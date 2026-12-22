"""History audit: one test per bug this repo has already fixed once.

Each test names the commit (or the source bug a module docstring records) whose
regression it catches. Every MEME binary is replaced at the subprocess
boundary: `subprocess.run` / `subprocess.Popen` are swapped for recorders that
replay a canned reply and write the files the binary would. `find_tool` stays
real; it resolves a stub executable in `tmp_path` that exits 99 if anything
ever reaches it unmocked.

Tests marked `xfail(strict=True)` reproduce bugs that are live on this commit:
a lesson from LESSONS.md applied to one wrapper and not carried to its sibling.
They use `raises=AssertionError`, so an unrelated crash is not counted as the
bug, and `strict`, so a fix turns them red until the marker is removed.
"""

from __future__ import annotations

import ast
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import completed

from memewrap.tomtom import _default_outdir
from memewrap import (
    AmeError,
    MemeToolNotFound,
    SeaError,
    StremeError,
    TomtomError,
    find_tool,
    match_count,
    read_ame,
    run_ame,
    run_sea,
    run_streme,
    run_tomtom,
    verify_meme_db,
)
from memewrap.fimo import (
    NO_QVALUES_IN_TEXT_MODE,
    FimoError,
    build_feature_matrix,
    run_fimo,
    run_fimo_parallel,
    split_fasta,
)
from memewrap.motifdb import MotifDb

TESTS_DIR = Path(__file__).resolve().parent

# FIMO 5.5.9 headers: `--text` has no q-value column worth the name (it is
# empty); `--oc`'s fimo.tsv carries a computed one.
FIMO_TEXT_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
FIMO_OC_HEADER = FIMO_TEXT_HEADER
FIMO_OC_TRAILER = (
    "\n"
    "# FIMO (Find Individual Motif Occurrences): Version 5.5.9\n"
    "# The format of this file is described at "
    "https://meme-suite.org/meme/doc/fimo-output-format.html.\n"
)


def _fimo_row(motif: str, seq: str, score: float, q: str = "") -> str:
    return f"{motif}\tplanted\t{seq}\t1\t8\t+\t{score}\t1e-05\t{q}\tTGTCTCTC\n"


SEA_HEADER = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
)
SEA_TABLE = (
    SEA_HEADER
    + "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16\t"
    "1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23\n"
    "\n# SEA (Simple Enrichment Analysis): Version 5.5.9\n"
)

AME_HEADER = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
)
AME_TABLE = (
    AME_HEADER
    + "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t4.37e-97\t8.08e-95\t1.62e-94\t"
    "185\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
    "\n# AME (Analysis of Motif Enrichment): Version 5.5.9\n"
)

TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)


def _tt_row(query: str, target: str, q: str) -> str:
    return f"{query}\t{target}\t0\t1e-06\t1e-04\t{q}\t8\tTGTCTCTC\tTGTCTCTC\t+\n"


TT_TRAILER = "\n# Tomtom (Motif Comparison Tool): Version 5.5.9\n"

STREME_TXT = "MEME version 5.5.9\n\nMOTIF 1-TGTCTCTC STREME-1\n"

MEME_DB = (
    "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
    "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
    "MOTIF PLANTED1 planted\n"
    "letter-probability matrix: alength= 4 w= 2 nsites= 100 E= 1e-30\n"
    "0.997 0.001 0.001 0.001\n0.001 0.001 0.001 0.997\n"
)


# --------------------------------------------------------------------------
# The subprocess boundary
# --------------------------------------------------------------------------


@dataclass
class Reply:
    """What one binary invocation does: exit status, streams, files written."""

    returncode: int = 0
    stdout: str = ""
    stderr: str = ""
    writes: dict[Path, str] = field(default_factory=dict)
    # Files written into whichever directory follows -oc / --oc in the argv.
    oc_files: dict[str, str] = field(default_factory=dict)


@dataclass
class FakeRun:
    """Replaces subprocess.run. Replays `replies` in order; records each argv."""

    replies: list[Reply] = field(default_factory=list)
    argvs: list[list[str]] = field(default_factory=list)

    def __call__(self, cmd, **kw):
        self.argvs.append(list(cmd))
        if not self.replies:
            raise AssertionError(f"binary launched with no reply queued: {cmd}")
        r = self.replies.pop(0)
        for p, text in r.writes.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        for flag in ("-oc", "--oc"):
            if r.oc_files and flag in cmd:
                oc = Path(cmd[cmd.index(flag) + 1])
                oc.mkdir(parents=True, exist_ok=True)
                for name, text in r.oc_files.items():
                    (oc / name).write_text(text)
        out = kw.get("stdout")
        if out is not None and hasattr(out, "write"):
            out.write(r.stdout)  # FIMO --text streams into the caller's handle
            return completed(cmd, r.returncode, None, r.stderr, kw)
        if kw.get("capture_output"):
            return completed(cmd, r.returncode, r.stdout, r.stderr, kw)
        return completed(cmd, r.returncode, None, r.stderr, kw)


@pytest.fixture
def fake_run(monkeypatch) -> FakeRun:
    fake = FakeRun()
    monkeypatch.setattr(subprocess, "run", fake)
    return fake


@dataclass
class FakePopen:
    """One `subprocess.Popen` child. Its reply is chosen by the chunk it scans."""

    cmd: list[str]
    fh: object
    reply: Reply
    text: bool = True
    communicated: bool = False

    @property
    def returncode(self) -> int | None:
        return self.reply.returncode if self.communicated else None

    def communicate(self):
        self.fh.write(self.reply.stdout)
        self.communicated = True
        # As the real pipe answers: str only when the call asked for text.
        err = self.reply.stderr
        return None, err if self.text else err.encode()


@dataclass
class PopenFactory:
    by_chunk: dict[str, Reply] = field(default_factory=dict)
    children: list[FakePopen] = field(default_factory=list)

    def __call__(self, cmd, stdout=None, stderr=None, text=None):
        child = FakePopen(
            list(cmd), stdout, self.by_chunk[Path(cmd[-1]).name], bool(text)
        )
        self.children.append(child)
        return child


@pytest.fixture
def fake_popen(monkeypatch) -> PopenFactory:
    factory = PopenFactory()
    monkeypatch.setattr(subprocess, "Popen", factory)
    return factory


@pytest.fixture
def bindir(tmp_path) -> Path:
    """Executable stubs for every tool; reaching one unmocked exits 99."""
    d = tmp_path / "bin"
    d.mkdir()
    for name in ("streme", "fimo", "tomtom", "sea", "ame"):
        p = d / name
        p.write_text("#!/bin/sh\nexit 99\n")
        p.chmod(0o755)
    return d


def _fasta(path: Path, records: list[tuple[str, str]]) -> Path:
    path.write_text("".join(f">{h}\n{s}\n" for h, s in records))
    return path


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    p = _fasta(tmp_path / "p.fa", [("s0", "ACGTACGTAC")])
    c = _fasta(tmp_path / "c.fa", [("c0", "TTTTGGGGCC")])
    m = tmp_path / "db.meme"
    m.write_text(MEME_DB)
    return p, c, m


# --------------------------------------------------------------------------
# 435f623: FIMO's q-values. Both paths hard-coded --text, which never
# computes them; the column was empty on every row and read as NaN.
# --------------------------------------------------------------------------


def test_run_fimo_default_is_oc_mode_and_keeps_fimos_qvalues(
    tmp_path, bindir, fake_run
):
    fasta, _, motifs = _inputs(tmp_path)
    out = tmp_path / "res" / "hits.tsv"
    workdir = out.parent / ".hits_fimo_oc"
    table = FIMO_OC_HEADER + _fimo_row("PLANTED1", "s0", 12.5, q="0.0123")
    fake_run.replies = [
        Reply(writes={workdir / "fimo.tsv": table + FIMO_OC_TRAILER}),
        Reply(stdout=FIMO_TEXT_HEADER + _fimo_row("PLANTED1", "s0", 12.5)),
    ]

    assert run_fimo(fasta, motifs, out, meme_bin=bindir) == out
    assert fake_run.argvs[0] == [
        str(bindir / "fimo"),
        "--oc",
        str(workdir),
        "--thresh",
        "1e-4",
        "--max-stored-scores",
        "100000",
        str(motifs),
        str(fasta),
    ]
    assert out.read_text() == table  # trailer and blank line stripped
    assert pd.read_csv(out, sep="\t")["q-value"].tolist() == [0.0123]

    # Contrast: text mode is still available, and is the one without q-values.
    run_fimo(fasta, motifs, out, meme_bin=bindir, text=True)
    assert fake_run.argvs[1] == [
        str(bindir / "fimo"),
        "--text",
        "--thresh",
        "1e-4",
        str(motifs),
        str(fasta),
    ]
    assert pd.read_csv(out, sep="\t")["q-value"].isna().tolist() == [True]


def test_run_fimo_parallel_warns_every_call_that_it_has_no_qvalues(
    tmp_path, bindir, fake_popen
):
    fasta = _fasta(tmp_path / "in.fa", [("s0", "ACGT"), ("s1", "TTTT")])
    _, _, motifs = _inputs(tmp_path)
    fake_popen.by_chunk = {
        "chunk_0.fa": Reply(stdout=FIMO_TEXT_HEADER + _fimo_row("M", "s0", 1.0)),
        "chunk_1.fa": Reply(stdout=""),
    }
    for _ in range(2):  # every call, not once per process
        with pytest.warns(UserWarning) as rec:
            merged = run_fimo_parallel(
                fasta, motifs, tmp_path / "par", n_chunks=2, meme_bin=bindir
            )
        assert [str(w.message) for w in rec] == [NO_QVALUES_IN_TEXT_MODE]
    assert merged.read_text() == FIMO_TEXT_HEADER + _fimo_row("M", "s0", 1.0)


# --------------------------------------------------------------------------
# 93e17f1: run_sea wrote SEA's stdout to sea.tsv, then found it was no table.
# --------------------------------------------------------------------------


def test_run_sea_that_raises_leaves_no_sea_tsv(tmp_path, bindir, fake_run):
    p, c, m = _inputs(tmp_path)
    out = tmp_path / "sea"
    tsv = out / "sea.tsv"
    fake_run.replies = [
        Reply(stdout=SEA_TABLE),
        Reply(stdout="5.5.9\n"),  # what SEA 5.5.9 prints for --version
        Reply(stdout="\n" + SEA_HEADER),  # a header behind a blank line
    ]
    assert run_sea(p, m, out, control=c, meme_bin=bindir) == tsv
    assert tsv.read_text() == SEA_TABLE  # positive control

    for extra in (["--version"], ["--x"]):
        with pytest.raises(SeaError) as e:
            run_sea(p, m, out, control=c, meme_bin=bindir, extra=extra)
        argv = [str(bindir / "sea"), "--text", "--p", str(p), "--n", str(c)]
        argv += ["--m", str(m), *extra]
        assert str(e.value) == (
            f"sea exited 0 but produced no results table at {tsv}\n"
            f"  command: {' '.join(argv)}\n"
            f"  stderr: "
        )
        assert sorted(os.listdir(out)) == []


# --------------------------------------------------------------------------
# 73a607d: FIMO writes NOTHING for a no-hit scan; build_feature_matrix raised
# EmptyDataError on it.
# --------------------------------------------------------------------------


def test_a_real_no_hit_scan_flows_through_run_fimo_into_a_zero_matrix(
    tmp_path, bindir, fake_run
):
    fasta, _, motifs = _inputs(tmp_path)
    out = tmp_path / "hits.tsv"
    workdir = tmp_path / ".hits_fimo_oc"
    # FIMO 5.5.9 --oc with no hit: a fimo.tsv of comments only.
    fake_run.replies = [
        Reply(writes={workdir / "fimo.tsv": FIMO_OC_TRAILER}),
        Reply(
            writes={
                workdir / "fimo.tsv": FIMO_OC_HEADER
                + _fimo_row("M2", "g1", 3.5)
                + _fimo_row("M2", "g1", 7.25)
                + _fimo_row("M1", "g0", -1.5)
                + _fimo_row("M1", "unlisted", 9.0)
                + FIMO_OC_TRAILER
            }
        ),
    ]

    run_fimo(fasta, motifs, out, meme_bin=bindir)
    assert out.read_text() == ""
    X = build_feature_matrix(out, ["g0", "g1", "g2"], ["M1", "M2"])
    assert X.shape == (3, 2)
    assert np.array_equal(X, np.zeros((3, 2)))

    # Positive control: hits land where the labels say, max per pair.
    run_fimo(fasta, motifs, out, meme_bin=bindir)
    X = build_feature_matrix(out, ["g0", "g1", "g2"], ["M1", "M2"])
    assert np.array_equal(X, np.array([[-1.5, 0.0], [0.0, 7.25], [0.0, 0.0]]))


# --------------------------------------------------------------------------
# 4e1815f: a FIMO run that raised left a table at its output path.
# --------------------------------------------------------------------------


def test_run_fimo_text_failure_leaves_nothing_at_out_tsv(tmp_path, bindir, fake_run):
    fasta, _, motifs = _inputs(tmp_path)
    out = tmp_path / "res" / "hits.tsv"
    good = FIMO_TEXT_HEADER + _fimo_row("PLANTED1", "s0", 12.5)
    fake_run.replies = [
        Reply(stdout=good),
        Reply(returncode=1, stdout="", stderr="FATAL: bad motif file\n"),
        Reply(stdout=good),
    ]
    run_fimo(fasta, motifs, out, meme_bin=bindir, text=True)
    assert out.read_text() == good  # positive control

    with pytest.raises(FimoError) as e:
        run_fimo(fasta, motifs, out, meme_bin=bindir, text=True)
    cmd = f"{bindir / 'fimo'} --text --thresh 1e-4 {motifs} {fasta}"
    assert str(e.value) == (
        f"fimo exited 1\n  command: {cmd}\n  stderr: FATAL: bad motif file"
    )
    # Neither the earlier table, nor an empty "no hits" file, nor the .part.
    assert sorted(os.listdir(out.parent)) == []

    run_fimo(fasta, motifs, out, meme_bin=bindir, text=True)
    assert sorted(os.listdir(out.parent)) == ["hits.tsv"]


def test_run_fimo_oc_failed_rerun_leaves_no_earlier_table(tmp_path, bindir, fake_run):
    fasta, _, motifs = _inputs(tmp_path)
    out = tmp_path / "hits.tsv"
    workdir = tmp_path / ".hits_fimo_oc"
    table = FIMO_OC_HEADER + _fimo_row("PLANTED1", "s0", 12.5, q="0.01")
    fake_run.replies = [
        Reply(writes={workdir / "fimo.tsv": table + FIMO_OC_TRAILER}),
        Reply(returncode=1, stderr="FATAL: no sequences\n"),
    ]
    run_fimo(fasta, motifs, out, meme_bin=bindir)
    assert out.read_text() == table  # positive control

    with pytest.raises(FimoError, match=r"\Afimo exited 1\n"):
        run_fimo(fasta, motifs, out, meme_bin=bindir)
    assert not out.exists()


def test_run_fimo_parallel_failed_rerun_leaves_no_merged_table(
    tmp_path, bindir, fake_popen
):
    fasta = _fasta(tmp_path / "in.fa", [("s0", "ACGT"), ("s1", "TTTT")])
    _, _, motifs = _inputs(tmp_path)
    outdir = tmp_path / "par"
    fake_popen.by_chunk = {
        "chunk_0.fa": Reply(stdout=FIMO_TEXT_HEADER + _fimo_row("M", "s0", 1.0)),
        "chunk_1.fa": Reply(stdout=FIMO_TEXT_HEADER + _fimo_row("M", "s1", 2.0)),
    }
    with pytest.warns(UserWarning):
        merged = run_fimo_parallel(fasta, motifs, outdir, n_chunks=2, meme_bin=bindir)
    assert merged.read_text() == (
        FIMO_TEXT_HEADER + _fimo_row("M", "s0", 1.0) + _fimo_row("M", "s1", 2.0)
    )

    fake_popen.by_chunk["chunk_1.fa"] = Reply(returncode=2, stderr="FATAL: x\n")
    with pytest.warns(UserWarning), pytest.raises(FimoError):
        run_fimo_parallel(fasta, motifs, outdir, n_chunks=2, meme_bin=bindir)
    assert not (outdir / "fimo.tsv").exists()


# --------------------------------------------------------------------------
# face95e: TOMTOM leaves -oc as it found it when it fails, so an earlier
# run's tomtom.tsv was read as this run's, or returned for a run that wrote
# none.
# --------------------------------------------------------------------------


def test_run_tomtom_rerun_into_one_outdir_never_returns_the_earlier_table(
    tmp_path, bindir, fake_run
):
    _, _, q = _inputs(tmp_path)
    out = tmp_path / "tt"
    tsv = out / "tomtom.tsv"
    table = TT_HEADER + _tt_row("PLANTED1", "PLANTED1", "6e-05") + TT_TRAILER
    fake_run.replies = [
        Reply(writes={tsv: table, out / "tomtom.html": "<html/>"}),
        Reply(returncode=1, stderr="FATAL: bad target\n"),
        Reply(returncode=0),  # exits 0, writes nothing
    ]
    assert run_tomtom(q, q, out, meme_bin=bindir) == tsv
    assert tsv.read_text() == table  # positive control

    cmd = f"{bindir / 'tomtom'} -oc {out} -thresh 0.5 -dist ed -min-overlap 4 {q} {q}"
    with pytest.raises(TomtomError) as e:
        run_tomtom(q, q, out, meme_bin=bindir)
    assert str(e.value) == (
        f"tomtom exited 1\n  command: {cmd}\n  stderr: FATAL: bad target"
    )
    assert sorted(os.listdir(out)) == ["tomtom.html"]

    tsv.write_text(table)  # an earlier table present again
    with pytest.raises(TomtomError) as e:
        run_tomtom(q, q, out, meme_bin=bindir)
    assert str(e.value) == (
        f"tomtom exited 0 but wrote no tomtom.tsv in {out}\n"
        f"  command: {cmd}\n  stderr: "
    )
    assert sorted(os.listdir(out)) == ["tomtom.html"]


# --------------------------------------------------------------------------
# 4ba690c: run_streme checked that a streme.txt existed, not that this run
# wrote it.
# --------------------------------------------------------------------------


def test_run_streme_never_returns_an_earlier_runs_streme_txt(
    tmp_path, bindir, fake_run
):
    p, c, _ = _inputs(tmp_path)
    out = tmp_path / "st"
    txt = out / "streme.txt"
    fake_run.replies = [
        Reply(writes={txt: STREME_TXT, out / "streme.html": "<html/>"}),
        Reply(returncode=0, stdout=STREME_TXT),  # --text: stdout, not --oc
        Reply(writes={txt: STREME_TXT}),
        # A bad letter: STREME truncates streme.txt to 0 bytes, then exits 1.
        Reply(returncode=1, stderr="ERROR: unknown letter 'o'\n", writes={txt: ""}),
    ]
    assert run_streme(p, c, out, meme_bin=bindir) == txt
    assert txt.read_text() == STREME_TXT  # positive control

    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, meme_bin=bindir, extra=["--text"])
    assert str(e.value) == (
        f"streme exited 0 but wrote no streme.txt in {out} (contents: ['streme.html'])"
        f"\n  command: {' '.join(fake_run.argvs[-1])}\n  stderr: "
    )

    run_streme(p, c, out, meme_bin=bindir)
    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, meme_bin=bindir)
    argv = [str(bindir / "streme"), "--p", str(p), "--n", str(c), "--oc", str(out)]
    argv += ["--minw", "8", "--maxw", "15", "--dna"]
    assert str(e.value) == (
        f"streme exited 1\n  command: {' '.join(argv)}\n"
        f"  stderr: ERROR: unknown letter 'o'"
    )
    assert sorted(os.listdir(out)) == ["streme.html"]


# --------------------------------------------------------------------------
# Source bugs recorded in the module docstrings (888e564), each fixed when the
# wrappers were mined. Driven here through the public entry points.
# --------------------------------------------------------------------------


def test_parallel_merge_keeps_the_header_when_chunk_zero_found_nothing(
    tmp_path, bindir, fake_popen
):
    """fimo.py docstring: the source kept chunk 0's line 0 as THE header and
    dropped line 0 of every later chunk, so an empty chunk 0 cost the header
    and pandas promoted a hit to column names."""
    fasta = _fasta(tmp_path / "in.fa", [("s0", "A"), ("s1", "C"), ("s2", "G")])
    _, _, motifs = _inputs(tmp_path)
    fake_popen.by_chunk = {
        "chunk_0.fa": Reply(stdout=""),
        "chunk_1.fa": Reply(stdout=FIMO_TEXT_HEADER + _fimo_row("M", "s1", 4.0)),
        "chunk_2.fa": Reply(stdout=FIMO_TEXT_HEADER + _fimo_row("M", "s2", 5.0)),
    }
    with pytest.warns(UserWarning):
        merged = run_fimo_parallel(
            fasta, motifs, tmp_path / "o", n_chunks=3, meme_bin=bindir
        )
    assert merged.read_text() == (
        FIMO_TEXT_HEADER + _fimo_row("M", "s1", 4.0) + _fimo_row("M", "s2", 5.0)
    )
    df = pd.read_csv(merged, sep="\t")
    assert df["sequence_name"].tolist() == ["s1", "s2"]
    assert df["score"].tolist() == [4.0, 5.0]


def test_split_fasta_never_writes_an_empty_chunk(tmp_path):
    """fimo.py split_fasta docstring: the source wrote `recs[i::n]` for every
    i < n, so more chunks than records gave empty FASTAs."""
    recs = [("a", "AC"), ("b", "GT"), ("c", "TT")]
    fasta = _fasta(tmp_path / "in.fa", recs)

    paths = split_fasta(fasta, tmp_path / "many", 8)
    assert [p.name for p in paths] == ["chunk_0.fa", "chunk_1.fa", "chunk_2.fa"]
    assert [p.read_text() for p in paths] == [">a\nAC\n", ">b\nGT\n", ">c\nTT\n"]
    assert sorted(os.listdir(tmp_path / "many")) == [p.name for p in paths]

    # Positive control: fewer chunks than records still deals round-robin.
    two = split_fasta(fasta, tmp_path / "two", 2)
    assert [p.read_text() for p in two] == [">a\nAC\n>c\nTT\n", ">b\nGT\n"]


def test_parallel_scan_reports_every_failed_chunk_and_waits_for_all(
    tmp_path, bindir, fake_popen
):
    """fimo.py: the source raised on the first failed chunk, leaving the other
    children running and unwaited."""
    fasta = _fasta(tmp_path / "in.fa", [("s0", "A"), ("s1", "C"), ("s2", "G")])
    _, _, motifs = _inputs(tmp_path)
    fake_popen.by_chunk = {
        "chunk_0.fa": Reply(returncode=1, stderr="FATAL: zero\n"),
        "chunk_1.fa": Reply(stdout=FIMO_TEXT_HEADER + _fimo_row("M", "s1", 4.0)),
        "chunk_2.fa": Reply(returncode=3, stderr="FATAL: two\n"),
    }
    with pytest.warns(UserWarning), pytest.raises(FimoError) as e:
        run_fimo_parallel(fasta, motifs, tmp_path / "o", n_chunks=3, meme_bin=bindir)
    argv = [" ".join(c.cmd) for c in fake_popen.children]
    assert str(e.value) == (
        "FIMO chunk(s) failed:\n"
        f"  fimo_0.txt (rc=1): FATAL: zero\n    command: {argv[0]}\n"
        f"  fimo_2.txt (rc=3): FATAL: two\n    command: {argv[2]}"
    )
    assert [c.communicated for c in fake_popen.children] == [True, True, True]
    assert all(c.fh.closed for c in fake_popen.children)

    # Positive control: the same scan with every chunk succeeding merges all.
    fake_popen.by_chunk["chunk_0.fa"] = Reply(stdout="")
    fake_popen.by_chunk["chunk_2.fa"] = Reply(stdout="")
    with pytest.warns(UserWarning):
        merged = run_fimo_parallel(
            fasta, motifs, tmp_path / "o", n_chunks=3, meme_bin=bindir
        )
    assert merged.read_text() == FIMO_TEXT_HEADER + _fimo_row("M", "s1", 4.0)


def test_streme_refuses_nmotifs_with_thresh_and_carries_stderr_on_failure(
    tmp_path, bindir, fake_run
):
    """streme.py docstring: the source passed --nmotifs with --thresh (STREME
    then ignores --thresh), and ran with check=True, whose message never
    showed STREME's stderr."""
    p, c, _ = _inputs(tmp_path)
    out = tmp_path / "st"
    with pytest.raises(ValueError) as e:
        run_streme(p, c, out, nmotifs=5, thresh=0.05, meme_bin=bindir)
    assert str(e.value) == (
        "nmotifs and thresh are mutually exclusive: STREME's --nmotifs "
        "overrides --thresh when > 0, so passing both makes thresh inert "
        "and the run stops at a fixed count regardless of significance. "
        "Pass one."
    )
    assert fake_run.argvs == []
    assert not out.exists()

    txt = out / "streme.txt"
    fake_run.replies = [
        Reply(writes={txt: STREME_TXT}),
        Reply(writes={txt: STREME_TXT}),
        Reply(returncode=1, stderr="sequences too short\n"),
    ]
    base = [str(bindir / "streme"), "--p", str(p), "--n", str(c), "--oc", str(out)]
    base += ["--minw", "8", "--maxw", "15", "--dna"]
    assert run_streme(p, c, out, nmotifs=5, meme_bin=bindir) == txt
    assert fake_run.argvs[-1] == [*base, "--nmotifs", "5"]
    assert run_streme(p, c, out, thresh=0.05, meme_bin=bindir) == txt
    assert fake_run.argvs[-1] == [*base, "--thresh", "0.05"]

    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, meme_bin=bindir)
    assert str(e.value) == (
        f"streme exited 1\n  command: {' '.join(base)}\n  stderr: sequences too short"
    )


def test_find_tool_wants_an_executable_file_not_a_path_that_exists(
    tmp_path, monkeypatch
):
    """tools.py docstring: the source's verify_tools used os.path.exists, true
    for a directory or a non-executable file named like the tool."""
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.delenv("MEME_BIN", raising=False)
    d = tmp_path / "meme"
    (d / "streme").mkdir(parents=True)  # a directory
    (d / "fimo").write_text("#!/bin/sh\n")  # a file without the x bit
    (d / "fimo").chmod(0o644)
    (d / "tomtom").write_text("#!/bin/sh\n")
    (d / "tomtom").chmod(0o755)

    for name, why in (
        ("streme", "is a directory, not an executable"),
        ("fimo", "exists but is not executable"),
    ):
        with pytest.raises(MemeToolNotFound) as e:
            find_tool(name, d)
        assert str(e.value) == (
            f"MEME-suite tool {name!r} rejected: {d / name} {why} "
            f"(searched: {d}, PATH). "
            f"Point at the install with the MEME_BIN environment variable or the "
            f"meme_bin= argument, e.g. MEME_BIN=~/miniconda3/envs/meme-suite/bin"
        )
    assert find_tool("tomtom", d) == d / "tomtom"  # positive control


def test_match_count_runs_tomtom_permissively_and_counts_at_q_thresh(
    tmp_path, bindir, fake_run
):
    """tomtom.py docstring: the source passed q_thresh as TOMTOM's -thresh AND
    re-filtered at it, so the written table held only what one threshold
    admitted and the pandas filter could never remove a row."""
    _, _, q = _inputs(tmp_path)
    tdir = tmp_path / "null_3"
    tdir.mkdir()
    t = tdir / "streme.txt"
    t.write_text(MEME_DB)
    outdir = _default_outdir(q, t)
    table = (
        TT_HEADER
        + _tt_row("A", "X", "0.05")
        + _tt_row("A", "Y", "0.01")
        + _tt_row("B", "X", "0.5")
        + _tt_row("C", "X", "0.1")
        + TT_TRAILER
    )
    fake_run.replies = [Reply(writes={outdir / "tomtom.tsv": table})]

    with pytest.raises(ValueError) as e:
        match_count(q, t, q_thresh=0.1, tomtom_thresh=0.05, meme_bin=bindir)
    assert str(e.value) == (
        "tomtom_thresh (0.05) is below q_thresh (0.1): TOMTOM would discard "
        "matches this function is meant to count, and the count would silently "
        "be a floor rather than the answer"
    )
    assert fake_run.argvs == []

    assert match_count(q, t, q_thresh=0.1, meme_bin=bindir) == 1  # A only; C is not <
    assert fake_run.argvs == [
        [
            str(bindir / "tomtom"),
            "-oc",
            str(outdir),
            "-no-ssc",
            "-thresh",
            "1.0",
            "-dist",
            "ed",
            "-min-overlap",
            "4",
            str(q),
            str(t),
        ]
    ]
    # The written table is the whole comparison, re-filterable without a rerun.
    assert (outdir / "tomtom.tsv").read_text() == table


def _oc(argv: list[str]) -> Path:
    return Path(argv[argv.index("-oc") + 1])


def test_match_count_gives_each_streme_output_its_own_outdir(
    tmp_path, bindir, fake_run
):
    """tomtom.py docstring: the source keyed the out dir on the query alone, so
    every null comparison of a permutation test overwrote the observed one's
    tomtom.tsv. STREME's output is always `streme.txt`, so the target's
    directory is what tells the comparisons apart."""
    _, _, q = _inputs(tmp_path)
    tables = {}
    for name in ("observed", "perm_0"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "streme.txt").write_text(MEME_DB)
        tables[name] = TT_HEADER + _tt_row("Q", name, "0.01") + TT_TRAILER
    fake_run.replies = [Reply(oc_files={"tomtom.tsv": t}) for t in tables.values()]

    for name in tables:
        assert match_count(q, tmp_path / name / "streme.txt", meme_bin=bindir) == 1
    assert [_oc(a) for a in fake_run.argvs] == [
        _default_outdir(q, tmp_path / "observed" / "streme.txt"),
        _default_outdir(q, tmp_path / "perm_0" / "streme.txt"),
    ]
    for name, table in tables.items():
        detail = _default_outdir(q, tmp_path / name / "streme.txt") / "tomtom.tsv"
        assert detail.read_text() == table


def test_verify_meme_db_does_not_take_an_html_error_page_for_a_database(tmp_path):
    """motifdb.py docstring: a JASPAR download that 404s lands on disk as a
    plausible file; the version header is what tells it from a database."""
    page = tmp_path / "jaspar.meme"
    page.write_text(
        "<!DOCTYPE html>\n<html><body>\nMOTIF not found\n404</body></html>\n"
    )
    db = verify_meme_db(page)
    assert db == MotifDb(path=page, n_motifs=1, meme_version=None, exists=True)
    assert db.ok is False
    with pytest.raises(ValueError) as e:
        db.require()
    assert str(e.value) == (
        f"{page} has no 'MEME version' header -- it is not a MEME-format "
        f"database. A failed download often lands here as an HTML error page."
    )

    good = tmp_path / "good.meme"
    good.write_text(MEME_DB)
    gdb = verify_meme_db(good)
    assert gdb == MotifDb(path=good, n_motifs=1, meme_version="4", exists=True)
    assert gdb.ok is True
    assert gdb.require() is gdb


# --------------------------------------------------------------------------
# 17bdee9 / LESSONS 2026-09-24: a skipif(verify_tools()) gate ran package
# code while conftest was imported, so mutmut's forced-fail probe became a
# conftest ImportError and every nightly mutation run aborted.
# --------------------------------------------------------------------------


def _import_time_package_calls(source: str) -> list[str]:
    """Names imported from memewrap that are CALLED outside any function body."""
    tree = ast.parse(source)
    pkg_names = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and (node.module or "").split(".")[0] == "memewrap"
        for alias in node.names
    }
    hits: list[str] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            # Decorators and defaults run at import; the body does not.
            for d in getattr(node, "decorator_list", []):
                visit(d)
            for d in [*node.args.defaults, *node.args.kw_defaults]:
                if d is not None:
                    visit(d)
            return
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in pkg_names
        ):
            hits.append(node.func.id)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return hits


def test_conftest_runs_no_package_code_at_import_time():
    conftest = (TESTS_DIR / "conftest.py").read_text()
    assert _import_time_package_calls(conftest) == []

    # Seen to fail: the gate as it was before 17bdee9.
    old = (
        "import pytest\n"
        "from memewrap.tools import verify_tools\n"
        "requires_meme = pytest.mark.skipif(\n"
        "    not all(verify_tools().values()), reason='MEME suite not installed')\n"
    )
    assert _import_time_package_calls(old) == ["verify_tools"]

    # Positive control: conftest still gates on verify_tools, inside fixtures.
    tree = ast.parse(conftest)
    in_fixtures = sorted(
        f.name
        for f in tree.body
        if isinstance(f, ast.FunctionDef)
        for n in ast.walk(f)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "verify_tools"
    )
    assert in_fixtures == ["_meme_enrichment", "_meme_suite"]


# --------------------------------------------------------------------------
# 2950673: run_ame wrote AME's stdout to ame.tsv before checking it was a
# table -- 93e17f1's run_sea bug, repeated in the sibling wrapper.
# --------------------------------------------------------------------------


def test_run_ame_that_raises_leaves_no_ame_tsv(tmp_path, bindir, fake_run):
    p, c, m = _inputs(tmp_path)
    out = tmp_path / "ame"
    tsv = out / "ame.tsv"
    fake_run.replies = [
        Reply(stdout=AME_TABLE),
        Reply(stdout="\n" + AME_HEADER),  # a header behind a blank line
    ]
    assert run_ame(p, m, out, control=c, meme_bin=bindir) == tsv
    assert tsv.read_text() == AME_TABLE  # positive control
    assert read_ame(tsv)["motif_ID"].tolist() == ["PLANTED1"]

    with pytest.raises(AmeError) as e:
        run_ame(p, m, out, control=c, meme_bin=bindir)
    argv = [str(bindir / "ame"), "--text", "--control", str(c), str(p), str(m)]
    assert str(e.value) == (
        f"ame exited 0 but produced no results table at {tsv}\n"
        f"  command: {' '.join(argv)}\n"
        f"  stderr: "
    )
    # Before 2950673 the rejected stdout was left at ame.tsv, where it parses
    # as "nothing enriched" (an empty, typed frame) for the next reader.
    assert sorted(os.listdir(out)) == []


# --------------------------------------------------------------------------
# Live bugs: a fixed lesson not carried to a sibling wrapper.
# --------------------------------------------------------------------------


def test_match_count_default_outdir_is_distinct_per_target(tmp_path, bindir, fake_run):
    _, _, q = _inputs(tmp_path)
    dbs = tmp_path / "dbs"
    dbs.mkdir()
    (dbs / "jaspar.meme").write_text(MEME_DB)
    (dbs / "homer.meme").write_text(MEME_DB)
    jaspar_table = TT_HEADER + _tt_row("Q", "JASPAR1", "0.01") + TT_TRAILER
    homer_table = TT_HEADER + _tt_row("Q", "HOMER1", "0.01") + TT_TRAILER
    fake_run.replies = [
        Reply(oc_files={"tomtom.tsv": jaspar_table}),
        Reply(oc_files={"tomtom.tsv": homer_table}),
    ]

    assert match_count(q, dbs / "jaspar.meme", meme_bin=bindir) == 1
    jaspar_dir = _oc(fake_run.argvs[-1])
    assert (jaspar_dir / "tomtom.tsv").read_text() == jaspar_table  # positive control

    assert match_count(q, dbs / "homer.meme", meme_bin=bindir) == 1
    homer_dir = _oc(fake_run.argvs[-1])
    # The bug: both land in tomtom_vs_dbs, and HOMER's table replaces JASPAR's.
    assert (jaspar_dir / "tomtom.tsv").read_text() == jaspar_table
    assert jaspar_dir != homer_dir


def test_run_fimo_oc_never_returns_an_earlier_scans_hits(tmp_path, bindir, fake_run):
    fasta, _, motifs = _inputs(tmp_path)
    other = _fasta(tmp_path / "other.fa", [("o0", "GGGGGGGG")])
    out = tmp_path / "hits.tsv"
    workdir = tmp_path / ".hits_fimo_oc"
    table = FIMO_OC_HEADER + _fimo_row("PLANTED1", "s0", 12.5, q="0.01")
    fake_run.replies = [
        Reply(writes={workdir / "fimo.tsv": table + FIMO_OC_TRAILER}),
        Reply(returncode=0),  # exits 0, writes no fimo.tsv
    ]
    run_fimo(fasta, motifs, out, meme_bin=bindir)
    assert out.read_text() == table  # positive control

    cmd = (
        f"{bindir / 'fimo'} --oc {workdir} --thresh 1e-4 --max-stored-scores 100000 "
        f"{motifs} {other}"
    )
    try:
        got = run_fimo(other, motifs, out, meme_bin=bindir)
    except FimoError as e:
        outcome = str(e)
    else:
        outcome = f"returned {got.name} holding {got.read_text()!r}"
    assert outcome == (
        f"fimo exited 0 but wrote no {workdir / 'fimo.tsv'}\n  command: {cmd}"
    )
    assert not out.exists()
