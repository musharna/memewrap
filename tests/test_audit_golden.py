"""Golden-output audit: every rendered table, file, argv and message, pinned whole.

Each expected value below was worked out by hand from the code path it pins,
not captured from the code under test: a golden value recorded from the code
would agree with any bug the code has. The MEME outputs that are REPLAYED
(the `REAL_*` strings) are the bytes MEME 5.5.9 wrote, as captured for the
per-module tests (test_tomtom.py, test_sea.py, test_ame.py, test_fimo.py); they
are copied here rather than imported so this file does not move when those do.

No MEME binary runs. `subprocess.run` / `subprocess.Popen` are replaced by a
fake that records the argv and then hands the wrapper's OWN keyword arguments
to the real subprocess machinery around a stub process, so `capture_output=`,
`text=`, `stdout=fh` and `check=` keep their real meaning. The executables in
`meme_bin` exit 99 if anything ever runs them, so a patch that did not bind
fails loudly. Nothing here touches the network.

Every test asserts a legitimate path's exact output (the positive control)
before, or beside, the failure it pins. Tests marked `xfail(strict=True)` are
live defects in the code as it stands; each names the line and the input.
"""

from __future__ import annotations

import contextlib
import subprocess
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from memewrap.ame import AME_SHUFFLE, AmeError, read_ame, run_ame
from memewrap.fimo import (
    NO_QVALUES_IN_TEXT_MODE,
    FimoError,
    build_feature_matrix,
    merge_fimo_tsvs,
    run_fimo,
    run_fimo_parallel,
    split_fasta,
)
from memewrap.motifdb import MotifDb, verify_meme_db
from memewrap.sea import SeaError, read_sea, run_sea
from memewrap.streme import StremeError, run_streme
from memewrap.tomtom import TomtomError, match_count, read_tomtom, run_tomtom
from memewrap.tools import MemeToolNotFound, find_tool, require_tools, verify_tools

_REAL_RUN = subprocess.run
_REAL_POPEN = subprocess.Popen

# Prints argv[1] to stdout and argv[2] to stderr, exits argv[3].
_STUB = (
    "import sys; sys.stdout.write(sys.argv[1]); sys.stderr.write(sys.argv[2]); "
    "sys.exit(int(sys.argv[3]))"
)
TOOLS = ("streme", "tomtom", "fimo", "sea", "ame")


# --------------------------------------------------------------------------
# Real MEME 5.5.9 outputs, replayed
# --------------------------------------------------------------------------

TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)
# `tomtom -oc multi -no-ssc -thresh 1.0 -dist ed -min-overlap 4 two.meme
# planted.meme two.meme`, <oc>/tomtom.tsv.
REAL_TT_MULTI_TSV = (
    TT_HEADER
    + "PLANTED1\tPLANTED1\t0\t2.96784e-05\t8.90353e-05\t8.90353e-05\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
    + "PLANTED1\tPLANTED1\t0\t2.96784e-05\t8.90353e-05\t8.90353e-05\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
    + "PLANTED1\tDECOY1\t1\t0.964507\t2.89352\t0.999992\t7\tTGTCTCTC\tCTGTAATC\t-\n"
    + "DECOY1\tDECOY1\t0\t3.50745e-05\t0.000105223\t0.000210447\t8\tGATTACAG\tGATTACAG\t+\n"
    + "DECOY1\tPLANTED1\t1\t0.972272\t2.91682\t0.999995\t7\tGATTACAG\tGAGAGACA\t-\n"
    + "DECOY1\tPLANTED1\t1\t0.972272\t2.91682\t0.999995\t7\tGATTACAG\tGAGAGACA\t-\n"
    + "\n"
    + "# Tomtom (Motif Comparison Tool): Version 5.5.9 compiled on May 27 2026 at 12:41:21\n"
    + "# The format of this file is described at https://meme-suite.org/meme/doc/tomtom-output-format.html.\n"
    + "# tomtom -oc multi -no-ssc -thresh 1.0 -dist ed -min-overlap 4 two.meme planted.meme two.meme\n"
)

# `sea --text --p p.fa --n c.fa --m db.meme`, stdout.
REAL_SEA_TSV = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
    "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16\t"
    "1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23\n"
    "2\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t12\t6.67\t24\t13.33\t0.52\t-1e-06\t"
    "9.89e-1\t-0.01\t1.98e0\t0.68\t9.89e-1\t-0.01\n"
    "\n"
    "# SEA (Simple Enrichment Analysis): Version 5.5.9 compiled on May 27 2026 at 12:41:20\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/sea-output-format.html.\n"
    "# sea --text --p p.fa --n c.fa --m db.meme\n"
)
SEA_HEADER = REAL_SEA_TSV.splitlines(keepends=True)[0]

# `ame --text --control c.fa p.fa db.meme`, stdout (method=fisher).
REAL_AME_TSV = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
    "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t4.37e-97\t8.08e-95\t1.62e-94\t"
    "185\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
    "2\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t1.00e0\t1.00e0\t2.00e0\t"
    "1\t200\t200\t200\t224\t0\t0.00\t1\t0.50\n"
    "\n"
    "# AME (Analysis of Motif Enrichment): Version 5.5.9 compiled on May 27 2026 at 12:40:54\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/ame-output-format.html.\n"
    "# ame --text --control c.fa p.fa db.meme\n"
)
AME_HEADER = REAL_AME_TSV.splitlines(keepends=True)[0]

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
# `fimo --text --thresh 1e-3 planted.meme two.fa`, stdout: q-value empty.
REAL_FIMO_TEXT = (
    FIMO_HEADER
    + "PLANTED1\tplanted\ts1\t5\t12\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    + "PLANTED1\tplanted\ts2\t3\t10\t-\t16\t1.47e-05\t\tTGTCTCTC\n"
)
# `fimo --oc oc ...`, oc/fimo.tsv: rows with q-values, a blank line, provenance.
REAL_FIMO_OC_ROWS = (
    FIMO_HEADER
    + "PLANTED1\tplanted\ts1\t5\t12\t+\t16\t1.47e-05\t0.00022\tTGTCTCTC\n"
    + "PLANTED1\tplanted\ts2\t3\t10\t-\t16\t1.47e-05\t0.00022\tTGTCTCTC\n"
)
REAL_FIMO_OC_TSV = (
    REAL_FIMO_OC_ROWS
    + "\n"
    + "# FIMO (Find Individual Motif Occurrences): Version 5.5.9 compiled on May 27 2026 at 12:41:17\n"
    + "# The format of this file is described at https://meme-suite.org/meme/doc/fimo-output-format.html#tsv_results.\n"
    + "# fimo --oc oc --thresh 1e-3 --max-stored-scores 100000 planted.meme two.fa\n"
)
# `fimo --text --thresh 1e-3 two.fa two.fa` (a FASTA as the motif file): exit 1.
REAL_FIMO_FAIL_STDERR = (
    "Warning: text mode turns off computation of q-values\n"
    "There were no convincing matches to any MEME Suite motif format.\n"
    "FATAL: An error occurred reading the motif file.\n\n"
)

MEME_DB = (
    "MEME version 5\n\n"
    "ALPHABET= ACGT\n\n"
    "strands: + -\n\n"
    "Background letter frequencies\n"
    "A 0.25 C 0.25 G 0.25 T 0.25\n\n"
    "MOTIF MA0001.3 AGL3\n"
    "letter-probability matrix: alength= 4 w= 2 nsites= 20 E= 0\n"
    "0.9 0.0 0.1 0.0\n0.0 1.0 0.0 0.0\n\n"
    "MOTIF MA0005.2 AG\n"
    "letter-probability matrix: alength= 4 w= 2 nsites= 20 E= 0\n"
    "0.0 0.0 0.0 1.0\n0.5 0.0 0.5 0.0\n"
)


# --------------------------------------------------------------------------
# The subprocess boundary
# --------------------------------------------------------------------------


@dataclass
class FakeMeme:
    """`subprocess.run` for every wrapper: records argv, writes what the tool
    would write into its `-oc`/`--oc` directory, then runs a stub that prints
    `stdout`/`stderr` and exits `returncode` under the caller's own kwargs."""

    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    # file name -> text, or -> callable(argv) giving the text, written into -oc.
    writes: dict[str, str | Callable[[list[str]], str]] = field(default_factory=dict)
    argvs: list[list[str]] = field(default_factory=list)

    def run(self, cmd, **kwargs):
        argv = list(cmd)
        self.argvs.append(argv)
        oc = next(
            (argv[i + 1] for i, a in enumerate(argv) if a in ("-oc", "--oc")), None
        )
        if oc is not None:
            Path(oc).mkdir(parents=True, exist_ok=True)
            for name, text in self.writes.items():
                (Path(oc) / name).write_text(text(argv) if callable(text) else text)
        stub = [sys.executable, "-I", "-S", "-c", _STUB]
        return _REAL_RUN(
            [*stub, self.stdout, self.stderr, str(self.returncode)], **kwargs
        )


@dataclass
class FakePopen:
    """`subprocess.Popen` for run_fimo_parallel, keyed by the chunk FASTA name."""

    stdout_for: dict[str, str] = field(default_factory=dict)
    fail: dict[str, tuple[str, int]] = field(default_factory=dict)
    argvs: list[list[str]] = field(default_factory=list)

    def popen(self, cmd, **kwargs):
        argv = list(cmd)
        self.argvs.append(argv)
        chunk = Path(argv[-1]).name
        stderr, rc = self.fail.get(chunk, ("", 0))
        stdout = "" if rc else self.stdout_for.get(chunk, "")
        stub = [sys.executable, "-I", "-S", "-c", _STUB, stdout, stderr, str(rc)]
        return _REAL_POPEN(stub, **kwargs)


@pytest.fixture
def bindir(tmp_path, monkeypatch) -> Path:
    """A meme_bin holding every tool, and nothing else findable."""
    d = tmp_path / "meme_bin"
    d.mkdir()
    for name in TOOLS:
        exe = d / name
        exe.write_text(f"#!/bin/sh\necho 'stub {name} ran: not patched' >&2\nexit 99\n")
        exe.chmod(0o755)
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty_PATH"))
    return d


@pytest.fixture
def fake(bindir, monkeypatch) -> FakeMeme:
    f = FakeMeme()
    monkeypatch.setattr(subprocess, "run", f.run)
    return f


def _files(d: Path, *names: str, text: str = MEME_DB) -> list[Path]:
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for n in names:
        (d / n).write_text(text)
        out.append(d / n)
    return out


def _fasta(path: Path, records: list[tuple[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f">{h}\n{s}\n" for h, s in records))
    return path


# --------------------------------------------------------------------------
# tools: the setup messages
# --------------------------------------------------------------------------


def test_tool_lookup_messages_are_pinned_whole(tmp_path, monkeypatch):
    d = tmp_path / "bin"
    d.mkdir()
    (d / "streme").write_text("#!/bin/sh\n")
    (d / "streme").chmod(0o755)
    (d / "fimo").write_text("not executable\n")  # exists, no x bit
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty_PATH"))

    # Positive controls: an executable resolves, by argument and by MEME_BIN.
    assert find_tool("streme", d) == d / "streme"
    assert verify_tools(("streme", "fimo"), d) == {"streme": d / "streme", "fimo": None}
    monkeypatch.setenv("MEME_BIN", str(d))
    assert find_tool("streme") == d / "streme"
    monkeypatch.delenv("MEME_BIN")

    with pytest.raises(MemeToolNotFound) as e:
        find_tool("fimo", d)
    assert str(e.value) == (
        f"MEME-suite tool 'fimo' not found (searched: {d}, PATH). Point at the "
        "install with the MEME_BIN environment variable or the meme_bin= "
        "argument, e.g. MEME_BIN=~/miniconda3/envs/meme-suite/bin"
    )
    with pytest.raises(MemeToolNotFound) as e:
        require_tools(("streme", "fimo", "tomtom"), d)
    assert str(e.value) == (
        f"missing MEME-suite tools: ['fimo', 'tomtom'] (searched {d} then PATH)"
    )
    with pytest.raises(MemeToolNotFound) as e:
        require_tools(("streme",))
    assert str(e.value) == "missing MEME-suite tools: ['streme'] (searched PATH)"


# --------------------------------------------------------------------------
# motifdb: the record and its messages
# --------------------------------------------------------------------------


def test_verify_meme_db_records_and_require_messages(tmp_path):
    db = tmp_path / "jaspar.meme"
    db.write_text(MEME_DB)
    rec = verify_meme_db(db)
    assert rec == MotifDb(path=db, n_motifs=2, meme_version="5", exists=True)
    assert rec.ok is True
    assert rec.require(2) is rec
    with pytest.raises(ValueError) as e:
        rec.require(3)
    assert str(e.value) == (
        f"{db} has 2 motifs, expected at least 3. A truncated download parses "
        "cleanly and simply finds fewer hits, which reads as a biological result."
    )

    html = tmp_path / "404.meme"
    html.write_text("<!DOCTYPE html>\n<html><body>MOTIF not found</body></html>\n")
    rec = verify_meme_db(html)
    assert rec == MotifDb(path=html, n_motifs=0, meme_version=None, exists=True)
    assert rec.ok is False
    with pytest.raises(ValueError) as e:
        rec.require()
    assert str(e.value) == (
        f"{html} has no 'MEME version' header -- it is not a MEME-format "
        "database. A failed download often lands here as an HTML error page."
    )

    gone = tmp_path / "gone.meme"
    assert verify_meme_db(gone) == MotifDb(
        path=gone, n_motifs=0, meme_version=None, exists=False
    )
    with pytest.raises(FileNotFoundError) as e:
        verify_meme_db(gone).require()
    assert str(e.value) == f"motif database does not exist: {gone}"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="motifdb.py:29 _VERSION_RE's \\s+ crosses the line break: a bare "
    "'MEME version' line takes the NEXT line's first token as the version",
)
def test_a_meme_version_line_without_a_number_has_no_version(tmp_path):
    good = tmp_path / "good.meme"
    good.write_text("MEME version 4\n\nALPHABET= ACGT\n\nMOTIF M1 alt\n")
    assert verify_meme_db(good).meme_version == "4"  # positive control

    bare = tmp_path / "bare.meme"
    bare.write_text("MEME version\n\nALPHABET= ACGT\n\nMOTIF M1 alt\n")
    rec = verify_meme_db(bare)
    # Observed: meme_version == "ALPHABET=", so .ok is True and require() passes.
    assert rec.meme_version is None
    assert rec.ok is False


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="motifdb.py:28 _MOTIF_RE's \\s+ crosses the line break: a 'MOTIF' "
    "line with no identifier is counted as a motif",
)
def test_a_motif_line_without_an_identifier_is_not_counted(tmp_path):
    head = "MEME version 4\n\nALPHABET= ACGT\n\n"
    matrix = "letter-probability matrix: alength= 4 w= 1 nsites= 1 E= 0\n0.25 0.25 0.25 0.25\n"
    good = tmp_path / "good.meme"
    good.write_text(head + "MOTIF M1\n" + matrix)
    assert verify_meme_db(good).n_motifs == 1  # positive control

    nameless = tmp_path / "nameless.meme"
    nameless.write_text(head + "MOTIF\n" + matrix)
    # Observed: n_motifs == 1 ("MOTIF\nl" matches), so require() accepts it.
    assert verify_meme_db(nameless).n_motifs == 0


# --------------------------------------------------------------------------
# TOMTOM
# --------------------------------------------------------------------------


def test_run_tomtom_argv_table_and_both_failure_messages(tmp_path, fake, bindir):
    q, t1, t2 = _files(tmp_path / "in", "q.meme", "t1.meme", "t2.meme")
    out = tmp_path / "tt"
    fake.writes = {"tomtom.tsv": REAL_TT_MULTI_TSV}
    tsv = run_tomtom(
        q, [t1, t2], out, dist="pearson", min_overlap=5, no_ssc=True, meme_bin=bindir
    )
    argv = [
        str(bindir / "tomtom"),
        *("-oc", str(out), "-no-ssc", "-thresh", "0.5", "-dist", "pearson"),
        *("-min-overlap", "5", str(q), str(t1), str(t2)),
    ]
    assert fake.argvs == [argv]
    assert tsv == out / "tomtom.tsv"
    assert tsv.read_text() == REAL_TT_MULTI_TSV

    fake.writes, fake.returncode = {}, 1
    fake.stderr = "Reading motifs.\nFATAL: bad motif file\n\n"
    with pytest.raises(TomtomError) as e:
        run_tomtom(
            q,
            [t1, t2],
            out,
            dist="pearson",
            min_overlap=5,
            no_ssc=True,
            meme_bin=bindir,
        )
    assert str(e.value) == (
        f"tomtom exited 1\n  command: {' '.join(argv)}\n"
        "  stderr: Reading motifs.\nFATAL: bad motif file"
    )
    assert not tsv.exists()

    fake.returncode, fake.stderr = 0, ""
    with pytest.raises(TomtomError) as e:
        run_tomtom(q, t1, out, meme_bin=bindir)
    assert str(e.value) == f"tomtom exited 0 but wrote no tomtom.tsv in {out}"
    assert fake.argvs[-1] == [
        str(bindir / "tomtom"),
        *("-oc", str(out), "-thresh", "0.5", "-dist", "ed", "-min-overlap", "4"),
        *(str(q), str(t1)),
    ]


def test_read_tomtom_and_match_count_on_the_real_multi_table(tmp_path, fake, bindir):
    p = tmp_path / "tomtom.tsv"
    p.write_text(REAL_TT_MULTI_TSV)
    df = read_tomtom(p)
    assert list(df.columns) == TT_HEADER.rstrip("\n").split("\t")
    assert len(df) == 6  # no phantom row from the blank line or the trailer
    assert list(df["Query_ID"]) == ["PLANTED1"] * 3 + ["DECOY1"] * 3
    assert list(df["Target_ID"]) == [
        "PLANTED1",
        "PLANTED1",
        "DECOY1",
        "DECOY1",
        "PLANTED1",
        "PLANTED1",
    ]
    assert list(df["Optimal_offset"]) == [0, 0, 1, 0, 1, 1]
    assert list(df["Overlap"]) == [8, 8, 7, 8, 7, 7]
    assert list(df["Orientation"]) == ["+", "+", "-", "+", "-", "-"]
    assert list(df["q-value"]) == pytest.approx(
        [8.90353e-05, 8.90353e-05, 0.999992, 0.000210447, 0.999995, 0.999995],
        rel=1e-12,
        abs=0,
    )

    q, t = _files(tmp_path / "in", "q.meme", "t.meme")
    out = tmp_path / "mc"
    fake.writes = {"tomtom.tsv": REAL_TT_MULTI_TSV}
    # Distinct QUERY motifs under q: both at 0.1, PLANTED1 only at 9e-5, none at 8.9e-5.
    assert match_count(q, t, outdir=out, meme_bin=bindir) == 2
    assert match_count(q, t, q_thresh=9e-5, outdir=out, meme_bin=bindir) == 1
    assert match_count(q, t, q_thresh=8.9e-5, outdir=out, meme_bin=bindir) == 0
    assert fake.argvs[0] == [
        str(bindir / "tomtom"),
        *("-oc", str(out), "-no-ssc", "-thresh", "1.0", "-dist", "ed"),
        *("-min-overlap", "4", str(q), str(t)),
    ]
    fake.writes = {"tomtom.tsv": TT_HEADER}  # TOMTOM's no-match table
    assert match_count(q, t, outdir=out, meme_bin=bindir) == 0

    # q < q_thresh is strict. 0.5 is exact in binary, so the boundary is exact.
    fake.writes = {
        "tomtom.tsv": TT_HEADER + "Q1\tT1\t0\t1e-06\t1e-04\t0.5\t8\tA\tA\t+\n"
    }
    assert match_count(q, t, q_thresh=0.5, outdir=out, meme_bin=bindir) == 0
    assert match_count(q, t, q_thresh=0.5000001, outdir=out, meme_bin=bindir) == 1


def _table_naming_target(argv: list[str]) -> str:
    """A tomtom.tsv whose one row names the target file it compared against."""
    target = Path(argv[-1]).stem
    return TT_HEADER + f"Q1\t{target}\t0\t1e-06\t1e-04\t0.001\t8\tA\tA\t+\n"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="tomtom.py:185 match_count's default outdir is keyed on the target's "
    "DIRECTORY, so two targets in one directory share an outdir and the second "
    "comparison overwrites the first's tomtom.tsv",
)
def test_targets_in_one_directory_get_their_own_default_outdirs(tmp_path, fake, bindir):
    (q,) = _files(tmp_path / "q", "query.meme")
    fake.writes = {"tomtom.tsv": _table_naming_target}

    # Positive control: targets in different directories (STREME's streme.txt
    # layout) get different outdirs, and each keeps its own table.
    (a,) = _files(tmp_path / "rep_a", "streme.txt")
    (b,) = _files(tmp_path / "rep_b", "streme.txt")
    assert match_count(q, a, meme_bin=bindir) == 1
    assert match_count(q, b, meme_bin=bindir) == 1
    assert fake.argvs[0][2] == str(tmp_path / "q" / "tomtom_vs_rep_a")
    assert fake.argvs[1][2] == str(tmp_path / "q" / "tomtom_vs_rep_b")

    # A permutation test's null sets as sibling files: observed, then a null.
    observed, null = _files(tmp_path / "sets", "observed.meme", "null_001.meme")
    assert match_count(q, observed, meme_bin=bindir) == 1
    assert match_count(q, null, meme_bin=bindir) == 1
    # Observed: both runs used <q>/tomtom_vs_sets, and the observed detail is gone.
    assert fake.argvs[2][2] != fake.argvs[3][2]
    observed_tsv = Path(fake.argvs[2][2]) / "tomtom.tsv"
    assert read_tomtom(observed_tsv)["Target_ID"].tolist() == ["observed"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="tomtom.py:135 read_tomtom infers Query_ID's dtype, so numeric-looking "
    "IDs '1' and '01' both read as 1 and match_count counts them once",
)
def test_numeric_looking_query_ids_are_counted_as_distinct(tmp_path, fake, bindir):
    q, t = _files(tmp_path / "in", "q.meme", "t.meme")

    def table(*ids):
        rows = "".join(f"{i}\tT1\t0\t1e-06\t1e-04\t0.001\t8\tA\tA\t+\n" for i in ids)
        return TT_HEADER + rows

    fake.writes = {"tomtom.tsv": table("M1", "M01")}
    assert match_count(q, t, outdir=tmp_path / "a", meme_bin=bindir) == 2  # control

    fake.writes = {"tomtom.tsv": table("1", "01")}
    tsv = tmp_path / "b" / "tomtom.tsv"
    # Observed: 1, and read_tomtom gives Query_ID == [1, 1].
    assert match_count(q, t, outdir=tmp_path / "b", meme_bin=bindir) == 2
    assert read_tomtom(tsv)["Query_ID"].tolist() == ["1", "01"]


# --------------------------------------------------------------------------
# STREME
# --------------------------------------------------------------------------

STREME_TXT = (
    "MEME version 5.5.9\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
    "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
    "MOTIF 1-TGTCTCTC STREME-1\n"
    "letter-probability matrix: alength= 4 w= 1 nsites= 180 E= 1.2e-020\n"
    " 0.000000 0.000000 0.000000 1.000000\n"
)


def test_run_streme_argv_for_each_stopping_rule_and_its_output(tmp_path, fake, bindir):
    p = _fasta(tmp_path / "p.fa", [("a", "ACGT" * 10)])
    c = _fasta(tmp_path / "c.fa", [("b", "TGCA" * 10)])
    out = tmp_path / "st"
    fake.writes = {"streme.txt": STREME_TXT}
    exe = str(bindir / "streme")

    res = run_streme(
        p, c, out, minw=6, maxw=10, thresh=0.01, order=1,
        extra=["--seed", "7"], meme_bin=bindir,
    )  # fmt: skip
    assert res == out / "streme.txt"
    assert res.read_text() == STREME_TXT
    assert run_streme(p, c, out, nmotifs=5, dna=False, meme_bin=bindir) == res
    assert fake.argvs == [
        [
            *(exe, "--p", str(p), "--n", str(c), "--oc", str(out)),
            *("--minw", "6", "--maxw", "10", "--dna", "--order", "1"),
            *("--thresh", "0.01", "--seed", "7"),
        ],
        [
            *(exe, "--p", str(p), "--n", str(c), "--oc", str(out)),
            *("--minw", "8", "--maxw", "15", "--nmotifs", "5"),
        ],
    ]


def test_run_streme_failure_messages_and_what_each_leaves(tmp_path, fake, bindir):
    p = _fasta(tmp_path / "p.fa", [("a", "ACGT" * 10)])
    c = _fasta(tmp_path / "c.fa", [("b", "TGCA" * 10)])
    out = tmp_path / "st"
    fake.writes = {"streme.txt": STREME_TXT}
    good = run_streme(p, c, out, meme_bin=bindir)
    assert good.read_text() == STREME_TXT  # positive control
    argv = [
        str(bindir / "streme"),
        *("--p", str(p), "--n", str(c), "--oc", str(out)),
        *("--minw", "8", "--maxw", "15", "--dna"),
    ]

    # A bad sequence: STREME truncates streme.txt to 0 bytes, then exits 1.
    fake.writes, fake.returncode = {"streme.txt": ""}, 1
    fake.stderr = "  The primary sequences are too short.\n"
    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, meme_bin=bindir)
    assert str(e.value) == (
        f"streme exited 1\n  command: {' '.join(argv)}\n"
        "  stderr: The primary sequences are too short."
    )
    assert not good.exists()

    fake.writes, fake.returncode, fake.stderr = {"streme.html": "<html/>"}, 0, ""
    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, meme_bin=bindir)
    assert str(e.value) == (
        f"streme exited 0 but wrote no streme.txt in {out} (contents: ['streme.html'])"
    )


def test_run_streme_argument_errors_are_pinned_and_launch_nothing(
    tmp_path, fake, bindir
):
    p = _fasta(tmp_path / "p.fa", [("a", "ACGT" * 10)])
    c = _fasta(tmp_path / "c.fa", [("b", "TGCA" * 10)])
    out = tmp_path / "st"
    cases = [
        (
            {"nmotifs": 3, "thresh": 0.05},
            ValueError,
            "nmotifs and thresh are mutually exclusive: STREME's --nmotifs "
            "overrides --thresh when > 0, so passing both makes thresh inert and "
            "the run stops at a fixed count regardless of significance. Pass one.",
        ),
        ({"nmotifs": 0}, ValueError, "nmotifs must be positive, got 0"),
        ({"minw": 2}, ValueError, "minw must be >= 3 (STREME's floor), got 2"),
        ({"minw": 8, "maxw": 5}, ValueError, "maxw (5) is below minw (8)"),
    ]
    for kwargs, exc, msg in cases:
        with pytest.raises(exc) as e:
            run_streme(p, c, out, meme_bin=bindir, **kwargs)
        assert str(e.value) == msg, kwargs
    with pytest.raises(FileNotFoundError) as e:
        run_streme(tmp_path / "nope.fa", c, out, meme_bin=bindir)
    assert str(e.value) == f"primary FASTA does not exist: {tmp_path / 'nope.fa'}"
    assert fake.argvs == []
    assert not out.exists()

    fake.writes = {"streme.txt": STREME_TXT}  # positive control: a legal call runs
    assert run_streme(p, c, out, minw=3, maxw=3, nmotifs=1, meme_bin=bindir).is_file()
    assert len(fake.argvs) == 1


# --------------------------------------------------------------------------
# SEA
# --------------------------------------------------------------------------


def test_run_sea_argv_and_the_table_it_writes_and_reads(tmp_path, fake, bindir):
    p = _fasta(tmp_path / "p.fa", [("a", "ACGT" * 10)])
    c = _fasta(tmp_path / "c.fa", [("b", "TGCA" * 10)])
    m1, m2 = _files(tmp_path / "db", "a.meme", "b.meme")
    out = tmp_path / "sea"
    exe = str(bindir / "sea")
    fake.stdout = REAL_SEA_TSV

    tsv = run_sea(
        p, [m1, m2], out, control=c, thresh=0.05, threshold_on="qvalue",
        order=1, seed=3, extra=["--align", "center"], meme_bin=bindir,
    )  # fmt: skip
    assert fake.argvs[-1] == [
        *(exe, "--text", "--p", str(p), "--n", str(c), "--m", str(m1), "--m", str(m2)),
        *("--thresh", "0.05", "--qvalue", "--order", "1", "--seed", "3"),
        *("--align", "center"),
    ]
    assert tsv == out / "sea.tsv"
    assert tsv.read_text() == REAL_SEA_TSV

    df = read_sea(tsv)
    assert list(df["RANK"]) == [1, 2]
    assert list(df["ID"]) == ["PLANTED1", "DECOY1"]
    assert list(df["TP"]) == [156, 12]
    assert list(df["FP"]) == [0, 24]
    assert list(df["SCORE_THR"]) == pytest.approx([16.0, -1e-06], rel=1e-12, abs=0)
    assert list(df["EVALUE"]) == pytest.approx([2.16e-76, 1.98], rel=1e-12, abs=0)
    assert list(df["LOG_QVALUE"]) == pytest.approx([-174.23, -0.01], rel=1e-12, abs=0)

    # --oc mode: SEA writes the table itself; nothing goes to stdout.
    fake.stdout, fake.writes = "", {"sea.tsv": REAL_SEA_TSV}
    assert (
        run_sea(p, m1, out, text=False, threshold_on="pvalue", meme_bin=bindir) == tsv
    )
    assert fake.argvs[-1] == [
        exe,
        "--oc",
        str(out),
        "--p",
        str(p),
        "--m",
        str(m1),
        "--pvalue",
    ]
    assert tsv.read_text() == REAL_SEA_TSV


def test_run_sea_failure_and_argument_messages(tmp_path, fake, bindir):
    p = _fasta(tmp_path / "p.fa", [("a", "ACGT" * 10)])
    (m,) = _files(tmp_path / "db", "a.meme")
    out = tmp_path / "sea"
    argv = [str(bindir / "sea"), "--text", "--p", str(p), "--m", str(m)]
    fake.stdout = REAL_SEA_TSV
    good = run_sea(p, m, out, meme_bin=bindir)
    assert good.read_text() == REAL_SEA_TSV  # positive control

    fake.stdout, fake.returncode = SEA_HEADER, 1
    fake.stderr = "FATAL: Template does not contain data section.\n"
    with pytest.raises(SeaError) as e:
        run_sea(p, m, out, meme_bin=bindir)
    assert str(e.value) == (
        f"sea exited 1\n  command: {' '.join(argv)}\n"
        "  stderr: FATAL: Template does not contain data section."
    )
    assert not good.exists()

    # Exit 0, and a header behind a blank line: pandas would read it as a table.
    fake.stdout, fake.returncode, fake.stderr = "\n" + REAL_SEA_TSV, 0, ""
    with pytest.raises(SeaError) as e:
        run_sea(p, m, out, meme_bin=bindir)
    assert str(e.value) == (
        f"sea exited 0 but produced no results table at {good}\n"
        f"  command: {' '.join(argv)}\n  stderr: "
    )
    assert not good.exists()

    n = len(fake.argvs)
    for kwargs, msg in [
        (
            {"threshold_on": "fdr"},
            "threshold_on must be one of ['evalue', 'pvalue', 'qvalue'], got 'fdr'",
        ),
        ({"thresh": 0}, "thresh must be positive, got 0"),
        (
            {"thresh": 2, "threshold_on": "qvalue"},
            "thresh must be in (0, 1] when threshold_on='qvalue', got 2; "
            "only an E-value threshold may exceed 1",
        ),
    ]:
        with pytest.raises(ValueError) as e:
            run_sea(p, m, out, meme_bin=bindir, **kwargs)
        assert str(e.value) == msg
    with pytest.raises(ValueError) as e:
        run_sea(p, [], out, meme_bin=bindir)
    assert str(e.value) == "no motif files given"
    assert len(fake.argvs) == n


# --------------------------------------------------------------------------
# AME
# --------------------------------------------------------------------------


def test_run_ame_argv_and_the_table_it_writes_and_reads(tmp_path, fake, bindir):
    p = _fasta(tmp_path / "p.fa", [("a", "ACGT" * 10)])
    (m,) = _files(tmp_path / "db", "a.meme")
    out = tmp_path / "ame"
    exe = str(bindir / "ame")
    fake.stdout = REAL_AME_TSV

    tsv = run_ame(
        p, [m], out, control=AME_SHUFFLE, method="fisher", scoring="avg",
        evalue_report_threshold=0.5, seed=0, extra=["--kmer", "2"], meme_bin=bindir,
    )  # fmt: skip
    assert run_ame(p, m, out, control=None, meme_bin=bindir) == tsv
    assert fake.argvs == [
        [
            *(exe, "--text", "--control", "--shuffle--", "--method", "fisher"),
            *("--scoring", "avg", "--evalue-report-threshold", "0.5", "--seed", "0"),
            *("--kmer", "2", str(p), str(m)),
        ],
        [exe, "--text", str(p), str(m)],
    ]
    assert tsv == out / "ame.tsv"
    assert tsv.read_text() == REAL_AME_TSV

    df = read_ame(tsv)
    assert list(df["rank"]) == [1, 2]
    assert list(df["motif_ID"]) == ["PLANTED1", "DECOY1"]
    assert list(df["tests"]) == [185, 1]
    assert list(df["TP"]) == [185, 0]
    assert list(df["FP"]) == [0, 1]
    assert list(df["%TP"]) == [92.5, 0.0]
    assert list(df["%FP"]) == [0.0, 0.5]
    assert list(df["E-value"]) == pytest.approx([1.62e-94, 2.0], rel=1e-12, abs=0)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="ame.py:156 run_ame writes AME's stdout to ame.tsv BEFORE checking it "
    "is a table, so an AmeError leaves that stdout behind as ame.tsv",
)
def test_ame_stdout_that_is_not_a_table_is_not_left_as_ame_tsv(tmp_path, fake, bindir):
    p = _fasta(tmp_path / "p.fa", [("a", "ACGT" * 10)])
    (m,) = _files(tmp_path / "db", "a.meme")
    out = tmp_path / "ame"
    tsv = out / "ame.tsv"
    fake.stdout = REAL_AME_TSV
    assert run_ame(p, m, out, control=None, meme_bin=bindir).read_text() == REAL_AME_TSV

    # Exit 0 with the table behind a blank line: refused, as run_sea refuses it.
    fake.stdout = "\n" + REAL_AME_TSV
    with pytest.raises(AmeError) as e:
        run_ame(p, m, out, control=None, meme_bin=bindir)
    argv = [str(bindir / "ame"), "--text", str(p), str(m)]
    assert str(e.value) == (
        f"ame exited 0 but produced no results table at {tsv}\n"
        f"  command: {' '.join(argv)}\n  stderr: "
    )
    # Observed: ame.tsv holds that stdout, and read_ame(tsv) reads both rows.
    assert not tsv.exists()


@pytest.mark.parametrize(
    "tool",
    [
        pytest.param(
            "sea",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="sea.py:194 run_sea(text=False) raises SeaError on a "
                "non-zero exit but leaves the header-only sea.tsv SEA wrote, "
                "which reads as 'nothing enriched'",
            ),
        ),
        pytest.param(
            "ame",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="ame.py:149 run_ame(text=False) raises AmeError on a "
                "non-zero exit but leaves the header-only ame.tsv AME wrote, "
                "which reads as 'nothing enriched'",
            ),
        ),
    ],
)
def test_an_oc_run_that_fails_rendering_leaves_no_table(tmp_path, fake, bindir, tool):
    """The bioconda 5.5.9 build's broken HTML template (sea.py's docstring):
    `--oc` computes, writes a header-only table, then exits 1 with FATAL."""
    p = _fasta(tmp_path / "p.fa", [("a", "ACGT" * 10)])
    (m,) = _files(tmp_path / "db", "a.meme")
    out = tmp_path / tool
    tsv = out / f"{tool}.tsv"
    run, err, real, header = {
        "sea": (lambda: run_sea(p, m, out, text=False, meme_bin=bindir), SeaError,
                REAL_SEA_TSV, SEA_HEADER),
        "ame": (lambda: run_ame(p, m, out, control=None, text=False, meme_bin=bindir),
                AmeError, REAL_AME_TSV, AME_HEADER),
    }[tool]  # fmt: skip

    fake.writes = {tsv.name: real}
    assert run().read_text() == real  # positive control: an intact install

    fake.writes, fake.returncode = {tsv.name: header}, 1
    fake.stderr = "FATAL: Template does not contain data section.\n"
    with pytest.raises(err) as e:
        run()
    assert str(e.value).startswith(f"{tool} exited 1\n  command: ")
    assert str(e.value).endswith(
        "\n  stderr: FATAL: Template does not contain data section."
    )
    # Observed: tsv holds the header only; read_sea/read_ame give an empty frame.
    assert not tsv.exists()


# --------------------------------------------------------------------------
# FIMO
# --------------------------------------------------------------------------


def test_split_fasta_writes_each_chunk_exactly(tmp_path):
    fa = tmp_path / "in.fa"
    fa.write_text(">g1 desc\nACGT\nACGT\n\n>g2\nTTTT\n>g3\nGG\nCC\n>g4\nA\n>g5\nC\n")
    paths = split_fasta(fa, tmp_path / "two", 2)
    assert paths == [tmp_path / "two" / "chunk_0.fa", tmp_path / "two" / "chunk_1.fa"]
    assert [x.read_text() for x in paths] == [
        ">g1 desc\nACGTACGT\n>g3\nGGCC\n>g5\nC\n",
        ">g2\nTTTT\n>g4\nA\n",
    ]
    many = split_fasta(fa, tmp_path / "many", 9)
    assert [x.name for x in many] == [f"chunk_{i}.fa" for i in range(5)]
    assert [x.read_text() for x in many] == [
        ">g1 desc\nACGTACGT\n",
        ">g2\nTTTT\n",
        ">g3\nGGCC\n",
        ">g4\nA\n",
        ">g5\nC\n",
    ]

    with pytest.raises(ValueError) as e:
        split_fasta(fa, tmp_path / "zero", 0)
    assert str(e.value) == "n_chunks must be >= 1, got 0"
    empty = tmp_path / "empty.fa"
    empty.write_text("\n")
    with pytest.raises(ValueError) as e:
        split_fasta(empty, tmp_path / "e", 2)
    assert str(e.value) == f"no FASTA records in {empty}"


def test_merge_fimo_tsvs_writes_one_header_then_every_row_in_order(tmp_path):
    row = "PLANTED1\tplanted\t{}\t5\t12\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    parts = []
    for i, text in enumerate(
        [
            "",  # an empty first chunk: FIMO writes nothing for no hits
            FIMO_HEADER + row.format("a"),
            FIMO_HEADER + row.format("b") + row.format("c"),
            row.format("d"),  # a part with no header still contributes its rows
        ]
    ):
        parts.append(tmp_path / f"fimo_{i}.txt")
        parts[-1].write_text(text)
    merged = merge_fimo_tsvs(parts, tmp_path / "fimo.tsv")
    assert merged == tmp_path / "fimo.tsv"
    assert merged.read_text() == FIMO_HEADER + "".join(row.format(s) for s in "abcd")

    assert merge_fimo_tsvs(parts[:1], tmp_path / "none.tsv").read_text() == ""


def test_run_fimo_both_modes_argv_and_out_tsv(tmp_path, fake, bindir):
    fa = _fasta(tmp_path / "two.fa", [("s1", "ACGT" * 5), ("s2", "TGCA" * 5)])
    (m,) = _files(tmp_path / "db", "planted.meme")
    out = tmp_path / "res" / "hits.tsv"
    exe = str(bindir / "fimo")
    fake.writes = {"fimo.tsv": REAL_FIMO_OC_TSV}
    fake.stdout = REAL_FIMO_TEXT  # only --text reads it

    assert (
        run_fimo(fa, m, out, thresh=1e-3, max_stored_scores=500, meme_bin=bindir) == out
    )
    workdir = tmp_path / "res" / ".hits_fimo_oc"
    assert fake.argvs[-1] == [
        *(exe, "--oc", str(workdir), "--thresh", "0.001"),
        *("--max-stored-scores", "500", str(m), str(fa)),
    ]
    assert out.read_text() == REAL_FIMO_OC_ROWS  # provenance and blank line gone

    assert run_fimo(fa, m, out, text=True, meme_bin=bindir) == out
    assert fake.argvs[-1] == [exe, "--text", "--thresh", "1e-4", str(m), str(fa)]
    assert out.read_text() == REAL_FIMO_TEXT
    assert sorted(x.name for x in out.parent.iterdir()) == [".hits_fimo_oc", "hits.tsv"]

    np.testing.assert_array_equal(
        build_feature_matrix(out, ["s2", "s1", "s9"], ["PLANTED1"]),
        np.array([[16.0], [16.0], [0.0]]),
    )


def test_run_fimo_failure_messages_and_what_each_leaves(tmp_path, fake, bindir):
    fa = _fasta(tmp_path / "two.fa", [("s1", "ACGT" * 5)])
    (m,) = _files(tmp_path / "db", "planted.meme")
    out = tmp_path / "hits.tsv"
    exe = str(bindir / "fimo")
    fake.stdout = REAL_FIMO_TEXT
    assert (
        run_fimo(fa, m, out, text=True, meme_bin=bindir).read_text() == REAL_FIMO_TEXT
    )

    fake.stdout, fake.stderr, fake.returncode = "", REAL_FIMO_FAIL_STDERR, 1
    with pytest.raises(FimoError) as e:
        run_fimo(fa, m, out, text=True, meme_bin=bindir)
    cmd = [exe, "--text", "--thresh", "1e-4", str(m), str(fa)]
    assert str(e.value) == (
        f"fimo exited 1\n  command: {' '.join(cmd)}\n"
        "  stderr: Warning: text mode turns off computation of q-values\n"
        "There were no convincing matches to any MEME Suite motif format.\n"
        "FATAL: An error occurred reading the motif file."
    )
    assert sorted(x.name for x in tmp_path.iterdir()) == ["db", "meme_bin", "two.fa"]

    # --oc, exit 0, no fimo.tsv written.
    fake.stderr, fake.returncode = "", 0
    with pytest.raises(FimoError) as e:
        run_fimo(fa, m, out, meme_bin=bindir)
    workdir = tmp_path / ".hits_fimo_oc"
    cmd = [
        *(exe, "--oc", str(workdir), "--thresh", "1e-4"),
        *("--max-stored-scores", "100000", str(m), str(fa)),
    ]
    assert str(e.value) == (
        f"fimo exited 0 but wrote no {workdir / 'fimo.tsv'}\n  command: {' '.join(cmd)}"
    )
    assert not out.exists()


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="fimo.py:202 run_fimo's --oc postcondition checks that <workdir>/fimo.tsv "
    "exists, not that this run wrote it, so a rerun that writes none returns the "
    "earlier run's hits",
)
def test_an_oc_rerun_that_writes_no_table_does_not_return_the_last_ones(
    tmp_path, fake, bindir
):
    fa = _fasta(tmp_path / "two.fa", [("s1", "ACGT" * 5)])
    (m,) = _files(tmp_path / "db", "planted.meme")
    out = tmp_path / "hits.tsv"
    fake.writes = {"fimo.tsv": REAL_FIMO_OC_TSV}
    assert run_fimo(fa, m, out, meme_bin=bindir).read_text() == REAL_FIMO_OC_ROWS

    fake.writes = {}  # this run exits 0 and writes nothing
    # Positive control for the postcondition: into a fresh path it raises.
    with pytest.raises(FimoError):
        run_fimo(fa, m, tmp_path / "fresh.tsv", meme_bin=bindir)
    returned = None
    with contextlib.suppress(FimoError):
        returned = run_fimo(fa, m, out, meme_bin=bindir)
    # Observed: no FimoError; out_tsv holds the FIRST run's two hits again.
    assert returned is None, f"returned {returned}: {returned.read_text()!r}"


def test_run_fimo_parallel_merged_table_warning_and_failure(
    tmp_path, bindir, monkeypatch
):
    fa = _fasta(tmp_path / "in.fa", [("s0", "AAAA"), ("s1", "CCCC"), ("s2", "GGGG")])
    (m,) = _files(tmp_path / "db", "planted.meme")
    out = tmp_path / "par"
    exe = str(bindir / "fimo")
    hit = "PLANTED1\tplanted\ts1\t1\t8\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    # chunk_0 holds s0 and s2 and has no hits, so FIMO writes nothing for it;
    # the header must come from chunk_1.
    fake = FakePopen(stdout_for={"chunk_1.fa": FIMO_HEADER + hit})
    monkeypatch.setattr(subprocess, "Popen", fake.popen)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        merged = run_fimo_parallel(fa, m, out, n_chunks=2, meme_bin=bindir)
    assert [(x.category, str(x.message)) for x in w] == [
        (UserWarning, NO_QVALUES_IN_TEXT_MODE)
    ]
    assert merged == out / "fimo.tsv"
    assert merged.read_text() == FIMO_HEADER + hit
    assert fake.argvs == [
        [exe, "--text", "--thresh", "1e-4", str(m), str(out / f"chunk_{i}.fa")]
        for i in (0, 1)
    ]
    assert (out / "chunk_0.fa").read_text() == ">s0\nAAAA\n>s2\nGGGG\n"
    assert (out / "chunk_1.fa").read_text() == ">s1\nCCCC\n"

    # 407 characters once stripped; a chunk failure carries the last 400.
    tail = "." * 391 + "\nFATAL: x"
    fake.fail = {"chunk_1.fa": ("\nDROPPED" + tail + "\n", 2)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(FimoError) as e:
            run_fimo_parallel(fa, m, out, n_chunks=2, meme_bin=bindir)
    assert len(tail) == 400
    assert str(e.value) == f"FIMO chunk(s) failed:\n  fimo_1.txt (rc=2): {tail}"
    assert not merged.exists()


def test_build_feature_matrix_is_the_max_per_pair_in_the_callers_order(tmp_path):
    def row(motif, seq, score):
        return f"{motif}\talt\t{seq}\t1\t8\t+\t{score}\t1e-05\t\tACGTACGT\n"

    tsv = tmp_path / "fimo.tsv"
    tsv.write_text(
        FIMO_HEADER
        + row("M1", "gA", 5.0)
        + row("M1", "gA", 7.5)  # the max for (gA, M1)
        + row("M2", "gB", -1.25)  # a negative score is a hit, not a zero
        + row("M3", "gA", 9)  # motif not asked for
        + row("M1", "gZ", 3)  # gene not asked for
    )
    X = build_feature_matrix(tsv, ["gB", "gA", "gC"], ["M2", "M1"])
    assert X.dtype == np.float64
    np.testing.assert_array_equal(X, np.array([[-1.25, 0.0], [0.0, 7.5], [0.0, 0.0]]))

    empty = tmp_path / "none.tsv"
    empty.write_text("")  # FIMO's no-hit output
    np.testing.assert_array_equal(
        build_feature_matrix(empty, ["g"], ["M1", "M2"]), [[0.0, 0.0]]
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="fimo.py:347 build_feature_matrix reads sequence_name with inferred "
    "dtype, so numeric FASTA names (e.g. '839580') become ints, never match the "
    "caller's string gene_ids, and the matrix is silently all zero",
)
def test_numeric_sequence_names_still_land_in_the_matrix(tmp_path):
    def table(*names):
        return FIMO_HEADER + "".join(
            f"PLANTED1\tplanted\t{n}\t5\t12\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
            for n in names
        )

    alpha = tmp_path / "alpha.tsv"
    alpha.write_text(table("AT1G01010", "AT1G01020"))
    np.testing.assert_array_equal(  # positive control
        build_feature_matrix(alpha, ["AT1G01020", "AT1G01010"], ["PLANTED1"]),
        [[16.0], [16.0]],
    )

    numeric = tmp_path / "numeric.tsv"
    numeric.write_text(table("839580", "007"))
    # Gene IDs as they appear in the FASTA headers FIMO scanned.
    X = build_feature_matrix(numeric, ["007", "839580"], ["PLANTED1"])
    # Observed: [[0.0], [0.0]].
    np.testing.assert_array_equal(X, [[16.0], [16.0]])
