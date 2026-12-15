"""Reproducibility audit: the same inputs give byte-identical outputs.

Across repeated runs, across processes, and across PYTHONHASHSEED values --
with every MEME-suite binary replaced at the subprocess boundary, so nothing
here needs MEME installed and no test touches the network.

What can make a wrapper's output depend on something other than its inputs:

- iteration order of a set or dict keyed by strings, which PYTHONHASHSEED
  reshuffles per process;
- provenance the binaries print (compile timestamp, the command line with its
  absolute paths) leaking into a table the wrapper hands back;
- the order concurrent children finish in;
- files an earlier run left on disk, read back as this run's output;
- a performance knob (`n_chunks`) changing the result rather than only the
  speed.

The first three are guarded below and hold today. The last two are where the
bugs are: each is kept as a strict xfail that reproduces it, so the day it is
fixed the xfail turns XPASS and the marker has to come off.

The fakes are self-contained rather than imported from the per-module test
files, which other branches are editing.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

import memewrap
from memewrap import (
    AmeError,
    FimoError,
    build_feature_matrix,
    match_count,
    read_ame,
    read_sea,
    read_tomtom,
    run_ame,
    run_fimo,
    run_fimo_parallel,
    run_sea,
    run_streme,
    run_tomtom,
)
from memewrap.fimo import split_fasta

TESTS_DIR = Path(__file__).resolve().parent
MOTIF = "TGTCTCTC"

# --------------------------------------------------------------------------
# What the binaries print. Header and row shapes are MEME 5.5.9's, as recorded
# verbatim in test_fimo.py / test_tomtom.py / test_sea.py / test_ame.py.
# --------------------------------------------------------------------------

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)
SEA_ROWS = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
    "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16\t"
    "1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23\n"
    "2\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t12\t6.67\t24\t13.33\t0.52\t-1e-06\t"
    "9.89e-1\t-0.01\t1.98e0\t0.68\t9.89e-1\t-0.01\n"
)
AME_ROWS = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
    "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t4.37e-97\t8.08e-95\t1.62e-94\t"
    "185\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
    "2\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t1.00e0\t1.00e0\t2.00e0\t"
    "1\t200\t200\t200\t224\t0\t0.00\t1\t0.50\n"
)
STREME_TXT = "MEME version 5.5.9\n\nALPHABET= ACGT\n\nMOTIF 1-TGTCTCTC STREME-1\n"

STAMP = "May 27 2026 at 12:41:21"
LATER_STAMP = "Dec 15 2026 at 23:59:59"

_TOOL_TITLE = {
    "fimo": "FIMO (Find Individual Motif Occurrences)",
    "tomtom": "Tomtom (Motif Comparison Tool)",
    "sea": "SEA (Simple Enrichment Analysis)",
    "ame": "AME (Analysis of Motif Enrichment)",
}


def _trailer(tool: str, stamp: str, argv: list[str]) -> str:
    """The provenance block each tool appends: it changes with the build, the
    clock and the command line (absolute paths included), never with the data."""
    return (
        "\n"
        f"# {_TOOL_TITLE[tool]}: Version 5.5.9 compiled on {stamp}\n"
        f"# The format of this file is described at https://meme-suite.org/meme/doc/{tool}-output-format.html.\n"
        f"# {tool} {' '.join(argv[1:])}\n"
    )


def _fasta_records(path: Path) -> list[tuple[str, str]]:
    out = []
    for block in path.read_text().split(">")[1:]:
        name, seq = block.split("\n", 1)
        out.append((name, seq.replace("\n", "")))
    return out


def _fimo_rows(fasta: Path, *, qvalues: bool) -> str:
    """FIMO's table for `fasta`: one PLANTED1 hit per sequence carrying MOTIF,
    in input order -- and NOTHING, not even the header, when there is no hit."""
    rows = []
    for name, seq in _fasta_records(fasta):
        if MOTIF in seq:
            start = seq.index(MOTIF) + 1
            q = "0.00022" if qvalues else ""
            rows.append(
                f"PLANTED1\tplanted\t{name}\t{start}\t{start + 7}\t+\t16\t1.47e-05\t"
                f"{q}\t{MOTIF}\n"
            )
    return FIMO_HEADER + "".join(rows) if rows else ""


def _tt_row(query_id: str, target_id: str, q_value: str) -> str:
    return (
        f"{query_id}\t{target_id}\t0\t2.96784e-05\t8.90353e-05\t{q_value}\t8\t"
        f"{MOTIF}\t{MOTIF}\t+\n"
    )


DEFAULT_TT_ROWS = (
    TT_HEADER
    + _tt_row("PLANTED1", "PLANTED1", "8.90353e-05")
    + _tt_row("DECOY1", "PLANTED1", "0.999995")
)


class _DoneProc:
    """What run_fimo_parallel needs from a Popen: communicate() and returncode."""

    returncode = 0

    def communicate(self):
        return None, ""


@dataclass
class FakeMeme:
    """Every MEME binary, at `subprocess.run` / `subprocess.Popen`.

    Answers as the 5.5.9 binaries do for a good run, writing where each writes
    (an `--oc`/`-oc` directory, or stdout), and appends the tool's provenance
    trailer stamped with `stamp`. Records every argv.
    """

    stamp: str = STAMP
    # False: `fimo --oc` exits 0 and writes nothing.
    fimo_oc_writes: bool = True
    # (query path, target path) -> TOMTOM's table rows for that comparison.
    tomtom_rows: dict[tuple[str, str], str] = field(default_factory=dict)
    # None: AME prints AME_ROWS and its trailer.
    ame_stdout: str | None = None
    argvs: list[list[str]] = field(default_factory=list)

    def run(self, cmd, **kwargs):
        argv = [str(a) for a in cmd]
        self.argvs.append(argv)
        tool = Path(argv[0]).name
        stdout = ""
        if tool == "fimo" and "--oc" in argv:
            if self.fimo_oc_writes:
                oc = Path(argv[argv.index("--oc") + 1])
                oc.mkdir(parents=True, exist_ok=True)
                (oc / "fimo.tsv").write_text(
                    _fimo_rows(Path(argv[-1]), qvalues=True)
                    + _trailer("fimo", self.stamp, argv)
                )
        elif tool == "fimo":
            kwargs["stdout"].write(_fimo_rows(Path(argv[-1]), qvalues=False))
        elif tool == "tomtom":
            oc = Path(argv[argv.index("-oc") + 1])
            i = argv.index("-min-overlap")
            query, target = argv[i + 2], argv[i + 3]
            rows = self.tomtom_rows.get((query, target), DEFAULT_TT_ROWS)
            (oc / "tomtom.tsv").write_text(rows + _trailer("tomtom", self.stamp, argv))
        elif tool == "streme":
            (Path(argv[argv.index("--oc") + 1]) / "streme.txt").write_text(STREME_TXT)
        elif tool == "sea":
            stdout = SEA_ROWS + _trailer("sea", self.stamp, argv)
        elif tool == "ame":
            stdout = self.ame_stdout
            if stdout is None:
                stdout = AME_ROWS + _trailer("ame", self.stamp, argv)
        else:
            raise AssertionError(f"unexpected binary {argv[0]}")
        return subprocess.CompletedProcess(argv, 0, stdout, "")

    def popen(self, cmd, **kwargs):
        argv = [str(a) for a in cmd]
        self.argvs.append(argv)
        assert Path(argv[0]).name == "fimo" and "--text" in argv, argv
        kwargs["stdout"].write(_fimo_rows(Path(argv[-1]), qvalues=False))
        return _DoneProc()


@contextmanager
def _meme_replaced(fake: FakeMeme):
    with (
        mock.patch.object(subprocess, "run", fake.run),
        mock.patch.object(subprocess, "Popen", fake.popen),
    ):
        yield


def _bindir(root: Path) -> Path:
    """Executables for find_tool to resolve. Each exits 99 if anything ever
    runs it, so a patch that did not bind fails loud instead of running MEME."""
    d = root / "meme_bin"
    d.mkdir(parents=True, exist_ok=True)
    for tool in ("fimo", "tomtom", "streme", "sea", "ame"):
        exe = d / tool
        exe.write_text(f"#!/bin/sh\necho 'unpatched {tool} ran' >&2\nexit 99\n")
        exe.chmod(0o755)
    return d


def _corpus(n: int, carriers: set[int]) -> str:
    return "".join(
        f">s{i}\nAAAA{MOTIF if i in carriers else 'CCCCCCCC'}GGGG\n" for i in range(n)
    )


def _hit(i: int, q: str = "") -> str:
    return f"PLANTED1\tplanted\ts{i}\t5\t12\t+\t16\t1.47e-05\t{q}\t{MOTIF}\n"


def _frame_text(df: pd.DataFrame) -> str:
    return df.to_csv(sep="\t", index=False) + repr(
        {c: str(t) for c, t in df.dtypes.items()}
    )


# --------------------------------------------------------------------------
# The pipeline every reproducibility check below runs
# --------------------------------------------------------------------------

PIPE_CORPUS = _corpus(7, {1, 2, 5})
PIPE_GENES = ["s6", "s5", "s1", "s2", "s0"]
PIPE_MOTIFS = ["ABSENT", "PLANTED1"]


def _pipeline_artifacts(work: Path, stamp: str = STAMP) -> dict[str, str]:
    """Drive every public entry point once and return what each produced, with
    `work` replaced by `<W>` so runs in different directories compare."""
    work.mkdir(parents=True, exist_ok=True)
    bindir = _bindir(work)
    fa = work / "in.fa"
    fa.write_text(PIPE_CORPUS)
    ctl = work / "ctl.fa"
    ctl.write_text(">c0\nACGTACGTACGT\n")
    db = work / "db.meme"
    db.write_text("MEME version 4\n")
    (work / "targets").mkdir(exist_ok=True)
    db2 = work / "targets" / "ref.meme"
    db2.write_text("MEME version 4\n")

    fake = FakeMeme(stamp=stamp)
    art: dict[str, str] = {}
    with _meme_replaced(fake), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the no-q-value warning
        chunks = split_fasta(fa, work / "split", 3)
        art["split_fasta"] = "".join(f"{p.name}\n{p.read_text()}" for p in chunks)
        merged = run_fimo_parallel(fa, db, work / "par", n_chunks=3, meme_bin=bindir)
        art["run_fimo_parallel"] = merged.read_text()
        oc = run_fimo(fa, db, work / "oc" / "hits.tsv", meme_bin=bindir)
        art["run_fimo_oc"] = oc.read_text()
        tx = run_fimo(fa, db, work / "tx" / "hits.tsv", text=True, meme_bin=bindir)
        art["run_fimo_text"] = tx.read_text()
        X = build_feature_matrix(merged, PIPE_GENES, PIPE_MOTIFS)
        art["build_feature_matrix"] = f"{X.dtype} {X.shape} {X.tolist()!r}"
        st = run_streme(fa, ctl, work / "streme", nmotifs=3, meme_bin=bindir)
        art["run_streme"] = st.read_text()
        tt = run_tomtom(db, [db2, db], work / "tt", meme_bin=bindir)
        art["read_tomtom"] = _frame_text(read_tomtom(tt))
        art["match_count"] = str(match_count(db, db2, q_thresh=0.05, meme_bin=bindir))
        sea = run_sea(fa, [db2, db], work / "sea", control=ctl, seed=0, meme_bin=bindir)
        art["run_sea"] = sea.read_text()
        art["read_sea"] = _frame_text(read_sea(sea))
        ame = run_ame(fa, [db2, db], work / "ame", control=ctl, seed=0, meme_bin=bindir)
        art["read_ame"] = _frame_text(read_ame(ame))
    art["argvs"] = json.dumps(fake.argvs, indent=0)
    return {k: v.replace(str(work), "<W>") for k, v in art.items()}


# Hand-derived, not captured: chunk i of 3 holds s{i}, s{i+3}, s{i+6}.
EXPECTED_SPLIT = (
    "chunk_0.fa\n>s0\nAAAACCCCCCCCGGGG\n>s3\nAAAACCCCCCCCGGGG\n>s6\nAAAACCCCCCCCGGGG\n"
    f"chunk_1.fa\n>s1\nAAAA{MOTIF}GGGG\n>s4\nAAAACCCCCCCCGGGG\n"
    f"chunk_2.fa\n>s2\nAAAA{MOTIF}GGGG\n>s5\nAAAA{MOTIF}GGGG\n"
)
EXPECTED_PIPE_TEXT = FIMO_HEADER + _hit(1) + _hit(2) + _hit(5)
EXPECTED_PIPE_OC = (
    FIMO_HEADER + _hit(1, "0.00022") + _hit(2, "0.00022") + _hit(5, "0.00022")
)
EXPECTED_PIPE_MATRIX = (
    "float64 (5, 2) [[0.0, 0.0], [0.0, 16.0], [0.0, 16.0], [0.0, 16.0], [0.0, 0.0]]"
)

# Run in a fresh interpreter: import this module from TESTS_DIR, then either
# drive the pipeline or print a value whose order IS hash-dependent (the
# harness's own positive control).
_CHILD = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import memewrap, test_audit_repro as t
if sys.argv[3] == "probe":
    print(json.dumps({"probe": ",".join({f"g{i}" for i in range(20)})}))
else:
    art = t._pipeline_artifacts(Path(sys.argv[2]))
    art["_memewrap_file"] = memewrap.__file__
    print(json.dumps(art))
"""

SEEDS = ("0", "1", "2", "3", "4294967295")


def _in_child(seed: str, work: Path, mode: str) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONHASHSEED": seed,
        # The package under test, wherever this interpreter found it.
        "PYTHONPATH": str(Path(memewrap.__file__).resolve().parent.parent),
    }
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, str(TESTS_DIR), str(work), mode],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


# --------------------------------------------------------------------------
# Guards: these hold today
# --------------------------------------------------------------------------


def test_every_output_is_byte_identical_across_hash_seeds_and_processes(tmp_path):
    here = _pipeline_artifacts(tmp_path / "inproc")
    # Exact values first, so "identical" cannot mean "identically wrong".
    assert here["split_fasta"] == EXPECTED_SPLIT
    assert here["run_fimo_parallel"] == EXPECTED_PIPE_TEXT
    assert here["run_fimo_text"] == EXPECTED_PIPE_TEXT
    assert here["run_fimo_oc"] == EXPECTED_PIPE_OC
    assert here["build_feature_matrix"] == EXPECTED_PIPE_MATRIX
    assert here["match_count"] == "1"
    assert here["run_streme"] == STREME_TXT

    for seed in SEEDS:
        there = _in_child(seed, tmp_path / f"seed_{seed}", "pipeline")
        assert (
            Path(there.pop("_memewrap_file")).resolve()
            == Path(memewrap.__file__).resolve()
        ), "the child imported a different memewrap"
        differing = {k: (here[k], there[k]) for k in here if here[k] != there[k]}
        assert differing == {}, f"PYTHONHASHSEED={seed}"
        assert there.keys() == here.keys()

    # Positive control for the harness: a value that IS hash-ordered differs
    # across these same seeds, so the identical results above are evidence.
    probes = {s: _in_child(s, tmp_path / "probe", "probe")["probe"] for s in SEEDS}
    assert len(set(probes.values())) > 1, probes
    assert {tuple(sorted(p.split(","))) for p in probes.values()} == {
        tuple(sorted(f"g{i}" for i in range(20)))
    }


def test_a_rerun_later_into_the_same_directories_gives_the_same_bytes(tmp_path):
    """The second run finds the first run's files everywhere it writes, and the
    binaries stamp a later compile time. Neither may reach a returned table.
    `run_sea` is the one artifact that is the binary's stdout verbatim, trailer
    included -- its change is the control that the later stamp was observable."""
    first = _pipeline_artifacts(tmp_path / "w")
    again = _pipeline_artifacts(tmp_path / "w")
    later = _pipeline_artifacts(tmp_path / "w", stamp=LATER_STAMP)
    assert again == first
    assert {k for k in first if later[k] != first[k]} == {"run_sea"}
    assert later["run_sea"] == first["run_sea"].replace(STAMP, LATER_STAMP)
    assert first["read_sea"] == later["read_sea"]
    assert first["run_fimo_oc"] == EXPECTED_PIPE_OC


def test_run_fimo_strips_the_provenance_that_changes_between_runs(tmp_path):
    """FIMO's `--oc` table ends with its compile stamp and the command line --
    the workdir's absolute path included. run_fimo's `out_tsv` must be the rows
    only, so two scans of one input in two places are the same file."""
    bindir = _bindir(tmp_path)
    fa = tmp_path / "in.fa"
    fa.write_text(_corpus(3, {0, 2}))
    db = tmp_path / "db.meme"
    db.write_text("MEME version 4\n")
    outs = []
    for where, stamp in (("a", STAMP), ("b/deeper", LATER_STAMP)):
        fake = FakeMeme(stamp=stamp)
        with _meme_replaced(fake):
            out = run_fimo(fa, db, tmp_path / where / "hits.tsv", meme_bin=bindir)
        produced = tmp_path / where / ".hits_fimo_oc" / "fimo.tsv"
        assert stamp in produced.read_text()  # control: FIMO's file carries it
        outs.append(out.read_bytes())
    expected = (FIMO_HEADER + _hit(0, "0.00022") + _hit(2, "0.00022")).encode()
    assert outs == [expected, expected]


_REAL_POPEN = subprocess.Popen
_SLOW_STUB = (
    "import sys, time; time.sleep(float(sys.argv[2])); sys.stdout.write(sys.argv[1])"
)


def test_the_merge_order_does_not_depend_on_which_chunk_finishes_first(tmp_path):
    """Chunks run as concurrent children. Real processes here (a Python stub in
    FIMO's place), slowed so they finish first-to-last in one run and
    last-to-first in the other; the merged table must be the same bytes."""
    bindir = _bindir(tmp_path)
    fa = tmp_path / "in.fa"
    fa.write_text(_corpus(8, {0, 1, 3, 6}))
    db = tmp_path / "db.meme"
    db.write_text("MEME version 4\n")

    def launcher(delay_of):
        finished = []

        def popen(cmd, **kwargs):
            chunk = Path(cmd[-1])
            i = int(chunk.stem.split("_")[1])
            stub = [sys.executable, "-I", "-S", "-c", _SLOW_STUB]
            proc = _REAL_POPEN(
                [*stub, _fimo_rows(chunk, qvalues=False), str(delay_of(i))], **kwargs
            )
            finished.append(i)
            return proc

        return popen, finished

    merged = []
    for delay_of in (lambda i: 0.05 * i, lambda i: 0.05 * (4 - i)):
        popen, launched = launcher(delay_of)
        with (
            mock.patch.object(subprocess, "Popen", popen),
            pytest.warns(UserWarning, match="q-value"),
        ):
            out = run_fimo_parallel(
                fa, db, tmp_path / "par", n_chunks=4, meme_bin=bindir
            )
        assert launched == [0, 1, 2, 3]
        merged.append(out.read_text())
    # chunk 0: s0 s4; chunk 1: s1 s5; chunk 2: s2 s6; chunk 3: s3 s7
    expected = FIMO_HEADER + _hit(0) + _hit(1) + _hit(6) + _hit(3)
    assert merged == [expected, expected]


def test_the_feature_matrix_is_the_same_for_every_row_order_of_the_scan(tmp_path):
    """Max per (gene, motif): duplicate pairs, a negative-only pair and rows for
    ids outside the caller's lists, in all 720 orders."""
    rows = [
        "M1\ta\tg1\t1\t8\t+\t5.0\t1e-4\t\tACGT\n",
        "M1\ta\tg1\t3\t10\t-\t7.5\t1e-5\t\tACGT\n",
        "M2\ta\tg2\t1\t8\t+\t-1.25\t1e-4\t\tACGT\n",
        "M1\ta\tg3\t1\t8\t+\t3.0\t1e-4\t\tACGT\n",
        "M2\ta\tg1\t1\t8\t+\t2.0\t1e-4\t\tACGT\n",
        "M1\ta\tgX\t1\t8\t+\t99.0\t1e-9\t\tACGT\n",
    ]
    expected = np.array([[0.0, 3.0], [2.0, 7.5], [-1.25, 0.0]])
    tsv = tmp_path / "f.tsv"
    seen = set()
    for perm in itertools.permutations(rows):
        tsv.write_text(FIMO_HEADER + "".join(perm))
        X = build_feature_matrix(tsv, ["g3", "g1", "g2"], ["M2", "M1"])
        assert X.dtype == np.float64
        seen.add(X.tobytes())
    assert seen == {expected.tobytes()}
    # Control: the comparison has teeth -- a changed score is a changed matrix.
    tsv.write_text(FIMO_HEADER + "".join(rows).replace("7.5", "7.25"))
    assert build_feature_matrix(tsv, ["g3", "g1", "g2"], ["M2", "M1"]).tobytes() != (
        expected.tobytes()
    )


@pytest.mark.parametrize(
    ("reader", "rows", "tool", "column", "values"),
    [
        (read_sea, SEA_ROWS, "sea", "ID", ["PLANTED1", "DECOY1"]),
        (read_ame, AME_ROWS, "ame", "motif_ID", ["PLANTED1", "DECOY1"]),
        (read_tomtom, DEFAULT_TT_ROWS, "tomtom", "Query_ID", ["PLANTED1", "DECOY1"]),
    ],
    ids=["sea", "ame", "tomtom"],
)
def test_reading_a_table_ignores_provenance_that_changes_run_to_run(
    tmp_path, reader, rows, tool, column, values
):
    a = tmp_path / "a.tsv"
    b = tmp_path / "b.tsv"
    a.write_text(rows + _trailer(tool, STAMP, [tool, "--p", "/x/run1/p.fa"]))
    b.write_text(rows + _trailer(tool, LATER_STAMP, [tool, "--p", "/y/run2/p.fa"]))
    assert a.read_bytes() != b.read_bytes()
    fa, fb = reader(a), reader(b)
    pd.testing.assert_frame_equal(fa, fb)
    assert fa[column].tolist() == values
    assert len(fa) == 2
    # Control: a changed data cell IS a changed frame.
    c = tmp_path / "c.tsv"
    c.write_text(rows.replace("DECOY1", "DECOY2", 1))
    assert reader(c)[column].tolist() != values


def test_match_count_is_the_same_for_every_row_order(tmp_path):
    bindir = _bindir(tmp_path)
    q = tmp_path / "q.meme"
    t = tmp_path / "t.meme"
    q.write_text("MEME version 4\n")
    t.write_text("MEME version 4\n")
    rows = [
        _tt_row("PLANTED1", "PLANTED1", "8.90353e-05"),
        _tt_row("PLANTED1", "PLANTED1", "8.90353e-05"),
        _tt_row("PLANTED1", "DECOY1", "0.999992"),
        _tt_row("DECOY1", "DECOY1", "0.000210447"),
        _tt_row("DECOY1", "PLANTED1", "0.999995"),
    ]
    counts = set()
    for perm in itertools.permutations(rows):
        fake = FakeMeme(tomtom_rows={(str(q), str(t)): TT_HEADER + "".join(perm)})
        with _meme_replaced(fake):
            counts.add(
                (
                    match_count(
                        q, t, q_thresh=0.05, outdir=tmp_path / "o", meme_bin=bindir
                    ),
                    match_count(
                        q, t, q_thresh=1e-4, outdir=tmp_path / "o", meme_bin=bindir
                    ),
                )
            )
    assert counts == {(2, 1)}


def test_the_command_line_is_a_function_of_the_arguments_alone(tmp_path):
    """Two identical calls send identical argv; seed=0 is sent (not dropped as
    falsy, which would hand the shuffle to the binary's default); the order the
    caller lists motif files in is the order sent."""
    bindir = _bindir(tmp_path)
    fa = tmp_path / "p.fa"
    fa.write_text(">a\nACGT\n")
    ctl = tmp_path / "c.fa"
    ctl.write_text(">b\nTGCA\n")
    mb = tmp_path / "b.meme"
    ma = tmp_path / "a.meme"
    for m in (mb, ma):
        m.write_text("MEME version 4\n")

    def calls():
        fake = FakeMeme()
        with _meme_replaced(fake):
            run_sea(
                fa, [mb, ma], tmp_path / "sea", seed=0, thresh=1e-5, meme_bin=bindir
            )
            run_ame(
                fa, [mb, ma], tmp_path / "ame", control=ctl, seed=0, meme_bin=bindir
            )
            run_tomtom(mb, [mb, ma], tmp_path / "tt", thresh=1e-4, meme_bin=bindir)
            run_fimo(
                fa, mb, tmp_path / "f.tsv", thresh=1e-4, text=True, meme_bin=bindir
            )
        return fake.argvs

    first, second = calls(), calls()
    assert first == second
    exe = {t: str(bindir / t) for t in ("sea", "ame", "tomtom", "fimo")}
    assert first == [
        [
            *(exe["sea"], "--text", "--p", str(fa), "--m", str(mb), "--m", str(ma)),
            *("--thresh", "1e-05", "--seed", "0"),
        ],
        [
            *(exe["ame"], "--text", "--control", str(ctl), "--seed", "0", str(fa)),
            *(str(mb), str(ma)),
        ],
        [
            *(exe["tomtom"], "-oc", str(tmp_path / "tt"), "-thresh", "0.0001"),
            *("-dist", "ed", "-min-overlap", "4", str(mb), str(mb), str(ma)),
        ],
        [exe["fimo"], "--text", "--thresh", "0.0001", str(mb), str(fa)],
    ]


# --------------------------------------------------------------------------
# Bugs: each reproduced, strict xfail
# --------------------------------------------------------------------------


def _tt_ids(root: Path, column: str) -> list[str]:
    """`column`'s first value in every default-outdir table under `root`."""
    return sorted(
        read_tomtom(p)[column].iloc[0] for p in root.glob("tomtom_vs_*/tomtom.tsv")
    )


@pytest.mark.xfail(
    strict=True,
    reason="match_count's default outdir is keyed on the target's parent dir only, "
    "so two targets in one directory share it and the second run overwrites the first",
)
def test_targets_in_one_directory_do_not_share_a_default_outdir(tmp_path):
    """The permutation-test shape the docstring names: one query, an observed
    target and null targets, all `.meme` files in one `db/` directory. The
    docstring promises "repeated calls with one query and many targets do not
    overwrite each other"; the observed comparison's tomtom.tsv must survive
    the null run."""
    bindir = _bindir(tmp_path)
    q = tmp_path / "run" / "streme.txt"
    q.parent.mkdir()
    q.write_text("MEME version 4\n")
    tables = {}
    for d, name in (
        ("sep_a", "streme.txt"),
        ("sep_b", "streme.txt"),
        ("db", "OBSERVED.meme"),
        ("db", "NULL1.meme"),
    ):
        t = tmp_path / d / name
        t.parent.mkdir(exist_ok=True)
        t.write_text("MEME version 4\n")
        tid = d.upper() if name == "streme.txt" else t.stem
        tables[(str(q), str(t))] = TT_HEADER + _tt_row("PLANTED1", tid, "8.9e-05")
    fake = FakeMeme(tomtom_rows=tables)

    with _meme_replaced(fake):
        # Positive control: targets in DIFFERENT directories keep both tables.
        for d in ("sep_a", "sep_b"):
            assert match_count(q, tmp_path / d / "streme.txt", meme_bin=bindir) == 1
        assert _tt_ids(q.parent, "Target_ID") == ["SEP_A", "SEP_B"]

        assert match_count(q, tmp_path / "db" / "OBSERVED.meme", meme_bin=bindir) == 1
        assert match_count(q, tmp_path / "db" / "NULL1.meme", meme_bin=bindir) == 1
    assert _tt_ids(q.parent, "Target_ID") == ["NULL1", "OBSERVED", "SEP_A", "SEP_B"], (
        "the observed comparison's tomtom.tsv was overwritten by the null run"
    )


@pytest.mark.xfail(
    strict=True,
    reason="match_count's default outdir ignores the query's file name, so two "
    "queries in one directory against one target share it, despite the module "
    "docstring saying it derives from both query and target",
)
def test_queries_in_one_directory_do_not_share_a_default_outdir(tmp_path):
    bindir = _bindir(tmp_path)
    target = tmp_path / "jaspar" / "plants.meme"
    target.parent.mkdir()
    target.write_text("MEME version 4\n")
    tables = {}
    queries = []
    for rel in ("sep1/streme.txt", "sep2/streme.txt", "qs/Q1.meme", "qs/Q2.meme"):
        q = tmp_path / rel
        q.parent.mkdir(exist_ok=True)
        q.write_text("MEME version 4\n")
        qid = q.parent.name.upper() if q.name == "streme.txt" else q.stem
        tables[(str(q), str(target))] = TT_HEADER + _tt_row(qid, "PLANTED1", "8.9e-05")
        queries.append(q)
    fake = FakeMeme(tomtom_rows=tables)

    with _meme_replaced(fake):
        for q in queries:
            assert match_count(q, target, meme_bin=bindir) == 1
    # Positive control: queries in different directories keep their own tables.
    assert _tt_ids(tmp_path / "sep1", "Query_ID") == ["SEP1"]
    assert _tt_ids(tmp_path / "sep2", "Query_ID") == ["SEP2"]
    assert _tt_ids(tmp_path / "qs", "Query_ID") == ["Q1", "Q2"], (
        "Q1's comparison was overwritten by Q2's"
    )


@pytest.mark.xfail(
    strict=True,
    reason="run_fimo(--oc) never clears its .<stem>_fimo_oc workdir, so a FIMO that "
    "exits 0 without writing fimo.tsv returns the previous run's hits instead of raising",
)
def test_an_oc_rerun_that_writes_no_table_does_not_return_the_previous_runs(tmp_path):
    bindir = _bindir(tmp_path)
    db = tmp_path / "db.meme"
    db.write_text("MEME version 4\n")
    first = tmp_path / "first.fa"
    first.write_text(_corpus(3, {0}))
    second = tmp_path / "second.fa"
    second.write_text(_corpus(3, {1, 2}))
    out = tmp_path / "hits.tsv"
    fake = FakeMeme()
    with _meme_replaced(fake):
        # Positive control: a good run, then the postcondition on a fresh path.
        assert run_fimo(first, db, out, meme_bin=bindir).read_text() == (
            FIMO_HEADER + _hit(0, "0.00022")
        )
        fake.fimo_oc_writes = False
        with pytest.raises(FimoError, match=r"^fimo exited 0 but wrote no "):
            run_fimo(first, db, tmp_path / "fresh.tsv", meme_bin=bindir)

        # The same postcondition, over the first run's workdir.
        with pytest.raises(FimoError, match=r"^fimo exited 0 but wrote no "):
            got = run_fimo(second, db, out, meme_bin=bindir)
            pytest.fail(
                f"returned the FIRST run's hits for `second`: {got.read_text()!r}"
            )
    assert not out.exists()


@pytest.mark.xfail(
    strict=True,
    reason="run_fimo_parallel concatenates round-robin chunks chunk-major, so the "
    "merged fimo.tsv's row order (its bytes) changes with n_chunks",
)
def test_the_parallel_scan_is_the_same_file_for_every_n_chunks(tmp_path):
    """n_chunks is a speed knob (README: n_chunks=8; a natural choice is the host's
    CPU count). It must not change the result: every n_chunks should give the
    file a single-process `fimo --text` gives, rows in input order."""
    bindir = _bindir(tmp_path)
    fa = tmp_path / "in.fa"
    fa.write_text(_corpus(7, {1, 2, 5}))
    db = tmp_path / "db.meme"
    db.write_text("MEME version 4\n")
    fake = FakeMeme()
    with _meme_replaced(fake), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        serial = run_fimo(fa, db, tmp_path / "serial.tsv", text=True, meme_bin=bindir)
        assert serial.read_text() == FIMO_HEADER + _hit(1) + _hit(2) + _hit(5)
        by_n = {
            n: run_fimo_parallel(
                fa, db, tmp_path / f"par{n}", n_chunks=n, meme_bin=bindir
            ).read_text()
            for n in (1, 2, 3, 4, 7)
        }
    # Positive control: one chunk is the serial scan.
    assert by_n[1] == serial.read_text()
    assert {n: t for n, t in by_n.items() if t != serial.read_text()} == {}, (
        "n_chunks=2 deals s0,s2,s4,s6 | s1,s3,s5 and gives s2, s1, s5"
    )


@pytest.mark.xfail(
    strict=True,
    reason="run_ame(text=True) writes AME's stdout to ame.tsv before checking it is "
    "a table, so a run that raises AmeError leaves a file read_ame parses as results",
)
def test_an_ame_run_that_raises_leaves_no_table(tmp_path):
    """Found alongside the audit (not a hash/order defect): the leave-no-table
    rule run_sea, run_fimo, run_tomtom and run_streme each now keep, unmet in
    run_ame. Stdout with a blank line before the header is not a table to
    run_ame's check -- but it is to read_ame."""
    bindir = _bindir(tmp_path)
    fa = tmp_path / "p.fa"
    fa.write_text(">a\nACGT\n")
    db = tmp_path / "db.meme"
    db.write_text("MEME version 4\n")
    out = tmp_path / "ame"
    fake = FakeMeme()
    with _meme_replaced(fake):
        # Positive control: a good run writes and returns the table.
        good = run_ame(fa, db, out, control=None, meme_bin=bindir)
        assert read_ame(good)["motif_ID"].tolist() == ["PLANTED1", "DECOY1"]

        fake.ame_stdout = "\n" + AME_ROWS
        with pytest.raises(
            AmeError, match=r"^ame exited 0 but produced no results table"
        ):
            run_ame(fa, db, out, control=None, meme_bin=bindir)
    assert not (out / "ame.tsv").exists(), (
        f"left behind, and read_ame reads it as results: "
        f"{read_ame(out / 'ame.tsv')['motif_ID'].tolist()}"
    )
