"""Warnings audit: every public path, run with warnings recorded or raised.

What this file checks, and how:

- The module runs under `filterwarnings("error")`, so a DeprecationWarning,
  FutureWarning, RuntimeWarning or library warning raised on any path below
  fails the test that reached it. ResourceWarning is the exception that cannot
  be caught that way: it is emitted from `__del__`, where an exception cannot
  propagate. So each test also runs its calls inside `recorded()`, which
  records every warning, collects garbage before it closes, and is asserted
  empty (or equal to the one warning a path is documented to raise).
- `test_the_recorder_sees_a_dropped_file` is the control for that recorder: a
  file object dropped without close() must show up in it, or every "no
  warnings" assertion below is vacuous.
- No MEME binary runs. Each tool is an executable in a temp `meme_bin` that
  exits 99 if anything ever launches it; `subprocess.run` / `subprocess.Popen`
  are replaced by fakes that record the argv and hand the wrapper's own keyword
  arguments to the REAL subprocess call around a Python stub, so capture,
  text mode and pipes keep their real behaviour. The tool outputs replayed are
  MEME 5.5.9's, as captured in test_sea.py, test_ame.py, test_tomtom.py,
  test_fimo.py and test_streme.py (copied, not imported: those files belong to
  their own modules' sweeps).

Bugs found are kept as `xfail(strict=True)` tests at the bottom; each one's
reason is the bug in one line.
"""

from __future__ import annotations

import errno
import gc
import os
import subprocess
import sys
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

import memewrap.fimo as fimo_module
from memewrap import (
    AME_SHUFFLE,
    AmeError,
    FimoError,
    MemeToolNotFound,
    MotifDb,
    SeaError,
    StremeError,
    TomtomError,
    build_feature_matrix,
    find_tool,
    match_count,
    read_ame,
    read_sea,
    read_tomtom,
    require_tools,
    run_ame,
    run_fimo,
    run_fimo_parallel,
    run_sea,
    run_streme,
    run_tomtom,
    verify_meme_db,
    verify_tools,
)
from memewrap.fimo import NO_QVALUES_IN_TEXT_MODE

pytestmark = pytest.mark.filterwarnings("error")

_REAL_RUN = subprocess.run
_REAL_POPEN = subprocess.Popen

ALL_TOOLS = ("streme", "tomtom", "fimo", "sea", "ame")

# Prints the stdout and stderr it is handed, exits with the status it is handed.
_STUB = (
    "import sys; sys.stdout.write(sys.argv[1]); sys.stderr.write(sys.argv[2]); "
    "sys.exit(int(sys.argv[3]))"
)

# --------------------------------------------------------------------------
# Captured MEME 5.5.9 output (see the module docstring for where each is from)
# --------------------------------------------------------------------------

REAL_STREME_TXT = (
    "*" * 80 + "\n"
    "STREME - Sensitive, Thorough, Rapid, Enriched Motif Elicitation\n"
    + "*"
    * 80
    + "\n"
    "MEME version 5.5.9 (Release date: Fri Nov 21 15:33:51 2025 -0800)\n"
)

TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)
REAL_TT_SELF_TSV = (
    TT_HEADER
    + "PLANTED1\tPLANTED1\t0\t3.05173e-05\t3.05173e-05\t6.10347e-05\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
    + "\n"
    "# Tomtom (Motif Comparison Tool): Version 5.5.9 compiled on May 27 2026 at 12:41:21\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/tomtom-output-format.html.\n"
    "# tomtom -oc self -thresh 0.5 -dist ed -min-overlap 4 planted.meme planted.meme\n"
)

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

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
REAL_FIMO_TEXT = (
    FIMO_HEADER
    + "PLANTED1\tplanted\ts1\t5\t12\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    + "PLANTED1\tplanted\ts2\t3\t10\t-\t16\t1.47e-05\t\tTGTCTCTC\n"
)
REAL_FIMO_OC_ROWS = (
    FIMO_HEADER
    + "PLANTED1\tplanted\ts1\t5\t12\t+\t16\t1.47e-05\t0.00022\tTGTCTCTC\n"
    + "PLANTED1\tplanted\ts2\t3\t10\t-\t16\t1.47e-05\t0.00022\tTGTCTCTC\n"
)
REAL_FIMO_OC_TSV = REAL_FIMO_OC_ROWS + (
    "\n"
    "# FIMO (Find Individual Motif Occurrences): Version 5.5.9 compiled on May 27 2026 at 12:41:17\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/fimo-output-format.html#tsv_results.\n"
    "# fimo --oc oc --thresh 1e-3 --max-stored-scores 100000 planted.meme two.fa\n"
)

MEME_DB = (
    "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
    "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
    "MOTIF PLANTED1 planted\n"
    "letter-probability matrix: alength= 4 w= 2 nsites= 20 E= 1e-10\n"
    "0.9 0.1 0.0 0.0\n0.0 0.0 0.9 0.1\n"
)


# --------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------


@contextmanager
def recorded():
    """Record every warning, ResourceWarnings from finalizers included.

    `simplefilter("always")` so a warning already shown once elsewhere in the
    session is not deduplicated away; `gc.collect()` before the block closes so
    an object left in a reference cycle is finalised (and warns) while the
    recorder is still listening. Garbage is collected on the way in too, so a
    finalizer left over from an earlier test cannot land in this one.
    """
    gc.collect()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        yield rec
        gc.collect()


def _shown(rec) -> list[tuple[str, str]]:
    return [(w.category.__name__, str(w.message)) for w in rec]


@pytest.fixture
def meme_bin(tmp_path, monkeypatch):
    """A directory holding one executable per MEME tool, each exiting 99.

    find_tool resolves them through meme_bin=; PATH and MEME_BIN hold nothing,
    so an unpatched call fails loudly instead of reaching a real install.
    """
    d = tmp_path / "meme_bin"
    d.mkdir()
    for name in ALL_TOOLS:
        exe = d / name
        exe.write_text(f"#!/bin/sh\necho 'unpatched {name} ran' >&2\nexit 99\n")
        exe.chmod(0o755)
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty_PATH"))
    return d


@dataclass
class FakeRun:
    """`subprocess.run` for every wrapper: records the argv, answers as the tool.

    `oc_files` are written into the directory after `--oc` / `-oc`, but only on
    a zero exit, as the wrappers' tools do. Keyword arguments go to the real
    subprocess.run around `_STUB`.
    """

    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    oc_files: dict[str, str] = field(default_factory=dict)
    argvs: list[list[str]] = field(default_factory=list)

    def run(self, cmd, **kwargs):
        argv = list(cmd)
        self.argvs.append(argv)
        if self.returncode == 0:
            for flag in ("--oc", "-oc"):
                if flag in argv:
                    oc = Path(argv[argv.index(flag) + 1])
                    oc.mkdir(parents=True, exist_ok=True)
                    for name, text in self.oc_files.items():
                        (oc / name).write_text(text)
        stub = [sys.executable, "-I", "-S", "-c", _STUB]
        return _REAL_RUN(
            [*stub, self.stdout, self.stderr, str(self.returncode)], **kwargs
        )


@pytest.fixture
def fake_run(monkeypatch):
    fake = FakeRun()
    # Every wrapper calls `subprocess.run` through the one subprocess module.
    monkeypatch.setattr(subprocess, "run", fake.run)
    return fake


def _inputs(tmp_path) -> dict[str, Path]:
    """The input files every wrapper checks exist. No fake reads them."""
    fa = tmp_path / "p.fa"
    fa.write_text(">s1\nCCCCTGTCTCTCGGGG\n>s2\nAATGTCTCTCAA\n")
    ctl = tmp_path / "c.fa"
    ctl.write_text(">c1\nAAAAAAAAAAAAAAAA\n")
    db = tmp_path / "db.meme"
    db.write_text(MEME_DB)
    return {"fa": fa, "ctl": ctl, "db": db}


def _text_hits(chunk: Path) -> str:
    """`fimo --text` stdout for a chunk: one hit per record, nothing if none."""
    names = [ln[1:].strip() for ln in chunk.read_text().splitlines() if ln[:1] == ">"]
    rows = [
        f"PLANTED1\tplanted\t{n}\t5\t12\t+\t16\t1.47e-05\t\tTGTCTCTC\n" for n in names
    ]
    return FIMO_HEADER + "".join(rows) if rows else ""


# --------------------------------------------------------------------------
# The recorder's own control
# --------------------------------------------------------------------------


def test_the_recorder_sees_a_dropped_file(tmp_path):
    """Without this, every `== []` below could pass on a recorder that is deaf
    to the finalizer warnings it exists to catch."""
    with recorded() as rec:
        fh = open(tmp_path / "leak.txt", "w")  # noqa: SIM115
        shown = repr(fh)
        del fh
    assert _shown(rec) == [("ResourceWarning", f"unclosed file {shown}")]

    # Positive control: the same file closed is silent.
    with recorded() as rec, open(tmp_path / "leak.txt", "w") as fh:
        fh.write("x")
    assert _shown(rec) == []


# --------------------------------------------------------------------------
# Every wrapper's success and failure path is warning-free
# --------------------------------------------------------------------------


def _call(tool: str, inp: dict[str, Path], out: Path, meme_bin: Path):
    """Run one public wrapper with its tool faked; return what it returned."""
    if tool == "streme":
        return run_streme(inp["fa"], inp["ctl"], out, nmotifs=1, meme_bin=meme_bin)
    if tool == "tomtom":
        return run_tomtom(inp["db"], inp["db"], out, meme_bin=meme_bin)
    if tool == "match_count":
        return match_count(inp["db"], inp["db"], outdir=out, meme_bin=meme_bin)
    if tool == "sea":
        return run_sea(inp["fa"], inp["db"], out, control=inp["ctl"], meme_bin=meme_bin)
    if tool == "ame":
        return run_ame(
            inp["fa"], inp["db"], out, control=AME_SHUFFLE, meme_bin=meme_bin
        )
    if tool == "fimo":
        return run_fimo(inp["fa"], inp["db"], out / "hits.tsv", meme_bin=meme_bin)
    if tool == "fimo_text":
        return run_fimo(
            inp["fa"], inp["db"], out / "hits.tsv", text=True, meme_bin=meme_bin
        )
    raise AssertionError(tool)


# tool -> (FakeRun settings for a good run, exception class a failed run raises)
_GOOD = {
    "streme": ({"oc_files": {"streme.txt": REAL_STREME_TXT}}, StremeError),
    "tomtom": ({"oc_files": {"tomtom.tsv": REAL_TT_SELF_TSV}}, TomtomError),
    "match_count": ({"oc_files": {"tomtom.tsv": REAL_TT_SELF_TSV}}, TomtomError),
    "sea": ({"stdout": REAL_SEA_TSV}, SeaError),
    "ame": ({"stdout": REAL_AME_TSV}, AmeError),
    "fimo": ({"oc_files": {"fimo.tsv": REAL_FIMO_OC_TSV}}, FimoError),
    "fimo_text": ({"stdout": REAL_FIMO_TEXT}, FimoError),
}


def _check_result(tool: str, result, out: Path) -> None:
    """The exact value each wrapper returns for the replayed 5.5.9 output."""
    if tool == "streme":
        assert result == out / "streme.txt"
        assert result.read_text() == REAL_STREME_TXT
    elif tool == "tomtom":
        assert result == out / "tomtom.tsv"
        df = read_tomtom(result)
        assert df["Query_ID"].tolist() == ["PLANTED1"]
        assert df["q-value"].tolist() == [6.10347e-05]
    elif tool == "match_count":
        assert result == 1 and type(result) is int
    elif tool == "sea":
        assert result == out / "sea.tsv"
        df = read_sea(result)
        assert df["ID"].tolist() == ["PLANTED1", "DECOY1"]
        assert df["QVALUE"].tolist() == [2.16e-76, 0.989]
    elif tool == "ame":
        assert result == out / "ame.tsv"
        df = read_ame(result)
        assert df["motif_ID"].tolist() == ["PLANTED1", "DECOY1"]
        assert df["%TP"].tolist() == [92.5, 0.0]
    elif tool == "fimo":
        assert result == out / "hits.tsv"
        assert result.read_text() == REAL_FIMO_OC_ROWS
    elif tool == "fimo_text":
        assert result == out / "hits.tsv"
        assert result.read_text() == REAL_FIMO_TEXT


@pytest.mark.parametrize("tool", sorted(_GOOD))
def test_each_wrapper_runs_and_fails_without_a_warning(
    tool, tmp_path, meme_bin, fake_run
):
    """A good run, then a failed run into the same outdir: neither warns.

    The failed run is where a wrapper is most likely to leave a file handle or
    pipe behind (it raises between opening and closing things); the good run is
    the positive control that the fake answered as the tool does.
    """
    inp = _inputs(tmp_path)
    out = tmp_path / "out"
    settings, error = _GOOD[tool]
    for k, v in settings.items():
        setattr(fake_run, k, v)

    with recorded() as rec:
        result = _call(tool, inp, out, meme_bin)
    assert _shown(rec) == []
    _check_result(tool, result, out)
    assert len(fake_run.argvs) == 1
    assert fake_run.argvs[0][0] == str(
        meme_bin / ("tomtom" if tool == "match_count" else tool.split("_")[0])
    )

    fake_run.returncode = 1
    fake_run.stderr = "FATAL: replayed failure\n"
    with recorded() as rec:
        with pytest.raises(error) as e:
            _call(tool, inp, out, meme_bin)
        message = str(e.value)
        del e  # the traceback holds the wrapper's frame and its locals
    assert _shown(rec) == []
    assert message.endswith("  stderr: FATAL: replayed failure")


def test_the_readers_parse_real_and_edge_tables_without_a_warning(tmp_path):
    """Each reader on MEME's real table and on the edge a real run produces:
    SEA's and AME's header-only table (nothing passed the report threshold),
    TOMTOM's header-plus-trailer, FIMO's EMPTY no-hit file."""
    sea, ame, tt, fimo = (tmp_path / n for n in ("s.tsv", "a.tsv", "t.tsv", "f.tsv"))
    with recorded() as rec:
        sea.write_text(REAL_SEA_TSV)
        assert read_sea(sea)["RANK"].tolist() == [1, 2]
        sea.write_text(REAL_SEA_TSV.splitlines(keepends=True)[0])
        empty_sea = read_sea(sea)

        ame.write_text(REAL_AME_TSV)
        assert read_ame(ame)["tests"].tolist() == [185, 1]
        # A --method other than fisher omits the optional pos/neg/TP columns.
        ame.write_text(
            "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\t"
            "adj_p-value\tE-value\ttests\n"
        )
        empty_ame = read_ame(ame)

        tt.write_text(REAL_TT_SELF_TSV)
        assert read_tomtom(tt)["Target_ID"].tolist() == ["PLANTED1"]
        tt.write_text(TT_HEADER + REAL_TT_SELF_TSV.split("\n\n", 1)[1])
        empty_tt = read_tomtom(tt)

        fimo.write_text(REAL_FIMO_TEXT)
        X = build_feature_matrix(fimo, ["s1", "s2", "s3"], ["PLANTED1", "OTHER"])
        fimo.write_text("")
        X_empty = build_feature_matrix(fimo, ["s1"], ["PLANTED1"])
    assert _shown(rec) == []

    assert (len(empty_sea), str(empty_sea["RANK"].dtype)) == (0, "int64")
    assert (len(empty_ame), str(empty_ame["tests"].dtype)) == (0, "int64")
    assert (len(empty_tt), list(empty_tt.columns)) == (0, TT_HEADER.strip().split("\t"))
    np.testing.assert_array_equal(X, [[16.0, 0.0], [16.0, 0.0], [0.0, 0.0]])
    np.testing.assert_array_equal(X_empty, [[0.0]])


def test_tool_lookup_and_db_checks_are_warning_free(tmp_path, meme_bin):
    """find_tool / verify_tools / require_tools, found and missing, and
    verify_meme_db on a database with a byte that does not decode."""
    with recorded() as rec:
        assert find_tool("fimo", meme_bin) == meme_bin / "fimo"
        assert require_tools(ALL_TOOLS, meme_bin) == {
            t: meme_bin / t for t in ALL_TOOLS
        }
        assert verify_tools(("fimo", "dreme"), meme_bin) == {
            "fimo": meme_bin / "fimo",
            "dreme": None,
        }
        with pytest.raises(MemeToolNotFound) as e:
            require_tools(("dreme",), meme_bin)
        missing = str(e.value)
        del e
        db = tmp_path / "latin1.meme"
        db.write_bytes(MEME_DB.replace("planted", "caf\xe9").encode("latin-1"))
        record = verify_meme_db(db)
    assert _shown(rec) == []
    assert missing == (
        f"missing MEME-suite tools: ['dreme'] (searched {meme_bin} then PATH)"
    )
    assert record == MotifDb(path=db, n_motifs=1, meme_version="4", exists=True)


# --------------------------------------------------------------------------
# run_fimo_parallel: the one warning it is documented to raise, and no other
# --------------------------------------------------------------------------


@dataclass
class FakePopen:
    """`subprocess.Popen` for run_fimo_parallel, around the real Popen.

    `raise_on` maps a 0-based call index to (errno, class) of the OSError that
    call raises, the way a real Popen raises at launch (EAGAIN from fork,
    EMFILE). The exception is built per call: one kept in the fixture would
    keep its traceback, and the wrapper's frame and open files with it, alive
    into the next test.
    `hold` makes the child of that call index sleep instead of answering, so a
    test can see whether the wrapper waits for it.
    """

    raise_on: dict[int, tuple[int, type[OSError]]] = field(default_factory=dict)
    hold: frozenset[int] = frozenset()
    argvs: list[list[str]] = field(default_factory=list)
    children: list[subprocess.Popen] = field(default_factory=list)

    def popen(self, cmd, **kwargs):
        i = len(self.argvs)
        self.argvs.append(list(cmd))
        if i in self.raise_on:
            code, cls = self.raise_on[i]
            raise cls(code, os.strerror(code))
        if i in self.hold:
            stub = [sys.executable, "-I", "-S", "-c", "import time; time.sleep(60)"]
        else:
            stub = [sys.executable, "-I", "-S", "-c", _STUB]
            stub += [_text_hits(Path(cmd[-1])), "", "0"]
        child = _REAL_POPEN(stub, **kwargs)
        self.children.append(child)
        return child

    def reap(self) -> None:
        for c in self.children:
            if c.returncode is None:
                c.kill()
            c.wait()
            if c.stderr is not None:
                c.stderr.close()


@pytest.fixture
def fake_popen(monkeypatch):
    fake = FakePopen()
    monkeypatch.setattr(fimo_module.subprocess, "Popen", fake.popen)
    yield fake
    fake.reap()


def _four_seqs(tmp_path) -> tuple[Path, Path]:
    fa = tmp_path / "four.fa"
    fa.write_text("".join(f">s{i}\nAAAATGTCTCTCGGGG\n" for i in range(4)))
    db = tmp_path / "db.meme"
    db.write_text(MEME_DB)
    return fa, db


def _hit(name: str) -> str:
    return f"PLANTED1\tplanted\t{name}\t5\t12\t+\t16\t1.47e-05\t\tTGTCTCTC\n"


def test_parallel_scan_raises_exactly_its_q_value_warning(
    tmp_path, meme_bin, fake_popen
):
    """One UserWarning, the documented text, attributed outside memewrap; no
    ResourceWarning from the four children, their pipes or their stdout files."""
    fa, db = _four_seqs(tmp_path)
    with recorded() as rec:
        merged = run_fimo_parallel(
            fa, db, tmp_path / "scan", n_chunks=2, meme_bin=meme_bin
        )
    assert _shown(rec) == [("UserWarning", NO_QVALUES_IN_TEXT_MODE)]
    assert Path(rec[0].filename).resolve() != Path(fimo_module.__file__).resolve()
    assert merged.read_text() == FIMO_HEADER + _hit("s0") + _hit("s2") + _hit(
        "s1"
    ) + _hit("s3")
    assert [c.returncode for c in fake_popen.children] == [0, 0]
    # The fake holds each Popen (and closes its pipe at teardown), so a pipe the
    # wrapper left open would never reach a finalizer inside the recorder. Ask.
    assert [c.stderr.closed for c in fake_popen.children] == [True, True]


def test_under_warnings_as_errors_the_parallel_scan_stops_before_any_work(
    tmp_path, meme_bin, fake_popen
):
    """`-W error` turns the q-value warning into the exception, raised before
    outdir is created or a chunk launched -- not halfway through a scan."""
    fa, db = _four_seqs(tmp_path)
    out = tmp_path / "scan"
    with pytest.raises(UserWarning) as e:
        run_fimo_parallel(fa, db, out, n_chunks=2, meme_bin=meme_bin)
    assert str(e.value) == NO_QVALUES_IN_TEXT_MODE
    assert not out.exists()
    assert fake_popen.argvs == []

    # Positive control: the caller who has read the warning silences it, and
    # the same call scans.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="fimo --text streams hits")
        merged = run_fimo_parallel(fa, db, out, n_chunks=2, meme_bin=meme_bin)
    assert merged.read_text() == FIMO_HEADER + _hit("s0") + _hit("s2") + _hit(
        "s1"
    ) + _hit("s3")


# --------------------------------------------------------------------------
# Bugs: strict xfail until fixed
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "run_fimo_parallel (fimo.py:287-293) opens each chunk's stdout file before "
        "Popen with no try/finally: a launch that raises leaks the file "
        "(ResourceWarning: unclosed file .../fimo_0.txt)"
    ),
)
def test_a_chunk_that_fails_to_launch_does_not_leak_its_stdout_file(
    tmp_path, meme_bin, fake_popen, monkeypatch
):
    fa, db = _four_seqs(tmp_path)
    out = tmp_path / "scan"
    # Positive control: the same scan with every launch succeeding is clean
    # apart from the documented q-value warning.
    with recorded() as rec:
        run_fimo_parallel(fa, db, out, n_chunks=2, meme_bin=meme_bin)
    assert _shown(rec) == [("UserWarning", NO_QVALUES_IN_TEXT_MODE)]

    # A fimo the kernel will not exec: a text file with no #! line. The real
    # Popen raises the real OSError for it (ENOEXEC), so the error is not
    # invented here; it is what a wrong-architecture conda env produces too.
    noexec = tmp_path / "noexec"
    noexec.write_text("not a program\n")
    noexec.chmod(0o755)

    def popen(cmd, **kwargs):
        fake_popen.argvs.append(list(cmd))
        return _REAL_POPEN([str(noexec)], **kwargs)

    monkeypatch.setattr(fimo_module.subprocess, "Popen", popen)
    with recorded() as rec:
        with pytest.raises(OSError) as e:
            run_fimo_parallel(fa, db, out, n_chunks=2, meme_bin=meme_bin)
        err = e.value.errno
        del e  # drop the traceback, and with it the wrapper's frame
    assert err == errno.ENOEXEC
    assert _shown(rec) == [("UserWarning", NO_QVALUES_IN_TEXT_MODE)]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "run_fimo_parallel (fimo.py:281-294) does not wait for or kill chunks "
        "already launched when a later Popen raises: fimo keeps running, "
        "unreaped, after the call has raised"
    ),
)
def test_a_later_launch_failure_leaves_no_earlier_chunk_running(
    tmp_path, meme_bin, fake_popen
):
    fa, db = _four_seqs(tmp_path)
    # Positive control: two launches that both succeed are both reaped.
    with recorded() as rec:
        run_fimo_parallel(fa, db, tmp_path / "ok", n_chunks=2, meme_bin=meme_bin)
    assert _shown(rec) == [("UserWarning", NO_QVALUES_IN_TEXT_MODE)]
    assert [c.returncode for c in fake_popen.children] == [0, 0]

    # fork() failing with EAGAIN at the process limit, on the second chunk.
    fake_popen.children.clear()
    fake_popen.argvs.clear()
    fake_popen.hold = frozenset({0})
    fake_popen.raise_on = {1: (errno.EAGAIN, BlockingIOError)}
    with recorded() as rec:
        with pytest.raises(BlockingIOError) as e:
            run_fimo_parallel(fa, db, tmp_path / "bad", n_chunks=2, meme_bin=meme_bin)
        err = e.value.errno
        del e  # drop the traceback, and with it the wrapper's frame
    assert (err, len(fake_popen.argvs)) == (errno.EAGAIN, 2)
    (first,) = fake_popen.children
    # The wrapper returned control while chunk 0's process was still running;
    # nothing in the caller holds the Popen to wait on it.
    assert first.returncode is not None
    assert _shown(rec) == [("UserWarning", NO_QVALUES_IN_TEXT_MODE)]


def _numeric_then_named_fimo_tsv(path: Path, n: int, prefix: str) -> None:
    """`n` hits on sequences `{prefix}0..{prefix}{n-1}`, then one on `chrX_gene`.

    FASTA headers are whatever the caller's IDs are; numeric ones (Entrez gene
    IDs, row numbers) are common. `n` is large enough for pandas' chunked
    reader to infer the first chunk's sequence_name as integers.
    """
    with open(path, "w") as fh:
        fh.write(FIMO_HEADER)
        fh.writelines(
            f"PLANTED1\tplanted\t{prefix}{i}\t5\t12\t+\t5.5\t1e-05\t\tTGTCTCTC\n"
            for i in range(n)
        )
        fh.write("PLANTED1\tplanted\tchrX_gene\t5\t12\t+\t7\t1e-05\t\tTGTCTCTC\n")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "build_feature_matrix (fimo.py:339-341) reads sequence_name without "
        "dtype=str: a large table mixing numeric and other names raises "
        "DtypeWarning and the numeric-named hits come back as 0"
    ),
)
def test_a_large_scan_with_numeric_sequence_names_neither_warns_nor_drops_hits(
    tmp_path,
):
    n = 150_000
    tsv = tmp_path / "fimo.tsv"
    # Positive control: the same table with non-numeric names.
    _numeric_then_named_fimo_tsv(tsv, n, prefix="g")
    with recorded() as rec:
        X = build_feature_matrix(tsv, ["g0", f"g{n - 1}", "chrX_gene"], ["PLANTED1"])
    assert _shown(rec) == []
    np.testing.assert_array_equal(X, [[5.5], [5.5], [7.0]])

    _numeric_then_named_fimo_tsv(tsv, n, prefix="")
    with recorded() as rec:
        X = build_feature_matrix(tsv, ["0", str(n - 1), "chrX_gene"], ["PLANTED1"])
    assert [w.category.__name__ for w in rec] == []
    np.testing.assert_array_equal(X, [[5.5], [5.5], [7.0]])


@pytest.mark.xfail(
    strict=True,
    reason=(
        "build_feature_matrix (fimo.py:339-347) lets pandas infer ID columns: "
        "an all-numeric sequence_name or motif_id becomes int64, matches no "
        "str ID, and every hit is silently 0 -- with no warning to catch"
    ),
)
@pytest.mark.parametrize(
    ("seq", "motif"), [("101", "PLANTED1"), ("s1", "1")], ids=["seq", "motif"]
)
def test_numeric_ids_in_a_small_scan_are_matched(tmp_path, seq, motif):
    tsv = tmp_path / "fimo.tsv"
    row = "{m}\tplanted\t{s}\t5\t12\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    # Positive control: the same hit under non-numeric IDs.
    tsv.write_text(FIMO_HEADER + row.format(m="PLANTED1", s="s1"))
    with recorded() as rec:
        X = build_feature_matrix(tsv, ["s1"], ["PLANTED1"])
    assert _shown(rec) == []
    np.testing.assert_array_equal(X, [[16.0]])

    tsv.write_text(FIMO_HEADER + row.format(m=motif, s=seq))
    with recorded() as rec:
        X = build_feature_matrix(tsv, [seq], [motif])
    assert _shown(rec) == []
    np.testing.assert_array_equal(X, [[16.0]])
