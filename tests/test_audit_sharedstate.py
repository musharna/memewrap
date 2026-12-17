"""Audit: hidden state shared between calls, and between tests.

Every MEME binary is replaced at `subprocess.run` / `subprocess.Popen`; the
executables `find_tool` resolves are stubs that exit 99 if anything ever runs
them, so a patch that did not bind fails loud. Nothing here touches the network.

What "shared state" means for this package, and where each part is checked:

- process-global state read at call time: the `MEME_BIN` variable, `PATH` and
  the working directory (`find_tool`, `require_tools`);
- state on disk that outlives a call: output directories reused by a later call
  (`match_count`'s default outdir, `run_fimo`'s hidden `--oc` work dir,
  `run_fimo_parallel`'s chunk files);
- module-level objects a call could mutate: the dtype tables and NA list the
  readers hand to pandas, and the caller's own `extra` / target / motif lists;
- mutable default arguments, over every function in the package.

Tests marked xfail(strict=True) reproduce a bug in the current source; each
reason names it. Once the bug is fixed they pass, which strict xfail reports as
a failure: the signal to drop the marker.
"""

from __future__ import annotations

import copy
import inspect
import os
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from conftest import completed

import memewrap._table as _table
import memewrap.ame as ame
import memewrap.fimo as fimo
import memewrap.motifdb as motifdb
import memewrap.sea as sea
import memewrap.streme as streme
import memewrap.tomtom as tomtom
import memewrap.tools as tools
from memewrap.ame import AME_DTYPES, AME_SHUFFLE, read_ame, run_ame
from memewrap.fimo import FimoError, build_feature_matrix, run_fimo, run_fimo_parallel
from memewrap.sea import SEA_DTYPES, read_sea, run_sea
from memewrap.streme import run_streme
from memewrap.tomtom import match_count, read_tomtom, run_tomtom
from memewrap.tools import MemeToolNotFound, find_tool, require_tools

_STUB = "#!/bin/sh\necho 'stub ran: subprocess is not patched' >&2\nexit 99\n"


def _stub_exe(bindir: Path, name: str) -> Path:
    bindir.mkdir(parents=True, exist_ok=True)
    exe = bindir / name
    exe.write_text(_STUB)
    exe.chmod(0o755)
    return exe


def _not_found(name: str, searched: str) -> str:
    return (
        f"MEME-suite tool {name!r} not found (searched: {searched}). "
        f"Point at the install with the MEME_BIN environment variable or the "
        f"meme_bin= argument, e.g. MEME_BIN=~/miniconda3/envs/meme-suite/bin"
    )


@pytest.fixture(autouse=True)
def _no_tools_anywhere(tmp_path, monkeypatch):
    """No MEME_BIN, and a PATH that holds nothing: each test supplies its own."""
    monkeypatch.delenv("MEME_BIN", raising=False)
    empty = tmp_path / "empty_PATH"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))


class FakeRun:
    """`subprocess.run` stand-in: records each argv, then asks `respond(argv)`
    for (returncode, stdout, stderr). `respond` may write files, as the binary
    would."""

    def __init__(self, respond):
        self.respond = respond
        self.argvs: list[list[str]] = []

    def __call__(self, cmd, **kwargs):
        self.argvs.append(list(cmd))
        rc, out, err = self.respond(list(cmd))
        return completed(cmd, rc, out, err, kwargs)


def _fasta(path: Path, names: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f">{n}\nACGTTGTCTCTCACGT\n" for n in names))
    return path


def _meme_file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("MEME version 4\n\nMOTIF M1 m1\n")
    return path


# ---------------------------------------------------------------------------
# match_count: the default output directory is shared between targets
# ---------------------------------------------------------------------------

TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\tOverlap\t"
    "Query_consensus\tTarget_consensus\tOrientation\n"
)


def _tt_table(target: str) -> str:
    """One match, whose Target_ID is the target path TOMTOM was given: the file
    on disk says which comparison wrote it."""
    return TT_HEADER + f"Q1\t{target}\t0\t1e-05\t1e-05\t1e-05\t8\tACGT\tACGT\t+\n"


@pytest.fixture
def fake_tomtom(tmp_path, monkeypatch):
    exe = _stub_exe(tmp_path / "meme_bin", "tomtom")

    def respond(cmd):
        oc = Path(cmd[cmd.index("-oc") + 1])
        (oc / "tomtom.tsv").write_text(_tt_table(cmd[-1]))
        return 0, "", ""

    fake = FakeRun(respond)
    fake.exe = exe
    monkeypatch.setattr("memewrap.tomtom.subprocess.run", fake)
    return fake


def _oc(argv: list[str]) -> Path:
    return Path(argv[argv.index("-oc") + 1])


def _tomtom_writes_header_only(cmd):
    """TOMTOM's table for a comparison with no match at the threshold."""
    (_oc(cmd) / "tomtom.tsv").write_text(TT_HEADER)
    return 0, "", ""


@pytest.mark.xfail(
    strict=True,
    reason="match_count's default outdir is named for the target's parent "
    "directory, so targets in one directory overwrite each other's tomtom.tsv",
)
def test_match_count_default_outdirs_are_distinct_for_targets_in_one_directory(
    tmp_path, fake_tomtom
):
    """tomtom.py's promise: the default outdir is "named for the target, so
    repeated calls with one query and many targets do not overwrite each other".
    A permutation test's null sets are typically nulls/null_0.meme,
    nulls/null_1.meme, ...: one directory, many files."""
    bindir = fake_tomtom.exe.parent
    query = _meme_file(tmp_path / "q" / "query.meme")

    # Positive control: STREME outputs, one directory each, stay apart.
    a = _meme_file(tmp_path / "targ_a" / "streme.txt")
    b = _meme_file(tmp_path / "targ_b" / "streme.txt")
    assert match_count(query, a, meme_bin=bindir) == 1
    assert match_count(query, b, meme_bin=bindir) == 1
    oc_a, oc_b = _oc(fake_tomtom.argvs[0]), _oc(fake_tomtom.argvs[1])
    assert oc_a == tmp_path / "q" / "tomtom_vs_targ_a"
    assert oc_b == tmp_path / "q" / "tomtom_vs_targ_b"
    assert (oc_a / "tomtom.tsv").read_text() == _tt_table(str(a))
    assert (oc_b / "tomtom.tsv").read_text() == _tt_table(str(b))

    # Two null target sets in one directory.
    n0 = _meme_file(tmp_path / "nulls" / "null_0.meme")
    n1 = _meme_file(tmp_path / "nulls" / "null_1.meme")
    assert match_count(query, n0, meme_bin=bindir) == 1
    assert match_count(query, n1, meme_bin=bindir) == 1
    oc_0, oc_1 = _oc(fake_tomtom.argvs[2]), _oc(fake_tomtom.argvs[3])
    # Today both are q/tomtom_vs_nulls, and null_1's table has replaced null_0's.
    assert oc_0 != oc_1
    assert (oc_0 / "tomtom.tsv").read_text() == _tt_table(str(n0))
    assert (oc_1 / "tomtom.tsv").read_text() == _tt_table(str(n1))


def test_match_count_reruns_into_one_outdir_report_only_their_own_table(
    tmp_path, fake_tomtom
):
    """A rerun into the SAME outdir (here a given one) reads its own table,
    never the previous call's: the count follows what TOMTOM wrote this time."""
    bindir = fake_tomtom.exe.parent
    query = _meme_file(tmp_path / "query.meme")
    t = _meme_file(tmp_path / "t" / "streme.txt")
    out = tmp_path / "given"

    assert match_count(query, t, outdir=out, meme_bin=bindir) == 1
    # Second call: TOMTOM finds nothing (header only), so the count is 0, not
    # the 1 still remembered from the file the first call left.
    fake_tomtom.respond = _tomtom_writes_header_only
    assert match_count(query, t, outdir=out, meme_bin=bindir) == 0
    assert (out / "tomtom.tsv").read_text() == TT_HEADER
    assert [_oc(a) for a in fake_tomtom.argvs] == [out, out]


# ---------------------------------------------------------------------------
# run_fimo: the hidden --oc work dir outlives the call
# ---------------------------------------------------------------------------

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
FIMO_ROW_S1 = "M1\tm1\ts1\t5\t12\t+\t15.2\t1e-06\t0.002\tTGTCTCTC\n"
FIMO_OC_TABLE = (
    FIMO_HEADER
    + FIMO_ROW_S1
    + "\n# FIMO (Motif search tool): Version 5.5.9\n# The format of this file\n"
)


@pytest.fixture
def fake_fimo_oc(tmp_path, monkeypatch):
    exe = _stub_exe(tmp_path / "meme_bin", "fimo")

    def respond(cmd):
        if fake.table is not None:
            oc = Path(cmd[cmd.index("--oc") + 1])
            oc.mkdir(parents=True, exist_ok=True)
            (oc / "fimo.tsv").write_text(fake.table)
        return 0, None, ""

    fake = FakeRun(respond)
    fake.exe = exe
    fake.table = FIMO_OC_TABLE
    monkeypatch.setattr("memewrap.fimo.subprocess.run", fake)
    return fake


@pytest.mark.parametrize(
    "second_out",
    [
        pytest.param("hits.tsv", id="same-out_tsv-rerun"),
        pytest.param("hits.txt", id="other-out_tsv-same-stem"),
    ],
)
@pytest.mark.xfail(
    strict=True,
    reason="run_fimo does not clear its --oc work dir, so a FIMO that exits 0 "
    "without writing fimo.tsv returns the table an earlier call left there",
)
def test_run_fimo_does_not_return_an_earlier_calls_table(
    tmp_path, fake_fimo_oc, second_out
):
    """run_fimo's own postcondition ("fimo exited 0 but wrote no ...") is there
    for a FIMO that exits 0 without a table. It holds in a fresh directory; after
    any earlier call whose out_tsv has the same parent and stem, the work dir
    still has that call's fimo.tsv, so the check passes and the old hits come
    back as this run's. Not reproduced with a real FIMO (none installed here):
    what is shown is that the wrapper's guard cannot fire."""
    fa = _fasta(tmp_path / "in.fa", ["s1"])
    db = _meme_file(tmp_path / "db.meme")
    bindir = fake_fimo_oc.exe.parent

    # Positive control 1: in a fresh directory the guard fires, exact message.
    fresh = tmp_path / "fresh" / "hits.tsv"
    fake_fimo_oc.table = None
    with pytest.raises(FimoError) as e:
        run_fimo(fa, db, fresh, meme_bin=bindir)
    produced = fresh.parent / ".hits_fimo_oc" / "fimo.tsv"
    cmd = " ".join(fake_fimo_oc.argvs[-1])
    assert str(e.value) == f"fimo exited 0 but wrote no {produced}\n  command: {cmd}"
    assert not fresh.exists()

    # Positive control 2: a normal run, table stripped of FIMO's trailer.
    first = tmp_path / "run" / "hits.tsv"
    fake_fimo_oc.table = FIMO_OC_TABLE
    assert run_fimo(fa, db, first, meme_bin=bindir) == first
    assert first.read_text() == FIMO_HEADER + FIMO_ROW_S1

    # The second call: FIMO exits 0 and writes no table.
    second = tmp_path / "run" / second_out
    fake_fimo_oc.table = None
    produced = second.parent / ".hits_fimo_oc" / "fimo.tsv"
    with pytest.raises(FimoError) as e:
        # Today this returns `second`, holding the first call's s1 hit.
        run_fimo(fa, db, second, meme_bin=bindir)
    cmd = " ".join(fake_fimo_oc.argvs[-1])
    assert str(e.value) == f"fimo exited 0 but wrote no {produced}\n  command: {cmd}"
    assert not second.exists()


# ---------------------------------------------------------------------------
# run_fimo_parallel: an earlier call's chunk files in a reused outdir
# ---------------------------------------------------------------------------

FIMO_TEXT_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)


def _text_row(seq: str) -> str:
    return f"M1\tm1\t{seq}\t5\t12\t+\t15.2\t1e-06\t\tTGTCTCTC\n"


class FakePopen:
    """Writes one hit per sequence of the chunk it is given to its stdout."""

    argvs: ClassVar[list[list[str]]] = []

    def __init__(self, cmd, stdout, stderr, text):
        FakePopen.argvs.append(list(cmd))
        names = [
            ln[1:].strip()
            for ln in Path(cmd[-1]).read_text().splitlines()
            if ln.startswith(">")
        ]
        stdout.write(FIMO_TEXT_HEADER + "".join(_text_row(n) for n in names))
        self.returncode = 0

    def communicate(self):
        return None, ""


def test_run_fimo_parallel_rerun_with_fewer_chunks_ignores_stale_chunk_outputs(
    tmp_path, monkeypatch
):
    """A first scan over 4 chunks leaves chunk_0..3.fa and fimo_0..3.txt in
    outdir. A second scan into the same outdir that needs only 2 chunks must
    merge only its own 2 outputs, not the first scan's fimo_2/fimo_3."""
    monkeypatch.setattr(FakePopen, "argvs", [])
    monkeypatch.setattr("memewrap.fimo.subprocess.Popen", FakePopen)
    bindir = _stub_exe(tmp_path / "meme_bin", "fimo").parent
    db = _meme_file(tmp_path / "db.meme")
    out = tmp_path / "scan"

    first = _fasta(tmp_path / "first.fa", ["a1", "a2", "a3", "a4"])
    with pytest.warns(UserWarning, match="q-value column is present but EMPTY"):
        merged = run_fimo_parallel(first, db, out, n_chunks=4, meme_bin=bindir)
    # Positive control: round-robin, one record per chunk, merged in chunk order.
    assert merged.read_text() == FIMO_TEXT_HEADER + "".join(
        _text_row(n) for n in ["a1", "a2", "a3", "a4"]
    )
    assert (out / "fimo_3.txt").is_file()

    second = _fasta(tmp_path / "second.fa", ["b1", "b2"])
    with pytest.warns(UserWarning, match="q-value column is present but EMPTY"):
        merged = run_fimo_parallel(second, db, out, n_chunks=4, meme_bin=bindir)
    assert merged.read_text() == FIMO_TEXT_HEADER + _text_row("b1") + _text_row("b2")
    assert [a[-1] for a in FakePopen.argvs[4:]] == [
        str(out / "chunk_0.fa"),
        str(out / "chunk_1.fa"),
    ]


# ---------------------------------------------------------------------------
# find_tool / require_tools: the working directory leaks into the result
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_streme(tmp_path, monkeypatch):
    def respond(cmd):
        oc = Path(cmd[cmd.index("--oc") + 1])
        (oc / "streme.txt").write_text("MEME version 5.5.9\n\nMOTIF 1-TGTCTCTC\n")
        return 0, "", ""

    fake = FakeRun(respond)
    monkeypatch.setattr("memewrap.streme.subprocess.run", fake)
    return fake


@pytest.mark.parametrize(
    "how",
    [
        pytest.param({"meme_bin": "."}, id="meme_bin-dot"),
        pytest.param({"meme_bin": ""}, id="meme_bin-empty"),
        pytest.param({"env": "."}, id="MEME_BIN-dot"),
    ],
)
@pytest.mark.xfail(
    strict=True,
    reason="find_tool returns Path('streme') for a tool in the working directory; "
    "with no '/' the argv[0] is looked up on PATH, not where it was verified",
)
def test_a_tool_found_in_the_working_directory_is_the_one_that_runs(
    tmp_path, monkeypatch, fake_streme, how
):
    """`Path('.') / 'streme'` normalises to `Path('streme')`. find_tool checked
    ./streme is executable, but `subprocess.run(['streme', ...])` resolves a
    slash-free argv[0] through PATH: the caller gets FileNotFoundError (no
    streme on PATH) or a different STREME than the one verify_tools reported."""
    work = tmp_path / "work"
    exe = _stub_exe(work, "streme")
    monkeypatch.chdir(work)
    p = _fasta(tmp_path / "p.fa", ["p1"])
    n = _fasta(tmp_path / "n.fa", ["n1"])

    # Positive control: the same directory named absolutely.
    assert find_tool("streme", meme_bin=work) == exe
    run_streme(p, n, tmp_path / "o1", meme_bin=work)
    assert fake_streme.argvs[-1][0] == str(exe)

    if "env" in how:
        monkeypatch.setenv("MEME_BIN", how["env"])
        kwargs = {}
    else:
        kwargs = {"meme_bin": how["meme_bin"]}
    run_streme(p, n, tmp_path / "o2", **kwargs)
    # Today argv[0] is "streme".
    assert fake_streme.argvs[-1][0] == str(exe)
    assert find_tool("streme", **kwargs) == exe


@pytest.mark.xfail(
    strict=True,
    reason="find_tool/require_tools return relative paths for a relative "
    "MEME_BIN, which stop pointing at the tools after os.chdir",
)
def test_require_tools_paths_survive_a_change_of_working_directory(
    tmp_path, monkeypatch
):
    """find_tool's docstring: "Absolute path to a MEME-suite executable".
    require_tools exists to resolve the tools once, at setup; a pipeline that
    then changes directory (per sample, per run) holds paths that no longer
    exist."""
    monkeypatch.chdir(tmp_path)
    bindir = tmp_path / "bin"
    expected = {name: _stub_exe(bindir, name) for name in ("streme", "fimo", "tomtom")}
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    # Positive control: an absolute MEME_BIN gives absolute paths.
    monkeypatch.setenv("MEME_BIN", str(bindir))
    from_abs = require_tools()
    monkeypatch.setenv("MEME_BIN", "bin")
    from_rel = require_tools()

    monkeypatch.chdir(elsewhere)
    assert from_abs == expected
    assert all(p.is_file() for p in from_abs.values())
    # Today from_rel == {"streme": Path("bin/streme"), ...}: relative, and now
    # pointing into elsewhere/bin, which does not exist.
    assert from_rel == expected
    assert all(p.is_file() for p in from_rel.values())


def test_MEME_BIN_is_read_on_every_call_not_once_at_import(tmp_path, monkeypatch):
    """No resolution is cached: an environment change between calls is honoured
    by find_tool and by a wrapper, and so is the tool disappearing."""
    a = _stub_exe(tmp_path / "a", "tomtom")
    b = _stub_exe(tmp_path / "b", "tomtom")
    fake = FakeRun(_tomtom_writes_header_only)
    monkeypatch.setattr("memewrap.tomtom.subprocess.run", fake)
    q = _meme_file(tmp_path / "q.meme")

    monkeypatch.setenv("MEME_BIN", str(tmp_path / "a"))
    assert find_tool("tomtom") == a
    run_tomtom(q, q, tmp_path / "o")
    monkeypatch.setenv("MEME_BIN", str(tmp_path / "b"))
    assert find_tool("tomtom") == b
    run_tomtom(q, q, tmp_path / "o")
    assert [argv[0] for argv in fake.argvs] == [str(a), str(b)]

    # The tool goes away between calls: the next call says so, it does not
    # return the path it found last time.
    b.unlink()
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("tomtom")
    assert str(e.value) == _not_found("tomtom", f"{tmp_path / 'b'}, PATH")

    # Unset: back to PATH, which (per the autouse fixture) holds nothing.
    monkeypatch.delenv("MEME_BIN")
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("tomtom")
    assert str(e.value) == _not_found("tomtom", "PATH")
    assert len(fake.argvs) == 2


# ---------------------------------------------------------------------------
# Callers' lists and the process environment are not mutated, and repeated
# calls do not accumulate arguments
# ---------------------------------------------------------------------------

SEA_ROW = (
    "1\tdb.meme\tM1\tm1\tTGTCTCTC\t180\t90.0\t10\t5.0\t17.6\t8.1\t1e-50\t-115.1\t"
    "2e-50\t-114.4\t2e-50\t-114.4\n"
)
SEA_TABLE = "\t".join(SEA_DTYPES) + "\n" + SEA_ROW + "\n# SEA (Simple Enrichment)\n"

AME_COLUMNS = [*AME_DTYPES, "pos", "neg", "TP", "%TP", "FP", "%FP"]
AME_ROW = "1\tdb.meme\tM1\tm1\tTGTCTCTC\t1e-50\t2e-50\t2e-50\t5\t200\t200\t180\t90.0\t10\t5.0\n"
AME_TABLE = (
    "\t".join(AME_COLUMNS) + "\n" + AME_ROW + "\n# AME (Analysis of Motif Enrichment)\n"
)


def test_wrappers_leave_caller_lists_and_environment_unchanged(tmp_path, monkeypatch):
    """Each wrapper builds its argv from copies: the caller's `extra`, target
    and motif lists are untouched, a second call with the same lists sends the
    same argv (nothing accumulated), and os.environ is as it was."""
    bindir = tmp_path / "meme_bin"
    for name in ("streme", "tomtom", "sea", "ame"):
        _stub_exe(bindir, name)
    p = _fasta(tmp_path / "p.fa", ["p1"])
    n = _fasta(tmp_path / "n.fa", ["n1"])
    m1 = _meme_file(tmp_path / "m1.meme")
    m2 = _meme_file(tmp_path / "m2.meme")

    def respond(cmd):
        tool = Path(cmd[0]).name
        if tool == "streme":
            (Path(cmd[cmd.index("--oc") + 1]) / "streme.txt").write_text("MEME\n")
        elif tool == "tomtom":
            (_oc(cmd) / "tomtom.tsv").write_text(TT_HEADER)
        return 0, {"sea": SEA_TABLE, "ame": AME_TABLE}.get(tool, ""), ""

    fake = FakeRun(respond)
    for mod in (streme, tomtom, sea, ame):
        monkeypatch.setattr(mod.subprocess, "run", fake)

    extra = ["--verbosity", "1"]
    motifs = [m1, m2]
    env_before = dict(os.environ)
    calls = [
        lambda: run_streme(p, n, tmp_path / "s", extra=extra, meme_bin=bindir),
        lambda: run_tomtom(m1, motifs, tmp_path / "t", meme_bin=bindir),
        lambda: run_sea(p, motifs, tmp_path / "e", extra=extra, meme_bin=bindir),
        lambda: run_ame(
            p, motifs, tmp_path / "a", control=AME_SHUFFLE, extra=extra, meme_bin=bindir
        ),
    ]
    for call in calls:
        first = call()
        second = call()
        # Positive control: each call produced its table, at the same path.
        assert first == second and first.is_file()
        assert fake.argvs[-1] == fake.argvs[-2]

    assert extra == ["--verbosity", "1"]
    assert motifs == [m1, m2]
    assert dict(os.environ) == env_before
    # The extra flags appear once per call that takes them (streme, sea, ame),
    # and not at all in tomtom's argv.
    counts = [argv.count("--verbosity") for argv in fake.argvs]
    assert counts == [1, 1, 0, 0, 1, 1, 1, 1]
    assert [Path(argv[0]).name for argv in fake.argvs] == [
        "streme", "streme", "tomtom", "tomtom", "sea", "sea", "ame", "ame"
    ]  # fmt: skip
    # tomtom: the query, then both targets from the caller's list, in order.
    assert fake.argvs[2][-3:] == [str(m1), str(m1), str(m2)]


# ---------------------------------------------------------------------------
# Readers: module-level dtype tables and NA lists are not mutated by a read
# ---------------------------------------------------------------------------


def test_table_readers_leave_module_level_tables_unchanged(tmp_path):
    """The readers pass module-level dicts and lists into pandas. If any read
    mutated one (pandas, or a future `dtypes.update(...)`), the NEXT read would
    use different types. Two reads of each kind, snapshots compared whole."""
    shared = {
        "SEA_DTYPES": sea.SEA_DTYPES,
        "AME_DTYPES": ame.AME_DTYPES,
        "_AME_METHOD_DTYPES": ame._AME_METHOD_DTYPES,
        "_THRESHOLD_FLAGS": sea._THRESHOLD_FLAGS,
        "_NUMERIC_NA": _table._NUMERIC_NA,
        "_TOMTOM_TEXT_COLUMNS": tomtom._TOMTOM_TEXT_COLUMNS,
    }
    before = copy.deepcopy(shared)

    sea_tsv = tmp_path / "sea.tsv"
    sea_tsv.write_text(SEA_TABLE)
    ame_tsv = tmp_path / "ame.tsv"
    ame_tsv.write_text(AME_TABLE)
    tt_tsv = tmp_path / "tomtom.tsv"
    tt_tsv.write_text(_tt_table("NA") + "\n# Tomtom\n")
    fimo_tsv = tmp_path / "fimo.tsv"
    fimo_tsv.write_text(FIMO_HEADER + FIMO_ROW_S1)

    for _ in range(2):
        s = read_sea(sea_tsv)
        a = read_ame(ame_tsv)
        t = read_tomtom(tt_tsv)
        x = build_feature_matrix(fimo_tsv, ["s0", "s1"], ["M1"])
        # Positive control: each read is right, every time.
        assert s["ID"].tolist() == ["M1"]
        assert s["TP"].tolist() == [180]
        assert {c: str(s[c].dtype) for c in SEA_DTYPES} == SEA_DTYPES
        assert a["motif_ID"].tolist() == ["M1"]
        assert {c: str(a[c].dtype) for c in AME_DTYPES} == AME_DTYPES
        assert t["Target_ID"].tolist() == ["NA"]
        assert t["q-value"].tolist() == [1e-05]
        np.testing.assert_array_equal(x, np.array([[0.0], [15.2]]))

    assert shared == before
    assert shared["SEA_DTYPES"] is sea.SEA_DTYPES  # not rebound behind our back
    assert _table._NUMERIC_NA == ["", "nan", "-nan", "NaN", "-NaN"]


# ---------------------------------------------------------------------------
# Mutable default arguments, package-wide
# ---------------------------------------------------------------------------

_MODULES = (tools, streme, tomtom, fimo, sea, ame, motifdb, _table)
_MUTABLE = (list, dict, set, bytearray)


def _mutable_defaults(func) -> list[str]:
    return [
        name
        for name, prm in inspect.signature(func).parameters.items()
        if isinstance(prm.default, _MUTABLE)
    ]


def _package_functions():
    for mod in _MODULES:
        for name, obj in vars(mod).items():
            if inspect.isfunction(obj) and obj.__module__ == mod.__name__:
                yield f"{mod.__name__}.{name}", obj
            elif inspect.isclass(obj) and obj.__module__ == mod.__name__:
                for meth_name, meth in vars(obj).items():
                    if inspect.isfunction(meth):
                        yield f"{mod.__name__}.{name}.{meth_name}", meth


def test_no_function_in_the_package_has_a_mutable_default_argument():
    # Positive control: the check sees one when there is one.
    def bad(a, b=[], *, c={}, d=None):  # noqa: B006
        return a, b, c, d

    assert _mutable_defaults(bad) == ["b", "c"]

    scanned = dict(_package_functions())
    # The check reached the functions a caller drives (kwonly args included).
    assert {
        "memewrap.streme.run_streme",
        "memewrap.tomtom.run_tomtom",
        "memewrap.tomtom.match_count",
        "memewrap.fimo.run_fimo",
        "memewrap.fimo.run_fimo_parallel",
        "memewrap.fimo.split_fasta",
        "memewrap.sea.run_sea",
        "memewrap.ame.run_ame",
        "memewrap.tools.require_tools",
        "memewrap.motifdb.MotifDb.require",
        "memewrap._table.csv_options",
    } <= scanned.keys()
    assert {n: d for n, f in scanned.items() if (d := _mutable_defaults(f))} == {}
