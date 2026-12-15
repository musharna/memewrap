"""Boundary audit: zero, one, maximum, off-by-one, empty, very long and NaN inputs.

Every public entry point is driven at its edges with the MEME binaries replaced
at the subprocess boundary: `subprocess.run` / `subprocess.Popen` are patched
for each test, and the executables `find_tool` resolves are shell stubs that
exit 99 if anything ever runs them, so a patch that did not bind fails loudly.
No test here touches the network or a real MEME binary; the real-execution
counterparts live in the per-module test files.

Each test pairs the refused (or degenerate) input with the nearest accepted one
-- the positive control -- and asserts exact values: the argv, the message, the
matrix, the files left on disk.

Tests marked `xfail(strict=True)` reproduce a real bug in the current code;
each `reason` states it in one line. They are strict so that the fix turns them
into failures that must be un-marked, not silent passes.
"""

from __future__ import annotations

import io
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import write_fasta
from memewrap.ame import AME_DTYPES, AmeError, run_ame
from memewrap.fimo import (
    FimoError,
    build_feature_matrix,
    merge_fimo_tsvs,
    run_fimo,
    run_fimo_parallel,
    split_fasta,
)
from memewrap.motifdb import MotifDb, verify_meme_db
from memewrap.sea import SEA_DTYPES, SeaError, read_sea, run_sea
from memewrap.streme import StremeError, run_streme
from memewrap.tomtom import TomtomError, match_count, run_tomtom
from memewrap.tools import (
    MemeToolNotFound,
    find_tool,
    meme_bin_dir,
    require_tools,
    verify_tools,
)

# pytest.raises(...) that does not raise fails with this, not AssertionError.
DID_NOT_RAISE = pytest.fail.Exception

MEME_TOOLS = ("streme", "fimo", "tomtom", "sea", "ame")

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)
SEA_HEADER = "\t".join(SEA_DTYPES) + "\n"
AME_HEADER = "\t".join(AME_DTYPES) + "\n"


def _fimo_row(motif: str, seq: str, score: float) -> str:
    return f"{motif}\tx\t{seq}\t1\t8\t+\t{score}\t1e-05\t\tACGTACGT\n"


def _tt_row(query: str, target: str, q_value: str) -> str:
    return f"{query}\t{target}\t0\t1e-06\t1e-04\t{q_value}\t8\tACGTACGT\tACGTACGT\t+\n"


def _name_too_long_leaks() -> bool:
    """True where Path.is_file() raises ENAMETOOLONG instead of returning False.

    Pure stdlib, so it is safe at collection time. Before Python 3.14
    pathlib ignored only ENOENT/ENOTDIR/EBADF/ELOOP; the bugs below that rest on
    it exist only where this is True.
    """
    try:
        Path(tempfile.gettempdir(), "a" * 300).is_file()
    except OSError:
        return True
    return False


NAME_TOO_LONG_LEAKS = _name_too_long_leaks()


# --------------------------------------------------------------------------
# The subprocess boundary
# --------------------------------------------------------------------------


class FakeMeme:
    """Stands in for every MEME binary at `subprocess.run` / `subprocess.Popen`.

    `outputs` maps a tool name to what that tool "does": a dict with optional
    `stdout`, `stderr`, `returncode`, and `files` ({name: text} written into the
    run's -oc/--oc directory). Every argv is recorded.
    """

    def __init__(self, bindir: Path):
        self.bindir = bindir
        self.argvs: list[list[str]] = []
        self.outputs: dict[str, dict] = {}

    def exe(self, tool: str) -> str:
        return str(self.bindir / tool)

    def _behaviour(self, argv: list[str]) -> dict:
        return self.outputs.get(Path(argv[0]).name, {})

    def _write_oc_files(self, argv: list[str], b: dict) -> None:
        for flag in ("--oc", "-oc"):
            if flag in argv and b.get("files"):
                oc = Path(argv[argv.index(flag) + 1])
                oc.mkdir(parents=True, exist_ok=True)
                for name, text in b["files"].items():
                    (oc / name).write_text(text)

    def run(self, cmd, **kwargs):
        argv = [str(a) for a in cmd]
        self.argvs.append(argv)
        b = self._behaviour(argv)
        self._write_oc_files(argv, b)
        stdout = b.get("stdout", "")
        sink = kwargs.get("stdout")
        if isinstance(sink, io.IOBase):
            sink.write(stdout)  # run_fimo(text=True) streams into a file
            stdout = None
        return subprocess.CompletedProcess(
            argv, b.get("returncode", 0), stdout, b.get("stderr", "")
        )

    def popen(self, cmd, **kwargs):
        argv = [str(a) for a in cmd]
        self.argvs.append(argv)
        return _FakePopen(argv, self._behaviour(argv), kwargs.get("stdout"))


class _FakePopen:
    def __init__(self, argv, b, sink):
        self.args = argv
        out = b.get("stdout", "")
        if callable(out):
            out = out(argv)
        if sink is not None:
            sink.write(out)
        self.returncode = b.get("returncode", 0)
        self._stderr = b.get("stderr", "")

    def communicate(self):
        return None, self._stderr


@pytest.fixture
def meme(tmp_path, monkeypatch) -> FakeMeme:
    bindir = tmp_path / "meme_bin"
    bindir.mkdir()
    for tool in MEME_TOOLS:
        exe = bindir / tool
        exe.write_text(f"#!/bin/sh\necho 'stub {tool} ran: not patched' >&2\nexit 99\n")
        exe.chmod(0o755)
    fake = FakeMeme(bindir)
    monkeypatch.setattr(subprocess, "run", fake.run)
    monkeypatch.setattr(subprocess, "Popen", fake.popen)
    monkeypatch.delenv("MEME_BIN", raising=False)
    return fake


def _fa(tmp_path: Path, name: str = "p.fa", n: int = 1) -> Path:
    return write_fasta(tmp_path / name, [(f"s{i}", "ACGT" * 5) for i in range(n)])


def _motifs(tmp_path: Path, name: str = "m.meme") -> Path:
    p = tmp_path / name
    p.write_text("MEME version 4\n\nMOTIF M1\n")
    return p


# --------------------------------------------------------------------------
# tools
# --------------------------------------------------------------------------


def test_empty_name_tuple_is_an_empty_answer_not_an_error(meme):
    assert verify_tools((), meme_bin=meme.bindir) == {}
    assert require_tools((), meme_bin=meme.bindir) == {}
    # positive control: one name, resolved through meme_bin
    assert require_tools(("sea",), meme_bin=meme.bindir) == {"sea": meme.bindir / "sea"}


def test_require_tools_names_every_missing_tool_and_only_those(meme, monkeypatch):
    monkeypatch.setenv("PATH", str(meme.bindir.parent / "nowhere"))
    names = ("streme", "absent_one", "fimo", "absent_two")
    with pytest.raises(MemeToolNotFound) as e:
        require_tools(names, meme_bin=meme.bindir)
    assert str(e.value) == (
        "missing MEME-suite tools: ['absent_one', 'absent_two'] "
        f"(searched {meme.bindir} then PATH)"
    )
    assert verify_tools(names, meme_bin=meme.bindir) == {
        "streme": meme.bindir / "streme",
        "absent_one": None,
        "fimo": meme.bindir / "fimo",
        "absent_two": None,
    }


def _two_streme_installs(tmp_path, monkeypatch) -> tuple[Path, Path]:
    """An executable `streme` in the cwd, and the intended one on PATH."""
    cwd = tmp_path / "cwd"
    on_path = tmp_path / "on_path"
    for d in (cwd, on_path):
        d.mkdir()
        exe = d / "streme"
        exe.write_text("#!/bin/sh\nexit 99\n")
        exe.chmod(0o755)
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("PATH", str(on_path))
    return cwd / "streme", on_path / "streme"


def test_an_empty_meme_bin_environment_variable_falls_back_to_path(
    tmp_path, monkeypatch
):
    _, on_path = _two_streme_installs(tmp_path, monkeypatch)
    monkeypatch.setenv("MEME_BIN", "")
    assert meme_bin_dir() is None
    assert find_tool("streme") == on_path
    # positive control: a real MEME_BIN wins over PATH
    monkeypatch.setenv("MEME_BIN", str(tmp_path / "cwd"))
    assert find_tool("streme") == tmp_path / "cwd" / "streme"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="tools.py:62 meme_bin='' becomes Path('.'), so find_tool runs ./streme "
    "from the cwd before PATH, while MEME_BIN='' is treated as unset",
)
def test_an_empty_meme_bin_argument_falls_back_to_path_like_the_variable(
    tmp_path, monkeypatch
):
    _, on_path = _two_streme_installs(tmp_path, monkeypatch)
    monkeypatch.setenv("MEME_BIN", "")
    assert find_tool("streme") == on_path  # positive control: the env var
    assert find_tool("streme", meme_bin="") == on_path


@pytest.mark.xfail(
    NAME_TOO_LONG_LEAKS,
    strict=True,
    raises=OSError,
    reason="tools.py:69 Path.is_file() raises ENAMETOOLONG on Python < 3.14, so "
    "verify_tools (documented 'Does not raise') leaks OSError for a >255-byte name",
)
def test_verify_tools_reports_a_very_long_name_as_missing(meme):
    long_name = "x" * 300
    # positive control: a normal name resolves in the same call shape
    assert verify_tools(("fimo",), meme_bin=meme.bindir) == {
        "fimo": meme.bindir / "fimo"
    }
    assert verify_tools((long_name,), meme_bin=meme.bindir) == {long_name: None}


# --------------------------------------------------------------------------
# motifdb
# --------------------------------------------------------------------------


def _db(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "db.meme"
    p.write_text(text)
    return p


def test_require_accepts_exactly_expect_min_and_refuses_one_more(tmp_path):
    p = _db(tmp_path, "MEME version 5.5.9\n\nMOTIF A x\n\nMOTIF B y\n")
    db = verify_meme_db(p)
    assert db == MotifDb(path=p, n_motifs=2, meme_version="5.5.9", exists=True)
    assert db.require(expect_min=2) is db
    with pytest.raises(ValueError) as e:
        db.require(expect_min=3)
    assert str(e.value) == (
        f"{p} has 2 motifs, expected at least 3. A truncated download parses "
        f"cleanly and simply finds fewer hits, which reads as a biological result."
    )


def test_an_empty_file_exists_has_no_motifs_and_no_version(tmp_path):
    p = _db(tmp_path, "")
    db = verify_meme_db(p)
    assert db == MotifDb(path=p, n_motifs=0, meme_version=None, exists=True)
    assert db.ok is False
    with pytest.raises(ValueError) as e:
        db.require(expect_min=0)  # zero motifs is allowed; no header is not
    assert str(e.value).startswith(f"{p} has no 'MEME version' header")
    # positive control: a header with zero motifs passes require(0), fails ok
    p2 = _db(tmp_path, "MEME version 4\n")
    assert verify_meme_db(p2).require(expect_min=0).n_motifs == 0
    assert verify_meme_db(p2).ok is False


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=r"motifdb.py:28 '^MOTIF\s+\S' lets \s+ cross the newline, so a bare "
    "'MOTIF' line with no identifier is counted as a motif",
)
def test_a_motif_line_without_an_identifier_is_not_counted(tmp_path):
    named = _db(tmp_path, "MEME version 4\n\nMOTIF M1\nletter-probability matrix:\n")
    assert verify_meme_db(named).n_motifs == 1  # positive control
    bare = _db(tmp_path, "MEME version 4\n\nMOTIF\nletter-probability matrix:\n")
    assert verify_meme_db(bare).n_motifs == 0


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=r"motifdb.py:29 '^MEME version\s+(\S+)' crosses the newline, so a header "
    "with no version number reports the next line's first word as the version",
)
def test_a_version_header_without_a_number_has_no_version(tmp_path):
    good = _db(tmp_path, "MEME version 5.5.9\n\nALPHABET= ACGT\n")
    assert verify_meme_db(good).meme_version == "5.5.9"  # positive control
    bad = _db(tmp_path, "MEME version\n\nALPHABET= ACGT\n")
    assert verify_meme_db(bad).meme_version is None


@pytest.mark.xfail(
    NAME_TOO_LONG_LEAKS,
    strict=True,
    raises=OSError,
    reason="motifdb.py:72 Path.is_file() raises ENAMETOOLONG on Python < 3.14, so "
    "verify_meme_db (documented 'Does not raise') leaks OSError for a long name",
)
def test_verify_meme_db_reports_a_very_long_path_as_absent(tmp_path):
    missing = tmp_path / "absent.meme"
    assert verify_meme_db(missing) == MotifDb(
        path=missing, n_motifs=0, meme_version=None, exists=False
    )  # positive control
    long_path = tmp_path / ("d" * 300 + ".meme")
    assert verify_meme_db(long_path) == MotifDb(
        path=long_path, n_motifs=0, meme_version=None, exists=False
    )


# --------------------------------------------------------------------------
# streme
# --------------------------------------------------------------------------


def _streme_ok(meme: FakeMeme) -> None:
    meme.outputs["streme"] = {"files": {"streme.txt": "MEME version 5.5.9\n"}}


def _streme_argv(meme, p, c, out, minw, maxw, *rest) -> list[str]:
    return [
        meme.exe("streme"),
        *("--p", str(p), "--n", str(c), "--oc", str(out)),
        *("--minw", str(minw), "--maxw", str(maxw), "--dna"),
        *rest,
    ]


@pytest.mark.parametrize(
    ("refused", "message", "neighbour", "neighbour_argv"),
    [
        (
            {"minw": 2},
            "minw must be >= 3 (STREME's floor), got 2",
            {"minw": 3},
            ("3", "15"),
        ),
        (
            {"minw": 9, "maxw": 8},
            "maxw (8) is below minw (9)",
            {"minw": 8, "maxw": 8},
            ("8", "8"),
        ),
        (
            {"nmotifs": 0},
            "nmotifs must be positive, got 0",
            {"nmotifs": 1},
            ("8", "15", "--nmotifs", "1"),
        ),
        (
            {"nmotifs": -1},
            "nmotifs must be positive, got -1",
            {"nmotifs": 1},
            ("8", "15", "--nmotifs", "1"),
        ),
    ],
)
def test_streme_refuses_each_edge_before_launch_and_accepts_its_neighbour(
    tmp_path, meme, refused, message, neighbour, neighbour_argv
):
    p, c = _fa(tmp_path, "p.fa"), _fa(tmp_path, "c.fa")
    out = tmp_path / "out"
    out.mkdir()
    (out / "streme.txt").write_text("EARLIER RUN\n")
    _streme_ok(meme)

    with pytest.raises(ValueError) as e:
        run_streme(p, c, out, meme_bin=meme.bindir, **refused)
    assert str(e.value) == message
    assert meme.argvs == []
    # "Arguments refused before launch leave outdir as it was."
    assert (out / "streme.txt").read_text() == "EARLIER RUN\n"

    # positive control: the neighbour one step inside the boundary runs
    assert run_streme(p, c, out, meme_bin=meme.bindir, **neighbour) == (
        out / "streme.txt"
    )
    assert meme.argvs == [_streme_argv(meme, p, c, out, *neighbour_argv)]


def test_streme_passes_zero_valued_options_rather_than_dropping_them(tmp_path, meme):
    p, c = _fa(tmp_path, "p.fa"), _fa(tmp_path, "c.fa")
    out = tmp_path / "absent" / "out"
    _streme_ok(meme)
    run_streme(p, c, out, order=0, thresh=0.0, extra=[], meme_bin=meme.bindir)
    run_streme(p, c, out, order=None, thresh=None, extra=None, meme_bin=meme.bindir)
    assert meme.argvs == [
        _streme_argv(meme, p, c, out, 8, 15, "--order", "0", "--thresh", "0.0"),
        _streme_argv(meme, p, c, out, 8, 15),
    ]


def test_streme_keeps_exactly_the_last_2000_characters_of_stderr(tmp_path, meme):
    p, c = _fa(tmp_path, "p.fa"), _fa(tmp_path, "c.fa")
    out = tmp_path / "out"
    _streme_ok(meme)
    assert run_streme(p, c, out, meme_bin=meme.bindir).is_file()  # positive control

    tail = "T" * 1999 + "!"
    meme.outputs["streme"] = {"returncode": 1, "stderr": "H" + tail + "\n\n"}
    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, meme_bin=meme.bindir)
    argv = _streme_argv(meme, p, c, out, 8, 15)
    assert str(e.value) == (
        f"streme exited 1\n  command: {' '.join(argv)}\n  stderr: {tail}"
    )
    assert not (out / "streme.txt").exists()


# --------------------------------------------------------------------------
# tomtom
# --------------------------------------------------------------------------


def _tomtom_ok(meme: FakeMeme, rows: str) -> None:
    meme.outputs["tomtom"] = {"files": {"tomtom.tsv": TT_HEADER + rows}}


def test_an_empty_target_list_is_refused_before_anything_is_created(tmp_path, meme):
    q = _motifs(tmp_path, "q.meme")
    out = tmp_path / "out"
    for empty in ([], ()):
        with pytest.raises(ValueError) as e:
            run_tomtom(q, empty, out, meme_bin=meme.bindir)
        assert str(e.value) == "no target motif files given"
    assert not out.exists()
    assert meme.argvs == []

    # positive control: a one-element list is the same as the bare path
    _tomtom_ok(meme, "")
    run_tomtom(q, [q], out, min_overlap=0, thresh=0.0, meme_bin=meme.bindir)
    run_tomtom(q, q, out, min_overlap=0, thresh=0.0, meme_bin=meme.bindir)
    argv = [
        meme.exe("tomtom"),
        *("-oc", str(out), "-thresh", "0.0", "-dist", "ed", "-min-overlap", "0"),
        *(str(q), str(q)),
    ]
    assert meme.argvs == [argv, argv]


def test_match_count_threshold_is_strict_and_counts_distinct_queries(tmp_path, meme):
    q, t = _motifs(tmp_path, "q.meme"), _motifs(tmp_path, "t.meme")
    _tomtom_ok(
        meme,
        _tt_row("AT_EDGE", "T1", "0.1")  # q == q_thresh: excluded (q < q_thresh)
        + _tt_row("BELOW", "T1", "0.09999999")
        + _tt_row("BELOW", "T2", "0.0")  # same query again: still one
        + _tt_row("ABOVE", "T1", "0.5"),
    )
    assert match_count(q, t, q_thresh=0.1, meme_bin=meme.bindir) == 1
    # q_thresh == tomtom_thresh is allowed; one ulp below is not
    assert match_count(q, t, q_thresh=1.0, tomtom_thresh=1.0, meme_bin=meme.bindir) == 3
    below = math.nextafter(0.1, 0.0)
    with pytest.raises(ValueError) as e:
        match_count(q, t, q_thresh=0.1, tomtom_thresh=below, meme_bin=meme.bindir)
    assert str(e.value).startswith(f"tomtom_thresh ({below}) is below q_thresh (0.1)")
    assert len(meme.argvs) == 2


def test_match_count_of_a_header_only_table_is_zero(tmp_path, meme):
    q, t = _motifs(tmp_path, "q.meme"), _motifs(tmp_path, "t.meme")
    _tomtom_ok(meme, "")
    assert match_count(q, t, meme_bin=meme.bindir) == 0
    _tomtom_ok(meme, _tt_row("Q1", "T1", "0.01"))  # positive control
    assert match_count(q, t, meme_bin=meme.bindir) == 1


def test_tomtom_failure_keeps_exactly_the_last_2000_characters_of_stderr(
    tmp_path, meme
):
    q = _motifs(tmp_path, "q.meme")
    out = tmp_path / "out"
    _tomtom_ok(meme, _tt_row("Q1", "T1", "0.01"))
    assert run_tomtom(q, q, out, meme_bin=meme.bindir).is_file()  # positive control
    tail = "e" * 2000
    meme.outputs["tomtom"] = {"returncode": 2, "stderr": "\n" + "X" * 50 + tail}
    with pytest.raises(TomtomError) as e:
        run_tomtom(q, q, out, meme_bin=meme.bindir)
    assert str(e.value).endswith(f"\n  stderr: {tail}")
    assert str(e.value).startswith("tomtom exited 2\n")
    assert not (out / "tomtom.tsv").exists()


@pytest.mark.xfail(
    strict=True,
    raises=DID_NOT_RAISE,
    reason="tomtom.py:349 'tomtom_thresh < q_thresh' is False for NaN, so "
    "match_count(q_thresh=nan) silently returns 0 instead of raising",
)
def test_match_count_refuses_a_nan_threshold(tmp_path, meme):
    q, t = _motifs(tmp_path, "q.meme"), _motifs(tmp_path, "t.meme")
    _tomtom_ok(meme, _tt_row("Q1", "T1", "0.0001"))
    assert match_count(q, t, q_thresh=0.1, meme_bin=meme.bindir) == 1  # control
    with pytest.raises(ValueError):
        match_count(q, t, q_thresh=float("nan"), meme_bin=meme.bindir)


def test_match_count_default_outdir_is_named_for_the_targets_parent(tmp_path, meme):
    q = _motifs(tmp_path, "q.meme")
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()
    ta, tb = _motifs(run_a, "streme.txt"), _motifs(run_b, "streme.txt")
    _tomtom_ok(meme, _tt_row("Q1", "T1", "0.01"))
    match_count(q, ta, meme_bin=meme.bindir)
    match_count(q, tb, meme_bin=meme.bindir)
    ocs = [a[a.index("-oc") + 1] for a in meme.argvs]
    assert ocs == [str(tmp_path / "tomtom_vs_run_a"), str(tmp_path / "tomtom_vs_run_b")]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="tomtom.py:360 default outdir keys only on target.parent.name, so "
    "targets nulls/null_0.meme and nulls/null_1.meme share one outdir and overwrite",
)
def test_match_count_default_outdir_differs_for_targets_in_one_directory(
    tmp_path, meme
):
    q = _motifs(tmp_path, "q.meme")
    nulls = tmp_path / "nulls"
    nulls.mkdir()
    t0, t1 = _motifs(nulls, "null_0.meme"), _motifs(nulls, "null_1.meme")

    _tomtom_ok(meme, _tt_row("Q1", "NULL0", "0.01"))
    assert match_count(q, t0, meme_bin=meme.bindir) == 1
    _tomtom_ok(meme, _tt_row("Q1", "NULL1", "0.5"))
    assert match_count(q, t1, meme_bin=meme.bindir) == 0
    oc0, oc1 = (Path(a[a.index("-oc") + 1]) for a in meme.argvs)
    # The docstring: "repeated calls with one query and many targets do not
    # overwrite each other." The first comparison's detail must survive.
    assert "NULL0" in (oc0 / "tomtom.tsv").read_text()
    assert oc0 != oc1


# --------------------------------------------------------------------------
# fimo: split / merge / matrix
# --------------------------------------------------------------------------


def _records(path: Path) -> list[str]:
    return path.read_text().splitlines()


@pytest.mark.parametrize("n_chunks", [0, -1])
def test_split_fasta_refuses_fewer_than_one_chunk(tmp_path, n_chunks):
    fa = _fa(tmp_path, n=3)
    with pytest.raises(ValueError) as e:
        split_fasta(fa, tmp_path / "chunks", n_chunks)
    assert str(e.value) == f"n_chunks must be >= 1, got {n_chunks}"
    assert not (tmp_path / "chunks").exists()
    # positive control: one chunk holds every record, in order
    (only,) = split_fasta(fa, tmp_path / "chunks", 1)
    assert _records(only) == [">s0", "ACGT" * 5, ">s1", "ACGT" * 5, ">s2", "ACGT" * 5]


def test_split_fasta_deals_round_robin_and_never_writes_an_empty_chunk(tmp_path):
    fa = write_fasta(tmp_path / "in.fa", [(f"r{i}", "A" * (i + 1)) for i in range(5)])
    out = tmp_path / "c"
    # n == records, n == records + 1, and far beyond: five files each time
    for n in (5, 6, 10_000):
        paths = split_fasta(fa, out, n)
        assert paths == [out / f"chunk_{i}.fa" for i in range(5)]
        assert [_records(p) for p in paths] == [
            [f">r{i}", "A" * (i + 1)] for i in range(5)
        ]
    # n == records - 1: the last chunk takes the wrap-around record
    paths = split_fasta(fa, out, 4)
    assert [_records(p) for p in paths] == [
        [">r0", "A", ">r4", "AAAAA"],
        [">r1", "AA"],
        [">r2", "AAA"],
        [">r3", "AAAA"],
    ]


def test_split_fasta_of_an_empty_file_is_refused(tmp_path):
    empty = tmp_path / "empty.fa"
    empty.write_text("")
    with pytest.raises(ValueError) as e:
        split_fasta(empty, tmp_path / "c", 4)
    assert str(e.value) == f"no FASTA records in {empty}"
    # positive control: one record with an EMPTY sequence is still a record
    one = tmp_path / "one.fa"
    one.write_text(">lonely\n")
    (p,) = split_fasta(one, tmp_path / "c", 4)
    assert p.read_text() == ">lonely\n\n"


def test_merge_of_no_parts_or_only_empty_parts_is_an_empty_file(tmp_path):
    empties = []
    for i in range(3):
        e = tmp_path / f"e{i}.txt"
        e.write_text("")
        empties.append(e)
    assert merge_fimo_tsvs([], tmp_path / "none.tsv").read_text() == ""
    assert merge_fimo_tsvs(empties, tmp_path / "zeros.tsv").read_text() == ""
    # positive control: an empty FIRST part does not cost the next part its row
    hit = tmp_path / "hit.txt"
    hit.write_text(FIMO_HEADER + _fimo_row("M1", "g1", 3.0))
    merged = merge_fimo_tsvs([*empties, hit, hit], tmp_path / "m.tsv")
    assert merged.read_text() == FIMO_HEADER + _fimo_row("M1", "g1", 3.0) * 2


def test_feature_matrix_with_empty_label_lists_has_a_zero_length_axis(tmp_path):
    tsv = tmp_path / "f.tsv"
    tsv.write_text(FIMO_HEADER + _fimo_row("M1", "g1", 5.0))
    assert build_feature_matrix(tsv, [], []).shape == (0, 0)
    assert build_feature_matrix(tsv, ["g1"], []).shape == (1, 0)
    assert build_feature_matrix(tsv, [], ["M1"]).shape == (0, 1)
    # positive control
    np.testing.assert_array_equal(
        build_feature_matrix(tsv, ["g1"], ["M1"]), np.array([[5.0]])
    )


def test_feature_matrix_keeps_the_max_even_when_every_score_is_negative(tmp_path):
    tsv = tmp_path / "f.tsv"
    tsv.write_text(
        FIMO_HEADER
        + _fimo_row("M1", "g1", -3.5)
        + _fimo_row("M1", "g1", -0.25)
        + _fimo_row("M2", "g2", 0.0)
        + _fimo_row("M2", "g2", 1e300)
        + _fimo_row("M_unasked", "g1", 99.0)
    )
    X = build_feature_matrix(tsv, ["g1", "g2", "g_absent"], ["M1", "M2"])
    np.testing.assert_array_equal(X, np.array([[-0.25, 0.0], [0.0, 1e300], [0.0, 0.0]]))


def test_feature_matrix_of_header_only_and_empty_files_is_all_zero(tmp_path):
    header_only = tmp_path / "h.tsv"
    header_only.write_text(FIMO_HEADER)
    empty = tmp_path / "e.tsv"
    empty.write_text("")
    for f in (header_only, empty):
        X = build_feature_matrix(f, ["g1", "g2"], ["M1"])
        np.testing.assert_array_equal(X, np.zeros((2, 1)))
    hits = tmp_path / "x.tsv"  # positive control
    hits.write_text(FIMO_HEADER + _fimo_row("M1", "g2", 7.0))
    np.testing.assert_array_equal(
        build_feature_matrix(hits, ["g1", "g2"], ["M1"]), np.array([[0.0], [7.0]])
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="fimo.py:339 read_csv infers int64 for all-numeric sequence names, so "
    "string gene_ids like '814630' or '007' never match and the row is all zero",
)
def test_feature_matrix_matches_numeric_looking_sequence_names(tmp_path):
    named = tmp_path / "named.tsv"
    named.write_text(FIMO_HEADER + _fimo_row("M1", "AT1G01010", 12.5))
    np.testing.assert_array_equal(  # positive control: an alphanumeric name
        build_feature_matrix(named, ["AT1G01010"], ["M1"]), np.array([[12.5]])
    )
    numeric = tmp_path / "numeric.tsv"
    numeric.write_text(
        FIMO_HEADER + _fimo_row("M1", "814630", 12.5) + _fimo_row("M1", "007", 3.0)
    )
    np.testing.assert_array_equal(
        build_feature_matrix(numeric, ["814630", "007"], ["M1"]),
        np.array([[12.5], [3.0]]),
    )


# --------------------------------------------------------------------------
# fimo: run_fimo / run_fimo_parallel
# --------------------------------------------------------------------------


def test_run_fimo_passes_zero_and_tiny_thresholds_verbatim(tmp_path, meme):
    fa, m = _fa(tmp_path), _motifs(tmp_path)
    out = tmp_path / "hits.tsv"
    meme.outputs["fimo"] = {
        "files": {"fimo.tsv": FIMO_HEADER + _fimo_row("M1", "s0", 4.0) + "\n# c\n"},
        "stdout": FIMO_HEADER + _fimo_row("M1", "s0", 4.0),
    }
    run_fimo(fa, m, out, thresh=0, max_stored_scores=0, meme_bin=meme.bindir)
    assert out.read_text() == FIMO_HEADER + _fimo_row("M1", "s0", 4.0)
    run_fimo(fa, m, out, thresh=5e-324, text=True, meme_bin=meme.bindir)
    assert out.read_text() == FIMO_HEADER + _fimo_row("M1", "s0", 4.0)
    oc = tmp_path / ".hits_fimo_oc"
    assert meme.argvs == [
        [
            meme.exe("fimo"),
            *("--oc", str(oc), "--thresh", "0", "--max-stored-scores", "0"),
            *(str(m), str(fa)),
        ],
        [meme.exe("fimo"), "--text", "--thresh", "5e-324", str(m), str(fa)],
    ]


def test_run_fimo_text_failure_with_empty_stderr_leaves_nothing(tmp_path, meme):
    fa, m = _fa(tmp_path), _motifs(tmp_path)
    out = tmp_path / "hits.tsv"
    meme.outputs["fimo"] = {"stdout": FIMO_HEADER}
    assert run_fimo(fa, m, out, text=True, meme_bin=meme.bindir).read_text() == (
        FIMO_HEADER
    )  # positive control
    meme.outputs["fimo"] = {"stdout": "partial", "stderr": "", "returncode": 1}
    with pytest.raises(FimoError) as e:
        run_fimo(fa, m, out, text=True, meme_bin=meme.bindir)
    argv = [meme.exe("fimo"), "--text", "--thresh", "1e-4", str(m), str(fa)]
    assert str(e.value) == f"fimo exited 1\n  command: {' '.join(argv)}\n  stderr: "
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        ["meme_bin", fa.name, m.name]
    )


def test_run_fimo_parallel_launches_one_process_per_record_at_most(tmp_path, meme):
    fa, m = _fa(tmp_path, n=2), _motifs(tmp_path)
    out = tmp_path / "par"
    meme.outputs["fimo"] = {
        "stdout": lambda argv: FIMO_HEADER + _fimo_row("M1", Path(argv[-1]).stem, 1.0)
    }
    with pytest.warns(UserWarning):
        merged = run_fimo_parallel(fa, m, out, n_chunks=50, meme_bin=meme.bindir)
    assert meme.argvs == [
        [
            meme.exe("fimo"),
            "--text",
            "--thresh",
            "1e-4",
            str(m),
            str(out / f"chunk_{i}.fa"),
        ]
        for i in range(2)
    ]
    assert merged.read_text() == (
        FIMO_HEADER + _fimo_row("M1", "chunk_0", 1.0) + _fimo_row("M1", "chunk_1", 1.0)
    )

    # n_chunks=0 is refused before any process starts, and the earlier table
    # is gone ("a scan that raises leaves no fimo.tsv").
    with pytest.warns(UserWarning), pytest.raises(ValueError) as e:
        run_fimo_parallel(fa, m, out, n_chunks=0, meme_bin=meme.bindir)
    assert str(e.value) == "n_chunks must be >= 1, got 0"
    assert len(meme.argvs) == 2
    assert not merged.exists()


# --------------------------------------------------------------------------
# sea
# --------------------------------------------------------------------------

SEA_ROW = "1\tdb\tM1\tm1\tACGT\t5\t50.0\t1\t10.0\t5.0\t3.0\t1e-5\t-11.5\t2e-5\t-10.8\t2e-5\t-10.8\n"


def _sea_argv(meme, p, m, *rest) -> list[str]:
    return [meme.exe("sea"), "--text", "--p", str(p), "--m", str(m), *rest]


@pytest.mark.parametrize(
    ("thresh", "on", "message"),
    [
        (0, "evalue", "thresh must be positive, got 0"),
        (-1e-300, "evalue", "thresh must be positive, got -1e-300"),
        (0.0, "pvalue", "thresh must be positive, got 0.0"),
        (
            math.nextafter(1.0, 2.0),
            "qvalue",
            "thresh must be in (0, 1] when threshold_on='qvalue', got "
            "1.0000000000000002; only an E-value threshold may exceed 1",
        ),
        (
            float("inf"),
            "pvalue",
            "thresh must be in (0, 1] when threshold_on='pvalue', got inf; "
            "only an E-value threshold may exceed 1",
        ),
    ],
)
def test_sea_threshold_edges_are_refused_before_launch(
    tmp_path, meme, thresh, on, message
):
    p, m = _fa(tmp_path), _motifs(tmp_path)
    out = tmp_path / "sea"
    with pytest.raises(ValueError) as e:
        run_sea(p, m, out, thresh=thresh, threshold_on=on, meme_bin=meme.bindir)
    assert str(e.value) == message
    assert meme.argvs == []
    assert not out.exists()


def test_sea_threshold_edges_just_inside_the_range_reach_sea(tmp_path, meme):
    p, m = _fa(tmp_path), _motifs(tmp_path)
    meme.outputs["sea"] = {"stdout": SEA_HEADER + SEA_ROW}
    out = tmp_path / "sea"
    run_sea(p, m, out, thresh=1, threshold_on="qvalue", meme_bin=meme.bindir)
    run_sea(p, m, out, thresh=5e-324, threshold_on="pvalue", meme_bin=meme.bindir)
    run_sea(p, m, out, thresh=1e6, meme_bin=meme.bindir)  # E-value may exceed 1
    run_sea(p, m, out, order=0, seed=0, extra=[], meme_bin=meme.bindir)
    assert meme.argvs == [
        _sea_argv(meme, p, m, "--thresh", "1", "--qvalue"),
        _sea_argv(meme, p, m, "--thresh", "5e-324", "--pvalue"),
        _sea_argv(meme, p, m, "--thresh", "1000000.0"),
        _sea_argv(meme, p, m, "--order", "0", "--seed", "0"),
    ]
    assert (out / "sea.tsv").read_text() == SEA_HEADER + SEA_ROW


@pytest.mark.xfail(
    strict=True,
    raises=DID_NOT_RAISE,
    reason="sea.py:150 'thresh <= 0' and 'thresh > 1' are both False for NaN, so "
    "run_sea(thresh=nan) launches SEA with '--thresh nan' instead of raising",
)
def test_sea_refuses_a_nan_threshold(tmp_path, meme):
    p, m = _fa(tmp_path), _motifs(tmp_path)
    meme.outputs["sea"] = {"stdout": SEA_HEADER}
    out = tmp_path / "sea"
    run_sea(p, m, out, thresh=0.05, threshold_on="qvalue", meme_bin=meme.bindir)
    assert meme.argvs == [_sea_argv(meme, p, m, "--thresh", "0.05", "--qvalue")]
    with pytest.raises(ValueError):
        run_sea(
            p, m, out, thresh=float("nan"), threshold_on="qvalue", meme_bin=meme.bindir
        )


def test_sea_with_no_motif_files_is_refused_and_creates_nothing(tmp_path, meme):
    p = _fa(tmp_path)
    out = tmp_path / "sea"
    with pytest.raises(ValueError) as e:
        run_sea(p, [], out, meme_bin=meme.bindir)
    assert str(e.value) == "no motif files given"
    assert not out.exists()
    # positive control: a one-element list
    m = _motifs(tmp_path)
    meme.outputs["sea"] = {"stdout": SEA_HEADER}
    assert run_sea(p, [m], out, meme_bin=meme.bindir) == out / "sea.tsv"
    assert meme.argvs == [_sea_argv(meme, p, m)]


def test_sea_exit_zero_with_empty_stdout_raises_and_leaves_no_table(tmp_path, meme):
    p, m = _fa(tmp_path), _motifs(tmp_path)
    out = tmp_path / "sea"
    meme.outputs["sea"] = {"stdout": SEA_HEADER}
    good = run_sea(p, m, out, meme_bin=meme.bindir)
    df = read_sea(good)  # positive control: header-only is a typed empty frame
    assert len(df) == 0
    assert dict(df.dtypes.astype(str)) == SEA_DTYPES

    meme.outputs["sea"] = {"stdout": ""}
    with pytest.raises(SeaError) as e:
        run_sea(p, m, out, meme_bin=meme.bindir)
    assert str(e.value).startswith(
        f"sea exited 0 but produced no results table at {out / 'sea.tsv'}\n"
    )
    assert not (out / "sea.tsv").exists()


def test_read_sea_keeps_leading_zero_ids_and_reads_underflow_as_zero(tmp_path):
    tsv = tmp_path / "sea.tsv"
    tsv.write_text(
        SEA_HEADER
        + "1\tdb\t007\t007\tACGT\t5\t50.0\t1\t10.0\t5.0\t3.0\t"
        + "1e-400\t-921.0\t1e-400\t-921.0\t1e-400\t-921.0\n"
    )
    df = read_sea(tsv)
    assert list(df["ID"]) == ["007"]
    assert list(df["PVALUE"]) == [0.0]  # underflow, as the module docstring says
    assert list(df["LOG_PVALUE"]) == [-921.0]  # and the log column survives it


# --------------------------------------------------------------------------
# ame
# --------------------------------------------------------------------------

AME_ROW = "1\tdb\tM1\tm1\tACGT\t1e-5\t2e-5\t4e-5\t3\n"


def test_ame_passes_zero_valued_options_rather_than_dropping_them(tmp_path, meme):
    p, m = _fa(tmp_path), _motifs(tmp_path)
    out = tmp_path / "ame"
    meme.outputs["ame"] = {"stdout": AME_HEADER + AME_ROW}
    run_ame(
        p,
        m,
        out,
        control=None,
        evalue_report_threshold=0,
        seed=0,
        extra=[],
        meme_bin=meme.bindir,
    )
    run_ame(p, m, out, control=None, meme_bin=meme.bindir)
    assert meme.argvs == [
        [
            meme.exe("ame"),
            *("--text", "--evalue-report-threshold", "0", "--seed", "0"),
            *(str(p), str(m)),
        ],
        [meme.exe("ame"), "--text", str(p), str(m)],
    ]
    assert (out / "ame.tsv").read_text() == AME_HEADER + AME_ROW


def test_ame_with_no_motif_files_is_refused_and_creates_nothing(tmp_path, meme):
    p = _fa(tmp_path)
    out = tmp_path / "ame"
    with pytest.raises(ValueError) as e:
        run_ame(p, (), out, control=None, meme_bin=meme.bindir)
    assert str(e.value) == "no motif files given"
    assert not out.exists()
    assert meme.argvs == []
    m = _motifs(tmp_path)  # positive control
    meme.outputs["ame"] = {"stdout": AME_HEADER}
    assert run_ame(p, (m,), out, control=None, meme_bin=meme.bindir) == out / "ame.tsv"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="ame.py:404 writes AME's stdout to ame.tsv before checking it is a table, "
    "so exit 0 with empty stdout raises AmeError yet leaves a 0-byte ame.tsv",
)
def test_ame_exit_zero_with_empty_stdout_raises_and_leaves_no_table(tmp_path, meme):
    p, m = _fa(tmp_path), _motifs(tmp_path)
    out = tmp_path / "ame"
    meme.outputs["ame"] = {"stdout": AME_HEADER + AME_ROW}
    good = run_ame(p, m, out, control=None, meme_bin=meme.bindir)
    assert good.read_text() == AME_HEADER + AME_ROW  # positive control

    meme.outputs["ame"] = {"stdout": ""}
    with pytest.raises(AmeError) as e:
        run_ame(p, m, out, control=None, meme_bin=meme.bindir)
    assert str(e.value).startswith(
        f"ame exited 0 but produced no results table at {out / 'ame.tsv'}\n"
    )
    # As run_sea guarantees for sea.tsv: a run that raises leaves no table.
    assert not (out / "ame.tsv").exists()


def test_pandas_reads_the_numeric_id_column_as_integers(tmp_path):
    """Pins the pandas behaviour the build_feature_matrix xfail rests on, so a
    pandas change that made it pass for an unrelated reason is visible here."""
    tsv = tmp_path / "f.tsv"
    tsv.write_text(FIMO_HEADER + _fimo_row("M1", "007", 3.0))
    df = pd.read_csv(tsv, sep="\t", usecols=["motif_id", "sequence_name", "score"])
    assert df["sequence_name"].tolist() == [7]
    assert df["motif_id"].tolist() == ["M1"]  # control: a non-numeric id stays str
