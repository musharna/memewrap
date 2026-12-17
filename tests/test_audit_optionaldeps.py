"""Audit: what each entry point does when a MEME tool, an input file or a
setting it depends on is absent or misconfigured.

The question for every case is whether the caller gets a clear, typed error at
setup (MemeToolNotFound, FileNotFoundError naming the file) or a crash from deep
inside -- a raw OSError, a subprocess launched against a file that is not there,
a different binary from the one `verify_tools` reported.

Boundaries: every MEME binary call is replaced at `subprocess.run` /
`subprocess.Popen`, so nothing here needs the MEME suite. Tool discovery is
NOT mocked: `find_tool` runs against real files in tmp_path and the real
`shutil.which` over a PATH this module controls, because discovery is the
system boundary under audit.

Tests marked `xfail(strict=True)` reproduce a bug in the current code; the
reason names it. Each keeps its positive control BEFORE the assertion that
fails, so the control is checked on the buggy code too.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import completed

from memewrap import (
    MemeToolNotFound,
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
    verify_tools,
)
from memewrap.ame import AME_DTYPES
from memewrap.sea import SEA_DTYPES

# --------------------------------------------------------------------------
# Fakes: one stand-in for every MEME binary, at the subprocess boundary
# --------------------------------------------------------------------------

TOMTOM_TSV = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\tOverlap\t"
    "Query_consensus\tTarget_consensus\tOrientation\n"
    "M1\tT1\t0\t1e-05\t0.0001\t0.01\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
    "M2\tT1\t0\t0.5\t5\t0.9\t8\tGATTACAG\tTGTCTCTC\t+\n"
    "\n"
    "# Tomtom (Motif Comparison Tool): Version 5.5.9\n"
)
FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
FIMO_ROW = "PLANTED1\tplanted\ts0\t3\t10\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
# Every declared column, so read_sea/read_ame accept the tables.
SEA_TSV = (
    "\t".join(SEA_DTYPES)
    + "\n1\tdb.meme\tPLANTED1\tplanted\tTGTCTCTC\t90\t90.0\t0\t0.0\t182\t"
    "9.5\t1e-50\t-115.1\t2e-50\t-114.4\t1e-49\t-112.8\n"
)
AME_TSV = (
    "\t".join(AME_DTYPES)
    + "\n1\tdb.meme\tPLANTED1\tplanted\tTGTCTCTC\t1e-50\t1e-49\t2e-49\t1\n"
)
STREME_TXT = "MEME version 5.5.9\n\nMOTIF 1-TGTCTCTC STREME-1\n"


def _flag(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


class FakeMeme:
    """Records every MEME launch and answers it as a successful run would.

    `run` stands in for `subprocess.run`, `popen` for `subprocess.Popen`. The
    tool is told apart by argv[0]'s basename, so a test can assert both WHICH
    file was launched (argv[0] in full) and that nothing was launched at all.
    """

    def __init__(self) -> None:
        self.argvs: list[list[str]] = []

    def run(self, cmd, **kwargs):
        argv = [str(a) for a in cmd]
        self.argvs.append(argv)
        tool = os.path.basename(argv[0])
        stdout = ""
        if tool == "streme":
            Path(_flag(argv, "--oc"), "streme.txt").write_text(STREME_TXT)
        elif tool == "tomtom":
            Path(_flag(argv, "-oc"), "tomtom.tsv").write_text(TOMTOM_TSV)
        elif tool == "fimo" and "--text" in argv:
            kwargs["stdout"].write(FIMO_HEADER + FIMO_ROW)
        elif tool == "fimo":
            oc = Path(_flag(argv, "--oc"))
            oc.mkdir(parents=True, exist_ok=True)
            (oc / "fimo.tsv").write_text(FIMO_HEADER + FIMO_ROW + "\n# FIMO 5.5.9\n")
        elif tool == "sea":
            stdout = SEA_TSV
        elif tool == "ame":
            stdout = AME_TSV
        return completed(argv, 0, stdout, "", kwargs)

    def popen(self, cmd, **kwargs):
        argv = [str(a) for a in cmd]
        self.argvs.append(argv)
        kwargs["stdout"].write(FIMO_HEADER + FIMO_ROW)
        return _DonePopen()


class _DonePopen:
    returncode = 0

    def communicate(self):
        return None, ""


@pytest.fixture
def meme(monkeypatch):
    fake = FakeMeme()
    monkeypatch.setattr(subprocess, "run", fake.run)
    monkeypatch.setattr(subprocess, "Popen", fake.popen)
    return fake


@pytest.fixture
def no_meme_anywhere(monkeypatch, tmp_path_factory):
    """PATH is one empty directory and MEME_BIN is unset: whatever this host
    has installed, the real lookup finds no MEME tool unless a test puts one
    there."""
    path_dir = tmp_path_factory.mktemp("PATH")
    monkeypatch.setenv("PATH", str(path_dir))
    monkeypatch.delenv("MEME_BIN", raising=False)
    return path_dir


def _exe(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _not_found(tool: str, searched: str) -> str:
    return (
        f"MEME-suite tool {tool!r} not found (searched: {searched}). "
        f"Point at the install with the MEME_BIN environment variable or the "
        f"meme_bin= argument, e.g. MEME_BIN=~/miniconda3/envs/meme-suite/bin"
    )


class Inputs:
    """Real input files; their content is irrelevant because every binary is
    faked, but every wrapper checks that they exist."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.fa = root / "primary.fa"
        self.fa.write_text(">s0\nAATGTCTCTCAA\n>s1\nACGTACGTACGT\n")
        self.ctl = root / "control.fa"
        self.ctl.write_text(">c0\nACGTACGTACGT\n")
        self.db = root / "motifs.meme"
        self.db.write_text(STREME_TXT)
        self.out = root / "out"


def _parallel(i: Inputs, meme_bin, **kw):
    with pytest.warns(UserWarning, match=r"^fimo --text streams hits"):
        return run_fimo_parallel(i.fa, i.db, i.out, n_chunks=2, meme_bin=meme_bin, **kw)


# id -> (tool, call(inputs, meme_bin), expected return value for a good run)
WRAPPERS = {
    "run_streme": (
        "streme",
        lambda i, mb: run_streme(i.fa, i.ctl, i.out, meme_bin=mb),
        lambda i: i.out / "streme.txt",
    ),
    "run_tomtom": (
        "tomtom",
        lambda i, mb: run_tomtom(i.db, i.db, i.out, meme_bin=mb),
        lambda i: i.out / "tomtom.tsv",
    ),
    "match_count": (
        "tomtom",
        lambda i, mb: match_count(i.db, i.db, outdir=i.out, meme_bin=mb),
        lambda i: 1,
    ),
    "run_fimo": (
        "fimo",
        lambda i, mb: run_fimo(i.fa, i.db, i.out / "hits.tsv", meme_bin=mb),
        lambda i: i.out / "hits.tsv",
    ),
    "run_fimo_text": (
        "fimo",
        lambda i, mb: run_fimo(i.fa, i.db, i.out / "hits.tsv", meme_bin=mb, text=True),
        lambda i: i.out / "hits.tsv",
    ),
    "run_fimo_parallel": (
        "fimo",
        _parallel,
        lambda i: i.out / "fimo.tsv",
    ),
    "run_sea": (
        "sea",
        lambda i, mb: run_sea(i.fa, i.db, i.out, control=i.ctl, meme_bin=mb),
        lambda i: i.out / "sea.tsv",
    ),
    "run_ame": (
        "ame",
        lambda i, mb: run_ame(i.fa, i.db, i.out, control=i.ctl, meme_bin=mb),
        lambda i: i.out / "ame.tsv",
    ),
}


# --------------------------------------------------------------------------
# A missing tool is a setup error naming it, and nothing is launched
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(WRAPPERS))
def test_a_missing_tool_is_MemeToolNotFound_naming_it_and_where_it_looked(
    name, tmp_path, meme, no_meme_anywhere
):
    tool, call, expected = WRAPPERS[name]
    i = Inputs(tmp_path / "in")
    bindir = tmp_path / "meme_bin"
    bindir.mkdir()

    with pytest.raises(MemeToolNotFound) as e:
        call(i, bindir)
    assert str(e.value) == _not_found(tool, f"{bindir}, PATH")
    assert meme.argvs == []
    # Nothing that reads as a result is left behind.
    assert not (i.out / "fimo.tsv").exists()
    assert not (i.out / "hits.tsv").exists()
    assert sorted(p.name for p in i.out.glob("fimo_*.txt")) == []

    # Positive control: the same call once the tool is in meme_bin launches
    # exactly that file and returns the run's output.
    exe = _exe(bindir / tool)
    assert call(i, bindir) == expected(i)
    assert {argv[0] for argv in meme.argvs} == {str(exe)}


@pytest.mark.parametrize("name", list(WRAPPERS))
def test_with_no_meme_bin_the_error_says_only_PATH_was_searched(
    name, tmp_path, meme, no_meme_anywhere
):
    tool, call, expected = WRAPPERS[name]
    i = Inputs(tmp_path / "in")

    with pytest.raises(MemeToolNotFound) as e:
        call(i, None)
    assert str(e.value) == _not_found(tool, "PATH")
    assert meme.argvs == []

    # Positive control: the tool on PATH is found by the real lookup.
    exe = _exe(no_meme_anywhere / tool)
    assert call(i, None) == expected(i)
    assert {argv[0] for argv in meme.argvs} == {str(exe)}


# --------------------------------------------------------------------------
# A missing input is reported before a missing tool
# --------------------------------------------------------------------------

# id -> (call(inputs, path, meme_bin) with one input replaced by `path`,
#        message when that path is absent, tool, the Inputs attribute that is
#        the legitimate value of that input)
MISSING_INPUT = {
    "run_streme": (
        lambda i, a, mb: run_streme(i.fa, a, i.out, meme_bin=mb),
        "control FASTA does not exist: {a}",
        "streme",
        "ctl",
    ),
    "run_tomtom": (
        lambda i, a, mb: run_tomtom(a, i.db, i.out, meme_bin=mb),
        "query motif file does not exist: {a}",
        "tomtom",
        "db",
    ),
    "match_count": (
        lambda i, a, mb: match_count(i.db, a, outdir=i.out, meme_bin=mb),
        "target motif file does not exist: {a}",
        "tomtom",
        "db",
    ),
    "run_fimo": (
        lambda i, a, mb: run_fimo(i.fa, a, i.out / "hits.tsv", meme_bin=mb),
        "motif file does not exist: {a}",
        "fimo",
        "db",
    ),
    "run_sea": (
        lambda i, a, mb: run_sea(i.fa, i.db, i.out, control=a, meme_bin=mb),
        "control FASTA does not exist: {a}",
        "sea",
        "ctl",
    ),
    "run_ame": (
        lambda i, a, mb: run_ame(a, i.db, i.out, control=None, meme_bin=mb),
        "sequence FASTA does not exist: {a}",
        "ame",
        "fa",
    ),
}


@pytest.mark.parametrize("name", list(MISSING_INPUT))
def test_a_missing_input_is_named_before_the_tool_is_looked_up(
    name, tmp_path, meme, no_meme_anywhere
):
    call, message, tool, attr = MISSING_INPUT[name]
    i = Inputs(tmp_path / "in")
    absent = tmp_path / "absent.file"
    bindir = tmp_path / "empty_bin"
    bindir.mkdir()

    # Input AND tool both missing: the input is what the caller hears about.
    with pytest.raises(FileNotFoundError) as e:
        call(i, absent, bindir)
    assert str(e.value) == message.format(a=absent)
    assert meme.argvs == []
    assert not i.out.exists()

    # Positive control: with the input present and the tool in meme_bin, the
    # same call launches the tool.
    exe = _exe(bindir / tool)
    call(i, getattr(i, attr), bindir)
    assert [argv[0] for argv in meme.argvs] == [str(exe)]


def test_parallel_fimo_with_a_missing_fasta_raises_FileNotFoundError_naming_it(
    tmp_path, meme, no_meme_anywhere
):
    i = Inputs(tmp_path / "in")
    absent = tmp_path / "absent.fa"
    exe = _exe(tmp_path / "bin" / "fimo")

    with (
        pytest.warns(UserWarning, match=r"^fimo --text streams hits"),
        pytest.raises(FileNotFoundError) as e,
    ):
        run_fimo_parallel(absent, i.db, i.out, meme_bin=exe.parent)
    assert e.value.filename == str(absent)
    assert meme.argvs == []
    assert not (i.out / "fimo.tsv").exists()

    # Positive control: the FASTA present, one launch per chunk.
    assert _parallel(i, exe.parent) == i.out / "fimo.tsv"
    assert (i.out / "fimo.tsv").read_text() == FIMO_HEADER + FIMO_ROW + FIMO_ROW
    assert [argv[-1] for argv in meme.argvs] == [
        str(i.out / "chunk_0.fa"),
        str(i.out / "chunk_1.fa"),
    ]


@pytest.mark.xfail(
    strict=True,
    reason="run_fimo_parallel never checks that `motifs` exists: a missing motif "
    "file launches one FIMO per chunk instead of raising FileNotFoundError",
)
def test_parallel_fimo_with_a_missing_motif_file_is_refused_before_launching(
    tmp_path, meme, no_meme_anywhere
):
    i = Inputs(tmp_path / "in")
    exe = _exe(tmp_path / "bin" / "fimo")
    absent = tmp_path / "absent.meme"

    # Positive control first, so it is checked on the buggy code as well:
    # run_fimo, the single-process sibling, refuses the same input up front...
    with pytest.raises(FileNotFoundError) as e:
        run_fimo(i.fa, absent, i.out / "hits.tsv", meme_bin=exe.parent)
    assert str(e.value) == f"motif file does not exist: {absent}"
    # ...and the parallel scan works with the motif file present.
    assert _parallel(i, exe.parent) == i.out / "fimo.tsv"
    launched = len(meme.argvs)
    assert launched == 2

    with (
        pytest.warns(UserWarning, match=r"^fimo --text streams hits"),
        pytest.raises(FileNotFoundError) as e,
    ):
        run_fimo_parallel(i.fa, absent, i.out, n_chunks=2, meme_bin=exe.parent)
    assert str(e.value) == f"motif file does not exist: {absent}"
    assert len(meme.argvs) == launched


def test_a_missing_tool_leaves_an_earlier_streme_result_as_it_was(
    tmp_path, meme, no_meme_anywhere
):
    """run_streme: "Arguments refused before launch leave outdir as it was"."""
    i = Inputs(tmp_path / "in")
    exe = _exe(tmp_path / "bin" / "streme")
    assert run_streme(i.fa, i.ctl, i.out, meme_bin=exe.parent) == i.out / "streme.txt"
    before = {p.name: p.read_text() for p in i.out.iterdir()}
    assert before == {"streme.txt": STREME_TXT}

    with pytest.raises(MemeToolNotFound) as e:
        run_streme(i.fa, i.ctl, i.out, meme_bin=tmp_path / "nowhere")
    assert str(e.value) == _not_found("streme", f"{tmp_path / 'nowhere'}, PATH")
    assert {p.name: p.read_text() for p in i.out.iterdir()} == before
    assert len(meme.argvs) == 1


# --------------------------------------------------------------------------
# A misconfigured MEME_BIN: fall back to PATH, or say where it looked
# --------------------------------------------------------------------------


@pytest.mark.parametrize("shape", ["missing_dir", "the_binary_itself"])
def test_a_MEME_BIN_that_is_not_a_tool_directory_falls_back_to_PATH(
    shape, tmp_path, meme, no_meme_anywhere, monkeypatch
):
    """Two common slips: MEME_BIN names a directory that is not there, or
    names the binary instead of its directory."""
    i = Inputs(tmp_path / "in")
    if shape == "missing_dir":
        meme_bin = tmp_path / "envs" / "meme" / "bin"
    else:
        meme_bin = _exe(tmp_path / "elsewhere" / "sea")
    monkeypatch.setenv("MEME_BIN", str(meme_bin))

    with pytest.raises(MemeToolNotFound) as e:
        run_sea(i.fa, i.db, i.out, control=i.ctl)
    assert str(e.value) == _not_found("sea", f"{meme_bin}, PATH")
    assert meme.argvs == []

    # Positive control: with sea on PATH, the documented fallback finds it.
    on_path = _exe(no_meme_anywhere / "sea")
    assert run_sea(i.fa, i.db, i.out, control=i.ctl) == i.out / "sea.tsv"
    assert [argv[0] for argv in meme.argvs] == [str(on_path)]


def test_an_empty_MEME_BIN_is_unset_not_the_current_directory(
    tmp_path, no_meme_anywhere, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    _exe(tmp_path / "streme")
    monkeypatch.setenv("MEME_BIN", "")
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("streme")
    assert str(e.value) == _not_found("streme", "PATH")
    assert verify_tools(("streme",)) == {"streme": None}

    # Positive control: MEME_BIN naming that directory finds the tool there.
    monkeypatch.setenv("MEME_BIN", str(tmp_path))
    assert find_tool("streme") == tmp_path / "streme"


@pytest.mark.xfail(
    strict=True,
    reason="find_tool returns a relative path for a relative meme_bin/MEME_BIN "
    "(documented 'Absolute path'); for '.' it is the bare name, which "
    "subprocess resolves on PATH, not in the directory verify_tools searched",
)
@pytest.mark.parametrize("relative", [".", "bin"])
def test_a_relative_meme_bin_resolves_to_an_absolute_path(
    relative, tmp_path, no_meme_anywhere, monkeypatch
):
    bindir = tmp_path / "bin"
    exe = _exe(bindir / "streme")
    monkeypatch.chdir(bindir if relative == "." else tmp_path)

    # Positive control: the absolute spelling of the same directory.
    assert find_tool("streme", meme_bin=bindir) == exe
    assert verify_tools(("streme",), relative) != {"streme": None}

    assert find_tool("streme", meme_bin=relative) == exe


@pytest.mark.xfail(
    strict=True,
    reason="MEME_BIN='.' makes run_streme launch the bare name 'streme', which "
    "subprocess looks up on PATH: verify_tools reports ./streme found and the "
    "run raises FileNotFoundError or runs a different streme",
)
def test_MEME_BIN_dot_launches_the_streme_it_found(
    tmp_path, meme, no_meme_anywhere, monkeypatch
):
    i = Inputs(tmp_path / "in")
    bindir = tmp_path / "bin"
    exe = _exe(bindir / "streme")
    monkeypatch.chdir(bindir)

    # Positive control: MEME_BIN spelled absolutely launches that file.
    monkeypatch.setenv("MEME_BIN", str(bindir))
    assert run_streme(i.fa, i.ctl, i.out) == i.out / "streme.txt"
    assert meme.argvs[-1][0] == str(exe)

    monkeypatch.setenv("MEME_BIN", ".")
    assert verify_tools(("streme",)) != {"streme": None}
    run_streme(i.fa, i.ctl, i.out)
    assert meme.argvs[-1][0] == str(exe)


# A stat() of MEME_BIN/<tool> that fails with anything but ENOENT/ENOTDIR/
# EBADF/ELOOP escapes pathlib's is_file() on Python <= 3.13, and find_tool does
# not catch it. 3.14's is_file() is os.path.isfile(), which returns False.
_STAT_ESCAPES = sys.version_info < (3, 14)
_STAT_REASON = (
    "find_tool lets an OSError from stat()ing MEME_BIN/<tool> escape "
    "(EACCES on an unsearchable MEME_BIN, ENAMETOOLONG): verify_tools raises "
    "despite 'Does not raise', and a tool on PATH is never reached"
)


@pytest.mark.xfail(_STAT_ESCAPES, strict=True, reason=_STAT_REASON)
def test_an_unstattable_meme_bin_is_reported_not_raised_any_uid(
    tmp_path, no_meme_anywhere
):
    """ENAMETOOLONG reproduces the escape for any uid, root included."""
    too_long = tmp_path / ("x" * 300)

    # Positive control: a meme_bin that is merely absent is reported as None.
    assert verify_tools(("streme",), tmp_path / "absent") == {"streme": None}

    assert verify_tools(("streme",), too_long) == {"streme": None}
    on_path = _exe(no_meme_anywhere / "streme")
    assert require_tools(("streme",), too_long) == {"streme": on_path}


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root bypasses directory search permission, so EACCES cannot occur",
)
@pytest.mark.xfail(_STAT_ESCAPES, strict=True, reason=_STAT_REASON)
def test_an_unsearchable_MEME_BIN_falls_back_to_PATH(
    tmp_path, no_meme_anywhere, monkeypatch
):
    """The shape this takes on a shared host: MEME_BIN names another user's
    0700 conda env, and the tool is also on PATH."""
    home = tmp_path / "alice"
    _exe(home / "envs" / "meme" / "bin" / "streme")
    on_path = _exe(no_meme_anywhere / "streme")

    # Positive control: while the directory is searchable, MEME_BIN wins.
    monkeypatch.setenv("MEME_BIN", str(home / "envs" / "meme" / "bin"))
    assert find_tool("streme") == home / "envs" / "meme" / "bin" / "streme"

    home.chmod(0o000)
    try:
        assert verify_tools(("streme",)) == {"streme": on_path}
        assert require_tools(("streme",)) == {"streme": on_path}
    finally:
        home.chmod(0o700)


# --------------------------------------------------------------------------
# Readers given a path that is not there
# --------------------------------------------------------------------------

# id -> (reader(path), a table it accepts, what it reads from that table)
READERS = {
    "read_sea": (lambda p: list(read_sea(p)["ID"]), SEA_TSV, ["PLANTED1"]),
    "read_ame": (lambda p: list(read_ame(p)["motif_ID"]), AME_TSV, ["PLANTED1"]),
    "read_tomtom": (
        lambda p: list(read_tomtom(p)["Query_ID"]),
        TOMTOM_TSV,
        ["M1", "M2"],
    ),
    "build_feature_matrix": (
        lambda p: build_feature_matrix(p, ["s0"], ["PLANTED1"]).tolist(),
        FIMO_HEADER + FIMO_ROW,
        [[16.0]],
    ),
}


@pytest.mark.parametrize("name", list(READERS))
def test_a_reader_given_a_missing_file_raises_FileNotFoundError_naming_it(
    name, tmp_path
):
    reader, good, read = READERS[name]
    absent = tmp_path / "absent.tsv"
    with pytest.raises(FileNotFoundError) as e:
        reader(absent)
    assert e.value.filename == str(absent)

    # Positive control: the same reader on a table that is there.
    present = tmp_path / "present.tsv"
    present.write_text(good)
    assert reader(present) == read
