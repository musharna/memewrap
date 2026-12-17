"""Guards for tool discovery.

The predicate matters more than it looks. The source used `os.path.exists`,
which is true for things that cannot be executed, so `verify_tools` reported
success and the failure surfaced later inside a subprocess. Two of the tests
below are exactly those cases -- a directory named `streme`, and a
non-executable file named `streme` -- and both pass under the source predicate.
"""

from __future__ import annotations

import os
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from memewrap.tools import (
    MemeToolNotFound,
    find_tool,
    meme_bin_dir,
    require_tools,
    verify_tools,
)


def _make_exe(path, body="#!/bin/sh\nexit 0\n"):
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class _FakeWhich:
    """Stands in for `shutil.which`, the PATH lookup inside `find_tool`.

    Answers from `on_path` (name -> path string, the type the real lookup
    returns) and records each name asked for. It takes exactly one argument: a
    call that added `mode=` or `path=` would change what the real lookup
    accepts, so it raises TypeError here rather than being ignored.
    """

    def __init__(self) -> None:
        self.on_path: dict[str, str] = {}
        self.calls: list[str] = []

    def __call__(self, cmd: str) -> str | None:
        self.calls.append(cmd)
        return self.on_path.get(cmd)


@pytest.fixture
def fake_which(monkeypatch, tmp_path_factory):
    """PATH as `find_tool` sees it, whatever this host has installed.

    MEME_BIN is cleared and the real PATH points at an empty directory. If this
    patch ever stops binding (`from shutil import which` in tools.py, say), the
    real lookup searches that empty PATH instead, so the host's MEME install
    cannot satisfy it: the tests fail where they read `calls` or need a tool
    `on_path`, rather than pass. `test_PATH_is_the_fallback` checks the belief
    encoded here against the real lookup: it answers with the full path of the
    executable it found.
    """
    fake = _FakeWhich()
    monkeypatch.setattr("memewrap.tools.shutil.which", fake)
    monkeypatch.setenv("PATH", str(tmp_path_factory.mktemp("empty_PATH")))
    monkeypatch.delenv("MEME_BIN", raising=False)
    return fake


def test_an_explicit_directory_is_searched_first(tmp_path):
    exe = _make_exe(tmp_path / "streme")
    assert find_tool("streme", meme_bin=tmp_path) == exe


def test_the_MEME_BIN_environment_variable_is_honoured(tmp_path, monkeypatch):
    exe = _make_exe(tmp_path / "fimo")
    monkeypatch.setenv("MEME_BIN", str(tmp_path))
    assert find_tool("fimo") == exe


def test_an_explicit_argument_beats_the_environment(tmp_path, monkeypatch):
    """Otherwise a caller who passes meme_bin= is silently overridden by a stale
    variable in their shell, and gets a different binary than they asked for."""
    env_dir = tmp_path / "env"
    arg_dir = tmp_path / "arg"
    env_dir.mkdir()
    arg_dir.mkdir()
    _make_exe(env_dir / "tomtom")
    wanted = _make_exe(arg_dir / "tomtom")
    monkeypatch.setenv("MEME_BIN", str(env_dir))
    assert find_tool("tomtom", meme_bin=arg_dir) == wanted


def test_PATH_is_the_fallback(tmp_path, monkeypatch):
    """The real lookup on a real PATH, not `fake_which`: it answers with the
    full path of the executable it found, which find_tool returns as a Path."""
    exe = _make_exe(tmp_path / "streme")
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert find_tool("streme") == exe


def test_a_DIRECTORY_named_like_the_tool_is_not_accepted(tmp_path, monkeypatch):
    """Passes under the source's os.path.exists check.

    It also passes a naive os.access(X_OK) check on its own, because the execute
    bit on a directory means 'traversable' -- which is why the implementation
    requires is_file() as well.
    """
    (tmp_path / "streme").mkdir()
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", "/nonexistent-for-this-test")
    assert os.path.exists(tmp_path / "streme"), "precondition: the source check passes"
    with pytest.raises(MemeToolNotFound):
        find_tool("streme", meme_bin=tmp_path)
    # Positive control: an executable FILE at that same path is accepted.
    (tmp_path / "streme").rmdir()
    exe = _make_exe(tmp_path / "streme")
    assert find_tool("streme", meme_bin=tmp_path) == exe


def test_a_NON_EXECUTABLE_file_is_not_accepted(tmp_path, monkeypatch):
    """The shape of a failed download: an HTML error page saved as `streme`."""
    p = tmp_path / "streme"
    p.write_text("<html>404</html>")
    p.chmod(0o644)
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", "/nonexistent-for-this-test")
    assert os.path.exists(p), "precondition: the source check passes"
    with pytest.raises(MemeToolNotFound):
        find_tool("streme", meme_bin=tmp_path)
    # Positive control: the same file, with only the execute bit added, is accepted.
    p.chmod(0o755)
    assert find_tool("streme", meme_bin=tmp_path) == p


def test_the_error_names_where_it_looked(tmp_path, fake_which):
    """A 'not found' with no search path sends the reader to the wrong machine.

    The whole message is pinned, in both search shapes. Substring checks let
    two mutants live (#15): `"PATH" in msg` also holds for "XXPATHXX", and
    garbling the ", " between the places searched leaves both needles intact.
    """
    meme_dir = tmp_path / "meme"
    path_dir = tmp_path / "on_path"
    meme_dir.mkdir()
    path_dir.mkdir()
    fix = (
        "Point at the install with the MEME_BIN environment variable or the "
        "meme_bin= argument, e.g. MEME_BIN=~/miniconda3/envs/meme-suite/bin"
    )
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("streme", meme_bin=meme_dir)
    assert str(e.value) == (
        f"MEME-suite tool 'streme' not found (searched: {meme_dir}, PATH). {fix}"
    )
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("streme")
    assert str(e.value) == f"MEME-suite tool 'streme' not found (searched: PATH). {fix}"
    assert fake_which.calls == ["streme", "streme"], "each search really ended on PATH"

    # Positive control: the same two calls succeed once the tool is where each looks.
    in_dir = _make_exe(meme_dir / "streme")
    assert find_tool("streme", meme_bin=meme_dir) == in_dir
    on_path = _make_exe(path_dir / "streme")
    fake_which.on_path["streme"] = str(on_path)
    assert find_tool("streme") == on_path


def test_verify_tools_reports_None_rather_than_raising(tmp_path, monkeypatch):
    _make_exe(tmp_path / "fimo")
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", "/nonexistent-for-this-test")
    got = verify_tools(("streme", "fimo", "tomtom"), meme_bin=tmp_path)
    assert got["fimo"] is not None
    assert got["streme"] is None and got["tomtom"] is None


def test_require_tools_names_EVERY_missing_tool(tmp_path, monkeypatch, fake_which):
    """Reporting one at a time means one conda install per re-run.

    The message also says where it looked, as find_tool searched: the
    directory then PATH, or PATH alone. Nothing asserted that part, and 9
    mutants of it lived (#15). The directory named must be the one searched --
    meme_bin=, not a stale MEME_BIN that was never looked in.
    """
    bin_dir = tmp_path / "bin"
    stale = tmp_path / "stale"
    bin_dir.mkdir()
    stale.mkdir()
    fimo = _make_exe(bin_dir / "fimo")
    monkeypatch.setenv("MEME_BIN", str(stale))
    with pytest.raises(MemeToolNotFound) as e:
        require_tools(("streme", "fimo", "tomtom"), meme_bin=bin_dir)
    assert str(e.value) == (
        f"missing MEME-suite tools: ['streme', 'tomtom'] (searched {bin_dir} then PATH)"
    )

    # No directory configured: PATH alone, and the tool PATH has is not missing.
    monkeypatch.delenv("MEME_BIN")
    fake_which.on_path["fimo"] = str(fimo)
    with pytest.raises(MemeToolNotFound) as e:
        require_tools(("streme", "fimo", "tomtom"))
    assert (
        str(e.value) == "missing MEME-suite tools: ['streme', 'tomtom'] (searched PATH)"
    )

    # Positive control: with the missing two in place, the same call returns every path.
    streme = _make_exe(bin_dir / "streme")
    tomtom = _make_exe(bin_dir / "tomtom")
    assert require_tools(("streme", "fimo", "tomtom"), meme_bin=bin_dir) == {
        "streme": streme,
        "fimo": fimo,
        "tomtom": tomtom,
    }


def test_require_tools_returns_the_paths_when_all_present(tmp_path):
    """Positive control: the raising tests above are all satisfied by a function
    that raises unconditionally."""
    for t in ("streme", "fimo", "tomtom"):
        _make_exe(tmp_path / t)
    got = require_tools(meme_bin=tmp_path)
    assert sorted(got) == ["fimo", "streme", "tomtom"]
    assert all(p.is_file() for p in got.values())


# --------------------------------------------------------------------------
# Regressions from the tools.py review (2026-12-15). Each was seen to fail on
# the unfixed module, for the reason its docstring gives.
# --------------------------------------------------------------------------


class _FsPath:
    """An `os.PathLike` that is not a `pathlib.Path`: `__fspath__` and nothing
    else, so `str()` of it is the default `<_FsPath object at 0x...>`."""

    def __init__(self, path) -> None:
        self._path = path

    def __fspath__(self):
        return self._path


def test_a_relative_meme_bin_resolves_to_an_absolute_path(
    tmp_path, monkeypatch, fake_which
):
    """`find_tool` promises an absolute path; for `meme_bin="."` it returned the
    bare `Path("streme")` (pathlib drops the `.`).

    A bare name is not a path to anything: every wrapper runs
    `str(find_tool(...))`, and exec resolves an argv[0] with no `/` through PATH,
    so the verified `./streme` was not the binary that ran -- PATH's `streme`
    did, or nothing. Any relative answer also names a different file after a
    chdir. `fake_which` offers a PATH `streme` that must not be returned.
    """
    here = tmp_path / "here"
    here.mkdir()
    verified = _make_exe(here / "streme")
    fake_which.on_path["streme"] = str(_make_exe(tmp_path / "streme"))
    monkeypatch.chdir(here)

    for spelling in (".", "./", Path("."), "../here", f"{tmp_path}/here"):
        got = find_tool("streme", meme_bin=spelling)
        assert got.is_absolute(), spelling
        assert os.path.dirname(str(got)), f"{spelling!r}: a bare name is a PATH search"
        # samefile, not ==: `..` is kept as given, since folding it away
        # lexically names a different file when `here` is a symlink.
        assert got.samefile(verified), spelling
    assert find_tool("streme", meme_bin=".") == verified
    monkeypatch.setenv("MEME_BIN", ".")
    assert find_tool("streme") == verified
    assert verify_tools(("streme",)) == {"streme": verified}
    assert require_tools(("streme",)) == {"streme": verified}

    # Still the same file once the caller has moved on.
    got = find_tool("streme", meme_bin=".")
    monkeypatch.chdir(tmp_path)
    assert got.samefile(verified)
    assert fake_which.calls == [], "every lookup was answered by the directory"


def test_a_PATH_hit_in_a_relative_PATH_entry_is_absolute(tmp_path, monkeypatch):
    """The real PATH lookup answers `bin/fimo` for a relative PATH entry `bin`;
    `find_tool` returned it as given, so it named another file after a chdir."""
    (tmp_path / "bin").mkdir()
    _make_exe(tmp_path / "bin" / "fimo")
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", "bin")
    monkeypatch.chdir(tmp_path)
    got = find_tool("fimo")
    assert got == tmp_path / "bin" / "fimo"
    assert got.is_absolute()
    # Positive control: an absolute PATH entry gives the same answer.
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    assert find_tool("fimo") == tmp_path / "bin" / "fimo"


def test_an_os_PathLike_meme_bin_is_the_directory_searched(tmp_path, fake_which):
    """`meme_bin` is typed `str | os.PathLike`, but was read with `str()`, which
    for any PathLike other than pathlib's is its repr. That "directory" never
    exists, so the lookup fell through to PATH and returned a DIFFERENT binary
    than the one the caller pointed at. A bytes path (what `os.fsencode` and a
    bytes `os.PathLike` give) went the same way, as "b'/...'"."""
    pinned = _make_exe(tmp_path / "streme")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    fake_which.on_path["streme"] = str(_make_exe(elsewhere / "streme"))

    for meme_bin in (
        _FsPath(str(tmp_path)),
        _FsPath(os.fsencode(tmp_path)),
        os.fsencode(tmp_path),
    ):
        assert find_tool("streme", meme_bin=meme_bin) == pinned, meme_bin
        assert require_tools(("streme",), meme_bin=meme_bin) == {"streme": pinned}
    assert fake_which.calls == [], "PATH was never consulted"

    # Positive control: the str and Path spellings already worked, and still do.
    assert find_tool("streme", meme_bin=str(tmp_path)) == pinned
    assert find_tool("streme", meme_bin=tmp_path) == pinned
    # And a PathLike directory without the tool still falls back to PATH.
    assert find_tool("streme", meme_bin=_FsPath(str(tmp_path / "nope"))) == Path(
        fake_which.on_path["streme"]
    )


def test_a_name_the_filesystem_rejects_is_missing_not_an_OSError(tmp_path, fake_which):
    """`verify_tools` "does not raise", but a name longer than NAME_MAX made the
    directory probe raise `OSError(ENAMETOOLONG)` out of it, out of
    `find_tool` (whose contract is MemeToolNotFound), and out of
    `require_tools` -- so one bad name broke the whole batch instead of being
    reported as the one missing tool."""
    long_name = "s" * 300
    fimo = _make_exe(tmp_path / "fimo")

    assert verify_tools((long_name, "fimo"), meme_bin=tmp_path) == {
        long_name: None,
        "fimo": fimo,
    }
    with pytest.raises(MemeToolNotFound) as e:
        require_tools((long_name, "fimo"), meme_bin=tmp_path)
    assert str(e.value) == (
        f"missing MEME-suite tools: [{long_name!r}] (searched {tmp_path} then PATH)"
    )
    with pytest.raises(MemeToolNotFound) as e:
        find_tool(long_name, meme_bin=tmp_path)
    assert str(e.value).startswith(
        f"MEME-suite tool {long_name!r} not found (searched: "
    )
    assert fake_which.calls == [long_name, long_name, long_name]

    # Positive control: the good name in the same batch resolves.
    assert require_tools(("fimo",), meme_bin=tmp_path) == {"fimo": fimo}


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="root reads a mode-000 directory, so EACCES cannot be produced",
)
def test_an_unreadable_meme_bin_is_searched_past_not_raised(tmp_path, fake_which):
    """The same leak as ENAMETOOLONG, for EACCES: a meme_bin the user cannot
    traverse made `verify_tools` raise PermissionError. It is now a directory
    without the tool: PATH is tried, then MemeToolNotFound names both."""
    locked = tmp_path / "locked"
    locked.mkdir()
    _make_exe(locked / "streme")
    locked.chmod(0o000)
    try:
        assert verify_tools(("streme",), meme_bin=locked) == {"streme": None}
        with pytest.raises(MemeToolNotFound):
            find_tool("streme", meme_bin=locked)
    finally:
        locked.chmod(0o755)
    # Positive control: once traversable, the tool there is found.
    assert find_tool("streme", meme_bin=locked) == locked / "streme"


def test_a_single_name_string_is_one_tool_not_its_characters(tmp_path, fake_which):
    """`require_tools("streme")` iterated the string: it looked up "s", "t",
    "r", "e", "m" and raised "missing MEME-suite tools: ['s', 't', 'r', 'e',
    'm']" with `streme` sitting in meme_bin."""
    streme = _make_exe(tmp_path / "streme")
    assert verify_tools("streme", meme_bin=tmp_path) == {"streme": streme}
    assert require_tools("streme", meme_bin=tmp_path) == {"streme": streme}
    with pytest.raises(MemeToolNotFound) as e:
        require_tools("fimo", meme_bin=tmp_path)
    assert str(e.value) == (
        f"missing MEME-suite tools: ['fimo'] (searched {tmp_path} then PATH)"
    )
    # Positive control: the tuple spelling gives the same answers.
    assert verify_tools(("streme",), meme_bin=tmp_path) == {"streme": streme}
    assert verify_tools(("streme", "fimo"), meme_bin=tmp_path) == {
        "streme": streme,
        "fimo": None,
    }


# --------------------------------------------------------------------------
# Properties. Fixed-seed, so a failure reproduces; every Unicode category
# (surrogates and NUL included), names past NAME_MAX, and path separators.
# --------------------------------------------------------------------------

FUZZ = settings(
    max_examples=150,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

_REAL = ("streme", "fimo", "tomtom", "sea", "ame")

names = st.one_of(
    st.sampled_from(_REAL),
    st.text(st.characters(exclude_categories=()), max_size=12),
    st.integers(min_value=250, max_value=600).map(lambda n: "s" * n),
    st.sampled_from(("", ".", "..", "/", "bin", "../bin/fimo", "fimo/", "sea\x00")),
)


@contextmanager
def _scene(present=_REAL):
    """A directory `root` holding `bin/` with `present` as executable stubs,
    `bin/dir` as a directory named like a tool, and `bin/text` without the
    execute bit; PATH is an empty directory and MEME_BIN is unset, so every
    answer comes from `bin/` or nowhere. The stubs exit 99 if anything runs
    them. The working directory is `root` for the duration."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        b = root / "bin"
        b.mkdir()
        (root / "empty_PATH").mkdir()
        for t in present:
            _make_exe(b / t, "#!/bin/sh\nexit 99\n")
        (b / "dir").mkdir()
        (b / "text").write_text("not a program\n")
        env = {"PATH": str(root / "empty_PATH")}
        old = os.getcwd()
        with mock.patch.dict(os.environ, env):
            os.environ.pop("MEME_BIN", None)
            os.chdir(root)
            try:
                yield root, b
            finally:
                os.chdir(old)


def _check_answer(name, got, b):
    """What may be said about `name` in a full `_scene`: the five tools are
    each their stub in `bin/`; anything else is None or an absolute
    executable file (a name with a path separator can reach one outside
    meme_bin: left as is, see the PR's 'Needs owner decision')."""
    if name in _REAL:
        assert got == b / name
    elif got is not None:
        assert got.is_absolute(), got
        assert os.path.isfile(got) and os.access(got, os.X_OK), got


@FUZZ
@given(wanted=st.lists(names, max_size=6))
def test_verify_tools_answers_every_name_and_never_raises(wanted):
    """Keys are the names asked for, once each, in order; each value is an
    absolute executable file or None. Exactly the stubs in `bin/` resolve:
    the directory and the non-executable file named like tools do not."""
    with _scene() as (_root, b):
        for spelling in (tuple(wanted), list(wanted), iter(wanted)):
            got = verify_tools(spelling, meme_bin="bin")
            assert list(got) == list(dict.fromkeys(wanted))
            for n, p in got.items():
                _check_answer(n, p, b)
                if n in ("dir", "text", "", ".", "/"):
                    assert p is None
        # Positive control: the five real tools all resolve in the same scene.
        assert verify_tools(_REAL, meme_bin="bin") == {t: b / t for t in _REAL}


@FUZZ
@given(name=names)
def test_a_bare_string_is_the_one_tuple_name(name):
    with _scene() as (_root, _b):
        assert verify_tools(name, meme_bin="bin") == verify_tools(
            (name,), meme_bin="bin"
        )


@FUZZ
@given(present=st.sets(st.sampled_from(_REAL)), wanted=st.lists(names, max_size=6))
def test_require_tools_raises_exactly_when_verify_tools_has_a_None(present, wanted):
    """The two never disagree: require_tools returns verify_tools' answer when
    it has no None, and otherwise names every None, in order, and where it
    looked -- the meme_bin it was given (as spelled) then PATH."""
    with _scene(tuple(present)) as (_root, _b):
        found = verify_tools(tuple(wanted), meme_bin="bin")
        missing = [n for n, p in found.items() if p is None]
        if missing:
            with pytest.raises(MemeToolNotFound) as e:
                require_tools(tuple(wanted), meme_bin="bin")
            assert str(e.value) == (
                f"missing MEME-suite tools: {missing} (searched bin then PATH)"
            )
        else:
            assert require_tools(tuple(wanted), meme_bin="bin") == found


def _spellings(root: Path):
    """Every accepted way to name `root/bin` with the working directory at `root`."""
    b = root / "bin"
    return [
        str(b),
        b,
        "bin",
        "./bin",
        "bin/",
        "bin/../bin",
        Path("bin"),
        os.fsencode(b),
        os.fsencode("bin"),
        _FsPath(str(b)),
        _FsPath("bin"),
        _FsPath(os.fsencode("bin")),
    ]


@FUZZ
@given(tool=st.sampled_from(_REAL), pick=st.integers(min_value=0, max_value=11))
def test_every_spelling_of_meme_bin_finds_the_same_file_by_an_absolute_path(tool, pick):
    """However meme_bin is spelled -- str, Path, bytes, os.PathLike; absolute or
    relative to the working directory -- find_tool answers with an absolute
    path to the same file, which therefore still names it after a chdir and
    is never a bare name that exec would look up on PATH."""
    with _scene() as (root, b):
        meme_bin = _spellings(root)[pick]
        got = find_tool(tool, meme_bin=meme_bin)
        assert got.is_absolute() and os.path.dirname(str(got))
        assert got.samefile(b / tool)
        assert meme_bin_dir(meme_bin).samefile(b)
        os.chdir(b)
        assert got.samefile(b / tool), "still the same file from another cwd"


@FUZZ
@given(name=names)
def test_find_tool_returns_an_absolute_executable_or_raises_MemeToolNotFound(name):
    """No other exception escapes, whatever the name; the error names it."""
    with _scene() as (_root, b):
        try:
            got = find_tool(name, meme_bin="bin")
        except MemeToolNotFound as e:
            assert repr(name) in str(e)
            assert name not in _REAL
        else:
            _check_answer(name, got, b)
        # Positive control: a real tool resolves in the same scene.
        assert find_tool("ame", meme_bin="bin") == b / "ame"
