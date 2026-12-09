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

import pytest

from memewrap.tools import (
    MemeToolNotFound,
    find_tool,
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
