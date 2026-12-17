"""Audit, category 'cli': exit codes, stdout vs stderr, --help, bad flags.

memewrap ships no console script, so its command-line surface is three things:

1. `bench/run_bench.py`, an argparse CLI whose module docstring is its
   contract: "0 when every task ran; 1 when the harness's own controls fail;
   2 when any task raised". Results go to stdout; progress goes to stderr
   through `log()`.
2. `scripts/guardrails-hooks.py`, a pre-commit hook: exit 1 and a
   `path:line: message` on stdout per rule hit, a skip note on stderr for a
   file that does not parse, exit 0 otherwise.
3. The wrappers' handling of what a MEME binary does at ITS command line:
   exit status, stdout, and the files it leaves in the output directory.

Every MEME binary is mocked: `subprocess.run` is replaced by a fake that
records the argv and hands the call's own keyword arguments to the REAL
`subprocess.run` around a stub Python process, so `capture_output`, `text`,
`stdout=DEVNULL` and `check=True` keep their real meaning. Nothing here opens
a network connection (run_bench's network guard is installed at import, so it
is restored straight after; its self-check is replaced in the CLI tests).

Each bug found is a `strict` xfail whose `raises=` pins the failure to the
stated reason; each test also carries a positive control, run first.
"""

from __future__ import annotations

import importlib.util
import json
import os
import runpy
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import memewrap
from memewrap import (
    AmeError,
    FimoError,
    MemeToolNotFound,
    SeaError,
    run_ame,
    run_fimo,
    run_sea,
)

REPO = Path(__file__).resolve().parent.parent


def _repo_file(rel: str) -> Path:
    """`rel` (a file beside the package, not in it) from the repository root.

    mutmut runs this suite from a `mutants/` copy holding only the package and
    `tests/`, so there the checkout it was copied from, one level up, is the
    root (as `tests/test_audit_docs.py:_doc`). Resolved per test, never at
    import: a lookup that raised at collection would abort the mutation run.
    """
    for root in (REPO, REPO.parent) if REPO.name == "mutants" else (REPO,):
        if (root / rel).is_file():
            return root / rel
    pytest.fail(f"{rel} not found under {REPO}")


_REAL_RUN = subprocess.run
_STUB = (
    "import sys; sys.stdout.write(sys.argv[1]); sys.stderr.write(sys.argv[2]); "
    "sys.exit(int(sys.argv[3]))"
)


class FakeBinary:
    """`subprocess.run` for one MEME tool: records argv, answers as told.

    `oc_name`/`oc_table`: what the tool writes into the `--oc` directory, or
    `oc_table=None` for nothing. `check=` is honoured with the tool's own argv
    in the CalledProcessError, as the real call would report it.
    """

    def __init__(self, exe: Path, *, stdout: str = "", oc_name: str = "") -> None:
        self.exe = exe
        self.stdout = stdout
        self.stderr = ""
        self.returncode = 0
        self.oc_name = oc_name
        self.oc_table: str | None = None
        self.argvs: list[list[str]] = []

    def run(self, cmd, **kwargs):
        argv = [str(c) for c in cmd]
        self.argvs.append(argv)
        if self.oc_table is not None and "--oc" in argv:
            oc = Path(argv[argv.index("--oc") + 1])
            oc.mkdir(parents=True, exist_ok=True)
            (oc / self.oc_name).write_text(self.oc_table)
        check = kwargs.pop("check", False)
        stub = [sys.executable, "-I", "-S", "-c", _STUB]
        proc = _REAL_RUN(
            [*stub, self.stdout, self.stderr, str(self.returncode)], **kwargs
        )
        proc.args = argv
        if check:
            proc.check_returncode()
        return proc


def _fake_exe(bindir: Path, name: str) -> Path:
    """An executable `name` that find_tool resolves, and that fails loud if run."""
    bindir.mkdir(parents=True, exist_ok=True)
    exe = bindir / name
    exe.write_text(
        f"#!/bin/sh\necho 'stub {name} ran: run is not patched' >&2\nexit 99\n"
    )
    exe.chmod(0o755)
    return exe


@pytest.fixture
def fake_binary(tmp_path, monkeypatch):
    def make(name: str, **kwargs) -> FakeBinary:
        fake = FakeBinary(_fake_exe(tmp_path / "meme_bin", name), **kwargs)
        monkeypatch.setattr(subprocess, "run", fake.run)
        return fake

    return make


# ===========================================================================
# bench/run_bench.py
# ===========================================================================


@pytest.fixture(scope="module")
def rb():
    """bench/run_bench.py as a module, without leaving its network guard on."""
    saved = (socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo)
    path_before = list(sys.path)
    spec = importlib.util.spec_from_file_location(
        "run_bench", _repo_file("bench/run_bench.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_bench"] = mod  # @dataclass resolves annotations through it
    try:
        spec.loader.exec_module(mod)
    finally:
        del sys.modules["run_bench"]
        socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = saved
        sys.path[:] = path_before
    return mod


def _results(error: str | None = None) -> dict:
    """A run_all() result `render` can draw: one tool, ok or errored on C1."""
    ok = {"hits": 1, "true": 1, "extra": 0, "missed": 0, "qvalues": 0}
    return {
        "tasks": {
            "fimo_planted": {"toolX": {"error": error} if error else ok},
            "fimo_nohit": {"toolX": {"hits": 0}},
            "fimo_missing_fasta": {
                "toolX": {"raised": "FileNotFoundError", "hits": None}
            },
            "discover_planted": {},
            "enrich_planted": {},
        },
        "speed": {},
        "notes": [],
    }


@pytest.fixture
def bench(rb, tmp_path, monkeypatch, capsys):
    """Drive `run_bench.main()` with every MEME call and pipeline stage mocked.

    `HERE` is redirected into tmp_path, so results.json / results.md /
    BENCHMARK.md are written there and the default `--work` lands there too.
    """
    here = tmp_path / "bench"
    here.mkdir()
    monkeypatch.setattr(rb, "HERE", here)
    monkeypatch.setenv("NUMBA_CACHE_DIR", "restored-after-test")
    monkeypatch.setenv("COLUMNS", "200")  # argparse wraps --help to this
    bindir = tmp_path / "meme_bin"
    _fake_exe(bindir, "fimo")
    monkeypatch.setenv("MEME_BIN", str(bindir))
    version = FakeBinary(bindir / "fimo", stdout="5.5.9\n")
    monkeypatch.setattr(subprocess, "run", version.run)

    h = SimpleNamespace(
        rb=rb,
        here=here,
        bindir=bindir,
        version=version,
        self_checks=0,
        builds=[],
        run_alls=[],
        control_failures=[],
        results=_results,
    )

    def self_check():
        h.self_checks += 1

    def build(work, bin_dir):
        h.builds.append((work, bin_dir))
        return SimpleNamespace(primary=tmp_path / "primary.fa")

    def run_all(inp, repeats, quick):
        h.run_alls.append((repeats, quick))
        return h.results()

    monkeypatch.setattr(rb._netguard, "self_check", self_check)
    monkeypatch.setattr(rb._inputs, "build", build)
    monkeypatch.setattr(rb._inputs, "planted_sites", lambda *a: set())
    monkeypatch.setattr(rb, "judge_controls", lambda inp, truth: h.control_failures)
    monkeypatch.setattr(rb, "run_all", run_all)
    monkeypatch.setattr(rb, "_versions", lambda: {"memewrap": "0.3.0"})

    def main(*argv):
        monkeypatch.setattr(sys, "argv", ["run_bench.py", *argv])
        capsys.readouterr()
        rc = rb.main()
        h.out, h.err = capsys.readouterr()
        return rc

    def main_exit(*argv):
        monkeypatch.setattr(sys, "argv", ["run_bench.py", *argv])
        capsys.readouterr()
        with pytest.raises(SystemExit) as e:
            rb.main()
        h.out, h.err = capsys.readouterr()
        return e.value.code

    h.main, h.main_exit = main, main_exit
    return h


def test_help_exits_0_on_stdout_names_every_option_and_runs_nothing(bench):
    # Positive control: a plain run reaches the pipeline.
    assert bench.main("--no-doc") == 0
    assert bench.self_checks == 1

    assert bench.main_exit("--help") == 0
    assert bench.err == ""
    lines = bench.out.splitlines()
    assert lines[0] == (
        "usage: run_bench.py [-h] [--work WORK] [--repeats REPEATS] [--quick] "
        "[--no-doc] [--debug]"
    )
    assert lines[2] == (
        "Head-to-head benchmark: memewrap against the closest current alternatives."
    )
    options = "\n".join(lines[3:])
    for flag in ("--work WORK", "--repeats REPEATS", "--quick", "--no-doc", "--debug"):
        assert f"  {flag}" in options, flag
    assert "1 repeat; skip MEME-via-ToolUniverse and Klf1 discovery" in options
    assert "do not rewrite BENCHMARK.md" in options
    assert bench.self_checks == 1, "--help ran the pipeline"


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ((), (3, False)),
        (("--repeats", "5"), (5, False)),
        (("--quick",), (1, True)),
        # --help: "1 repeat". --quick wins over an explicit --repeats.
        (("--quick", "--repeats", "5"), (1, True)),
    ],
)
def test_repeats_and_quick_reach_the_run_as_help_describes(bench, argv, expected):
    assert bench.main("--no-doc", *argv) == 0
    assert bench.run_alls == [expected]
    # The default --work is bench/.work, and the numba cache is put under it.
    work = bench.here / ".work"
    assert bench.builds == [(work, bench.bindir)]
    assert os.environ["NUMBA_CACHE_DIR"] == str(work / "numba-cache")
    assert bench.version.argvs == [[str(bench.bindir / "fimo"), "--version"]]
    meta = json.loads((bench.here / "results.json").read_text())["meta"]
    assert (meta["repeats"], meta["quick"], meta["meme"]) == (*expected, "5.5.9")


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (("--bogus",), "run_bench.py: error: unrecognized arguments: --bogus"),
        (
            ("--repeats", "abc"),
            "run_bench.py: error: argument --repeats: invalid int value: 'abc'",
        ),
        (
            ("--repeats",),
            "run_bench.py: error: argument --repeats: expected one argument",
        ),
        (("--work",), "run_bench.py: error: argument --work: expected one argument"),
        (("--quick", "x"), "run_bench.py: error: unrecognized arguments: x"),
    ],
)
def test_a_bad_flag_is_a_usage_error_on_stderr_and_runs_nothing(bench, argv, message):
    # Positive control: a valid flag of the same kind is accepted.
    assert bench.main("--no-doc", "--repeats", "2") == 0
    assert bench.run_alls == [(2, False)]

    assert bench.main_exit(*argv) == 2
    assert bench.out == ""
    assert bench.err.splitlines()[0].startswith("usage: run_bench.py ")
    assert bench.err.splitlines()[-1] == message
    assert (bench.self_checks, bench.run_alls) == (1, [(2, False)])


@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason="run_bench accepts --repeats 0 / -1; measure() then never calls the "
    "tool and Run.timing() raises IndexError minutes into the run",
)
@pytest.mark.parametrize("n", ["0", "-1"])
def test_a_non_positive_repeat_count_is_a_usage_error(bench, rb, n):
    # Positive control: one repeat calls the tool once and times it.
    calls = []
    run = rb.measure(lambda: calls.append(1) or "v", 1)
    assert (run.value, calls, run.timing()["runs"]) == ("v", [1], 1)

    with pytest.raises(SystemExit) as e:
        bench.main("--no-doc", "--repeats", n)
    assert e.value.code == 2
    assert bench.run_alls == []


def test_exit_status_and_streams_follow_the_documented_contract(bench):
    doc = bench.here.parent / "BENCHMARK.md"
    original = "intro\n<!-- bench:results:start -->\nold table\n<!-- bench:results:end -->\ntail\n"
    doc.write_text(original)

    # Every task ran: exit 0; stdout is exactly the report; nothing on stderr.
    assert bench.main("--no-doc") == 0
    md = (bench.here / "results.md").read_text()
    assert md.startswith("_Run ")
    assert "| toolX | 1 | 1 | 0 | 0 | no |" in md.splitlines()
    assert (bench.out, bench.err) == (md + "\n", "")
    saved = json.loads((bench.here / "results.json").read_text())
    assert saved["tasks"] == _results()["tasks"]
    assert doc.read_text() == original, "--no-doc rewrote BENCHMARK.md"

    # Without --no-doc the table between the markers is replaced, and only it.
    assert bench.main() == 0
    assert doc.read_text() == (
        f"intro\n<!-- bench:results:start -->\n{md}<!-- bench:results:end -->\ntail\n"
    )

    # A task raised: exit 2, and the last stdout line names it.
    bench.results = lambda: _results(error="OSError: no fimo")
    assert bench.main("--no-doc") == 2
    md = (bench.here / "results.md").read_text()
    assert "| toolX | error: OSError: no fimo | | | | |" in md.splitlines()
    assert bench.out == md + "\ntasks that raised: ['fimo_planted/toolX']\n"
    assert bench.err == ""


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_bench prints 'MEME suite not found' to stdout, the report stream, "
    "not stderr",
)
def test_a_missing_meme_suite_exits_1_with_the_reason_on_stderr(
    bench, monkeypatch, tmp_path
):
    # Positive control: with MEME_BIN set the run gets past the lookup.
    assert bench.main("--no-doc") == 0

    empty = tmp_path / "empty_path"
    empty.mkdir()
    monkeypatch.delenv("MEME_BIN")
    monkeypatch.setenv("PATH", str(empty))
    with pytest.raises(MemeToolNotFound) as nf:
        memewrap.find_tool("fimo")
    expected = (
        f"MEME suite not found ({nf.value}); every task needs it as the reference. "
        "Create the environment in bench/environment.yml.\n"
    )
    assert bench.main("--no-doc") == 1
    assert bench.run_alls == [(3, False)], "the pipeline ran without MEME"
    assert bench.out + bench.err == expected
    assert (bench.out, bench.err) == ("", expected)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_bench prints 'harness controls FAILED' to stdout, the report "
    "stream, not stderr",
)
def test_failed_harness_controls_exit_1_with_the_failures_on_stderr(bench):
    assert bench.main("--no-doc") == 0  # positive control
    (bench.here / "results.json").unlink()

    bench.control_failures = ["site judge accepted off-by-one coordinates: {}"]
    expected = (
        "harness controls FAILED:\n  site judge accepted off-by-one coordinates: {}\n"
    )
    assert bench.main("--no-doc") == 1
    assert bench.run_alls == [(3, False)], "tasks ran after a failed control"
    assert not (bench.here / "results.json").exists()  # BENCHMARK.md: "writes no table"
    assert bench.out + bench.err == expected
    assert (bench.out, bench.err) == ("", expected)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="argparse accepts --deb/--debu as --debug, but measure() tests the "
    "literal '--debug' in sys.argv, so no traceback is printed",
)
def test_an_abbreviated_debug_flag_prints_the_traceback_as_debug_does(bench, rb):
    def boom():
        raise RuntimeError("boom")

    def failing_run():
        return _results(error=rb.measure(boom).error)

    bench.results = failing_run

    assert bench.main("--no-doc") == 2  # no flag, no traceback
    assert bench.err == ""

    assert bench.main("--no-doc", "--debug") == 2  # positive control
    full = bench.err
    assert full.startswith("Traceback (most recent call last):\n")
    assert full.splitlines()[-1] == "RuntimeError: boom"

    # argparse resolves an unambiguous prefix to --debug, so this is accepted...
    assert bench.main("--no-doc", "--deb") == 2
    # ...and should do what --debug does.
    assert bench.err == full


_DISCOVERED = (
    "MEME version 5\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
    "MOTIF D1 alt\n"
    "letter-probability matrix: alength= 4 w= 2 nsites= 20 E= 1e-05\n"
    " 1 0 0 0\n 0 1 0 0\n"
)
_TOMTOM_TEXT = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\tOverlap\t"
    "Query_consensus\tTarget_consensus\tOrientation\n"
    "D1\tPLANTED1\t0\t1e-06\t1e-05\t1e-05\t2\tAC\tAC\t+\n"
)


@pytest.mark.xfail(
    strict=True,
    raises=(KeyError, subprocess.CalledProcessError),
    reason="judged() runs the judge outside measure()'s try, so a judge that raises "
    "on one tool's output kills the whole bench (exit 1, no results.json) "
    "instead of recording an error (exit 2)",
)
@pytest.mark.parametrize("judge", ["sites_vs_reference", "tomtom_discovery"])
def test_a_judge_raising_on_one_tools_output_is_recorded_not_fatal(
    rb, fake_binary, tmp_path, judge
):
    # Positive controls: an errored run passes through, a good one is judged.
    assert rb.judged(rb.Run(error="OSError: x"), lambda v: {}) == {
        "error": "OSError: x"
    }

    if judge == "sites_vs_reference":
        Hit = rb._tools.Hit
        seqs, widths = {"s1": "ACGTACGTAC"}, {"M1": 4}

        def judge_fn(v):
            return rb.judge_vs_reference(v, {"default": []}, seqs, widths)

        good = [Hit("M1", "s1", 3, "+", 1e-5, None)]
        assert rb.judged(rb.Run(value=good), judge_fn) == {
            "hits": 1,
            "jaccard_default": 0.0,
            "median_dlog10p_default": None,
            "only_tool": 1,
            "only_ref": 0,
            "only_tool_on_N": 0,
        }
        # A tool that reports a sequence under a name the FASTA does not have
        # (e.g. the whole header line rather than its first word).
        bad = [Hit("M1", "s1 description", 3, "+", 1e-5, None)]
        expected_prefix = "KeyError: "
    else:
        tomtom = fake_binary("tomtom", stdout=_TOMTOM_TEXT)
        motifs = tmp_path / "discovered.meme"
        motifs.write_text(_DISCOVERED)
        truth = tmp_path / "truth.meme"
        truth.write_text("MEME version 5\n")

        def judge_fn(v):
            return rb.tomtom_judge(
                tomtom.exe.parent, v, truth, lambda t: t == "PLANTED1"
            )

        assert rb.judged(rb.Run(value=motifs), judge_fn) == {
            "motifs": 1,
            "significant": 1,
            "first_true_rank": 1,
            "significant_unmatched": 0,
        }
        # A tool whose motif file TOMTOM refuses.
        tomtom.stdout, tomtom.returncode = "", 1
        tomtom.stderr = "FATAL: Unable to parse motif file."
        bad = motifs
        expected_prefix = "CalledProcessError: "

    result = rb.judged(rb.Run(value=bad), judge_fn)
    assert list(result) == ["error"]
    assert result["error"].startswith(expected_prefix)


# ===========================================================================
# scripts/guardrails-hooks.py
# ===========================================================================


def _hook(monkeypatch, capsys, *paths) -> tuple[int, str, str]:
    hooks = _repo_file("scripts/guardrails-hooks.py")
    monkeypatch.setattr(sys, "argv", [str(hooks), *map(str, paths)])
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(hooks), run_name="__main__")
    out, err = capsys.readouterr()
    return e.value.code, out, err


def test_hook_exit_status_and_streams(tmp_path, monkeypatch, capsys):
    clean = tmp_path / "clean.py"
    clean.write_text('name = "x"\nname = name.replace("a", "b")\n')
    bare = tmp_path / "bare.py"
    bare.write_text('name = "x"\nname.replace("a", "b")\n')
    defused = tmp_path / "defused.py"
    defused.write_text(
        "import defusedxml.ElementTree as ET\n"
        "try:\n    ET.fromstring('<a/>')\n"
        "except ET.ParseError:\n    pass\n"
    )
    broken = tmp_path / "broken.py"
    broken.write_text("x = (\n")

    assert _hook(monkeypatch, capsys, clean) == (0, "", "")
    assert _hook(monkeypatch, capsys, bare) == (
        1,
        f"{bare}:2: bare str.replace() discards its result (silent no-op)\n",
        "",
    )
    assert _hook(monkeypatch, capsys, defused) == (
        1,
        f"{defused}:4: except ParseError with defusedxml imported: "
        "DefusedXmlException is a ValueError, not a ParseError; the attack path "
        "escapes unwrapped\n",
        "",
    )
    # A file that does not parse is left to ruff: a note on stderr, exit 0...
    skipped = f"{broken}: skipped (SyntaxError: '(' was never closed)\n"
    assert _hook(monkeypatch, capsys, broken) == (0, "", skipped)
    # ...and does not stop the files after it from being checked.
    rc, out, err = _hook(monkeypatch, capsys, broken, bare, clean)
    assert (rc, err) == (1, skipped)
    assert out == f"{bare}:2: bare str.replace() discards its result (silent no-op)\n"


@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason="guardrails-hooks.py decodes every file as UTF-8, ignoring a PEP 263 "
    "coding cookie, so a valid latin-1 source crashes the hook (exit 1, traceback)",
)
def test_hook_passes_a_valid_source_file_declared_latin_1(
    tmp_path, monkeypatch, capsys
):
    body = '# -*- coding: {} -*-\nname = "caf\xe9"\n'
    as_utf8 = tmp_path / "utf8.py"
    as_utf8.write_bytes(body.format("utf-8").encode("utf-8"))
    assert _hook(monkeypatch, capsys, as_utf8) == (0, "", "")  # positive control

    as_latin1 = tmp_path / "latin1.py"
    as_latin1.write_bytes(body.format("latin-1").encode("latin-1"))
    compile(as_latin1.read_bytes(), str(as_latin1), "exec")  # it IS valid Python
    assert _hook(monkeypatch, capsys, as_latin1) == (0, "", "")


# ===========================================================================
# What the wrappers do with a MEME binary's exit status and stdout
# ===========================================================================

AME_TABLE = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
    "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t4.37e-97\t8.08e-95\t1.62e-94\t"
    "185\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
)
SEA_TABLE = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
    "1\tdb.meme\tPLANTED1\tplanted\tTGTCTCTC\t185\t92.5\t0\t0.0\t185.0\t9.0\t"
    "1e-90\t-207.2\t2e-90\t-206.5\t1e-90\t-207.2\n"
)


def _inputs(tmp_path):
    p = tmp_path / "p.fa"
    p.write_text(">a\nACGTACGT\n")
    c = tmp_path / "c.fa"
    c.write_text(">b\nTGCATGCA\n")
    db = tmp_path / "db.meme"
    db.write_text("MEME version 5\n")
    return p, c, db


# Both are stdout AME exited 0 with that is not a table. The second is the case
# run_sea's comment names: a header behind a blank line, which read_ame parses
# as a one-motif result. (Was a strict xfail here; fixed on main by f00eb6a.)
@pytest.mark.parametrize("stdout", ["", "\n" + AME_TABLE], ids=["empty", "blank-first"])
def test_ame_stdout_that_is_not_a_table_is_not_left_as_ame_tsv(
    tmp_path, fake_binary, stdout
):
    p, c, db = _inputs(tmp_path)
    out = tmp_path / "ame"
    ame = fake_binary("ame", stdout=AME_TABLE)
    # Positive control: a table on stdout is written verbatim.
    tsv = run_ame(p, db, out, control=c, meme_bin=ame.exe.parent)
    assert tsv.read_text() == AME_TABLE

    ame.stdout = stdout
    with pytest.raises(AmeError) as e:
        run_ame(p, db, out, control=c, meme_bin=ame.exe.parent)
    argv = " ".join([str(ame.exe), "--text", "--control", str(c), str(p), str(db)])
    assert str(e.value) == (
        f"ame exited 0 but produced no results table at {tsv}\n"
        f"  command: {argv}\n  stderr: "
    )
    assert sorted(x.name for x in out.iterdir()) == []


@pytest.mark.parametrize("stdout", ["", "\n" + SEA_TABLE], ids=["empty", "blank-first"])
def test_sea_stdout_that_is_not_a_table_is_not_left_as_sea_tsv(
    tmp_path, fake_binary, stdout
):
    """The sibling wrapper's behaviour the AME test above holds run_ame to."""
    p, c, db = _inputs(tmp_path)
    out = tmp_path / "sea"
    sea = fake_binary("sea", stdout=SEA_TABLE)
    tsv = run_sea(p, db, out, control=c, meme_bin=sea.exe.parent)
    assert tsv.read_text() == SEA_TABLE  # positive control

    sea.stdout = stdout
    with pytest.raises(SeaError) as e:
        run_sea(p, db, out, control=c, meme_bin=sea.exe.parent)
    argv = " ".join(
        [str(sea.exe), "--text", "--p", str(p), "--n", str(c), "--m", str(db)]
    )
    assert str(e.value) == (
        f"sea exited 0 but produced no results table at {tsv}\n"
        f"  command: {argv}\n  stderr: "
    )
    assert sorted(x.name for x in out.iterdir()) == []


FIMO_ROWS = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
    "PLANTED1\tplanted\ts1\t5\t12\t+\t16\t1.47e-05\t0.00022\tTGTCTCTC\n"
)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_fimo (--oc mode) never clears its .<stem>_fimo_oc workdir, so a "
    "FIMO that exits 0 without writing fimo.tsv returns the earlier run's hits",
)
def test_fimo_exiting_0_without_a_table_raises_even_after_an_earlier_run(
    tmp_path, fake_binary
):
    fa, _, db = _inputs(tmp_path)
    out = tmp_path / "hits.tsv"
    fimo = fake_binary("fimo", oc_name="fimo.tsv")

    # Positive control: FIMO writes its table, and run_fimo copies it.
    fimo.oc_table = FIMO_ROWS + "\n# FIMO (Find Individual Motif Occurrences)\n"
    assert run_fimo(fa, db, out, meme_bin=fimo.exe.parent).read_text() == FIMO_ROWS

    # The same call, but this time FIMO writes nothing and exits 0. With no
    # earlier run, run_fimo raises FimoError("fimo exited 0 but wrote no ...")
    # (tests/test_fimo.py pins that); after one, it must still.
    fimo.oc_table = None
    try:
        got = run_fimo(fa, db, out, meme_bin=fimo.exe.parent)
    except FimoError as e:
        produced = tmp_path / ".hits_fimo_oc" / "fimo.tsv"
        assert str(e) == (
            f"fimo exited 0 but wrote no {produced}\n  command: {' '.join(fimo.argvs[-1])}"
        )
        assert not out.exists()
    else:
        raise AssertionError(
            f"FIMO wrote nothing, yet run_fimo returned {got} holding "
            f"{got.read_text()!r}: the earlier run's hits"
        )
