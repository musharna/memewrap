"""Logging and observability audit: what each wrapper says on success and on
failure, and what it must never say.

memewrap configures no `logging`; its observability surface is

- the exception a failed run raises (exit status, the command, the tool's
  stderr tail),
- one `UserWarning` (`run_fimo_parallel`: the q-value column is empty),
- and silence on success: a library that echoed STREME's progress chatter to
  the caller's terminal would bury the caller's own output.

Every MEME binary is replaced at the subprocess boundary. As in the per-module
suites, the wrapper's own keyword arguments go to the REAL `subprocess.run` /
`Popen` around a stub process, so `capture_output`, `stderr=PIPE` and
`text=True` keep their real meaning: a wrapper that stopped capturing the
tool's stderr would leak it to this process's fd 2, which `capfd` sees.

Bugs found are kept as strict xfails; each names the line it is about.
"""

from __future__ import annotations

import re
import shlex
import subprocess
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from memewrap import (
    AmeError,
    FimoError,
    MemeToolNotFound,
    SeaError,
    StremeError,
    TomtomError,
    find_tool,
    run_ame,
    run_fimo,
    run_fimo_parallel,
    run_sea,
    run_streme,
    run_tomtom,
)
import memewrap.fimo as fimo_module
from memewrap.fimo import NO_QVALUES_IN_TEXT_MODE

REPO_ROOT = Path(__file__).resolve().parents[1]

_REAL_RUN = subprocess.run
_REAL_POPEN = subprocess.Popen
_STUB = (
    "import sys\n"
    "sys.stdout.write(sys.argv[1]); sys.stdout.flush()\n"
    "sys.stderr.write(sys.argv[2]); sys.stderr.flush()\n"
    "sys.exit(int(sys.argv[3]))\n"
)

# What each tool "prints" on a good run. Real MEME tools write progress to
# stderr on success; none of it is the caller's business.
CHATTER = "Reading sequences.\nScoring motifs.\nDone.\n"
# A tool's complaint on failure. It names no input data, so anything sensitive
# in a failure message came from the wrapper, not from the tool.
COMPLAINT = "FATAL: alphabet mismatch in input.\n"

# Data a failure message must never carry: an environment secret and the
# content of the caller's FASTA (header and sequence of a human sample).
ENV_SECRET = "tok-AUDIT-9f3c1e7a"
FASTA_HEADER = "patient-0042 DOB=1970-01-01"
FASTA_SEQ = "GATTACAGATTACAGATTACAGATTACA"

STREME_TXT = (
    "MEME version 5.5.9\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
    "MOTIF 1-TGTCTCTC STREME-1\n"
)
TOMTOM_TSV = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\tOverlap\t"
    "Query_consensus\tTarget_consensus\tOrientation\n"
    "PLANTED1\tPLANTED1\t0\t3.05e-05\t3.05e-05\t6.1e-05\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
    "\n# Tomtom (Motif Comparison Tool): Version 5.5.9\n"
)
SEA_TSV = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
    "1\tmotifs.meme\tPLANTED1\tplanted\tTGTCTCTC\t180\t90.0\t3\t1.5\t60.0\t9.1\t"
    "1e-50\t-115.1\t2e-50\t-114.4\t2e-50\t-114.4\n"
)
AME_TSV = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
    "1\tmotifs.meme\tPLANTED1\tplanted\tTGTCTCTC\t4.4e-97\t8.7e-97\t1.7e-96\t1\t"
    "9.9\t200\t200\t2.1\t180\t90.0\t3\t1.5\n"
)
FIMO_TABLE = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\tp-value\t"
    "q-value\tmatched_sequence\n"
    "PLANTED1\tplanted\ts0\t5\t12\t+\t16\t1.47e-05\t0.0003\tTGTCTCTC\n"
)
FIMO_OC_TSV = (
    FIMO_TABLE + "\n# FIMO (Find Individual Motif Occurrences): Version 5.5.9\n"
)


@dataclass
class FakeMeme:
    """Stands in for every MEME binary at `subprocess.run`.

    `oc_files` are written into the `--oc`/`-oc` directory on a zero exit, as
    the real tool writes its outputs there; `stdout`/`stderr`/`returncode` are
    what the stub process emits through the wrapper's own pipes.
    """

    bindir: Path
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
        stub += [self.stdout, self.stderr, str(self.returncode)]
        return _REAL_RUN(stub, **kwargs)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    bindir = tmp_path / "meme_bin"
    bindir.mkdir()
    for tool in ("streme", "tomtom", "fimo", "sea", "ame"):
        exe = bindir / tool
        # Exits 99 if anything really runs it: a patch that did not bind fails loud.
        exe.write_text(f"#!/bin/sh\necho 'unpatched {tool} ran' >&2\nexit 99\n")
        exe.chmod(0o755)
    f = FakeMeme(bindir)
    monkeypatch.setattr(subprocess, "run", f.run)
    monkeypatch.setenv("MEMEWRAP_AUDIT_API_TOKEN", ENV_SECRET)
    return f


def _inputs(d: Path) -> tuple[Path, Path, Path, Path]:
    """primary FASTA, control FASTA, query motifs, target motifs under `d`."""
    d.mkdir(parents=True, exist_ok=True)
    fa = d / "primary.fa"
    fa.write_text(f">{FASTA_HEADER}\n{FASTA_SEQ}\n")
    ctl = d / "control.fa"
    ctl.write_text(">c1\nCCCCGGGGCCCCGGGG\n")
    q = d / "query.meme"
    q.write_text("MEME version 4\n\nMOTIF PLANTED1 planted\n")
    t = d / "motifs.meme"
    t.write_text("MEME version 4\n\nMOTIF PLANTED1 planted\n")
    return fa, ctl, q, t


@dataclass(frozen=True)
class Case:
    tool: str
    good: dict  # FakeMeme fields for a successful run
    call: Callable[[Path, Path], Path]  # (workdir, bindir) -> returned path
    expected: str  # what the returned path holds after a good run
    error: type[Exception]


def _streme(d, b):
    fa, ctl, _, _ = _inputs(d)
    return run_streme(fa, ctl, d / "out", meme_bin=b)


def _tomtom(d, b):
    _, _, q, t = _inputs(d)
    return run_tomtom(q, t, d / "out", meme_bin=b)


def _sea(d, b):
    fa, ctl, _, t = _inputs(d)
    return run_sea(fa, t, d / "out", control=ctl, meme_bin=b)


def _ame(d, b):
    fa, ctl, _, t = _inputs(d)
    return run_ame(fa, t, d / "out", control=ctl, meme_bin=b)


def _fimo_oc(d, b):
    fa, _, _, t = _inputs(d)
    return run_fimo(fa, t, d / "out" / "hits.tsv", meme_bin=b)


def _fimo_text(d, b):
    fa, _, _, t = _inputs(d)
    return run_fimo(fa, t, d / "out" / "hits.tsv", meme_bin=b, text=True)


CASES = {
    "streme": Case(
        "streme",
        {"oc_files": {"streme.txt": STREME_TXT}},
        _streme,
        STREME_TXT,
        StremeError,
    ),
    "tomtom": Case(
        "tomtom",
        {"oc_files": {"tomtom.tsv": TOMTOM_TSV}},
        _tomtom,
        TOMTOM_TSV,
        TomtomError,
    ),
    "sea": Case("sea", {"stdout": SEA_TSV}, _sea, SEA_TSV, SeaError),
    "ame": Case("ame", {"stdout": AME_TSV}, _ame, AME_TSV, AmeError),
    "fimo_oc": Case(
        "fimo", {"oc_files": {"fimo.tsv": FIMO_OC_TSV}}, _fimo_oc, FIMO_TABLE, FimoError
    ),
    "fimo_text": Case(
        "fimo", {"stdout": FIMO_TABLE}, _fimo_text, FIMO_TABLE, FimoError
    ),
}


def _configure(fake: FakeMeme, **fields) -> None:
    fake.stdout, fake.stderr, fake.returncode, fake.oc_files = "", "", 0, {}
    for k, v in fields.items():
        setattr(fake, k, v)


def _command_line(msg: str) -> str:
    m = re.search(r"^  command: (.*)$", msg, re.M)
    assert m is not None, f"no command line in:\n{msg}"
    return m.group(1)


# --------------------------------------------------------------------------
# Success: the returned table, and nothing on stdout, stderr, logging or warnings
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(CASES))
def test_a_successful_run_returns_its_table_and_says_nothing(
    name, tmp_path, fake, capfd, caplog
):
    """The tool's progress chatter goes to the wrapper's pipe and stops there.

    `capfd` reads this process's real fds 1 and 2, so a wrapper that stopped
    capturing the child's stderr (or printed it) fails here, and so does any
    `print`, log record or warning on the good path.
    """
    case = CASES[name]
    _configure(fake, stderr=CHATTER, **case.good)
    caplog.set_level("DEBUG")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = case.call(tmp_path / "w", fake.bindir)

    assert out.read_text() == case.expected  # positive control: the run worked
    assert fake.argvs[-1][0] == str(fake.bindir / case.tool)
    assert capfd.readouterr() == ("", "")
    assert caplog.records == []
    assert [str(w.message) for w in caught] == []


def test_the_parallel_scan_warns_once_per_call_at_the_callers_line(
    tmp_path, fake, monkeypatch, capfd
):
    """`run_fimo_parallel` is the one wrapper that speaks on success: the
    q-value column it returns is empty on every row. The warning is attributed
    to the CALLER (stacklevel=2), so a `-W error::UserWarning:mymodule` filter
    can target it, and it is the only thing said."""

    def popen(cmd, **kwargs):
        argv = list(cmd)
        out = FIMO_TABLE if Path(argv[-1]).name == "chunk_0.fa" else ""
        stub = [sys.executable, "-I", "-S", "-c", _STUB, out, CHATTER, "0"]
        return _REAL_POPEN(stub, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", popen)
    fa, _, _, t = _inputs(tmp_path / "w")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        merged = run_fimo_parallel(fa, t, tmp_path / "scan", meme_bin=fake.bindir)
        call_line = sys._getframe().f_lineno - 1
        run_fimo_parallel(fa, t, tmp_path / "scan", meme_bin=fake.bindir)

    assert merged.read_text() == FIMO_TABLE  # positive control
    assert [(w.category, str(w.message)) for w in caught] == [
        (UserWarning, NO_QVALUES_IN_TEXT_MODE)
    ] * 2
    where = (caught[0].filename, caught[0].lineno)
    # Never the line in memewrap that raises it (what stacklevel=1 would give).
    assert Path(where[0]).resolve() != Path(fimo_module.__file__).resolve()
    # Under mutmut a trampoline frame (site-packages/mutmut/...) sits between
    # this test and run_fimo_parallel, and stacklevel=2 then names that frame,
    # so the exact caller line is only observable when the trampoline is absent.
    if "mutmut" not in Path(where[0]).parts:
        assert where == (__file__, call_line)
    assert capfd.readouterr() == ("", "")

    # Negative control: the single-process default mode HAS q-values, and
    # says nothing.
    _configure(fake, oc_files={"fimo.tsv": FIMO_OC_TSV})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert run_fimo(fa, t, tmp_path / "one.tsv", meme_bin=fake.bindir).is_file()
    assert caught == []


def test_importing_the_package_configures_no_logging():
    """A library must not install handlers or levels on the caller's loggers.

    Run in a fresh interpreter, so no other test's logging state counts. The
    positive control is the same probe after `basicConfig()` and after a
    `memewrap.*` logger is created: both are seen, so the probe can see them.
    """
    probe = (
        "import logging\n"
        "{pre}"
        "import memewrap, memewrap.fimo, memewrap.sea, memewrap.ame\n"
        "import memewrap.streme, memewrap.tomtom, memewrap.tools, memewrap.motifdb\n"
        "root = logging.getLogger()\n"
        "names = sorted(n for n, lg in logging.root.manager.loggerDict.items()\n"
        "               if n.split('.')[0] == 'memewrap'\n"
        "               and isinstance(lg, logging.Logger))\n"
        "print(len(root.handlers), root.level, names)\n"
    )

    def run(pre: str) -> str:
        proc = _REAL_RUN(
            [sys.executable, "-c", probe.format(pre=pre)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stderr == ""
        return proc.stdout

    assert run("") == "0 30 []\n"
    control = "logging.basicConfig()\nlogging.getLogger('memewrap.probe')\n"
    assert run(control) == "1 30 ['memewrap.probe']\n"


# --------------------------------------------------------------------------
# Failure: the exception carries the context, and nothing else leaks
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(CASES))
def test_a_failure_says_exit_command_and_stderr_and_no_secret_or_sequence(
    name, tmp_path, fake, capfd, caplog
):
    """The exception is the whole report: exit status, the argv as sent, the
    tool's own complaint. It does not carry the environment (the child inherits
    it, the message must not) or the caller's sequence data, and nothing is
    printed or logged beside it."""
    case = CASES[name]
    _configure(fake, **case.good)
    assert case.call(tmp_path / "good", fake.bindir).read_text() == case.expected

    _configure(fake, stderr=CHATTER + COMPLAINT, returncode=1)
    caplog.set_level("DEBUG")
    with pytest.raises(case.error) as e:
        case.call(tmp_path / "bad", fake.bindir)

    msg = str(e.value)
    assert msg == (
        f"{case.tool} exited 1\n"
        f"  command: {' '.join(fake.argvs[-1])}\n"
        f"  stderr: {(CHATTER + COMPLAINT).strip()}"
    )
    for leaked in (ENV_SECRET, FASTA_HEADER, FASTA_SEQ):
        assert leaked not in msg
    capfd.readouterr()  # the good run's output is not this assertion's subject
    assert caplog.records == []


_NO_STDERR = (
    "the exit-0-but-no-output error drops the tool's stderr{and_cmd}, so the "
    "only account of why the tool wrote nothing is discarded"
)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            "streme",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="streme.py:171 " + _NO_STDERR.format(and_cmd=" and command"),
            ),
        ),
        pytest.param(
            "tomtom",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="tomtom.py:116 " + _NO_STDERR.format(and_cmd=" and command"),
            ),
        ),
        pytest.param(
            "fimo_oc",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="fimo.py:205 " + _NO_STDERR.format(and_cmd=""),
            ),
        ),
        "sea",
        "ame",
    ],
)
def test_a_zero_exit_without_output_carries_the_command_and_the_tools_stderr(
    name, tmp_path, fake
):
    """A tool that exits 0 and writes nothing has said why on stderr, if
    anywhere (`--text` in STREME's `extra`, for one). SEA and AME already
    carry the command and stderr on this path; they are the passing positive
    controls for the shape asserted on the other three."""
    case = CASES[name]
    _configure(fake, **case.good)
    assert case.call(tmp_path / "good", fake.bindir).read_text() == case.expected

    _configure(fake, stderr=CHATTER)  # exit 0, no table on stdout or in --oc
    with pytest.raises(case.error) as e:
        case.call(tmp_path / "bad", fake.bindir)

    first, _, rest = str(e.value).partition("\n")
    assert first.startswith(f"{case.tool} exited 0 but ")
    assert rest == (
        f"  command: {' '.join(fake.argvs[-1])}\n  stderr: {CHATTER.strip()}"
    )


_UNQUOTED = (
    "{where} renders the command as ' '.join(cmd): a path with a space reads "
    "as two arguments, so the logged command is not the one that ran"
)


@pytest.mark.parametrize(
    "name, where",
    [
        ("streme", "streme.py:163"),
        ("tomtom", "tomtom.py:111"),
        ("sea", "sea.py:226"),
        ("ame", "ame.py:152"),
        ("fimo_oc", "fimo.py:220"),
    ],
)
def test_the_command_in_a_failure_message_is_the_argv_that_ran(
    name, where, tmp_path, fake, request
):
    """`command:` is there to be re-run. Split as a shell would split it, it
    must give back the argv the wrapper handed to subprocess. The positive
    control is the same failure under a directory without a space."""
    request.applymarker(
        pytest.mark.xfail(
            strict=True, raises=AssertionError, reason=_UNQUOTED.format(where=where)
        )
    )
    case = CASES[name]
    _configure(fake, stderr=COMPLAINT, returncode=1)

    for d in (tmp_path / "plain", tmp_path / "my data"):
        with pytest.raises(case.error) as e:
            case.call(d, fake.bindir)
        assert shlex.split(_command_line(str(e.value))) == fake.argvs[-1], d.name


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "fimo.py:305 a failed chunk is reported as 'fimo_<i>.txt (rc=N)' only: "
        "no command, no input chunk path, no directory"
    ),
)
def test_a_failed_chunk_names_the_command_that_failed(tmp_path, fake, monkeypatch):
    """`run_fimo` reports `command: ...` on failure; a failed chunk of the
    parallel scan reports only its output file's basename, which neither
    locates the chunk's input nor lets the caller re-run it."""
    argvs: list[list[str]] = []
    fail = {"chunk_1.fa"}

    def popen(cmd, **kwargs):
        argv = list(cmd)
        argvs.append(argv)
        rc = "1" if Path(argv[-1]).name in fail else "0"
        stub = [sys.executable, "-I", "-S", "-c", _STUB, "", COMPLAINT, rc]
        return _REAL_POPEN(stub, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", popen)
    fa = tmp_path / "in.fa"
    fa.write_text("".join(f">s{i}\nACGTACGT\n" for i in range(4)))
    _, _, _, t = _inputs(tmp_path / "w")
    out = tmp_path / "scan"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(FimoError) as e:
            run_fimo_parallel(fa, t, out, meme_bin=fake.bindir)
        msg = str(e.value)
        assert f"(rc=1): {COMPLAINT.strip()}" in msg  # the part that is reported

        failed = next(a for a in argvs if a[-1] == str(out / "chunk_1.fa"))
        assert " ".join(failed) in msg

        fail.clear()  # positive control: the same scan with no failing chunk
        assert run_fimo_parallel(fa, t, out, meme_bin=fake.bindir).is_file()


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "tools.py:94 an existing but non-executable candidate is reported as "
        "'not found', without naming the file it rejected or why"
    ),
)
def test_a_rejected_non_executable_tool_is_named_not_reported_missing(
    tmp_path, monkeypatch
):
    """The failed-download case `find_tool` was written for (an HTML page saved
    as `streme`, mode 0644). The reader of 'not found (searched: DIR)' lists DIR,
    sees `streme` there, and goes looking for the wrong problem; the fix is a
    chmod, and the message never says so."""
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-on-path"))
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fix = (
        "Point at the install with the MEME_BIN environment variable or the "
        "meme_bin= argument, e.g. MEME_BIN=~/miniconda3/envs/meme-suite/bin"
    )
    # Positive control: a truly absent tool gets the 'not found' message.
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("streme", meme_bin=bindir)
    assert str(e.value) == (
        f"MEME-suite tool 'streme' not found (searched: {bindir}, PATH). {fix}"
    )

    cand = bindir / "streme"
    cand.write_text("<html>404</html>\n")
    cand.chmod(0o644)
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("streme", meme_bin=bindir)
    msg = str(e.value)
    assert str(cand) in msg
    assert "not executable" in msg

    cand.chmod(0o755)
    assert find_tool("streme", meme_bin=bindir) == cand
