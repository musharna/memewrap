"""Resource-leak audit: files, fds, child processes and files left on disk.

Every MEME binary is mocked at the subprocess boundary (`subprocess.run` /
`subprocess.Popen`), so nothing here needs MEME installed or starts a process.
What is real: every `open()` the wrappers make, every file they write, unlink or
rename, and the process's fd table.

The instrument, `leak_probe`, reports two things after the code under test
returns or raises:

* fds open now that were not open before, read from /proc/self/fd BEFORE a
  garbage collection -- a handle the code dropped but a traceback still holds;
* ResourceWarnings, including those a gc.collect() then provokes -- a handle
  freed by refcount or by the collector without being closed.

`test_the_probe_sees_a_handle_left_open` is the probe's own seen-to-fail
control. Every other test asserts `probe.leaks == []` on the path it covers,
beside the exact table or directory listing that path must leave.

Tests marked xfail(strict=True) reproduce a bug in the current code; each
reason names it in one line. They XPASS -- and so fail -- once it is fixed.
"""

from __future__ import annotations

import codecs
import errno
import gc
import io
import locale
import os
import subprocess
import warnings
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from memewrap.ame import AmeError, read_ame, run_ame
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
from memewrap.tomtom import TomtomError, read_tomtom, run_tomtom

_FD_DIR = Path("/proc/self/fd")

pytestmark = pytest.mark.skipif(
    not _FD_DIR.is_dir(), reason="fd accounting reads /proc/self/fd (Linux only)"
)


# --------------------------------------------------------------------------
# The instrument
# --------------------------------------------------------------------------


def _open_fds() -> dict[int, str]:
    """fd -> what it points at. The listdir's own fd is closed by the time it
    is read back, so readlink fails on it and it drops out of both snapshots."""
    out: dict[int, str] = {}
    for name in os.listdir(_FD_DIR):
        try:
            out[int(name)] = os.readlink(_FD_DIR / name)
        except OSError:
            continue
    return out


@dataclass
class LeakProbe:
    before: dict[int, str]
    new_fds: list[str] = field(default_factory=list)
    resource_warnings: list[str] = field(default_factory=list)

    @property
    def leaks(self) -> list[str]:
        return [f"fd -> {t}" for t in self.new_fds] + self.resource_warnings


@contextmanager
def leak_probe():
    gc.collect()
    probe = LeakProbe(before=_open_fds())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        try:
            yield probe
        finally:
            after = _open_fds()
            probe.new_fds = sorted(
                t for fd, t in after.items() if probe.before.get(fd) != t
            )
            gc.collect()
            probe.resource_warnings = [
                str(w.message)
                for w in caught
                if issubclass(w.category, ResourceWarning)
            ]


def test_the_probe_sees_a_handle_left_open(tmp_path):
    """Seen to fail: the probe reports a handle still referenced (by fd) and
    one dropped unclosed (by ResourceWarning). Positive control: a handle
    closed by `with` reports nothing."""
    p = tmp_path / "f.txt"
    p.write_text("x")

    with leak_probe() as held:
        fh = open(p)  # noqa: SIM115 -- the leak under test
    assert held.new_fds == [str(p)]
    fh.close()

    with leak_probe() as dropped:
        open(p).read()  # noqa: SIM115 -- the leak under test
    assert dropped.new_fds == []
    assert len(dropped.resource_warnings) == 1
    assert dropped.resource_warnings[0].startswith(
        f"unclosed file <_io.TextIOWrapper name='{p}'"
    )

    with leak_probe() as clean, open(p) as fh:
        assert fh.read() == "x"
    assert clean.leaks == []


# --------------------------------------------------------------------------
# Inputs and fakes
# --------------------------------------------------------------------------

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
FIMO_ROW = "PLANTED1\tplanted\ts1\t5\t12\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
FIMO_TRAILER = "\n# FIMO (Find Individual Motif Occurrences): Version 5.5.9\n"
STREME_TXT = "MEME version 5.5.9\n\nALPHABET= ACGT\n"
TOMTOM_TSV = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\tOverlap\t"
    "Query_consensus\tTarget_consensus\tOrientation\n"
    "PLANTED1\tPLANTED1\t0\t3.05e-05\t3.05e-05\t6.1e-05\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
)
SEA_TSV = "\t".join(SEA_DTYPES) + "\n"
AME_TSV = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\n"
)
TOOLS = ("streme", "tomtom", "fimo", "sea", "ame")


@dataclass
class FakeRun:
    """`subprocess.run` for every single-process wrapper. Records each call;
    writes `writes` into the `--oc`/`-oc` directory, as the binary would; sends
    `stdout` to a file passed as stdout= (fimo --text) or returns it when
    captured; then raises `raises`, or returns a CompletedProcess."""

    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    writes: dict[str, str | bytes] = field(default_factory=dict)
    raises: BaseException | None = None
    argvs: list[list[str]] = field(default_factory=list)

    def __call__(self, cmd, **kwargs):
        argv = [str(a) for a in cmd]
        self.argvs.append(argv)
        oc = next(
            (argv[i + 1] for i, a in enumerate(argv[:-1]) if a in ("--oc", "-oc")),
            None,
        )
        if oc is not None and self.writes:
            Path(oc).mkdir(parents=True, exist_ok=True)
            for name, content in self.writes.items():
                target = Path(oc) / name
                if isinstance(content, bytes):
                    target.write_bytes(content)
                else:
                    target.write_text(content)
        out = kwargs.get("stdout")
        captured = kwargs.get("capture_output", False)
        if hasattr(out, "fileno"):
            os.write(out.fileno(), self.stdout.encode())
        if self.raises is not None:
            raise self.raises
        return subprocess.CompletedProcess(
            argv,
            self.returncode,
            self.stdout if captured or out is subprocess.PIPE else None,
            self.stderr
            if captured or kwargs.get("stderr") is subprocess.PIPE
            else None,
        )


@pytest.fixture
def bindir(tmp_path, monkeypatch):
    """Executables find_tool resolves; each exits 99 if anything ever runs it."""
    d = tmp_path / "meme_bin"
    d.mkdir()
    for name in TOOLS:
        exe = d / name
        exe.write_text(f"#!/bin/sh\necho 'unpatched {name} ran' >&2\nexit 99\n")
        exe.chmod(0o755)
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty_PATH"))
    return d


@pytest.fixture
def inputs(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    fa = d / "primary.fa"
    fa.write_text(">s1\nCCCCTGTCTCTCGGGG\n>s2\nAAAAAAAAAAAAAAAA\n>s3\nTGTCTCTCAAAA\n")
    ctrl = d / "control.fa"
    ctrl.write_text(">c1\nGGGGGGGGGGGGGGGG\n")
    db = d / "planted.meme"
    db.write_text("MEME version 4\n\nALPHABET= ACGT\n\nMOTIF PLANTED1 planted\n")
    return fa, ctrl, db


def _patch_run(monkeypatch, fake: FakeRun) -> FakeRun:
    monkeypatch.setattr("subprocess.run", fake)
    return fake


# --------------------------------------------------------------------------
# Single-process wrappers: success, non-zero exit, launch failure
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    tool: str
    error: type[Exception]
    call: Callable[[tuple[Path, Path, Path], Path, Path], Path]
    ok: dict  # FakeRun fields for a successful run
    table: str  # what the returned path holds after it
    listing: list[str]  # the output directory after it
    failing_output: dict  # what the binary leaves behind as it fails


CASES = {
    "streme": Case(
        "streme",
        StremeError,
        lambda i, b, out: run_streme(i[0], i[1], out, meme_bin=b),
        {"writes": {"streme.txt": STREME_TXT}},
        STREME_TXT,
        ["streme.txt"],
        # STREME 5.5.9 truncates streme.txt to 0 bytes before a fatal error.
        {"writes": {"streme.txt": ""}},
    ),
    "tomtom": Case(
        "tomtom",
        TomtomError,
        lambda i, b, out: run_tomtom(i[2], i[2], out, meme_bin=b),
        {"writes": {"tomtom.tsv": TOMTOM_TSV}},
        TOMTOM_TSV,
        ["tomtom.tsv"],
        {},
    ),
    "sea": Case(
        "sea",
        SeaError,
        lambda i, b, out: run_sea(i[0], i[2], out, control=i[1], meme_bin=b),
        {"stdout": SEA_TSV},
        SEA_TSV,
        ["sea.tsv"],
        {"stdout": SEA_TSV},
    ),
    "ame": Case(
        "ame",
        AmeError,
        lambda i, b, out: run_ame(i[0], i[2], out, control=i[1], meme_bin=b),
        {"stdout": AME_TSV},
        AME_TSV,
        ["ame.tsv"],
        {"stdout": AME_TSV},
    ),
    "fimo-oc": Case(
        "fimo",
        FimoError,
        lambda i, b, out: run_fimo(i[0], i[2], out / "hits.tsv", meme_bin=b),
        {"writes": {"fimo.tsv": FIMO_HEADER + FIMO_ROW + FIMO_TRAILER}},
        FIMO_HEADER + FIMO_ROW,
        # FIMO's own --oc directory is kept by design (test_fimo pins it).
        [".hits_fimo_oc", "hits.tsv"],
        {},
    ),
    "fimo-text": Case(
        "fimo",
        FimoError,
        lambda i, b, out: run_fimo(i[0], i[2], out / "hits.tsv", text=True, meme_bin=b),
        {"stdout": FIMO_HEADER + FIMO_ROW},
        FIMO_HEADER + FIMO_ROW,
        ["hits.tsv"],
        # FIMO streamed its header, then died.
        {"stdout": FIMO_HEADER},
    ),
}


def _good_run(case: Case, monkeypatch, inputs, bindir, out: Path) -> FakeRun:
    """The positive control each test starts from: a zero exit holds no fd and
    leaves exactly the table and the listing the case names."""
    fake = _patch_run(monkeypatch, FakeRun(**case.ok))
    with leak_probe() as probe:
        got = case.call(inputs, bindir, out)
    assert probe.leaks == []
    assert got.read_text() == case.table
    assert sorted(os.listdir(out)) == case.listing
    assert fake.argvs[0][0] == str(bindir / case.tool)
    return fake


@pytest.mark.parametrize("name", list(CASES))
def test_a_zero_exit_holds_no_fd_and_leaves_only_its_table(
    name, monkeypatch, inputs, bindir, tmp_path
):
    _good_run(CASES[name], monkeypatch, inputs, bindir, tmp_path / "out")
    # And a second run into the same directory replaces, never accumulates.
    _good_run(CASES[name], monkeypatch, inputs, bindir, tmp_path / "out")


@pytest.mark.parametrize("name", list(CASES))
def test_a_nonzero_exit_holds_no_fd_and_leaves_no_table(
    name, monkeypatch, inputs, bindir, tmp_path
):
    case = CASES[name]
    _good_run(case, monkeypatch, inputs, bindir, tmp_path / "ok")

    out = tmp_path / "failed"
    _patch_run(
        monkeypatch,
        FakeRun(returncode=1, stderr="FATAL: planted\n", **case.failing_output),
    )
    with leak_probe() as probe, pytest.raises(case.error) as e:
        case.call(inputs, bindir, out)
    assert str(e.value).splitlines()[0] == f"{case.tool} exited 1"
    assert str(e.value).splitlines()[-1] == "  stderr: FATAL: planted"
    assert probe.leaks == []
    assert sorted(os.listdir(out)) == []


# subprocess.run raising rather than returning: the binary is an executable
# file the kernel cannot run (a truncated download, a conda wrapper without a
# shebang -- find_tool checks only the execute bit), or the user interrupts a
# minutes-long scan. subprocess.run has already killed and reaped the child.
LAUNCH_FAILURES = {
    "ENOEXEC": lambda: OSError(errno.ENOEXEC, "Exec format error"),
    "KeyboardInterrupt": KeyboardInterrupt,
}

_PART_LEFT = (
    "run_fimo(text=True) leaves .<out_tsv>.part on disk when subprocess.run "
    "raises (fimo.py:176-183 has no cleanup outside the returncode branch)"
)


@pytest.mark.parametrize("exc", list(LAUNCH_FAILURES))
@pytest.mark.parametrize(
    "name",
    [
        pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=_PART_LEFT))
        if n == "fimo-text"
        else n
        for n in CASES
    ],
)
def test_a_raising_subprocess_holds_no_fd_and_leaves_no_file(
    name, exc, monkeypatch, inputs, bindir, tmp_path
):
    case = CASES[name]
    _good_run(case, monkeypatch, inputs, bindir, tmp_path / "ok")

    out = tmp_path / "failed"
    raised = LAUNCH_FAILURES[exc]()
    fake = _patch_run(
        monkeypatch,
        FakeRun(raises=raised, stdout=case.failing_output.get("stdout", "")),
    )
    with leak_probe() as probe, pytest.raises(type(raised)) as e:
        case.call(inputs, bindir, out)
    assert e.value is raised
    assert len(fake.argvs) == 1
    assert probe.leaks == []
    assert sorted(os.listdir(out)) == []


# --------------------------------------------------------------------------
# run_fimo --oc: copying fimo.tsv into out_tsv
# --------------------------------------------------------------------------

_UTF8 = codecs.lookup(locale.getpreferredencoding(False)).name == "utf-8"


@pytest.mark.skipif(not _UTF8, reason="the undecodable byte is undecodable in UTF-8")
@pytest.mark.xfail(
    strict=True,
    reason=(
        "run_fimo --oc leaves a truncated out_tsv when fimo.tsv holds a byte the "
        "locale cannot decode (fimo.py:207-211 writes out_tsv while reading)"
    ),
)
def test_an_undecodable_fimo_tsv_leaves_no_partial_table(
    monkeypatch, inputs, bindir, tmp_path
):
    """FIMO copies FASTA names into fimo.tsv byte for byte; a Latin-1 'é'
    (0xE9) in a sequence name is not UTF-8. Whatever run_fimo does with it --
    decode it, or raise -- out_tsv must not be left holding the rows before it,
    which reads as a scan that found fewer hits. No fd may outlive the call."""
    # Positive control: the same scan with an ASCII name.
    _good_run(CASES["fimo-oc"], monkeypatch, inputs, bindir, tmp_path / "ok")

    bad_row = FIMO_ROW.replace("\ts1\t", "\tgene_\xe9\t").encode("latin-1")
    table = FIMO_HEADER.encode() + FIMO_ROW.encode() + bad_row
    _patch_run(monkeypatch, FakeRun(writes={"fimo.tsv": table + FIMO_TRAILER.encode()}))
    out = tmp_path / "scan" / "hits.tsv"
    with leak_probe() as probe:
        try:
            run_fimo(inputs[0], inputs[2], out, meme_bin=bindir)
        except (UnicodeDecodeError, FimoError):
            raised = True
        else:
            raised = False
    assert probe.leaks == []
    if raised:
        assert sorted(os.listdir(out.parent)) == [".hits_fimo_oc"]
    else:
        assert len(out.read_bytes().splitlines()) == 3


# --------------------------------------------------------------------------
# run_fimo_parallel: one open file and one child per chunk
# --------------------------------------------------------------------------


class FakeProc:
    """A launched `fimo --text` chunk. It writes its hits through the fd it
    was handed, as a child does, and is reaped once wait() or communicate()
    has returned."""

    def __init__(self, argv, kwargs, stdout, stderr, rc, interrupt):
        self.args = argv
        self.stdin = self.stdout = None
        self.stderr = io.StringIO(stderr)
        self._stderr, self._rc, self._interrupt = stderr, rc, interrupt
        self.returncode = None
        self.killed = False
        os.write(kwargs["stdout"].fileno(), stdout.encode())

    @property
    def reaped(self) -> bool:
        return self.returncode is not None

    def communicate(self, input=None, timeout=None):
        if self._interrupt:
            self._interrupt = False
            raise KeyboardInterrupt
        self.wait()
        return None, self._stderr

    def wait(self, timeout=None):
        self.returncode = -9 if self.killed else self._rc
        return self.returncode

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed = True

    terminate = kill

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stderr.close()
        self.wait()


@dataclass
class FakePopen:
    """`subprocess.Popen` for run_fimo_parallel. `launch_error` is raised by
    the launch numbered `launch_error_at`; `interrupt_at` names the launch
    whose communicate() is interrupted; `fail` maps a chunk name to (stderr,
    rc)."""

    launch_error: BaseException | None = None
    launch_error_at: int = -1
    interrupt_at: int = -1
    fail: dict[str, tuple[str, int]] = field(default_factory=dict)
    launched: list[FakeProc] = field(default_factory=list)
    attempts: int = 0

    def __call__(self, cmd, **kwargs):
        n = self.attempts
        self.attempts += 1
        if n == self.launch_error_at:
            raise self.launch_error
        argv = [str(a) for a in cmd]
        chunk = Path(argv[-1])
        stderr, rc = self.fail.get(chunk.name, ("", 0))
        hits = [
            FIMO_ROW.replace("\ts1\t", f"\t{line[1:]}\t")
            for line in chunk.read_text().splitlines()
            if line.startswith(">")
        ]
        stdout = "" if rc else FIMO_HEADER + "".join(hits)
        proc = FakeProc(argv, kwargs, stdout, stderr, rc, n == self.interrupt_at)
        self.launched.append(proc)
        return proc


def _parallel(monkeypatch, inputs, bindir, out, fake: FakePopen, n_chunks=3):
    monkeypatch.setattr("subprocess.Popen", fake)
    with pytest.warns(UserWarning, match="^fimo --text streams hits"):
        return run_fimo_parallel(
            inputs[0], inputs[2], out, n_chunks=n_chunks, meme_bin=bindir
        )


PARALLEL_LISTING = [
    "chunk_0.fa",
    "chunk_1.fa",
    "chunk_2.fa",
    "fimo.tsv",
    "fimo_0.txt",
    "fimo_1.txt",
    "fimo_2.txt",
]


def _good_parallel(monkeypatch, inputs, bindir, out):
    fake = FakePopen()
    with leak_probe() as probe:
        merged = _parallel(monkeypatch, inputs, bindir, out, fake)
    assert probe.leaks == []
    assert [p.reaped for p in fake.launched] == [True, True, True]
    assert merged == out / "fimo.tsv"
    assert merged.read_text() == FIMO_HEADER + "".join(
        FIMO_ROW.replace("\ts1\t", f"\t{s}\t") for s in ("s1", "s2", "s3")
    )
    assert sorted(os.listdir(out)) == PARALLEL_LISTING


def test_parallel_success_and_chunk_failure_close_every_file_and_reap_every_child(
    monkeypatch, inputs, bindir, tmp_path
):
    """The paths that work today: three chunks succeed, and one of three exits
    non-zero. Either way every fimo_<i>.txt handle is closed and every child
    reaped, and a failed scan leaves no fimo.tsv."""
    _good_parallel(monkeypatch, inputs, bindir, tmp_path / "ok")

    out = tmp_path / "failed"
    fake = FakePopen(fail={"chunk_1.fa": ("FATAL: planted\n", 1)})
    with leak_probe() as probe, pytest.raises(FimoError) as e:
        _parallel(monkeypatch, inputs, bindir, out, fake)
    assert str(e.value) == "FIMO chunk(s) failed:\n  fimo_1.txt (rc=1): FATAL: planted"
    assert probe.leaks == []
    assert [p.reaped for p in fake.launched] == [True, True, True]
    assert "fimo.tsv" not in os.listdir(out)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "run_fimo_parallel leaks the open fimo_<i>.txt handles and leaves "
        "launched children unreaped when a later Popen raises (fimo.py:280-294)"
    ),
)
@pytest.mark.parametrize(
    ("at", "err"),
    [
        (0, lambda: OSError(errno.ENOEXEC, "Exec format error")),
        (2, lambda: BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")),
    ],
    ids=["first-launch-ENOEXEC", "third-launch-EAGAIN"],
)
def test_a_failed_launch_closes_every_chunk_file_and_reaps_launched_children(
    at, err, monkeypatch, inputs, bindir, tmp_path
):
    """A launch can fail on the first chunk (an executable the kernel cannot
    run) or part-way (fork hits RLIMIT_NPROC with many chunks). The handle
    opened for that chunk, and those of chunks already launched, must be
    closed, and the children already started must not be left running."""
    _good_parallel(monkeypatch, inputs, bindir, tmp_path / "ok")

    raised = err()
    fake = FakePopen(launch_error=raised, launch_error_at=at)
    with leak_probe() as probe, pytest.raises(type(raised)) as e:
        _parallel(monkeypatch, inputs, bindir, tmp_path / "failed", fake)
    assert e.value is raised
    assert fake.attempts == at + 1
    assert len(fake.launched) == at
    assert probe.leaks == []
    assert [p.reaped for p in fake.launched] == [True] * at


@pytest.mark.xfail(
    strict=True,
    reason=(
        "run_fimo_parallel leaks every fimo_<i>.txt handle and leaves later "
        "children unreaped when communicate() is interrupted (fimo.py:298-300)"
    ),
)
def test_an_interrupted_collection_closes_every_chunk_file_and_reaps_every_child(
    monkeypatch, inputs, bindir, tmp_path
):
    """Ctrl-C while the first chunk is being waited on: the interrupt must
    propagate, and must not leave three open files and two running scans."""
    _good_parallel(monkeypatch, inputs, bindir, tmp_path / "ok")

    fake = FakePopen(interrupt_at=0)
    with leak_probe() as probe, pytest.raises(KeyboardInterrupt):
        _parallel(monkeypatch, inputs, bindir, tmp_path / "failed", fake)
    assert len(fake.launched) == 3
    assert probe.leaks == []
    assert [p.reaped for p in fake.launched] == [True, True, True]


# --------------------------------------------------------------------------
# run_ame / run_sea: what a zero exit with no table leaves behind
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "run_ame writes AME's stdout to ame.tsv before checking it is a table, "
        "so a zero exit without one raises AmeError and leaves that file "
        "(ame.py:155-162)"
    ),
)
def test_a_zero_exit_without_a_table_leaves_no_file_in_outdir(
    monkeypatch, inputs, bindir, tmp_path
):
    """Positive control: run_sea, handed the same not-a-table stdout, raises
    and leaves nothing -- its comment names this exact shape, a header behind
    a blank line, which pandas still parses as a table. run_ame must do the
    same. Both start from a good run into the same directory."""
    stray = "\n" + AME_TSV

    for case, other in ((CASES["sea"], "\n" + SEA_TSV), (CASES["ame"], stray)):
        out = tmp_path / case.tool
        _good_run(case, monkeypatch, inputs, bindir, out)
        _patch_run(monkeypatch, FakeRun(stdout=other))
        with leak_probe() as probe, pytest.raises(case.error) as e:
            case.call(inputs, bindir, out)
        assert str(e.value).splitlines()[0] == (
            f"{case.tool} exited 0 but produced no results table at "
            f"{out / f'{case.tool}.tsv'}"
        )
        assert probe.leaks == []
        assert sorted(os.listdir(out)) == [], f"{case.tool} left a file"


def test_the_file_run_ame_leaves_parses_as_an_empty_result(tmp_path):
    """Why the leftover matters: the stdout run_ame keeps after raising reads
    back through read_ame as a well-formed table with no rows -- "no motif was
    enriched" -- where a missing file would raise. The well-formed file is the
    positive control; the stray one parses identically."""
    good, stray = tmp_path / "good.tsv", tmp_path / "stray.tsv"
    good.write_text(AME_TSV)
    stray.write_text("\n" + AME_TSV)
    assert list(read_ame(stray).columns) == list(read_ame(good).columns)
    assert len(read_ame(stray)) == len(read_ame(good)) == 0


# --------------------------------------------------------------------------
# Readers: every handle closed on success and on every parse error
# --------------------------------------------------------------------------


def test_readers_and_splitters_close_their_files_on_success_and_on_error(tmp_path):
    good_db = tmp_path / "db.meme"
    good_db.write_text("MEME version 4\n\nMOTIF A x\nMOTIF B y\n")
    junk = tmp_path / "junk.tsv"
    junk.write_text("a\tb\n1\t2\n")
    empty = tmp_path / "empty.tsv"
    empty.write_text("")
    tt, sea = tmp_path / "tomtom.tsv", tmp_path / "sea.tsv"
    tt.write_text(TOMTOM_TSV + "\n# Tomtom 5.5.9\n")
    sea.write_text(SEA_TSV + "\n# SEA 5.5.9\n")
    fimo = tmp_path / "fimo.tsv"
    fimo.write_text(FIMO_HEADER + FIMO_ROW)
    fa = tmp_path / "in.fa"
    fa.write_text(">a\nAC\n>b\nGT\n>c\nTT\n")

    with leak_probe() as probe:
        assert verify_meme_db(good_db) == MotifDb(good_db, 2, "4", True)
        assert verify_meme_db(tmp_path) == MotifDb(tmp_path, 0, None, False)
        assert read_tomtom(tt)["Query_ID"].tolist() == ["PLANTED1"]
        assert list(read_sea(sea).columns) == list(SEA_DTYPES)
        assert build_feature_matrix(fimo, ["s1", "s9"], ["PLANTED1"]).tolist() == [
            [16.0],
            [0.0],
        ]
        assert build_feature_matrix(empty, ["s1"], ["PLANTED1"]).tolist() == [[0.0]]
        assert merge_fimo_tsvs([empty, fimo, fimo], tmp_path / "m.tsv").read_text() == (
            FIMO_HEADER + FIMO_ROW + FIMO_ROW
        )
        assert split_fasta(fa, tmp_path / "ch", 2) == [
            tmp_path / "ch" / "chunk_0.fa",
            tmp_path / "ch" / "chunk_1.fa",
        ]
    assert probe.leaks == []

    with leak_probe() as probe:
        with pytest.raises(ValueError, match="is not a SEA results table"):
            read_sea(junk)
        with pytest.raises(ValueError, match=r"^Usecols do not match columns"):
            build_feature_matrix(junk, ["s1"], ["PLANTED1"])
        absent = tmp_path / "absent.tsv"
        with pytest.raises(FileNotFoundError) as e:
            merge_fimo_tsvs([fimo, absent], tmp_path / "m2.tsv")
        assert e.value.filename == str(absent)
        with pytest.raises(ValueError) as e:
            split_fasta(empty, tmp_path / "ch2", 2)
        assert str(e.value) == f"no FASTA records in {empty}"
    assert probe.leaks == []
    # merge_fimo_tsvs reads every part before opening `merged`, so a missing
    # part leaves no half-written merged table behind.
    assert not (tmp_path / "m2.tsv").exists()
