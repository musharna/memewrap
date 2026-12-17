"""Concurrency and re-entrancy audit: parallel calls, shared output paths,
interrupted runs, and retries into a directory an earlier run used.

Every MEME binary is mocked at `subprocess.run` / `subprocess.Popen`; no test
here needs MEME installed. Where a fake answers through a process, it runs a
Python stub with the wrapper's own keyword arguments passed to the REAL
`subprocess.run`, so `capture_output=`, `stdout=fh` and `text=` keep their real
meaning (the pattern of tests/test_fimo.py and tests/test_tomtom.py).

## How a race is made deterministic

A wall-clock sleep cannot tell a slow host from a race that did not happen. The
racing fakes instead write their output and then wait on a `threading.Barrier`
(or a `multiprocessing` one) sized to the number of concurrent calls, so every
call has written before any call reads. Two calls that share an output path
then ALWAYS read the same file, whatever the scheduler does; two calls that do
not share one ALWAYS read their own. The barrier has a timeout, so a wrapper
that serialised its calls would fail the test rather than hang it.

## Bugs reproduced here (strict xfail; see each test's reason)

- match_count's default outdir is keyed on the target's PARENT directory, so
  targets sharing a directory share one tomtom.tsv: concurrent calls (threads or
  a multiprocessing.Pool) return each other's counts, and sequential calls
  overwrite each other's detail.
- run_fimo's --oc work directory is keyed on out_tsv's STEM, so two concurrent
  scans whose outputs differ only in suffix read each other's hits.
- run_fimo's --oc copy writes out_tsv in place, so a copy that fails part-way
  leaves a partial table at out_tsv.
- run_fimo_parallel neither reaps the chunk processes it launched nor closes
  their stdout files when a later launch fails or the wait is interrupted.
- run_streme interrupted mid-run leaves STREME's truncated streme.txt.
- run_sea / run_ame in --oc mode leave the table the failed binary wrote.

A third case found here, run_ame writing non-table --text stdout to ame.tsv
before refusing it, was fixed on main (2950673); its test stays as a plain
regression test.
"""

from __future__ import annotations

import errno
import multiprocessing
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from memewrap import fimo as fimo_module
from memewrap.ame import AmeError, run_ame
from memewrap.fimo import run_fimo, run_fimo_parallel
from memewrap.sea import SEA_DTYPES, SeaError, read_sea, run_sea
from memewrap.streme import StremeError, run_streme
from memewrap.tomtom import match_count
from memewrap.tools import MemeToolNotFound, find_tool

_REAL_RUN = subprocess.run
_REAL_POPEN = subprocess.Popen

# The stand-in for a MEME binary: prints the stdout and stderr it is handed and
# exits with the status it is handed.
_STUB = (
    "import sys; sys.stdout.write(sys.argv[1]); sys.stderr.write(sys.argv[2]); "
    "sys.exit(int(sys.argv[3]))"
)

# Long enough for a loaded CI runner to start every racing call; short enough
# that a wrapper which serialised its calls fails in seconds, not minutes.
BARRIER_TIMEOUT = 20

NO_QVALUES_WARNING = "ignore:fimo --text streams hits without computing q-values"


def _stub(stdout: str = "", stderr: str = "", rc: int = 0) -> list[str]:
    return [sys.executable, "-I", "-S", "-c", _STUB, stdout, stderr, str(rc)]


def _meme_bin(tmp_path: Path, *names: str) -> Path:
    """A directory of executables the real find_tool resolves via meme_bin=.
    Each exits 99 if it is ever run: a patch that did not bind fails loud."""
    bindir = tmp_path / "meme_bin"
    bindir.mkdir(parents=True, exist_ok=True)
    for name in names:
        exe = bindir / name
        exe.write_text(f"#!/bin/sh\necho 'stub {name} ran unpatched' >&2\nexit 99\n")
        exe.chmod(0o755)
    return bindir


def _fasta(path: Path, *names: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f">{n}\nCCCCTGTCTCTCGGGG\n" for n in names))
    return path


def _names(fasta: Path) -> list[str]:
    return [ln[1:].strip() for ln in fasta.read_text().splitlines() if ln[:1] == ">"]


def _motif_file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("MEME version 4\n")
    return path


def _in_threads(fn, args_list):
    """Call fn(*args) for each args at once, one thread each; results in order."""
    with ThreadPoolExecutor(max_workers=len(args_list)) as ex:
        return list(ex.map(lambda a: fn(*a), args_list))


# ==========================================================================
# TOMTOM: match_count's default output directory
# ==========================================================================

TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)


def _tt_table(*query_ids: str) -> str:
    """A tomtom.tsv in which each named query motif matches at q = 0.01."""
    rows = "".join(
        f"{q}\tT1\t0\t1e-06\t1e-04\t0.01\t8\tTGTCTCTC\tTGTCTCTC\t+\n" for q in query_ids
    )
    return TT_HEADER + rows + "\n# Tomtom (Motif Comparison Tool): Version 5.5.9\n"


class RacingTomtom:
    """`subprocess.run` for TOMTOM. Writes the table registered for the call's
    target (the last argv element) to <-oc>/tomtom.tsv, then waits until every
    racing call has written before letting any of them return."""

    def __init__(self, tables: dict[str, str], barrier):
        self.tables = tables
        self.barrier = barrier
        self.ocs: list[str] = []
        self._lock = threading.Lock()

    def run(self, cmd, **kwargs):
        argv = list(cmd)
        oc = Path(argv[argv.index("-oc") + 1])
        with self._lock:
            self.ocs.append(str(oc))
        oc.mkdir(exist_ok=True)
        (oc / "tomtom.tsv").write_text(self.tables[argv[-1]])
        self.barrier.wait()
        return _REAL_RUN(_stub(), **kwargs)


def _null_targets(tmp_path: Path, shared_dir: bool) -> tuple[Path, Path, Path]:
    """A query and two null targets: in ONE directory (nulls/null_0.meme,
    nulls/null_1.meme), or each in its own (nulls/null_0/streme.txt, ...)."""
    query = _motif_file(tmp_path / "q" / "observed.meme")
    if shared_dir:
        t0 = _motif_file(tmp_path / "nulls" / "null_0.meme")
        t1 = _motif_file(tmp_path / "nulls" / "null_1.meme")
    else:
        t0 = _motif_file(tmp_path / "nulls" / "null_0" / "streme.txt")
        t1 = _motif_file(tmp_path / "nulls" / "null_1" / "streme.txt")
    return query, t0, t1


@pytest.mark.xfail(
    strict=True,
    reason="match_count's default outdir is keyed on the target's parent dir, so "
    "concurrent calls on targets in one directory read each other's tomtom.tsv",
)
def test_concurrent_match_counts_against_targets_in_one_directory_stay_separate(
    tmp_path, monkeypatch
):
    """A permutation test runs the observed query against N null target sets.
    Parallelised over threads, each count must be its own target's.

    Bug: tomtom.py:191-192 names the directory `tomtom_vs_<target.parent.name>`,
    so nulls/null_0.meme and nulls/null_1.meme both run in q/tomtom_vs_nulls.
    Each call unlinks, TOMTOM writes, and the later writer's table is what both
    calls read: the counts come back [2, 2] or [1, 1], never [1, 2].
    """
    bindir = _meme_bin(tmp_path, "tomtom")

    # Positive control: targets in their own directories (STREME's layout).
    q, t0, t1 = _null_targets(tmp_path / "own", shared_dir=False)
    fake = RacingTomtom(
        {str(t0): _tt_table("Q1"), str(t1): _tt_table("Q1", "Q2")},
        threading.Barrier(2, timeout=BARRIER_TIMEOUT),
    )
    monkeypatch.setattr(subprocess, "run", fake.run)
    counts = _in_threads(lambda t: match_count(q, t, meme_bin=bindir), [(t0,), (t1,)])
    assert counts == [1, 2]
    assert sorted(fake.ocs) == [
        str(q.parent / "tomtom_vs_null_0"),
        str(q.parent / "tomtom_vs_null_1"),
    ]

    # The same comparison, null targets as files in one directory.
    q, t0, t1 = _null_targets(tmp_path / "shared", shared_dir=True)
    fake = RacingTomtom(
        {str(t0): _tt_table("Q1"), str(t1): _tt_table("Q1", "Q2")},
        threading.Barrier(2, timeout=BARRIER_TIMEOUT),
    )
    monkeypatch.setattr(subprocess, "run", fake.run)

    def count(target):
        return match_count(q, target, meme_bin=bindir)

    counts = _in_threads(count, [(t0,), (t1,)])
    assert counts == [1, 2], (
        f"counts {counts}: both comparisons ran in {sorted(set(fake.ocs))}"
    )


@pytest.mark.xfail(
    strict=True,
    reason="match_count's default outdir is keyed on the target's parent dir, so a "
    "second target in the same directory overwrites the first's tomtom.tsv",
)
def test_sequential_match_counts_keep_each_targets_table_on_disk(tmp_path, monkeypatch):
    """match_count's docstring: the default outdir is named for the target 'so
    repeated calls with one query and many targets do not overwrite each other'.

    Bug (tomtom.py:191-192): for targets nulls/null_0.meme and nulls/null_1.meme
    both calls write q/tomtom_vs_nulls/tomtom.tsv. The counts are right, since
    each is read before the next call; the null_0 detail on disk is gone.
    """
    bindir = _meme_bin(tmp_path, "tomtom")
    tables = {}

    def run(cmd, **kwargs):
        argv = list(cmd)
        oc = Path(argv[argv.index("-oc") + 1])
        oc.mkdir(exist_ok=True)
        (oc / "tomtom.tsv").write_text(tables[argv[-1]])
        return _REAL_RUN(_stub(), **kwargs)

    monkeypatch.setattr(subprocess, "run", run)

    for shared in (False, True):  # positive control first
        q, t0, t1 = _null_targets(tmp_path / str(shared), shared_dir=shared)
        tables[str(t0)] = _tt_table("Q1")
        tables[str(t1)] = _tt_table("Q1", "Q2")
        assert match_count(q, t0, meme_bin=bindir) == 1
        assert match_count(q, t1, meme_bin=bindir) == 2
        on_disk = sorted(p.read_text() for p in q.parent.glob("tomtom_vs_*/tomtom.tsv"))
        assert on_disk == sorted([_tt_table("Q1"), _tt_table("Q1", "Q2")]), (
            f"shared_dir={shared}: {len(on_disk)} table(s) on disk for 2 comparisons"
        )


# A multiprocessing.Pool's workers cannot be handed a Barrier as an argument;
# they inherit this one, and the patched subprocess.run, across fork.
_POOL_FAKE: RacingTomtom | None = None


def _pool_match_count(args):
    query, target, bindir = args
    return match_count(query, target, meme_bin=bindir)


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="needs the fork start method to inherit the patched subprocess.run",
)
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded")
@pytest.mark.xfail(
    strict=True,
    reason="match_count's default outdir is keyed on the target's parent dir, so "
    "Pool workers on targets in one directory read each other's tomtom.tsv",
)
def test_a_pool_of_match_counts_on_targets_in_one_directory_stays_separate(
    tmp_path, monkeypatch
):
    """The permutation test's realistic shape: `Pool.map(match_count, nulls)`.
    Same defect as the threaded test (tomtom.py:191-192), across processes."""
    global _POOL_FAKE
    ctx = multiprocessing.get_context("fork")
    bindir = _meme_bin(tmp_path, "tomtom")
    try:
        for shared in (False, True):  # positive control first
            q, t0, t1 = _null_targets(tmp_path / str(shared), shared_dir=shared)
            _POOL_FAKE = RacingTomtom(
                {str(t0): _tt_table("Q1"), str(t1): _tt_table("Q1", "Q2")},
                ctx.Barrier(2, timeout=BARRIER_TIMEOUT),
            )
            monkeypatch.setattr(subprocess, "run", _POOL_FAKE.run)
            with ctx.Pool(2) as pool:
                counts = pool.map(
                    _pool_match_count, [(q, t0, bindir), (q, t1, bindir)], chunksize=1
                )
            assert counts == [1, 2], f"shared_dir={shared}: counts {counts}"
    finally:
        _POOL_FAKE = None


# ==========================================================================
# FIMO: run_fimo
# ==========================================================================

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
FIMO_TRAILER = "\n# FIMO (Find Individual Motif Occurrences): Version 5.5.9\n"


def _fimo_rows(names, qvalue="0.00022") -> str:
    return "".join(
        f"PLANTED1\tplanted\t{n}\t5\t12\t+\t16\t1.47e-05\t{qvalue}\tTGTCTCTC\n"
        for n in names
    )


def _oc_table(fasta: Path) -> str:
    """What `fimo --oc` writes to fimo.tsv: one hit per sequence, then FIMO's
    provenance comments, which run_fimo strips."""
    return FIMO_HEADER + _fimo_rows(_names(fasta)) + FIMO_TRAILER


def _scan_result(fasta: Path) -> str:
    """What run_fimo leaves at out_tsv for `fasta` in --oc mode."""
    return FIMO_HEADER + _fimo_rows(_names(fasta))


class RacingFimo:
    """`subprocess.run` for run_fimo. Under --oc it writes the scanned FASTA's
    hits to <oc>/fimo.tsv; under --text the stub prints them. Either way every
    racing call has produced its output before any returns."""

    def __init__(self, parties: int):
        self.barrier = threading.Barrier(parties, timeout=BARRIER_TIMEOUT)

    def run(self, cmd, **kwargs):
        argv = list(cmd)
        fasta = Path(argv[-1])
        if "--oc" in argv:
            oc = Path(argv[argv.index("--oc") + 1])
            oc.mkdir(parents=True, exist_ok=True)
            (oc / "fimo.tsv").write_text(_oc_table(fasta))
            self.barrier.wait()
            return _REAL_RUN(_stub(), **kwargs)
        self.barrier.wait()
        text = FIMO_HEADER + _fimo_rows(_names(fasta), qvalue="")
        return _REAL_RUN(_stub(text), **kwargs)


@pytest.mark.xfail(
    strict=True,
    reason="run_fimo's --oc work dir is keyed on out_tsv's stem, so concurrent "
    "scans to hits.tsv and hits.txt in one directory read each other's hits",
)
def test_concurrent_oc_scans_into_one_directory_keep_their_own_hits(
    tmp_path, monkeypatch
):
    """Two scans run at once, each writing its own out_tsv in one directory.

    Bug: fimo.py:187 runs FIMO in `<parent>/.<out_tsv.stem>_fimo_oc`. For
    out/hits.tsv and out/hits.txt that is the same directory: the later FIMO
    overwrites fimo.tsv and both outputs receive its hits. The caller sees no
    error, and one sample's table holds the other sample's sequences.
    """
    bindir = _meme_bin(tmp_path, "fimo")
    db = _motif_file(tmp_path / "planted.meme")
    a = _fasta(tmp_path / "sample_a.fa", "a1", "a2")
    b = _fasta(tmp_path / "sample_b.fa", "b1")

    def scan(fasta, out):
        return run_fimo(fasta, db, out, meme_bin=bindir)

    for out_a, out_b in (
        ("ok/a.tsv", "ok/b.tsv"),  # positive control: distinct stems
        ("bug/hits.tsv", "bug/hits.txt"),
    ):
        monkeypatch.setattr(subprocess, "run", RacingFimo(2).run)
        pa, pb = _in_threads(scan, [(a, tmp_path / out_a), (b, tmp_path / out_b)])
        assert (pa, pb) == (tmp_path / out_a, tmp_path / out_b)
        assert pa.read_text() == _scan_result(a), f"{out_a} holds another scan's hits"
        assert pb.read_text() == _scan_result(b), f"{out_b} holds another scan's hits"


@pytest.mark.filterwarnings(NO_QVALUES_WARNING)
def test_concurrent_text_scans_into_one_directory_keep_their_own_hits(
    tmp_path, monkeypatch
):
    """--text mode streams into `.<out_tsv.name>.part`, keyed on the full name,
    so the same pair of outputs that collides under --oc does not collide here,
    and neither does a pair with distinct stems."""
    bindir = _meme_bin(tmp_path, "fimo")
    db = _motif_file(tmp_path / "planted.meme")
    a = _fasta(tmp_path / "sample_a.fa", "a1", "a2")
    b = _fasta(tmp_path / "sample_b.fa", "b1")

    def scan(fasta, out):
        return run_fimo(fasta, db, out, meme_bin=bindir, text=True)

    for out_a, out_b in (("t1/a.tsv", "t1/b.tsv"), ("t2/hits.tsv", "t2/hits.txt")):
        monkeypatch.setattr(subprocess, "run", RacingFimo(2).run)
        pa, pb = _in_threads(scan, [(a, tmp_path / out_a), (b, tmp_path / out_b)])
        assert pa.read_text() == FIMO_HEADER + _fimo_rows(["a1", "a2"], qvalue="")
        assert pb.read_text() == FIMO_HEADER + _fimo_rows(["b1"], qvalue="")
        # Nothing but the two tables: no .part file survives a zero exit.
        assert sorted(os.listdir(pa.parent)) == sorted([pa.name, pb.name])


class _FullDisk:
    """A writable file that fails with ENOSPC after `ok_writes` writes, as a
    copy onto a full disk does part-way through."""

    def __init__(self, fh, ok_writes: int | None):
        self.fh = fh
        self.ok_writes = ok_writes
        self.writes = 0

    def write(self, s):
        if self.ok_writes is not None and self.writes >= self.ok_writes:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        self.writes += 1
        return self.fh.write(s)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.fh.close()
        return False


@pytest.mark.xfail(
    strict=True,
    reason="run_fimo's --oc mode copies fimo.tsv straight into out_tsv, so a copy "
    "that fails part-way leaves a partial table there",
)
def test_an_oc_copy_that_fails_part_way_leaves_nothing_at_out_tsv(
    tmp_path, monkeypatch
):
    """run_fimo's docstring: 'A run that raises leaves nothing at out_tsv'.

    Bug: fimo.py:208-212 opens out_tsv itself for writing and copies line by
    line (--text mode, by contrast, writes beside it and renames). When the
    copy fails -- ENOSPC here, equally an interrupt -- out_tsv holds the header
    and whatever rows were written: a well-formed table with hits missing,
    which a resumed pipeline that skips existing outputs takes as the result.
    """
    bindir = _meme_bin(tmp_path, "fimo")
    db = _motif_file(tmp_path / "planted.meme")
    fasta = _fasta(tmp_path / "in.fa", "s1", "s2", "s3")
    out = tmp_path / "out" / "hits.tsv"
    monkeypatch.setattr(subprocess, "run", RacingFimo(1).run)

    opened: list[_FullDisk] = []
    ok_writes: list[int | None] = [None]

    # Every file run_fimo opens for writing is the copy's destination (under
    # --oc nothing else is), so the fault reaches a fix that copies to a
    # temporary name as well as the current in-place copy.
    def open_(file, mode="r", *args, **kwargs):
        # Stands in for open() itself: the caller's `with` closes the handle.
        fh = open(file, mode, *args, **kwargs)  # noqa: SIM115
        if "w" in mode:
            opened.append(_FullDisk(fh, ok_writes[0]))
            return opened[-1]
        return fh

    monkeypatch.setattr(fimo_module, "open", open_, raising=False)

    # Positive control: the copy goes through the patched open and completes.
    assert run_fimo(fasta, db, out, meme_bin=bindir) == out
    assert out.read_text() == _scan_result(fasta)
    assert [f.writes for f in opened] == [4]  # header + 3 rows

    ok_writes[0] = 2  # the disk fills after the header and one row
    with pytest.raises(OSError) as e:
        run_fimo(fasta, db, out, meme_bin=bindir)
    assert e.value.errno == errno.ENOSPC
    assert not out.exists(), f"a run that raised left out_tsv: {out.read_text()!r}"


@pytest.mark.filterwarnings(NO_QVALUES_WARNING)
def test_an_interrupted_text_scan_leaves_no_table_and_a_retry_succeeds(
    tmp_path, monkeypatch
):
    """Ctrl-C while `fimo --text` is streaming: the partial stdout must not be
    at out_tsv, the earlier run's table must not be either, and rerunning the
    same call must produce exactly the full table."""
    bindir = _meme_bin(tmp_path, "fimo")
    db = _motif_file(tmp_path / "planted.meme")
    fasta = _fasta(tmp_path / "in.fa", "s1", "s2")
    out = tmp_path / "out" / "hits.tsv"
    full = FIMO_HEADER + _fimo_rows(["s1", "s2"], qvalue="")
    interrupt = [False]

    def run(cmd, **kwargs):
        if interrupt[0]:
            kwargs["stdout"].write(FIMO_HEADER + _fimo_rows(["s1"], qvalue=""))
            raise KeyboardInterrupt
        return _REAL_RUN(_stub(full), **kwargs)

    monkeypatch.setattr(subprocess, "run", run)

    assert run_fimo(fasta, db, out, meme_bin=bindir, text=True).read_text() == full

    interrupt[0] = True
    with pytest.raises(KeyboardInterrupt):
        run_fimo(fasta, db, out, meme_bin=bindir, text=True)
    assert not out.exists(), f"an interrupted scan left out_tsv: {out.read_text()!r}"

    interrupt[0] = False
    assert run_fimo(fasta, db, out, meme_bin=bindir, text=True).read_text() == full
    assert sorted(os.listdir(out.parent)) == ["hits.tsv"]


# ==========================================================================
# FIMO: run_fimo_parallel
# ==========================================================================


class _Proc:
    """An in-memory child for run_fimo_parallel: records whether it was ever
    waited for (reaped) or killed. `communicate` writes the chunk's hits to the
    stdout file it was given, as `fimo --text` would."""

    def __init__(self, argv, stdout, interrupt=False):
        self.argv = argv
        self.stdout = stdout
        self.interrupt = interrupt
        self.returncode = None
        self.killed = False
        self.reaped = False
        self.communicated = 0

    def communicate(self, input=None, timeout=None):
        self.communicated += 1
        if self.interrupt:
            raise KeyboardInterrupt
        names = _names(Path(self.argv[-1]))
        self.stdout.write(FIMO_HEADER + _fimo_rows(names, qvalue=""))
        self.returncode, self.reaped = 0, True
        return None, ""

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = -9 if self.killed else 0
        self.reaped = True
        return self.returncode

    def kill(self):
        self.killed = True

    terminate = kill

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.wait()
        return False


class FakePopen:
    """`subprocess.Popen` for run_fimo_parallel, handing out `_Proc`s. Launch
    number `fail_at` raises EAGAIN, as fork does at the process limit; child
    number `interrupt_at` raises KeyboardInterrupt from communicate()."""

    def __init__(self, fail_at=None, interrupt_at=None):
        self.fail_at = fail_at
        self.interrupt_at = interrupt_at
        self.procs: list[_Proc] = []
        self.stdouts: list = []

    def popen(self, cmd, **kwargs):
        self.stdouts.append(kwargs["stdout"])
        if len(self.stdouts) - 1 == self.fail_at:
            raise BlockingIOError(errno.EAGAIN, os.strerror(errno.EAGAIN))
        proc = _Proc(
            list(cmd), kwargs["stdout"], interrupt=len(self.procs) == self.interrupt_at
        )
        self.procs.append(proc)
        return proc


def _parallel_inputs(tmp_path):
    db = _motif_file(tmp_path / "planted.meme")
    fasta = _fasta(tmp_path / "in.fa", "s0", "s1", "s2", "s3")
    return fasta, db, _meme_bin(tmp_path, "fimo")


def _merged(names_by_chunk) -> str:
    return FIMO_HEADER + "".join(
        _fimo_rows(names, qvalue="") for names in names_by_chunk
    )


@pytest.mark.filterwarnings(NO_QVALUES_WARNING)
@pytest.mark.xfail(
    strict=True,
    reason="run_fimo_parallel leaves already-launched FIMO chunks unreaped and "
    "their stdout files open when a later Popen raises",
)
def test_a_failed_chunk_launch_reaps_the_chunks_already_running(tmp_path, monkeypatch):
    """Bug: fimo.py:282-295 launches each chunk in a loop with no cleanup. When
    Popen for chunk 2 raises (EAGAIN at the process limit, EMFILE, ENOMEM),
    the exception propagates past chunks 0 and 1: they keep running
    unwaited -- the very thing the collection loop's comment says the source
    got wrong -- and the three stdout files stay open.
    """
    fasta, db, bindir = _parallel_inputs(tmp_path)

    # Positive control: every launch succeeds, every child is reaped, every
    # stdout file is closed, and the merge is exact.
    fake = FakePopen()
    monkeypatch.setattr(subprocess, "Popen", fake.popen)
    merged = run_fimo_parallel(fasta, db, tmp_path / "ok", meme_bin=bindir)
    assert merged.read_text() == _merged([["s0"], ["s1"], ["s2"], ["s3"]])
    assert [(p.communicated, p.reaped) for p in fake.procs] == [(1, True)] * 4
    assert [fh.closed for fh in fake.stdouts] == [True] * 4

    fake = FakePopen(fail_at=2)
    monkeypatch.setattr(subprocess, "Popen", fake.popen)
    with pytest.raises(BlockingIOError) as e:
        run_fimo_parallel(fasta, db, tmp_path / "bad", meme_bin=bindir)
    assert e.value.errno == errno.EAGAIN
    assert len(fake.procs) == 2
    assert [p.reaped for p in fake.procs] == [True, True], "launched chunks orphaned"
    assert [fh.closed for fh in fake.stdouts] == [True] * 3, "stdout files leaked"


@pytest.mark.filterwarnings(NO_QVALUES_WARNING)
@pytest.mark.xfail(
    strict=True,
    reason="run_fimo_parallel leaves the other FIMO chunks running and their "
    "stdout files open when waiting on one chunk is interrupted",
)
def test_an_interrupted_parallel_scan_reaps_every_chunk(tmp_path, monkeypatch):
    """Bug: fimo.py:299-301 waits for the chunks one at a time with no
    try/finally. Ctrl-C while waiting on chunk 0 propagates at once; chunks 1-3
    are never waited for (nor killed) and every stdout file stays open."""
    fasta, db, bindir = _parallel_inputs(tmp_path)

    # Positive control, as above.
    fake = FakePopen()
    monkeypatch.setattr(subprocess, "Popen", fake.popen)
    merged = run_fimo_parallel(fasta, db, tmp_path / "ok", meme_bin=bindir)
    assert merged.read_text() == _merged([["s0"], ["s1"], ["s2"], ["s3"]])

    fake = FakePopen(interrupt_at=0)
    monkeypatch.setattr(subprocess, "Popen", fake.popen)
    with pytest.raises(KeyboardInterrupt):
        run_fimo_parallel(fasta, db, tmp_path / "bad", meme_bin=bindir)
    assert len(fake.procs) == 4
    assert not (tmp_path / "bad" / "fimo.tsv").exists()
    assert [p.reaped for p in fake.procs[1:]] == [True] * 3, "chunks left running"
    assert [fh.closed for fh in fake.stdouts] == [True] * 4, "stdout files leaked"


def _stub_popen(cmd, **kwargs):
    """`subprocess.Popen` that starts a real child: a stub printing `fimo --text`
    hits for every sequence in the chunk. The wrapper's stdout=fh, stderr=PIPE
    and text=True reach the real Popen."""
    names = _names(Path(list(cmd)[-1]))
    text = FIMO_HEADER + _fimo_rows(names, qvalue="")
    return _REAL_POPEN(_stub(text), **kwargs)


@pytest.mark.filterwarnings(NO_QVALUES_WARNING)
def test_concurrent_parallel_scans_in_separate_outdirs_keep_their_own_hits(
    tmp_path, monkeypatch
):
    """Two run_fimo_parallel calls at once, real child processes writing real
    file descriptors: each merged table holds exactly its own FASTA's hits, in
    chunk order, under one header."""
    db = _motif_file(tmp_path / "planted.meme")
    bindir = _meme_bin(tmp_path, "fimo")
    a = _fasta(tmp_path / "a.fa", "a0", "a1", "a2", "a3", "a4")
    b = _fasta(tmp_path / "b.fa", "b0", "b1", "b2")
    monkeypatch.setattr(subprocess, "Popen", _stub_popen)

    def scan(fasta, outdir):
        return run_fimo_parallel(fasta, db, outdir, n_chunks=2, meme_bin=bindir)

    for _ in range(3):  # a fresh outdir, then a rerun into each
        ma, mb = _in_threads(scan, [(a, tmp_path / "oa"), (b, tmp_path / "ob")])
        assert ma.read_text() == _merged([["a0", "a2", "a4"], ["a1", "a3"]])
        assert mb.read_text() == _merged([["b0", "b2"], ["b1"]])


@pytest.mark.filterwarnings(NO_QVALUES_WARNING)
def test_a_rerun_with_fewer_chunks_merges_only_its_own_chunks(tmp_path, monkeypatch):
    """A first scan into `outdir` leaves chunk_0..3.fa and fimo_0..3.txt. A
    rerun into the same directory with 2 chunks must merge fimo_0 and fimo_1
    of THIS run only -- the earlier fimo_2/fimo_3 are still on disk, and a merge
    that picked up whatever fimo_*.txt it found would add their hits."""
    db = _motif_file(tmp_path / "planted.meme")
    bindir = _meme_bin(tmp_path, "fimo")
    first = _fasta(tmp_path / "first.fa", "f0", "f1", "f2", "f3")
    second = _fasta(tmp_path / "second.fa", "x0", "x1")
    outdir = tmp_path / "scan"
    monkeypatch.setattr(subprocess, "Popen", _stub_popen)

    merged = run_fimo_parallel(first, db, outdir, n_chunks=4, meme_bin=bindir)
    assert merged.read_text() == _merged([["f0"], ["f1"], ["f2"], ["f3"]])

    merged = run_fimo_parallel(second, db, outdir, n_chunks=4, meme_bin=bindir)
    assert merged.read_text() == _merged([["x0"], ["x1"]])
    # The leftovers this rerun had to ignore really are there.
    assert (outdir / "fimo_3.txt").read_text() == _merged([["f3"]])


# ==========================================================================
# STREME
# ==========================================================================


def _streme_txt(primary: Path) -> str:
    return f"MEME version 5.5.9\n\nMOTIF 1-{primary.stem} STREME-1\n"


@pytest.mark.xfail(
    strict=True,
    reason="run_streme interrupted after STREME truncated streme.txt leaves that "
    "0-byte streme.txt in outdir",
)
def test_an_interrupted_streme_run_leaves_no_streme_txt(tmp_path, monkeypatch):
    """run_streme's docstring: 'Once STREME is launched, a run that raises
    leaves no streme.txt in outdir'. Its own comment (streme.py:154-155) says
    STREME opens and truncates streme.txt before it fails on a bad sequence,
    and the non-zero-exit path removes it.

    Bug: streme.py:152 has no cleanup when subprocess.run itself raises.
    Ctrl-C during a minutes-long STREME run propagates KeyboardInterrupt and
    the truncated 0-byte streme.txt stays: a resumed pipeline that skips
    finished outputs finds it, and its parser reads "no motifs".
    """
    bindir = _meme_bin(tmp_path, "streme")
    p = _fasta(tmp_path / "p.fa", "p1")
    n = _fasta(tmp_path / "n.fa", "n1")
    outdir = tmp_path / "out"
    mode = ["ok"]

    def run(cmd, **kwargs):
        argv = list(cmd)
        out = Path(argv[argv.index("--oc") + 1]) / "streme.txt"
        if mode[0] == "ok":
            out.write_text(_streme_txt(p))
            return _REAL_RUN(_stub(), **kwargs)
        out.write_text("")  # STREME has opened and truncated its output
        if mode[0] == "interrupt":
            raise KeyboardInterrupt
        return _REAL_RUN(_stub("", "FATAL: bad sequence", 1), **kwargs)

    monkeypatch.setattr(subprocess, "run", run)

    # Positive controls: a run that completes returns its table, and a run that
    # exits non-zero after truncating leaves no streme.txt.
    assert run_streme(p, n, outdir, meme_bin=bindir).read_text() == _streme_txt(p)
    mode[0] = "fail"
    with pytest.raises(StremeError):
        run_streme(p, n, outdir, meme_bin=bindir)
    assert not (outdir / "streme.txt").exists()

    mode[0] = "interrupt"
    with pytest.raises(KeyboardInterrupt):
        run_streme(p, n, outdir, meme_bin=bindir)
    assert not (outdir / "streme.txt").exists(), (
        "an interrupted run left STREME's truncated streme.txt"
    )


def test_concurrent_streme_runs_in_separate_outdirs_return_their_own_motifs(
    tmp_path, monkeypatch
):
    """Two discoveries at once, each into its own outdir: each returns the
    streme.txt STREME wrote for ITS primary set, after both have written."""
    bindir = _meme_bin(tmp_path, "streme")
    n = _fasta(tmp_path / "n.fa", "n1")
    barrier = threading.Barrier(3, timeout=BARRIER_TIMEOUT)

    def run(cmd, **kwargs):
        argv = list(cmd)
        primary = Path(argv[argv.index("--p") + 1])
        oc = Path(argv[argv.index("--oc") + 1])
        (oc / "streme.txt").write_text(_streme_txt(primary))
        barrier.wait()
        return _REAL_RUN(_stub(), **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    primaries = [_fasta(tmp_path / f"p{i}.fa", f"s{i}") for i in range(3)]

    def discover(p):
        return run_streme(p, n, tmp_path / f"out_{p.stem}", meme_bin=bindir)

    outs = _in_threads(discover, [(p,) for p in primaries])
    assert outs == [tmp_path / f"out_p{i}" / "streme.txt" for i in range(3)]
    assert [o.read_text() for o in outs] == [_streme_txt(p) for p in primaries]


# ==========================================================================
# SEA / AME: what a failed run leaves for the retry
# ==========================================================================

SEA_HEADER = "\t".join(SEA_DTYPES) + "\n"
SEA_ROW = (
    "1\tdb.meme\tPLANTED1\tplanted\tTGTCTCTC\t180\t90.0\t2\t1.0\t90.0\t9.5\t"
    "1e-50\t-115.1\t2e-50\t-114.4\t2e-50\t-114.4\n"
)
SEA_TABLE = SEA_HEADER + SEA_ROW
TEMPLATE_FATAL = "FATAL: Template does not contain data section.\n"


@pytest.mark.xfail(
    strict=True,
    reason="run_sea --oc leaves the header-only sea.tsv SEA wrote before exiting 1, "
    "which read_sea reads as 'nothing enriched'",
)
def test_a_failed_oc_sea_run_leaves_no_table_for_a_retry_to_find(tmp_path, monkeypatch):
    """sea.py's own docstring: bioconda SEA 5.5.9 under --oc 'exits 1 ... and
    leaves a header-only sea.tsv behind -- which is indistinguishable from
    "nothing was enriched"'; run_sea's comment: a table 'must not outlive a
    failed one'.

    Bug: sea.py:185 removes the EARLIER run's sea.tsv before launching,
    but not the one this failed run wrote under --oc. A resumed pipeline that
    skips outdirs holding sea.tsv reads it as an empty, valid result.
    """
    bindir = _meme_bin(tmp_path, "sea")
    p = _fasta(tmp_path / "p.fa", "p1")
    db = _motif_file(tmp_path / "db.meme")
    out = tmp_path / "out"
    oc_table = [SEA_TABLE]

    def run(cmd, **kwargs):
        argv = list(cmd)
        if "--oc" in argv:
            (Path(argv[argv.index("--oc") + 1]) / "sea.tsv").write_text(oc_table[0])
            rc = 0 if oc_table[0] == SEA_TABLE else 1
            return _REAL_RUN(_stub("", "" if rc == 0 else TEMPLATE_FATAL, rc), **kwargs)
        return _REAL_RUN(_stub(SEA_TABLE), **kwargs)

    monkeypatch.setattr(subprocess, "run", run)

    # Positive controls: --oc on an intact install returns SEA's table; and the
    # header-only leftover really does read as an empty, valid result.
    tsv = run_sea(p, db, out, text=False, meme_bin=bindir)
    assert tsv.read_text() == SEA_TABLE
    (tmp_path / "header_only.tsv").write_text(SEA_HEADER)
    assert read_sea(tmp_path / "header_only.tsv").empty

    oc_table[0] = SEA_HEADER  # the broken-template build
    with pytest.raises(SeaError) as e:
        run_sea(p, db, out, text=False, meme_bin=bindir)
    assert str(e.value).startswith("sea exited 1\n")
    assert not tsv.exists(), f"a failed run left sea.tsv: {tsv.read_text()!r}"


AME_TABLE = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\n1\tdb.meme\tPLANTED1\tplanted\tTGTCTCTC\t1e-50\t1e-49\t1e-49\t9\n"
)


def _ame_fake(oc_table, stdout):
    """`subprocess.run` for AME. `oc_table[0]` is what --oc writes to ame.tsv
    (with exit 1 unless it is the full table); `stdout[0]` is what --text
    prints, with exit 0."""

    def run(cmd, **kwargs):
        argv = list(cmd)
        if "--oc" in argv:
            (Path(argv[argv.index("--oc") + 1]) / "ame.tsv").write_text(oc_table[0])
            rc = 0 if oc_table[0] == AME_TABLE else 1
            return _REAL_RUN(_stub("", "" if rc == 0 else TEMPLATE_FATAL, rc), **kwargs)
        return _REAL_RUN(_stub(stdout[0]), **kwargs)

    return run


@pytest.mark.xfail(
    strict=True,
    reason="run_ame --oc leaves the 0-byte ame.tsv AME wrote before exiting 1",
)
def test_a_failed_oc_ame_run_leaves_no_table_for_a_retry_to_find(tmp_path, monkeypatch):
    """tests/test_ame.py records bioconda AME 5.5.9 under --oc: 'a 0-byte
    ame.tsv, the template error, exit 1'.

    Bug: ame.py:130 removes an earlier run's ame.tsv before launching but
    not the one this failed run wrote, so the failure leaves ame.tsv behind
    for a resume-by-existence check to accept.
    """
    bindir = _meme_bin(tmp_path, "ame")
    s = _fasta(tmp_path / "s.fa", "s1")
    c = _fasta(tmp_path / "c.fa", "c1")
    db = _motif_file(tmp_path / "db.meme")
    out = tmp_path / "out"
    oc_table, stdout = [AME_TABLE], [AME_TABLE]
    monkeypatch.setattr(subprocess, "run", _ame_fake(oc_table, stdout))

    tsv = run_ame(s, db, out, control=c, text=False, meme_bin=bindir)
    assert tsv.read_text() == AME_TABLE  # positive control

    oc_table[0] = ""
    with pytest.raises(AmeError) as e:
        run_ame(s, db, out, control=c, text=False, meme_bin=bindir)
    assert str(e.value).startswith("ame exited 1\n")
    assert not tsv.exists(), f"a failed run left ame.tsv: {tsv.read_text()!r}"


def test_a_text_ame_run_that_prints_no_table_leaves_no_ame_tsv(tmp_path, monkeypatch):
    """AME exits 0 having printed something that is not a table -- its version,
    for `extra=["--version"]`. run_ame raises AmeError, correctly.

    run_ame once wrote stdout to ame.tsv first and checked it second, so the
    version string was left as ame.tsv. Seen to fail on that code (this was a
    strict xfail until main's 2950673 moved the check before the write at
    ame.py:155-160, as run_sea does at sea.py:229-233); it now guards the fix
    in the retry shape: a good run, then the failing one into the same outdir.
    """
    bindir = _meme_bin(tmp_path, "ame")
    s = _fasta(tmp_path / "s.fa", "s1")
    c = _fasta(tmp_path / "c.fa", "c1")
    db = _motif_file(tmp_path / "db.meme")
    out = tmp_path / "out"
    oc_table, stdout = [AME_TABLE], [AME_TABLE]
    monkeypatch.setattr(subprocess, "run", _ame_fake(oc_table, stdout))

    tsv = run_ame(s, db, out, control=c, meme_bin=bindir)
    assert tsv.read_text() == AME_TABLE  # positive control

    stdout[0] = "5.5.9\n"
    with pytest.raises(AmeError) as e:
        run_ame(s, db, out, control=c, extra=["--version"], meme_bin=bindir)
    assert str(e.value).startswith(
        f"ame exited 0 but produced no results table at {tsv}\n"
    )
    assert not tsv.exists(), f"a run that raised left ame.tsv: {tsv.read_text()!r}"


def test_concurrent_sea_and_ame_runs_in_separate_outdirs_keep_their_own_tables(
    tmp_path, monkeypatch
):
    """Four enrichment runs at once -- two SEA, two AME, text mode -- each into
    its own outdir; each table is the one its own call printed."""
    bindir = _meme_bin(tmp_path, "sea", "ame")
    db = _motif_file(tmp_path / "db.meme")
    c = _fasta(tmp_path / "c.fa", "c1")
    barrier = threading.Barrier(4, timeout=BARRIER_TIMEOUT)

    def table(tool, primary):
        if tool == "sea":
            return SEA_HEADER + SEA_ROW.replace("PLANTED1", f"M_{primary.stem}", 1)
        return AME_TABLE.replace("PLANTED1", f"M_{primary.stem}", 1)

    def run(cmd, **kwargs):
        argv = list(cmd)
        tool = Path(argv[0]).name
        primary = Path(argv[argv.index("--p") + 1] if tool == "sea" else argv[-2])
        barrier.wait()
        return _REAL_RUN(_stub(table(tool, primary)), **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    p1, p2 = _fasta(tmp_path / "p1.fa", "a"), _fasta(tmp_path / "p2.fa", "b")

    def go(tool, primary):
        outdir = tmp_path / f"{tool}_{primary.stem}"
        if tool == "sea":
            return run_sea(primary, db, outdir, control=c, meme_bin=bindir)
        return run_ame(primary, db, outdir, control=c, meme_bin=bindir)

    calls = [("sea", p1), ("sea", p2), ("ame", p1), ("ame", p2)]
    outs = _in_threads(go, calls)
    assert [o.read_text() for o in outs] == [table(t, p) for t, p in calls]


# ==========================================================================
# tools: nothing is cached across calls or threads
# ==========================================================================


def test_find_tool_resolves_afresh_on_every_call_and_in_every_thread(
    tmp_path, monkeypatch
):
    """A resolution cache keyed on the tool name would return the first
    MEME_BIN's binary after MEME_BIN changed, or one thread's meme_bin= to
    another thread. Neither may happen; and an install that is gone is
    reported gone, not remembered."""
    one = _meme_bin(tmp_path / "one", "fimo")
    two = _meme_bin(tmp_path / "two", "fimo")
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "no_PATH"))

    monkeypatch.setenv("MEME_BIN", str(one))
    assert find_tool("fimo") == one / "fimo"
    monkeypatch.setenv("MEME_BIN", str(two))
    assert find_tool("fimo") == two / "fimo"

    args = [("fimo", one), ("fimo", two)] * 8
    assert _in_threads(find_tool, args) == [Path(d) / "fimo" for _, d in args]

    monkeypatch.setenv("MEME_BIN", str(empty))
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("fimo")
    assert str(e.value) == (
        f"MEME-suite tool 'fimo' not found (searched: {empty}, PATH). "
        "Point at the install with the MEME_BIN environment variable or the "
        "meme_bin= argument, e.g. MEME_BIN=~/miniconda3/envs/meme-suite/bin"
    )
