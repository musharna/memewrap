"""Audit: idempotency, reruns, resuming after a crash, and retry to exhaustion.

Every wrapper here writes into a directory or path the caller reuses: a
permutation test reruns TOMTOM into one outdir, a pipeline retries a failed
SEA, a notebook reruns a FIMO scan after Ctrl-C. So each test below runs a
wrapper more than once against the same paths and asserts what the SECOND run
leaves on disk and returns, not only what one run does.

MEME is mocked at the subprocess boundary throughout (subprocess.run, or
subprocess.Popen for run_fimo_parallel); nothing here needs the binaries, and
there is no network code in the package to mock. find_tool still resolves a real
executable file in a per-test bin dir, so the argv[0] the wrapper sends is the
path find_tool really returned. Each stub exits 97 with a message if it is ever
run, which would mean the patch stopped binding.

Strict xfails are defects found by this audit, one per test, each with a
positive control that runs first in the same test. The source is not changed
here (other branches are editing every module); each xfail flips to XPASS --
and so fails the suite -- when its bug is fixed, so the marker must be removed
with the fix.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from conftest import completed, write_fasta
from memewrap.ame import AME_DTYPES, AmeError, run_ame
from memewrap.fimo import FimoError, run_fimo, run_fimo_parallel
from memewrap.motifdb import verify_meme_db
from memewrap.sea import SEA_DTYPES, SeaError, read_sea, run_sea
from memewrap.streme import StremeError, run_streme
from memewrap.tomtom import TomtomError, match_count, run_tomtom
from memewrap.tools import MemeToolNotFound, require_tools

# --------------------------------------------------------------------------
# Shared stand-ins
# --------------------------------------------------------------------------

UNPATCHED_STUB = (
    "#!/bin/sh\necho 'audit stub: subprocess is not patched' >&2\nexit 97\n"
)


def _bin_dir(tmp_path: Path, *names: str) -> Path:
    """A meme_bin holding an executable stub per name, for find_tool to resolve."""
    d = tmp_path / "bin"
    d.mkdir(exist_ok=True)
    for n in names:
        exe = d / n
        exe.write_text(UNPATCHED_STUB)
        exe.chmod(0o755)
    return d


class FakeRun:
    """`subprocess.run` replaced by a queue of replies, one consumed per call.

    Each reply is a callable `(cmd, kwargs) -> CompletedProcess`; it may write
    files the way the binary would, or raise the way an interrupted run does.
    Every argv is recorded, copied, so a later mutation cannot rewrite history.
    """

    def __init__(self) -> None:
        self.argvs: list[list[str]] = []
        self.replies: list = []

    def __call__(self, cmd, **kwargs):
        self.argvs.append(list(cmd))
        assert self.replies, f"unexpected extra call: {cmd}"
        return self.replies.pop(0)(cmd, kwargs)


def _reply(rc: int = 0, stdout: str = "", stderr: str = "", write=None):
    """A reply that optionally writes `{relative name: text}` into `--oc`/`-oc`.

    Built through `conftest.completed`, so stdout and stderr come back as the
    type the real subprocess.run gives for the wrapper's own kwargs (bytes
    unless it asked for text); test_fakes.py holds that against a real child."""

    def reply(cmd, kwargs):
        if write:
            flag = "-oc" if "-oc" in cmd else "--oc"
            oc = Path(cmd[cmd.index(flag) + 1])
            for name, text in write.items():
                (oc / name).write_text(text)
        return completed(cmd, rc, stdout, stderr, kwargs)

    return reply


@pytest.fixture
def fake_run(monkeypatch) -> FakeRun:
    fake = FakeRun()
    # Every wrapper module calls `subprocess.run` through the one module object,
    # so one patch covers them all.
    monkeypatch.setattr(subprocess, "run", fake)
    return fake


def _listing(d: Path) -> list[str]:
    return sorted(p.name for p in d.iterdir())


# --------------------------------------------------------------------------
# STREME
# --------------------------------------------------------------------------


def _streme_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    p = write_fasta(tmp_path / "p.fa", [("a", "ACGT" * 20)])
    c = write_fasta(tmp_path / "c.fa", [("b", "TGCA" * 20)])
    return p, c, _bin_dir(tmp_path, "streme")


def test_streme_the_same_call_twice_sends_one_argv_and_returns_each_runs_own_file(
    tmp_path, fake_run
):
    """Rerunning into one outdir is idempotent in what is SENT, and the second
    call returns the second run's motifs, not the first's."""
    p, c, bindir = _streme_inputs(tmp_path)
    out = tmp_path / "out"
    extra = ["--seed", "1"]
    fake_run.replies = [
        _reply(write={"streme.txt": "MOTIF 1-AAA run1\n"}),
        _reply(write={"streme.txt": "MOTIF 1-CCC run2\n"}),
    ]

    first = run_streme(p, c, out, nmotifs=3, extra=extra, meme_bin=bindir)
    assert first.read_text() == "MOTIF 1-AAA run1\n"
    second = run_streme(p, c, out, nmotifs=3, extra=extra, meme_bin=bindir)

    assert second == first == out / "streme.txt"
    assert second.read_text() == "MOTIF 1-CCC run2\n"
    expected = [
        *(str(bindir / "streme"), "--p", str(p), "--n", str(c), "--oc", str(out)),
        *("--minw", "8", "--maxw", "15", "--dna", "--nmotifs", "3", "--seed", "1"),
    ]
    assert fake_run.argvs == [expected, expected]
    assert extra == ["--seed", "1"], "the caller's extra list was mutated"


def test_streme_retry_to_exhaustion_leaves_no_motifs_and_sends_one_argv(
    tmp_path, fake_run
):
    """A caller's retry loop: a good run, then three failures, then success.
    The first failure exits 0 over the good run's file without writing (only
    the pre-launch removal keeps that file from being returned); the second
    truncates streme.txt then exits 1, as STREME does for a bad sequence (only
    the post-failure removal clears it). No attempt that raised leaves
    streme.txt; every attempt sends one argv."""
    p, c, bindir = _streme_inputs(tmp_path)
    out = tmp_path / "out"
    fake_run.replies = [
        _reply(write={"streme.txt": "MOTIF 1-AAA good\n"}),
        _reply(rc=0),  # exit 0, wrote nothing
        _reply(rc=1, stderr="bad sequence\n", write={"streme.txt": ""}),
        _reply(rc=1, stderr="bad sequence\n"),
        _reply(write={"streme.txt": "MOTIF 1-GGG retry\n"}),
    ]
    assert run_streme(p, c, out, meme_bin=bindir).read_text() == "MOTIF 1-AAA good\n"

    errors = []
    for _ in range(3):
        with pytest.raises(StremeError) as e:
            run_streme(p, c, out, meme_bin=bindir)
        errors.append(str(e.value).splitlines()[0])
        assert _listing(out) == [], f"a failed attempt left {_listing(out)}"
    assert errors == [
        f"streme exited 0 but wrote no streme.txt in {out} (contents: [])",
        "streme exited 1",
        "streme exited 1",
    ]

    assert run_streme(p, c, out, meme_bin=bindir).read_text() == "MOTIF 1-GGG retry\n"
    assert len({tuple(a) for a in fake_run.argvs}) == 1
    assert len(fake_run.argvs) == 5


def test_streme_a_retry_after_an_interrupted_run_returns_the_retrys_motifs(
    tmp_path, fake_run
):
    """Ctrl-C mid-run: subprocess.run raises KeyboardInterrupt after STREME has
    begun writing. The retry must return its own complete file, not append to
    or return the interrupted one."""
    p, c, bindir = _streme_inputs(tmp_path)
    out = tmp_path / "out"

    def interrupted(cmd, kwargs):
        (out / "streme.txt").write_text("MOTIF 1-AAA partial")
        raise KeyboardInterrupt

    fake_run.replies = [interrupted, _reply(write={"streme.txt": "MOTIF full\n"})]
    with pytest.raises(KeyboardInterrupt):
        run_streme(p, c, out, meme_bin=bindir)

    assert run_streme(p, c, out, meme_bin=bindir).read_text() == "MOTIF full\n"
    assert _listing(out) == ["streme.txt"]


# --------------------------------------------------------------------------
# TOMTOM
# --------------------------------------------------------------------------

TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)


def _tt_table(*rows: tuple[str, str, float]) -> str:
    body = "".join(
        f"{q}\t{t}\t0\t1e-06\t1e-04\t{qv}\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
        for q, t, qv in rows
    )
    return TT_HEADER + body + "\n# Tomtom (Motif Comparison Tool): Version 5.5.9\n"


def _meme_file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("MEME version 4\n\nMOTIF X x\n")
    return path


def test_tomtom_the_same_count_twice_gives_one_count_one_dir_one_argv(
    tmp_path, fake_run
):
    q = _meme_file(tmp_path / "q" / "query.meme")
    t = _meme_file(tmp_path / "obs" / "streme.txt")
    bindir = _bin_dir(tmp_path, "tomtom")
    table = _tt_table(("M1", "T1", 0.01), ("M1", "T2", 0.02), ("M2", "T1", 0.5))
    fake_run.replies = [
        _reply(write={"tomtom.tsv": table}),
        _reply(write={"tomtom.tsv": table}),
    ]

    assert match_count(q, t, meme_bin=bindir) == 1
    assert match_count(q, t, meme_bin=bindir) == 1

    auto = tmp_path / "q" / "tomtom_vs_obs"
    expected = [
        *(str(bindir / "tomtom"), "-oc", str(auto), "-no-ssc", "-thresh", "1.0"),
        *("-dist", "ed", "-min-overlap", "4", str(q), str(t)),
    ]
    assert fake_run.argvs == [expected, expected]
    assert _listing(auto) == ["tomtom.tsv"]


def test_tomtom_a_targets_list_survives_a_retry_unchanged(tmp_path, fake_run):
    """A failed attempt, then a retry with the SAME list object: both send
    every target, and the caller's list is not consumed or rewritten."""
    q = _meme_file(tmp_path / "query.meme")
    targets = [_meme_file(tmp_path / "a.meme"), _meme_file(tmp_path / "b.meme")]
    before = list(targets)
    bindir = _bin_dir(tmp_path, "tomtom")
    out = tmp_path / "out"
    fake_run.replies = [
        _reply(rc=1, stderr="FATAL: oops\n"),
        _reply(write={"tomtom.tsv": _tt_table(("M1", "T1", 0.01))}),
    ]
    with pytest.raises(TomtomError, match=r"^tomtom exited 1\n"):
        run_tomtom(q, targets, out, meme_bin=bindir)
    assert run_tomtom(q, targets, out, meme_bin=bindir) == out / "tomtom.tsv"

    assert targets == before
    assert fake_run.argvs[0] == fake_run.argvs[1]
    assert fake_run.argvs[0][-3:] == [str(q), str(targets[0]), str(targets[1])]


@pytest.mark.xfail(
    strict=True,
    reason="run_tomtom leaves the tomtom.tsv a failing TOMTOM wrote, though its "
    "docstring says a run that raises leaves none",
)
def test_tomtom_a_run_that_writes_its_table_then_fails_leaves_no_table(
    tmp_path, fake_run
):
    """tomtom.py:107-114. run_tomtom removes an EARLIER table before launch but
    never removes one written by the run that fails, so a TOMTOM that writes
    tomtom.tsv and then exits non-zero (the HTML step is after the TSV, as with
    SEA's and AME's broken bioconda template) leaves that table in outdir after
    TomtomError -- where match_count's next caller, or a glob over outdirs,
    reads it as a result. run_streme removes the file on exactly this path."""
    q = _meme_file(tmp_path / "query.meme")
    t = _meme_file(tmp_path / "target.meme")
    bindir = _bin_dir(tmp_path, "tomtom")
    out = tmp_path / "out"
    good = _tt_table(("M1", "T1", 0.01))
    partial = _tt_table(("M1", "T9", 0.0))
    fake_run.replies = [
        _reply(write={"tomtom.tsv": good}),
        _reply(
            rc=1,
            stderr="FATAL: Template does not contain data section.\n",
            write={"tomtom.tsv": partial},
        ),
    ]
    # Positive control: a good run returns its table.
    assert run_tomtom(q, t, out, meme_bin=bindir).read_text() == good

    with pytest.raises(TomtomError) as e:
        run_tomtom(q, t, out, meme_bin=bindir)
    assert str(e.value) == (
        f"tomtom exited 1\n  command: {' '.join(fake_run.argvs[-1])}\n"
        "  stderr: FATAL: Template does not contain data section."
    )
    assert _listing(out) == [], f"after TomtomError outdir holds {_listing(out)}"


@pytest.mark.xfail(
    strict=True,
    reason="match_count's default outdir is named for the target's directory "
    "only, so two targets in one directory share it and the second overwrites "
    "the first's tomtom.tsv",
)
def test_match_count_two_targets_in_one_directory_do_not_share_an_outdir(
    tmp_path, fake_run
):
    """tomtom.py:203-207. The comment says the parent's name is used "when the
    file itself is a generic streme.txt", and the docstring promises repeated
    calls with one query and many targets do not overwrite each other; the code
    uses the parent's name for EVERY target. match_count(q, "db/jaspar.meme")
    then match_count(q, "db/hocomoco.meme") both run into q/tomtom_vs_db, and
    the first comparison's detail is gone -- the collision the module docstring
    says this default exists to prevent."""
    q = _meme_file(tmp_path / "q" / "query.meme")
    bindir = _bin_dir(tmp_path, "tomtom")

    def table_for_target(cmd, kwargs):
        oc = Path(cmd[cmd.index("-oc") + 1])
        target = Path(cmd[-1]).stem
        (oc / "tomtom.tsv").write_text(_tt_table(("M1", target, 0.01)))
        return completed(cmd, 0, "", "", kwargs)

    fake_run.replies = [table_for_target] * 4

    # Positive control: targets in different directories get different dirs.
    a = _meme_file(tmp_path / "run_a" / "streme.txt")
    b = _meme_file(tmp_path / "run_b" / "streme.txt")
    assert match_count(q, a, meme_bin=bindir) == 1
    assert match_count(q, b, meme_bin=bindir) == 1
    assert sorted(
        Path(argv[argv.index("-oc") + 1]).name for argv in fake_run.argvs
    ) == ["tomtom_vs_run_a", "tomtom_vs_run_b"]

    jaspar = _meme_file(tmp_path / "db" / "jaspar.meme")
    hocomoco = _meme_file(tmp_path / "db" / "hocomoco.meme")
    assert match_count(q, jaspar, meme_bin=bindir) == 1
    assert match_count(q, hocomoco, meme_bin=bindir) == 1
    oc_jaspar = fake_run.argvs[2][fake_run.argvs[2].index("-oc") + 1]
    oc_hocomoco = fake_run.argvs[3][fake_run.argvs[3].index("-oc") + 1]
    assert oc_jaspar != oc_hocomoco, f"both comparisons ran into {oc_jaspar}"


# --------------------------------------------------------------------------
# FIMO
# --------------------------------------------------------------------------

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)


def _fimo_row(seq: str, score: float = 15.5) -> str:
    return f"PLANTED1\tplanted\t{seq}\t10\t17\t+\t{score}\t1e-05\t\tTGTCTCTC\n"


def _fimo_inputs(tmp_path: Path, n: int = 2) -> tuple[Path, Path, Path]:
    fa = write_fasta(tmp_path / "in.fa", [(f"s{i}", "ACGT" * 10) for i in range(n)])
    db = _meme_file(tmp_path / "db.meme")
    return fa, db, _bin_dir(tmp_path, "fimo")


def test_fimo_text_a_retry_after_an_interrupted_scan_leaves_only_the_retrys_table(
    tmp_path, fake_run
):
    """`--text` streams into a `.part` file renamed only on success. An
    interrupt mid-stream leaves nothing at out_tsv; the retry's table is
    exactly its own stdout (not appended to the partial), and the `.part`
    file is gone once the retry succeeds."""
    fa, db, bindir = _fimo_inputs(tmp_path)
    out = tmp_path / "res" / "hits.tsv"

    def interrupted(cmd, kwargs):
        kwargs["stdout"].write(FIMO_HEADER + "PLANTED1\tplanted\ts0\t1")
        raise KeyboardInterrupt

    def full(cmd, kwargs):
        kwargs["stdout"].write(FIMO_HEADER + _fimo_row("s0") + _fimo_row("s1"))
        return completed(cmd, 0, None, "", kwargs)

    fake_run.replies = [interrupted, full]
    with pytest.raises(KeyboardInterrupt):
        run_fimo(fa, db, out, text=True, meme_bin=bindir)
    assert not out.exists()

    assert run_fimo(fa, db, out, text=True, meme_bin=bindir) == out
    assert out.read_text() == FIMO_HEADER + _fimo_row("s0") + _fimo_row("s1")
    assert _listing(out.parent) == ["hits.tsv"]
    assert (
        fake_run.argvs[0]
        == fake_run.argvs[1]
        == [
            *(str(bindir / "fimo"), "--text", "--thresh", "1e-4", str(db), str(fa)),
        ]
    )


# Was xfail(strict=True) until #33 fixed the bug; now a regression guard.
def test_fimo_oc_a_rerun_that_writes_no_table_is_an_error_not_the_last_runs_hits(
    tmp_path, fake_run
):
    """fimo.py:187-208. out_tsv is unlinked before launch (line 171), but the
    hidden `--oc` workdir `.<stem>_fimo_oc/fimo.tsv` it is copied FROM is
    never removed before FIMO runs (line 199). On a
    rerun into the same out_tsv, FIMO exiting 0 without writing fimo.tsv passes
    the "wrote no fimo.tsv" check on the stale file, and run_fimo copies the
    earlier run's hits to out_tsv as this run's: the postcondition miss the
    12-13 run_streme lesson fixed, in run_fimo's --oc path."""
    fa, db, bindir = _fimo_inputs(tmp_path)
    out = tmp_path / "hits.tsv"
    first = FIMO_HEADER + _fimo_row("s0")
    fake_run.replies = [
        _reply(rc=0),  # fresh workdir, writes nothing: the check fires
        _reply(write={"fimo.tsv": first + "\n# FIMO 5.5.9\n"}),
        _reply(rc=0),  # rerun, writes nothing
    ]
    produced = tmp_path / ".hits_fimo_oc" / "fimo.tsv"

    # Positive control: with no earlier run, a zero exit without a table raises.
    (tmp_path / ".hits_fimo_oc").mkdir()
    with pytest.raises(FimoError) as e:
        run_fimo(fa, db, out, meme_bin=bindir)
    assert str(e.value).splitlines()[0] == f"fimo exited 0 but wrote no {produced}"
    # ... and a run that writes one returns its rows.
    assert run_fimo(fa, db, out, meme_bin=bindir).read_text() == first

    with pytest.raises(FimoError) as e:
        got = run_fimo(fa, db, out, meme_bin=bindir)
        pytest.fail(f"returned the earlier run's table: {got.read_text()!r}")
    assert str(e.value).splitlines()[0] == f"fimo exited 0 but wrote no {produced}"
    assert not out.exists()


class FakePopen:
    """`subprocess.Popen` for run_fimo_parallel: each chunk "scans" by writing
    a header and one row per sequence of its chunk FASTA to the stdout handle
    it was given. `raise_on` makes the Nth launch (0-based) raise OSError, as
    fork/exec does under EMFILE or ENOMEM."""

    def __init__(self) -> None:
        self.procs: list[FakeProc] = []
        self.raise_on: int | None = None
        self.fail: set[str] = set()
        self.launches = 0

    def __call__(self, cmd, stdout=None, stderr=None, text=None):
        n = self.launches
        self.launches += 1
        if n == self.raise_on:
            raise OSError(24, "Too many open files")
        chunk = Path(cmd[-1])
        names = [
            ln[1:].strip() for ln in chunk.read_text().splitlines() if ln[:1] == ">"
        ]
        rc = 1 if chunk.name in self.fail else 0
        if rc == 0:
            stdout.write(FIMO_HEADER + "".join(_fimo_row(s) for s in names))
        proc = FakeProc(list(cmd), stdout, rc, bool(text))
        self.procs.append(proc)
        return proc


class FakeProc:
    def __init__(self, argv, fh, rc, text=True) -> None:
        self.argv, self.fh, self._rc, self._text = argv, fh, rc, text
        self.returncode = None
        self.reaped = False

    def _reap(self):
        self.reaped = True
        self.returncode = self._rc

    def communicate(self, input=None, timeout=None):
        self._reap()
        err = "" if self._rc == 0 else "FATAL: chunk failed\n"
        # As the real pipe answers: str only when the call asked for text.
        return None, err if self._text else err.encode()

    def wait(self, timeout=None):
        self._reap()
        return self.returncode

    def kill(self):
        pass

    terminate = kill

    def poll(self):
        return self.returncode


@pytest.fixture
def fake_popen(monkeypatch) -> FakePopen:
    fake = FakePopen()
    monkeypatch.setattr(subprocess, "Popen", fake)
    return fake


def test_fimo_parallel_a_rerun_with_fewer_chunks_merges_only_its_own_chunks(
    tmp_path, fake_popen
):
    """A 4-chunk run leaves chunk_3.fa and fimo_3.txt in outdir. A 2-chunk
    rerun into the same outdir must merge its own two outputs only -- were the
    stale fimo_3.txt picked up, s3 would be counted twice."""
    fa, db, bindir = _fimo_inputs(tmp_path, n=4)
    out = tmp_path / "scan"
    with pytest.warns(UserWarning, match="q-value"):
        four = run_fimo_parallel(fa, db, out, n_chunks=4, meme_bin=bindir)
    rows = "".join(_fimo_row(f"s{i}") for i in range(4))
    assert four.read_text() == FIMO_HEADER + rows
    assert "fimo_3.txt" in _listing(out)

    with pytest.warns(UserWarning, match="q-value"):
        two = run_fimo_parallel(fa, db, out, n_chunks=2, meme_bin=bindir)
    # Round-robin: chunk 0 holds s0, s2; chunk 1 holds s1, s3; merged in
    # input order.
    assert two.read_text() == FIMO_HEADER + "".join(
        _fimo_row(s) for s in ("s0", "s1", "s2", "s3")
    )
    assert [Path(p.argv[-1]).name for p in fake_popen.procs[4:]] == [
        "chunk_0.fa",
        "chunk_1.fa",
    ]
    assert all(p.reaped and p.fh.closed for p in fake_popen.procs)


def test_fimo_parallel_a_retry_after_a_failed_chunk_equals_a_clean_run(
    tmp_path, fake_popen
):
    """Good run, failed rerun, retry, all into one outdir: the failed attempt
    leaves no fimo.tsv (not the good run's), and the retry's merged table
    equals the one a clean run in a fresh directory writes."""
    fa, db, bindir = _fimo_inputs(tmp_path, n=3)
    out = tmp_path / "scan"
    with pytest.warns(UserWarning, match="q-value"):
        assert run_fimo_parallel(fa, db, out, n_chunks=3, meme_bin=bindir).is_file()
    fake_popen.fail = {"chunk_1.fa"}
    with (
        pytest.warns(UserWarning, match="q-value"),
        pytest.raises(FimoError) as e,
    ):
        run_fimo_parallel(fa, db, out, n_chunks=3, meme_bin=bindir)
    assert str(e.value) == (
        "FIMO chunk(s) failed:\n  fimo_1.txt (rc=1): FATAL: chunk failed\n"
        f"    command: {bindir / 'fimo'} --text --thresh 1e-4 {db} {out / 'chunk_1.fa'}"
    )
    assert not (out / "fimo.tsv").exists()

    fake_popen.fail = set()
    with pytest.warns(UserWarning, match="q-value"):
        retried = run_fimo_parallel(fa, db, out, n_chunks=3, meme_bin=bindir)
    with pytest.warns(UserWarning, match="q-value"):
        clean = run_fimo_parallel(
            fa, db, tmp_path / "clean", n_chunks=3, meme_bin=bindir
        )
    assert retried.read_text() == clean.read_text()
    assert clean.read_text() == FIMO_HEADER + "".join(
        _fimo_row(f"s{i}") for i in range(3)
    )


# Was xfail(strict=True) until #33 fixed the bug; now a regression guard.
def test_fimo_parallel_a_failed_launch_reaps_the_chunks_already_running(
    tmp_path, fake_popen
):
    """fimo.py:287-295. If Popen raises for chunk k (fork/exec failing under
    EMFILE or ENOMEM -- one fd per chunk is held open, so a large n_chunks
    makes EMFILE likely), the OSError leaves the launch loop with chunks
    0..k-1 still running, never waited (zombies), their `fimo_i.txt` handles
    open. A retry into the same outdir then truncates fimo_0.txt while the
    orphaned chunk 0 is still writing to it at its old offset. The collection
    loop's own comment names "children running and unwaited" as the bug it
    fixed; the launch loop still has it."""
    fa, db, bindir = _fimo_inputs(tmp_path, n=3)
    out = tmp_path / "scan"

    # Positive control: when every launch succeeds, every child is reaped
    # and every handle closed.
    with pytest.warns(UserWarning, match="q-value"):
        run_fimo_parallel(fa, db, out, n_chunks=3, meme_bin=bindir)
    assert [(p.reaped, p.fh.closed) for p in fake_popen.procs] == [(True, True)] * 3

    fake_popen.procs, fake_popen.launches, fake_popen.raise_on = [], 0, 2
    with (
        pytest.warns(UserWarning, match="q-value"),
        pytest.raises(OSError, match="Too many open files"),
    ):
        run_fimo_parallel(fa, db, out, n_chunks=3, meme_bin=bindir)
    assert len(fake_popen.procs) == 2
    for p in fake_popen.procs:
        p.fh.closed or p.fh.close()  # do not leak the handle out of this test
    assert [p.reaped for p in fake_popen.procs] == [True, True], (
        "chunks launched before the failing one were never waited"
    )


# --------------------------------------------------------------------------
# SEA and AME
# --------------------------------------------------------------------------

SEA_HEADER = "\t".join(SEA_DTYPES) + "\n"
SEA_ROW = (
    "1\tdb.meme\tPLANTED1\tplanted\tTGTCTCTC\t180\t90.0\t2\t1.0\t60.0\t7.5\t"
    "1e-50\t-115.1\t2e-50\t-114.4\t2e-50\t-114.4\n"
)
SEA_TABLE = SEA_HEADER + SEA_ROW + "\n# SEA (Simple Enrichment Analysis): 5.5.9\n"
TEMPLATE_ERROR = "FATAL: Template does not contain data section.\n"


def _enrichment_inputs(tmp_path: Path, tool: str):
    p = write_fasta(tmp_path / "p.fa", [("a", "ACGT" * 20)])
    c = write_fasta(tmp_path / "c.fa", [("b", "TGCA" * 20)])
    return p, c, _meme_file(tmp_path / "db.meme"), _bin_dir(tmp_path, tool)


def test_sea_retry_to_exhaustion_leaves_no_table_then_a_retry_succeeds(
    tmp_path, fake_run
):
    """Text mode, a caller retrying three times: each failure leaves outdir
    empty (no earlier table, no failing stdout), each attempt sends one argv
    with the caller's `extra` and motif list intact, and a fourth succeeds."""
    p, c, db, bindir = _enrichment_inputs(tmp_path, "sea")
    out = tmp_path / "out"
    extra, motifs = ["--verbosity", "1"], [db]
    fake_run.replies = [
        _reply(stdout=SEA_TABLE),
        _reply(rc=1, stdout=SEA_HEADER, stderr="FATAL: No alphabet found.\n"),
        _reply(rc=137, stderr="Killed\n"),
        _reply(rc=0, stdout="5.5.9\n"),
        _reply(stdout=SEA_TABLE),
    ]
    assert run_sea(
        p, motifs, out, control=c, extra=extra, meme_bin=bindir
    ).read_text() == (SEA_TABLE)

    firsts = []
    for _ in range(3):
        with pytest.raises(SeaError) as e:
            run_sea(p, motifs, out, control=c, extra=extra, meme_bin=bindir)
        firsts.append(str(e.value).splitlines()[0])
        assert _listing(out) == []
    assert firsts == [
        "sea exited 1",
        "sea exited 137",
        f"sea exited 0 but produced no results table at {out / 'sea.tsv'}",
    ]

    tsv = run_sea(p, motifs, out, control=c, extra=extra, meme_bin=bindir)
    assert list(read_sea(tsv)["ID"]) == ["PLANTED1"]
    assert extra == ["--verbosity", "1"] and motifs == [db]
    expected = [
        *(str(bindir / "sea"), "--text", "--p", str(p), "--n", str(c)),
        *("--m", str(db), "--verbosity", "1"),
    ]
    assert fake_run.argvs == [expected] * 5


@pytest.mark.xfail(
    strict=True,
    reason="run_sea --oc leaves the header-only sea.tsv a failing SEA wrote, "
    "which reads as 'nothing enriched'",
)
def test_sea_oc_a_failed_run_leaves_no_table(tmp_path, fake_run):
    """sea.py:223-228. On the bioconda 5.5.9 build the module docstring names,
    `sea --oc` writes a header-only sea.tsv, then fails on its HTML template and
    exits 1. run_sea raises SeaError but leaves that file, which read_sea
    returns as an empty, well-typed frame: "no motif enriched". The module
    docstring calls it "indistinguishable from 'nothing was enriched'", and a
    retry that falls back from oc to text mode, or a later glob for results,
    finds it. run_streme removes its tool's file on the same failure path."""
    p, c, db, bindir = _enrichment_inputs(tmp_path, "sea")
    out = tmp_path / "out"
    fake_run.replies = [
        _reply(write={"sea.tsv": SEA_TABLE}),
        _reply(rc=1, stderr=TEMPLATE_ERROR, write={"sea.tsv": SEA_HEADER}),
    ]
    # Positive control: an intact install's --oc run returns SEA's table.
    tsv = run_sea(p, db, out, control=c, text=False, meme_bin=bindir)
    assert tsv.read_text() == SEA_TABLE

    with pytest.raises(SeaError) as e:
        run_sea(p, db, out, control=c, text=False, meme_bin=bindir)
    assert str(e.value) == (
        f"sea exited 1\n  command: {' '.join(fake_run.argvs[-1])}\n"
        "  stderr: FATAL: Template does not contain data section."
    )
    assert not tsv.exists(), (
        f"after SeaError sea.tsv holds {tsv.read_text()!r}, which read_sea "
        f"reads as {len(read_sea(tsv))} enriched motifs"
    )


AME_HEADER = "\t".join(AME_DTYPES) + "\n"
AME_TABLE = (
    AME_HEADER
    + "1\tdb.meme\tPLANTED1\tplanted\tTGTCTCTC\t1e-90\t1e-89\t1e-89\t1\n"
    + "\n# AME (Analysis of Motif Enrichment): Version 5.5.9\n"
)


def test_ame_the_same_call_twice_sends_one_argv_and_returns_each_runs_table(
    tmp_path, fake_run
):
    p, c, db, bindir = _enrichment_inputs(tmp_path, "ame")
    out = tmp_path / "out"
    second = AME_TABLE.replace("1e-90", "2e-90")
    fake_run.replies = [_reply(stdout=AME_TABLE), _reply(stdout=second)]
    assert run_ame(p, db, out, control=c, meme_bin=bindir).read_text() == AME_TABLE
    assert run_ame(p, db, out, control=c, meme_bin=bindir).read_text() == second
    expected = [str(bindir / "ame"), "--text", "--control", str(c), str(p), str(db)]
    assert fake_run.argvs == [expected, expected]
    assert _listing(out) == ["ame.tsv"]


def test_ame_text_a_zero_exit_without_a_table_leaves_no_ame_tsv(tmp_path, fake_run):
    """run_ame used to write proc.stdout to ame.tsv on every zero exit, THEN
    raise AmeError "produced no results table at <ame.tsv>" -- with the
    non-table stdout sitting at that very path. Found by this audit as a strict
    xfail; main fixed it independently (the stdout is written only when it
    starts with AME's header), so this now guards the fix. `--version` in
    `extra` is the trigger the SEA tests use: SEA 5.5.9 prints the version and
    exits 0, and AME shares that option handling."""
    p, c, db, bindir = _enrichment_inputs(tmp_path, "ame")
    out = tmp_path / "out"
    fake_run.replies = [_reply(stdout=AME_TABLE), _reply(rc=0, stdout="5.5.9\n")]
    # Positive control, and the earlier table a failed rerun must not leave.
    good = run_ame(p, db, out, control=c, meme_bin=bindir)
    assert good.read_text() == AME_TABLE

    with pytest.raises(AmeError) as e:
        run_ame(p, db, out, control=c, extra=["--version"], meme_bin=bindir)
    assert str(e.value).splitlines()[0] == (
        f"ame exited 0 but produced no results table at {good}"
    )
    assert not good.exists(), f"a run that raised left ame.tsv: {good.read_text()!r}"


def test_ame_oc_a_failed_rerun_leaves_ames_own_file_never_the_earlier_table(
    tmp_path, fake_run
):
    """What bioconda AME 5.5.9 does under --oc (recorded in test_ame.py's oc
    test): writes a 0-byte ame.tsv, then fails on the HTML template and exits
    1. run_ame's docstring states the contract: a call that raises never
    leaves an EARLIER run's ame.tsv, but under --oc may leave the one AME
    itself wrote. This audit first recorded the leftover as a defect; main has
    since documented it as intended, so this pins the documented contract --
    the earlier run's table is gone, and what remains is AME's 0 bytes.

    The first failure writes nothing (AME refusing an option before it touches
    --oc), so only the wrapper's own removal can clear the earlier table."""
    p, c, db, bindir = _enrichment_inputs(tmp_path, "ame")
    out = tmp_path / "out"
    fake_run.replies = [
        _reply(write={"ame.tsv": AME_TABLE}),
        _reply(rc=1, stderr="FATAL: Unknown option --bogus\n"),
        _reply(write={"ame.tsv": AME_TABLE}),
        _reply(rc=1, stderr=TEMPLATE_ERROR, write={"ame.tsv": ""}),
    ]
    # Positive control: an intact install's --oc run returns AME's table.
    tsv = run_ame(p, db, out, control=c, text=False, meme_bin=bindir)
    assert tsv.read_text() == AME_TABLE

    with pytest.raises(AmeError) as e:
        run_ame(p, db, out, control=c, text=False, meme_bin=bindir)
    assert str(e.value).splitlines()[0] == "ame exited 1"
    assert _listing(out) == [], "the earlier run's table outlived the failure"

    assert run_ame(p, db, out, control=c, text=False, meme_bin=bindir) == tsv
    with pytest.raises(AmeError) as e:
        run_ame(p, db, out, control=c, text=False, meme_bin=bindir)
    assert str(e.value).splitlines()[0] == "ame exited 1"
    assert tsv.read_bytes() == b"", "the earlier run's table outlived the failure"


# --------------------------------------------------------------------------
# Setup checks: a retry after fixing the environment sees the fix
# --------------------------------------------------------------------------


def test_require_tools_retried_after_an_install_finds_the_new_tool(
    tmp_path, monkeypatch
):
    """Nothing is cached between calls: the first names what is missing, the
    retry after the install returns it, and a later removal is seen too."""
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.delenv("MEME_BIN", raising=False)
    bindir = _bin_dir(tmp_path, "streme")

    with pytest.raises(MemeToolNotFound) as e:
        require_tools(("streme", "fimo"), meme_bin=bindir)
    assert str(e.value) == (
        f"missing MEME-suite tools: ['fimo'] (searched {bindir} then PATH)"
    )

    _bin_dir(tmp_path, "fimo")
    assert require_tools(("streme", "fimo"), meme_bin=bindir) == {
        "streme": bindir / "streme",
        "fimo": bindir / "fimo",
    }

    os.remove(bindir / "fimo")
    with pytest.raises(MemeToolNotFound) as e:
        require_tools(("streme", "fimo"), meme_bin=bindir)
    assert str(e.value) == (
        f"missing MEME-suite tools: ['fimo'] (searched {bindir} then PATH)"
    )


def test_verify_meme_db_rechecked_after_a_resumed_download_sees_the_whole_file(
    tmp_path,
):
    """A download interrupted after one motif, then resumed: the first check
    refuses it against the expected count, the recheck accepts it. The result
    is a snapshot of the file at call time, not a cached one."""
    db = tmp_path / "jaspar.meme"
    head = "MEME version 4\n\nALPHABET= ACGT\n\n"
    db.write_text(head + "MOTIF MA0001 A\n")

    with pytest.raises(ValueError) as e:
        verify_meme_db(db).require(expect_min=3)
    assert str(e.value) == (
        f"{db} has 1 motifs, expected at least 3. A truncated download parses "
        "cleanly and simply finds fewer hits, which reads as a biological result."
    )

    with open(db, "a") as fh:
        fh.write("MOTIF MA0002 B\nMOTIF MA0003 C\n")
    rechecked = verify_meme_db(db).require(expect_min=3)
    assert (rechecked.n_motifs, rechecked.meme_version, rechecked.exists) == (
        3,
        "4",
        True,
    )
