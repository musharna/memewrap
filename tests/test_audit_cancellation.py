"""Cancellation audit: what each wrapper leaves behind when a run is cut short.

A run ends early in four ways this file drives:

- the child is KILLED by a signal (OOM killer, `kill -9`, a scheduler's
  timeout): `subprocess` reports a negative returncode;
- the caller is INTERRUPTED: SIGINT reaches Python alone (a Jupyter "interrupt
  kernel", `kill -INT <python pid>`), so KeyboardInterrupt surfaces from inside
  `subprocess.run` / `Popen.communicate` while the child is still running;
- the interrupt lands while the wrapper is COPYING or MERGING a table into
  place, after the binary has exited 0;
- the interrupt lands while `run_fimo_parallel` is still LAUNCHING children.

The contract under test is the wrappers' own: every module documents that a run
that raises leaves no results table at the output path (not even a partial one
this run wrote), and `run_fimo_parallel` documents that it collects every child
rather than leaving them "running and unwaited".

The MEME binaries are never run. Most tests replace `subprocess.run` /
`subprocess.Popen` inside the module under test; the `real_*` tests drive real
processes -- `/bin/sh` stand-ins named `streme`, `tomtom`, `sea` and `fimo`,
reached through `meme_bin=` -- so the beliefs the mocks encode (a SIGKILLed
child reports -9; `subprocess.run` kills its child on KeyboardInterrupt; a bare
`Popen` does not) are checked against the kernel, not asserted.

Each `xfail(strict=True)` below is a reproduced defect, failing on the
assertion its reason names; the assertions before it in the same test are the
positive controls and pass.
"""

from __future__ import annotations

import builtins
import io
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import pytest

import memewrap.fimo as fimo_mod
from memewrap.ame import AmeError, run_ame
from memewrap.fimo import FimoError, run_fimo, run_fimo_parallel
from memewrap.sea import SeaError, run_sea
from memewrap.streme import StremeError, run_streme
from memewrap.tomtom import TomtomError, run_tomtom

NO_QVALUE_WARNING = "ignore:fimo --text streams hits:UserWarning"

# ---------------------------------------------------------------------------
# Tables the stand-ins write. Shapes follow the real 5.5.9 outputs the other
# test modules replay; the values only have to be recognisable.
# ---------------------------------------------------------------------------

STREME_TXT = (
    "MEME version 5.5.9\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
    "MOTIF 1-TGTCTCTC STREME-1\n"
)
TOMTOM_TSV = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\tOverlap\t"
    "Query_consensus\tTarget_consensus\tOrientation\n"
    "PLANTED1\tPLANTED1\t0\t3.05e-05\t3.05e-05\t6.1e-05\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
)
SEA_TSV = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
    "1\tdb.meme\tPLANTED1\tplanted\tTGTCTCTC\t180\t90.00\t3\t1.50\t59.33\t8.7\t"
    "1.2e-50\t-114.9\t2.4e-50\t-114.2\t2.4e-50\t-114.2\n"
)
AME_TSV = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
    "1\tdb.meme\tPLANTED1\tplanted\tTGTCTCTC\t4.37e-97\t8.74e-97\t1.75e-96\t2\t"
    "200\t200\t200\t9.1\t180\t90.0\t3\t1.5\n"
)
FIMO_TSV = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
    "PLANTED1\tplanted\tseq0\t11\t18\t+\t15.2\t1.5e-06\t0.0021\tTGTCTCTC\n"
    "PLANTED1\tplanted\tseq1\t40\t47\t-\t14.9\t2.6e-06\t0.0021\tTGTCTCTC\n"
)
# What `fimo --oc` leaves in fimo.tsv: the table, a blank line, provenance.
FIMO_OC_TSV = FIMO_TSV + "\n# FIMO (Motif search tool) version 5.5.9\n"

# Table each tool writes into its --oc / -oc directory.
OC_TABLE = {
    "streme": ("streme.txt", STREME_TXT),
    "tomtom": ("tomtom.tsv", TOMTOM_TSV),
    "sea": ("sea.tsv", SEA_TSV),
    "ame": ("ame.tsv", AME_TSV),
    "fimo": ("fimo.tsv", FIMO_OC_TSV),
}
STDOUT_TABLE = {"sea": SEA_TSV, "ame": AME_TSV, "fimo": FIMO_TSV}


def _half(s: str) -> str:
    """What a writer killed partway leaves: the header and part of a row."""
    return s[: len(s) * 2 // 3]


# ---------------------------------------------------------------------------
# Inputs and a bin directory find_tool resolves through meme_bin=.
# ---------------------------------------------------------------------------


@pytest.fixture
def inputs(tmp_path: Path) -> dict[str, Path]:
    d = tmp_path / "in"
    d.mkdir()
    fa = "".join(f">seq{i}\nACGTTGTCTCTCACGT{'ACGT' * i}\n" for i in range(3))
    (d / "primary.fa").write_text(fa)
    (d / "control.fa").write_text(fa.replace("TGTCTCTC", "GGGGAAAA"))
    for name in ("motifs.meme", "query.meme", "target.meme"):
        (d / name).write_text("MEME version 4\n\nMOTIF PLANTED1 planted\n")
    return {
        "primary": d / "primary.fa",
        "control": d / "control.fa",
        "motifs": d / "motifs.meme",
        "query": d / "query.meme",
        "target": d / "target.meme",
    }


def _stub_bin(tmp_path: Path, tools: dict[str, str]) -> Path:
    """A bin dir of executable files; `tools` maps name -> script text."""
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    for name, text in tools.items():
        exe = bindir / name
        exe.write_text(text)
        exe.chmod(0o755)
    return bindir


# ---------------------------------------------------------------------------
# A stand-in for subprocess.run that ends the way a test asks.
# ---------------------------------------------------------------------------


def _oc_dir(cmd: list[str]) -> Path | None:
    for flag in ("--oc", "-oc"):
        if flag in cmd:
            return Path(cmd[cmd.index(flag) + 1])
    return None


class FakeRun:
    """`ending`: "ok" (exit 0, full table), "killed" (rc -9 after writing a
    partial table) or "interrupt" (KeyboardInterrupt from inside run after
    writing a partial table -- what `subprocess.run` re-raises once it has
    killed the child)."""

    def __init__(self) -> None:
        self.ending = "ok"
        self.calls: list[list[str]] = []

    def __call__(self, cmd, **kw):
        cmd = list(cmd)
        self.calls.append(cmd)
        tool = Path(cmd[0]).name
        ok = self.ending == "ok"
        oc = _oc_dir(cmd)
        stdout = None
        if oc is not None:
            name, body = OC_TABLE[tool]
            oc.mkdir(parents=True, exist_ok=True)  # as the binaries do for --oc
            (oc / name).write_text(body if ok else _half(body))
        else:
            body = STDOUT_TABLE[tool] if ok else _half(STDOUT_TABLE[tool])
            sink = kw.get("stdout")
            if sink is not None and hasattr(sink, "write"):
                sink.write(body)
                sink.flush()
            else:
                stdout = body
        if self.ending == "interrupt":
            raise KeyboardInterrupt
        rc = 0 if ok else -9
        return subprocess.CompletedProcess(cmd, rc, stdout, "")


# One row per wrapper variant: how to call it, where its table lands, what a
# good run leaves there, and its error type.
WRAPPERS = {
    "streme": dict(
        module="memewrap.streme",
        tool="streme",
        call=lambda i, out, b: run_streme(i["primary"], i["control"], out, meme_bin=b),
        table=lambda out: out / "streme.txt",
        content=STREME_TXT,
        error=StremeError,
    ),
    "tomtom": dict(
        module="memewrap.tomtom",
        tool="tomtom",
        call=lambda i, out, b: run_tomtom(i["query"], i["target"], out, meme_bin=b),
        table=lambda out: out / "tomtom.tsv",
        content=TOMTOM_TSV,
        error=TomtomError,
    ),
    "sea_text": dict(
        module="memewrap.sea",
        tool="sea",
        call=lambda i, out, b: run_sea(i["primary"], i["motifs"], out, meme_bin=b),
        table=lambda out: out / "sea.tsv",
        content=SEA_TSV,
        error=SeaError,
    ),
    "sea_oc": dict(
        module="memewrap.sea",
        tool="sea",
        call=lambda i, out, b: run_sea(
            i["primary"], i["motifs"], out, text=False, meme_bin=b
        ),
        table=lambda out: out / "sea.tsv",
        content=SEA_TSV,
        error=SeaError,
    ),
    "ame_text": dict(
        module="memewrap.ame",
        tool="ame",
        call=lambda i, out, b: run_ame(
            i["primary"], i["motifs"], out, control=i["control"], meme_bin=b
        ),
        table=lambda out: out / "ame.tsv",
        content=AME_TSV,
        error=AmeError,
    ),
    "ame_oc": dict(
        module="memewrap.ame",
        tool="ame",
        call=lambda i, out, b: run_ame(
            i["primary"], i["motifs"], out, control=i["control"], text=False, meme_bin=b
        ),
        table=lambda out: out / "ame.tsv",
        content=AME_TSV,
        error=AmeError,
    ),
    "fimo_text": dict(
        module="memewrap.fimo",
        tool="fimo",
        call=lambda i, out, b: run_fimo(
            i["primary"], i["motifs"], out / "hits.tsv", text=True, meme_bin=b
        ),
        table=lambda out: out / "hits.tsv",
        content=FIMO_TSV,
        error=FimoError,
    ),
    "fimo_oc": dict(
        module="memewrap.fimo",
        tool="fimo",
        call=lambda i, out, b: run_fimo(
            i["primary"], i["motifs"], out / "hits.tsv", meme_bin=b
        ),
        table=lambda out: out / "hits.tsv",
        content=FIMO_TSV,
        error=FimoError,
    ),
}

_TOMTOM_LEAVES = (
    "run_tomtom removes tomtom.tsv only BEFORE launching TOMTOM, so a TOMTOM "
    "killed or interrupted after it began writing leaves its partial table"
)
_SEA_OC_LEAVES = (
    "run_sea(text=False) never removes sea.tsv after a failed launch, so a SEA "
    "killed or interrupted mid-write leaves a partial table that starts RANK\\t"
)
_AME_OC_LEAVES = (
    "run_ame(text=False) never removes ame.tsv after a failed launch, so an AME "
    "killed or interrupted mid-write leaves a partial table that starts rank\\t"
)
_STREME_KI_LEAVES = (
    "run_streme removes streme.txt after a non-zero exit but not when "
    "subprocess.run raises (KeyboardInterrupt), so an interrupted STREME's "
    "streme.txt survives, against its docstring"
)


def _xf(reason: str):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)


ENDINGS = [
    pytest.param(w, e, id=f"{w}-{e}", marks=marks)
    for w, e, marks in [
        ("streme", "killed", ()),
        ("streme", "interrupt", _xf(_STREME_KI_LEAVES)),
        ("tomtom", "killed", _xf(_TOMTOM_LEAVES)),
        ("tomtom", "interrupt", _xf(_TOMTOM_LEAVES)),
        ("sea_text", "killed", ()),
        ("sea_text", "interrupt", ()),
        ("sea_oc", "killed", _xf(_SEA_OC_LEAVES)),
        ("sea_oc", "interrupt", _xf(_SEA_OC_LEAVES)),
        ("ame_text", "killed", ()),
        ("ame_text", "interrupt", ()),
        ("ame_oc", "killed", _xf(_AME_OC_LEAVES)),
        ("ame_oc", "interrupt", _xf(_AME_OC_LEAVES)),
        ("fimo_text", "killed", ()),
        ("fimo_text", "interrupt", ()),
        ("fimo_oc", "killed", ()),
        ("fimo_oc", "interrupt", ()),
    ]
]


@pytest.mark.parametrize("wrapper, ending", ENDINGS)
def test_a_run_cut_short_mid_write_leaves_no_table(
    wrapper, ending, inputs, tmp_path, monkeypatch
):
    """Good run, then a run that ends mid-write, then a good run, one outdir.

    The cut-short run must surface as the wrapper's own error carrying the
    signal's returncode (killed), or as the KeyboardInterrupt itself, unwrapped
    (interrupt) -- and the output path must hold neither the earlier run's table
    nor this run's fragment.
    """
    spec = WRAPPERS[wrapper]
    fake = FakeRun()
    monkeypatch.setattr(f"{spec['module']}.subprocess.run", fake)
    bindir = _stub_bin(tmp_path, {spec["tool"]: "#!/bin/sh\nexit 0\n"})
    out = tmp_path / "out"
    table = spec["table"](out)

    # Positive control: the legitimate path writes the full table.
    assert spec["call"](inputs, out, bindir) == table
    assert table.read_text() == spec["content"]

    fake.ending = ending
    if ending == "killed":
        with pytest.raises(spec["error"]) as e:
            spec["call"](inputs, out, bindir)
        assert type(e.value) is spec["error"]
        assert str(e.value) == (
            f"{spec['tool']} exited -9\n"
            f"  command: {' '.join(fake.calls[-1])}\n"
            f"  stderr: "
        )
    else:
        with pytest.raises(KeyboardInterrupt) as e:
            spec["call"](inputs, out, bindir)
        assert type(e.value) is KeyboardInterrupt

    leftover = table.read_text() if table.exists() else None
    assert leftover is None, f"{table.name} left behind: {leftover!r}"

    fake.ending = "ok"
    assert spec["call"](inputs, out, bindir) == table
    assert table.read_text() == spec["content"]


# ---------------------------------------------------------------------------
# run_fimo: the text-mode .part file, and the --oc copy into out_tsv.
# ---------------------------------------------------------------------------


@_xf(
    "run_fimo(text=True) unlinks its .part file after a non-zero exit but not "
    "when subprocess.run raises, so an interrupted scan leaves .<name>.part "
    "holding FIMO's partial stdout beside out_tsv"
)
def test_run_fimo_text_interrupted_leaves_no_part_file(inputs, tmp_path, monkeypatch):
    fake = FakeRun()
    monkeypatch.setattr("memewrap.fimo.subprocess.run", fake)
    bindir = _stub_bin(tmp_path, {"fimo": "#!/bin/sh\nexit 0\n"})
    out = tmp_path / "out"
    out_tsv = out / "hits.tsv"

    assert (
        run_fimo(
            inputs["primary"], inputs["motifs"], out_tsv, text=True, meme_bin=bindir
        )
        == out_tsv
    )
    assert sorted(os.listdir(out)) == ["hits.tsv"]

    # Killed: the non-zero branch cleans up -- the directory is empty.
    fake.ending = "killed"
    with pytest.raises(FimoError):
        run_fimo(
            inputs["primary"], inputs["motifs"], out_tsv, text=True, meme_bin=bindir
        )
    assert sorted(os.listdir(out)) == []

    # Interrupted: the same partial stdout, but the exception path skips cleanup.
    fake.ending = "interrupt"
    with pytest.raises(KeyboardInterrupt):
        run_fimo(
            inputs["primary"], inputs["motifs"], out_tsv, text=True, meme_bin=bindir
        )
    assert sorted(os.listdir(out)) == [], {
        p: (out / p).read_text() for p in os.listdir(out)
    }


class _InterruptingFile:
    """A real file whose `fail_on`-th write raises KeyboardInterrupt instead."""

    def __init__(self, fh, fail_on: int) -> None:
        self._fh, self._fail_on, self.writes = fh, fail_on, 0

    def write(self, s: str) -> int:
        self.writes += 1
        if self.writes >= self._fail_on:
            raise KeyboardInterrupt
        return self._fh.write(s)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def close(self) -> None:
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self._fh.close()


def _interrupt_writes_to(monkeypatch, target: Path, fail_on: int) -> None:
    """Make memewrap.fimo's `open(target, "w")` interrupt on its fail_on-th write.

    `open` is looked up in the module's globals before builtins, so this reaches
    only fimo.py's own opens; every other path opens normally.
    """

    def fake_open(path, mode="r", *a, **kw):
        # Returned to fimo.py, which closes it in its own `with`.
        fh = builtins.open(path, mode, *a, **kw)  # noqa: SIM115
        if Path(path) == target and "w" in mode:
            return _InterruptingFile(fh, fail_on)
        return fh

    monkeypatch.setattr(fimo_mod, "open", fake_open, raising=False)


@_xf(
    "run_fimo's --oc mode copies fimo.tsv into out_tsv in place, so an interrupt "
    "mid-copy leaves a truncated out_tsv (header only here) that reads as a scan "
    "with fewer hits"
)
def test_run_fimo_oc_interrupted_mid_copy_leaves_no_table(
    inputs, tmp_path, monkeypatch
):
    monkeypatch.setattr("memewrap.fimo.subprocess.run", FakeRun())
    bindir = _stub_bin(tmp_path, {"fimo": "#!/bin/sh\nexit 0\n"})
    out_tsv = tmp_path / "out" / "hits.tsv"

    assert (
        run_fimo(inputs["primary"], inputs["motifs"], out_tsv, meme_bin=bindir)
        == out_tsv
    )
    assert out_tsv.read_text() == FIMO_TSV

    # FIMO exited 0; Ctrl-C lands between the header and the first hit.
    _interrupt_writes_to(monkeypatch, out_tsv, fail_on=2)
    with pytest.raises(KeyboardInterrupt):
        run_fimo(inputs["primary"], inputs["motifs"], out_tsv, meme_bin=bindir)
    leftover = out_tsv.read_text() if out_tsv.exists() else None
    assert leftover is None, f"hits.tsv left behind: {leftover!r}"


# ---------------------------------------------------------------------------
# run_fimo_parallel: children, file handles and the merged table.
# ---------------------------------------------------------------------------


class FakePopen:
    """A FIMO child that runs until communicate()d, waited, or signalled.

    It writes its chunk's rows to the stdout file it is handed at launch, as
    `fimo --text` streams them. `ctl` decides which launch or communicate is
    interrupted.
    """

    def __init__(self, ctl, cmd, stdout=None, stderr=None, text=None, **kw) -> None:
        ctl.stdouts.append(stdout)
        if len(ctl.stdouts) - 1 == ctl.interrupt_launch:
            raise KeyboardInterrupt
        self.ctl, self.args, self.stdout_fh = ctl, list(cmd), stdout
        self.idx = len(ctl.children)
        self.pid = 40000 + self.idx
        self.returncode = None
        self.signalled = False
        self.reaped = False
        self.stderr = io.StringIO("")
        ctl.children.append(self)
        chunk = Path(cmd[-1]).stem
        stdout.write(
            FIMO_TSV.splitlines(keepends=True)[0]
            + f"PLANTED1\tplanted\t{chunk}\t11\t18\t+\t15.2\t1.5e-06\t\tTGTCTCTC\n"
        )
        stdout.flush()

    def _finish(self):
        self.reaped = True
        self.returncode = -9 if self.signalled else 0
        return self.returncode

    def communicate(self, input=None, timeout=None):
        if self.idx == self.ctl.interrupt_communicate and not self.signalled:
            self.ctl.interrupt_communicate = None
            raise KeyboardInterrupt
        self._finish()
        return None, ""

    def wait(self, timeout=None):
        return self._finish()

    def poll(self):
        return self.returncode

    def kill(self):
        self.signalled = True

    terminate = kill

    def send_signal(self, sig):
        self.signalled = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.wait()


class PopenCtl:
    def __init__(self) -> None:
        self.children: list[FakePopen] = []
        self.stdouts: list = []
        self.interrupt_launch: int | None = None
        self.interrupt_communicate: int | None = None

    def factory(self, *a, **kw):
        return FakePopen(self, *a, **kw)

    def reset(self) -> None:
        self.children.clear()
        self.stdouts.clear()


def _merged(n: int) -> str:
    rows = [
        f"PLANTED1\tplanted\tchunk_{i}\t11\t18\t+\t15.2\t1.5e-06\t\tTGTCTCTC\n"
        for i in range(n)
    ]
    return FIMO_TSV.splitlines(keepends=True)[0] + "".join(rows)


@pytest.fixture
def popen_ctl(monkeypatch) -> PopenCtl:
    ctl = PopenCtl()
    monkeypatch.setattr("memewrap.fimo.subprocess.Popen", ctl.factory)
    return ctl


def _good_parallel_run(inputs, out, bindir, ctl) -> None:
    """Positive control: three children launched, each reaped, each file closed."""
    assert (
        run_fimo_parallel(
            inputs["primary"], inputs["motifs"], out, n_chunks=3, meme_bin=bindir
        )
        == out / "fimo.tsv"
    )
    assert (out / "fimo.tsv").read_text() == _merged(3)
    assert [(c.signalled, c.reaped, c.stdout_fh.closed) for c in ctl.children] == [
        (False, True, True)
    ] * 3
    ctl.reset()


@pytest.mark.filterwarnings(NO_QVALUE_WARNING)
@_xf(
    "run_fimo_parallel waits on its children one by one with no cleanup, so a "
    "KeyboardInterrupt while waiting on chunk 0 leaves every child unkilled, "
    "unreaped and writing into outdir, with their stdout files open"
)
def test_parallel_interrupted_while_waiting_stops_every_child(
    inputs, tmp_path, popen_ctl
):
    bindir = _stub_bin(tmp_path, {"fimo": "#!/bin/sh\nexit 0\n"})
    out = tmp_path / "out"
    _good_parallel_run(inputs, out, bindir, popen_ctl)

    popen_ctl.interrupt_communicate = 0
    with pytest.raises(KeyboardInterrupt):
        run_fimo_parallel(
            inputs["primary"], inputs["motifs"], out, n_chunks=3, meme_bin=bindir
        )
    assert (out / "fimo.tsv").exists() is False
    assert [
        (c.signalled, c.reaped, c.stdout_fh.closed) for c in popen_ctl.children
    ] == [(True, True, True)] * 3


@pytest.mark.filterwarnings(NO_QVALUE_WARNING)
@_xf(
    "run_fimo_parallel launches children with no cleanup, so an interrupt while "
    "launching chunk 2 leaves chunks 0-1 running unreaped and chunk 2's stdout "
    "file open"
)
def test_parallel_interrupted_while_launching_stops_launched_children(
    inputs, tmp_path, popen_ctl
):
    bindir = _stub_bin(tmp_path, {"fimo": "#!/bin/sh\nexit 0\n"})
    out = tmp_path / "out"
    _good_parallel_run(inputs, out, bindir, popen_ctl)

    popen_ctl.interrupt_launch = 2
    with pytest.raises(KeyboardInterrupt):
        run_fimo_parallel(
            inputs["primary"], inputs["motifs"], out, n_chunks=3, meme_bin=bindir
        )
    assert len(popen_ctl.children) == 2
    assert (out / "fimo.tsv").exists() is False
    assert [(c.signalled, c.reaped) for c in popen_ctl.children] == [(True, True)] * 2
    assert [fh.closed for fh in popen_ctl.stdouts] == [True] * 3


@pytest.mark.filterwarnings(NO_QVALUE_WARNING)
@_xf(
    "merge_fimo_tsvs writes outdir/fimo.tsv in place, so an interrupt mid-merge "
    "leaves a header-only fimo.tsv after run_fimo_parallel raised, against its "
    "docstring"
)
def test_parallel_interrupted_mid_merge_leaves_no_table(
    inputs, tmp_path, popen_ctl, monkeypatch
):
    bindir = _stub_bin(tmp_path, {"fimo": "#!/bin/sh\nexit 0\n"})
    out = tmp_path / "out"
    _good_parallel_run(inputs, out, bindir, popen_ctl)

    _interrupt_writes_to(monkeypatch, out / "fimo.tsv", fail_on=2)
    with pytest.raises(KeyboardInterrupt):
        run_fimo_parallel(
            inputs["primary"], inputs["motifs"], out, n_chunks=3, meme_bin=bindir
        )
    # Every child finished before the merge began: nothing else to clean up.
    assert [(c.reaped, c.stdout_fh.closed) for c in popen_ctl.children] == [
        (True, True)
    ] * 3
    merged = out / "fimo.tsv"
    leftover = merged.read_text() if merged.exists() else None
    assert leftover is None, f"fimo.tsv left behind: {leftover!r}"


# ---------------------------------------------------------------------------
# Real processes: /bin/sh stand-ins, real signals.
# ---------------------------------------------------------------------------

# Argument scan shared by the stand-ins: $oc is the --oc/-oc value, $last the
# final argument (FIMO's sequence file).
_STUB_HEAD = """#!/bin/sh
oc=""; prev=""; last=""
for a in "$@"; do
  case "$prev" in --oc|-oc) oc="$a" ;; esac
  prev="$a"; last="$a"
done
"""
# Record this process's pid under $MW_PIDDIR, then sleep in the same process
# (exec) so the recorded pid is the one the wrapper holds.
_PID_AND_HANG = (
    'echo $$ > "$MW_PIDDIR/$1.tmp" && mv "$MW_PIDDIR/$1.tmp" "$MW_PIDDIR/$1"\n'
    "exec sleep 30\n"
)


def _stub(body: str) -> str:
    return _STUB_HEAD + "hang() {\n" + _PID_AND_HANG + "}\n" + body


def _printf(s: str) -> str:
    """A sh printf of `s` (tabs and newlines as escapes, no format directives)."""
    esc = s.replace("%", "%%").replace("\t", "\\t").replace("\n", "\\n")
    return "printf '" + esc + "'"


def _fate(pid: int, within: float = 3.0) -> tuple:
    """How child `pid` ended: ("signal", n), ("exit", code), ("reaped",) if
    something else already collected it, or ("running",) if it is still alive
    `within` seconds on.

    A bounded wait, not a snapshot: on KeyboardInterrupt `subprocess.run` sends
    SIGKILL but, by design (bpo-25942), does not block to reap, so a child can
    be checked in the instant before the kernel finishes it. The bound is how
    long a SIGKILLed process may take to die, never a test budget; it is spent
    in full only on a child nobody stopped.

    Whether `Popen.__exit__` collects the killed child itself within its 0.25 s
    grace wait depends on which `communicate` path ran (with one pipe it does),
    so a stopped stand-in shows as either KILLED or ("reaped",): see STOPPED.
    """
    end = time.monotonic() + within
    while True:
        try:
            done, status = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            return ("reaped",)
        if done:
            if os.WIFSIGNALED(status):
                return ("signal", os.WTERMSIG(status))
            return ("exit", os.WEXITSTATUS(status))
        if time.monotonic() > end:
            return ("running",)
        time.sleep(0.01)


KILLED = ("signal", signal.SIGKILL)
# A stand-in sleeping 30 s that is dead or collected within `_fate`'s bound
# was stopped; "reaped" there can only mean subprocess collected it, killed.
STOPPED = (KILLED, ("reaped",))


@pytest.fixture
def sigint_when(monkeypatch, tmp_path):
    """sigint_when(names): SIGINT the main thread once $MW_PIDDIR holds `names`.

    Sent to the main thread alone, as a Jupyter interrupt or `kill -INT` of the
    Python pid would be; the children do not see it. Returns the thread.
    """
    piddir = tmp_path / "pids"
    piddir.mkdir()
    monkeypatch.setenv("MW_PIDDIR", str(piddir))
    old = signal.signal(signal.SIGINT, signal.default_int_handler)
    main = threading.main_thread().ident

    def arm(names: list[str]) -> threading.Thread:
        def watch() -> None:
            end = time.monotonic() + 20
            while time.monotonic() < end:
                if all((piddir / n).exists() for n in names):
                    signal.pthread_kill(main, signal.SIGINT)
                    return
                time.sleep(0.01)

        t = threading.Thread(target=watch, daemon=True)
        t.start()
        return t

    arm.piddir = piddir
    yield arm
    signal.signal(signal.SIGINT, old)


def _pids(piddir: Path) -> list[int]:
    return sorted(int(p.read_text()) for p in piddir.iterdir() if p.suffix != ".tmp")


SEA_STUB = _stub(
    f'case "$MW_STUB" in\n  ok) {_printf(SEA_TSV)} ;;\n  hang) hang sea ;;\nesac\n'
)


def test_real_sigint_during_run_sea_kills_and_reaps_sea(
    inputs, tmp_path, monkeypatch, sigint_when
):
    """Control for the run_fimo_parallel case below: subprocess.run SIGKILLs its
    child on KeyboardInterrupt, so a single-process wrapper leaves no SEA
    running -- the belief FakeRun's "interrupt" ending encodes."""
    bindir = _stub_bin(tmp_path, {"sea": SEA_STUB})
    out = tmp_path / "out"
    monkeypatch.setenv("MW_STUB", "ok")
    assert (
        run_sea(inputs["primary"], inputs["motifs"], out, meme_bin=bindir)
        == out / "sea.tsv"
    )
    assert (out / "sea.tsv").read_text() == SEA_TSV

    monkeypatch.setenv("MW_STUB", "hang")
    watcher = sigint_when(["sea"])
    with pytest.raises(KeyboardInterrupt):
        run_sea(inputs["primary"], inputs["motifs"], out, meme_bin=bindir)
    watcher.join()
    (pid,) = _pids(sigint_when.piddir)
    assert _fate(pid) in STOPPED
    assert sorted(os.listdir(out)) == []


STREME_STUB = _stub(
    f'{_printf(STREME_TXT)} > "$oc/streme.txt"\n'
    'case "$MW_STUB" in hang) hang streme ;; esac\n'
)


@_xf(_STREME_KI_LEAVES)
def test_real_sigint_after_streme_wrote_its_table_leaves_no_table(
    inputs, tmp_path, monkeypatch, sigint_when
):
    bindir = _stub_bin(tmp_path, {"streme": STREME_STUB})
    out = tmp_path / "out"
    monkeypatch.setenv("MW_STUB", "ok")
    assert (
        run_streme(inputs["primary"], inputs["control"], out, meme_bin=bindir)
        == out / "streme.txt"
    )
    assert (out / "streme.txt").read_text() == STREME_TXT

    # STREME writes streme.txt, then is interrupted before it exits.
    monkeypatch.setenv("MW_STUB", "hang")
    watcher = sigint_when(["streme"])
    with pytest.raises(KeyboardInterrupt):
        run_streme(inputs["primary"], inputs["control"], out, meme_bin=bindir)
    watcher.join()
    (pid,) = _pids(sigint_when.piddir)
    assert _fate(pid) in STOPPED  # subprocess.run did kill STREME
    leftover = (
        (out / "streme.txt").read_text() if (out / "streme.txt").exists() else None
    )
    assert leftover is None, f"streme.txt left behind: {leftover!r}"


TOMTOM_STUB = _stub(
    'case "$MW_STUB" in\n'
    f'  ok) {_printf(TOMTOM_TSV)} > "$oc/tomtom.tsv" ;;\n'
    f'  killed) {_printf(_half(TOMTOM_TSV))} > "$oc/tomtom.tsv"; kill -9 $$ ;;\n'
    "esac\n"
)


@_xf(_TOMTOM_LEAVES)
def test_real_tomtom_sigkilled_mid_write_leaves_no_table(inputs, tmp_path, monkeypatch):
    bindir = _stub_bin(tmp_path, {"tomtom": TOMTOM_STUB})
    out = tmp_path / "out"
    q, t = inputs["query"], inputs["target"]
    monkeypatch.setenv("MW_STUB", "ok")
    assert run_tomtom(q, t, out, meme_bin=bindir) == out / "tomtom.tsv"
    assert (out / "tomtom.tsv").read_text() == TOMTOM_TSV

    monkeypatch.setenv("MW_STUB", "killed")
    with pytest.raises(TomtomError) as e:
        run_tomtom(q, t, out, meme_bin=bindir)
    cmd = [
        str(bindir / "tomtom"), "-oc", str(out), "-thresh", "0.5", "-dist", "ed",
        "-min-overlap", "4", str(q), str(t),
    ]  # fmt: skip
    # The kernel's answer for a SIGKILLed child: returncode -9, no stderr.
    assert str(e.value) == f"tomtom exited -9\n  command: {' '.join(cmd)}\n  stderr: "
    leftover = (
        (out / "tomtom.tsv").read_text() if (out / "tomtom.tsv").exists() else None
    )
    assert leftover is None, f"tomtom.tsv left behind: {leftover!r}"


FIMO_ROW = "PLANTED1\tplanted\t%s\t11\t18\t+\t15.2\t1.5e-06\t\tTGTCTCTC\n"
FIMO_HEADER = FIMO_TSV.splitlines(keepends=True)[0]
FIMO_STUB = _stub(
    'chunk=$(basename "$last" .fa)\n'
    "rows() {\n"
    f"  {_printf(FIMO_HEADER)}\n"
    "  printf '" + FIMO_ROW.replace("\t", "\\t").replace("\n", "\\n") + '\' "$chunk"\n'
    "}\n"
    'case "$MW_STUB" in\n'
    "  ok) rows ;;\n"
    '  hang) rows; hang "$chunk" ;;\n'
    '  killone) if [ "$chunk" = chunk_1 ]; then kill -9 $$; fi; rows ;;\n'
    "esac\n"
)


@_xf(
    "run_fimo(text=True) leaves .<name>.part, holding the interrupted FIMO's "
    "partial stdout, when SIGINT interrupts subprocess.run"
)
def test_real_sigint_during_run_fimo_text_leaves_no_part_file(
    inputs, tmp_path, monkeypatch, sigint_when
):
    bindir = _stub_bin(tmp_path, {"fimo": FIMO_STUB})
    out = tmp_path / "out"
    out_tsv = out / "hits.tsv"
    monkeypatch.setenv("MW_STUB", "ok")
    assert (
        run_fimo(
            inputs["primary"], inputs["motifs"], out_tsv, text=True, meme_bin=bindir
        )
        == out_tsv
    )
    assert out_tsv.read_text() == FIMO_HEADER + FIMO_ROW % "primary"

    monkeypatch.setenv("MW_STUB", "hang")
    watcher = sigint_when(["primary"])
    with pytest.raises(KeyboardInterrupt):
        run_fimo(
            inputs["primary"], inputs["motifs"], out_tsv, text=True, meme_bin=bindir
        )
    watcher.join()
    (pid,) = _pids(sigint_when.piddir)
    assert _fate(pid) in STOPPED
    assert sorted(os.listdir(out)) == [], {
        p: (out / p).read_text() for p in os.listdir(out)
    }


@pytest.mark.filterwarnings(NO_QVALUE_WARNING)
def test_real_parallel_one_child_sigkilled_reports_it_and_reaps_the_rest(
    inputs, tmp_path, monkeypatch
):
    bindir = _stub_bin(tmp_path, {"fimo": FIMO_STUB})
    out = tmp_path / "out"
    monkeypatch.setenv("MW_STUB", "ok")
    merged = out / "fimo.tsv"
    assert (
        run_fimo_parallel(
            inputs["primary"], inputs["motifs"], out, n_chunks=3, meme_bin=bindir
        )
        == merged
    )
    assert merged.read_text() == FIMO_HEADER + "".join(
        FIMO_ROW % f"chunk_{i}" for i in range(3)
    )

    monkeypatch.setenv("MW_STUB", "killone")
    with pytest.raises(FimoError) as e:
        run_fimo_parallel(
            inputs["primary"], inputs["motifs"], out, n_chunks=3, meme_bin=bindir
        )
    assert str(e.value) == "FIMO chunk(s) failed:\n  fimo_1.txt (rc=-9): "
    assert merged.exists() is False
    # The surviving chunks ran to completion and were collected, not orphaned.
    assert (out / "fimo_0.txt").read_text() == FIMO_HEADER + FIMO_ROW % "chunk_0"
    assert (out / "fimo_2.txt").read_text() == FIMO_HEADER + FIMO_ROW % "chunk_2"


@pytest.mark.filterwarnings(NO_QVALUE_WARNING)
@_xf(
    "run_fimo_parallel does not stop its children on KeyboardInterrupt: after "
    "SIGINT to Python every FIMO child is still running, unreaped"
)
def test_real_sigint_during_parallel_scan_leaves_no_child_running(
    inputs, tmp_path, monkeypatch, sigint_when
):
    bindir = _stub_bin(tmp_path, {"fimo": FIMO_STUB})
    out = tmp_path / "out"
    monkeypatch.setenv("MW_STUB", "ok")
    assert (
        run_fimo_parallel(
            inputs["primary"], inputs["motifs"], out, n_chunks=3, meme_bin=bindir
        )
        == out / "fimo.tsv"
    )

    monkeypatch.setenv("MW_STUB", "hang")
    watcher = sigint_when(["chunk_0", "chunk_1", "chunk_2"])
    pids: list[int] = []
    try:
        with pytest.raises(KeyboardInterrupt):
            run_fimo_parallel(
                inputs["primary"], inputs["motifs"], out, n_chunks=3, meme_bin=bindir
            )
        watcher.join()
        pids = _pids(sigint_when.piddir)
        assert len(pids) == 3
        assert (out / "fimo.tsv").exists() is False
        # A fix may SIGTERM or SIGKILL; either way none may still be running.
        assert [pid for pid in pids if _fate(pid, within=1.0) == ("running",)] == []
    finally:
        for pid in pids:  # never leave a stand-in behind, pass or fail
            try:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            except (ProcessLookupError, ChildProcessError):
                pass
