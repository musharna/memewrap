"""State-machine audit: every wrapper's run lifecycle, walked through its states.

memewrap has no status field; its state lives on disk. Each wrapper owns one
output path (`streme.txt`, `tomtom.tsv`, FIMO's `out_tsv` / merged `fimo.tsv`,
`sea.tsv`, `ame.tsv`) whose state after a call is the wrapper's contract:

    absent | an EARLIER run's table | THIS run's table

and each call ends in exactly one way:

    refused before launch   (bad argument, missing input, tool not found)
    launched -> exit 0 with a table      -> THIS run's table, returned
    launched -> exit 0 without a table   -> raises, absent
    launched -> exit != 0                -> raises, absent
    launched -> dies in launch / interrupted (OSError, KeyboardInterrupt)
                                          -> raises, absent

A refusal before launch must leave the earlier table where it is; anything
after launch must leave no table but this run's. The tests here drive each
wrapper through those transitions in sequence over ONE output directory -- a
good run, then an ending, then a retry -- because a state left behind by one
call is only visible to the next.

`run_fimo_parallel` adds a process lifecycle: chunks launched, collected,
failed or cancelled. Every chunk it starts must be waited for and every file it
opens closed, however the call ends.

Every MEME binary is replaced at `subprocess.run` / `subprocess.Popen`; the
`meme_bin` fixture provides executables that exit 99 if anything ever runs them
unpatched. Nothing here touches the network.

Tests marked `xfail(strict=True)` reproduce a bug in the current code; each
reason names it. They fail for that reason today and will XPASS (and so fail
the strict run) once it is fixed, at which point the marker comes off.
"""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from conftest import PLANTED_MOTIF, write_fasta
from memewrap import (
    AME_SHUFFLE,
    AmeError,
    MemeToolNotFound,
    SeaError,
    StremeError,
    TomtomError,
    match_count,
    read_ame,
    read_sea,
    run_ame,
    run_fimo,
    run_fimo_parallel,
    run_sea,
    run_streme,
    run_tomtom,
)
from memewrap.fimo import NO_QVALUES_IN_TEXT_MODE, FimoError, merge_fimo_tsvs
from memewrap.motifdb import MotifDb, verify_meme_db
from memewrap.tools import find_tool, require_tools, verify_tools

_REAL_RUN = subprocess.run
_REAL_POPEN = subprocess.Popen

# The stand-in for every MEME binary: prints the stdout and stderr it is
# handed, exits with the status it is handed.
_STUB = (
    "import sys; sys.stdout.write(sys.argv[1]); sys.stderr.write(sys.argv[2]); "
    "sys.exit(int(sys.argv[3]))"
)
# A chunk scan that is still running when the wrapper gives up on it.
_SLEEPER = [sys.executable, "-I", "-S", "-c", "import time; time.sleep(60)"]

TOOLS = ("streme", "tomtom", "fimo", "sea", "ame")


def _not_found(name: str, *searched) -> str:
    return (
        f"MEME-suite tool {name!r} not found (searched: "
        f"{', '.join(str(s) for s in searched)}). "
        f"Point at the install with the MEME_BIN environment variable or the "
        f"meme_bin= argument, e.g. MEME_BIN=~/miniconda3/envs/meme-suite/bin"
    )


# --------------------------------------------------------------------------
# Output tables. Headers are MEME 5.5.9's, byte for byte (see the per-tool
# test modules, which captured them from the real binaries).
# --------------------------------------------------------------------------

SEA_HEADER = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
)
SEA_RUN1 = (
    SEA_HEADER
    + "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16\t"
    "1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23\n"
)
SEA_RUN2 = (
    SEA_HEADER
    + "1\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t12\t6.67\t24\t13.33\t0.52\t-1e-06\t"
    "9.89e-1\t-0.01\t1.98e0\t0.68\t9.89e-1\t-0.01\n"
)

AME_HEADER = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
)
AME_RUN1 = (
    AME_HEADER
    + "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t4.37e-97\t8.08e-95\t1.62e-94\t"
    "185\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
)
AME_RUN2 = (
    AME_HEADER + "1\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t1.00e0\t1.00e0\t2.00e0\t"
    "1\t200\t200\t200\t224\t0\t0.00\t1\t0.50\n"
)

TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)
# A query motif matching its target (q well under 0.1): match_count 1.
TT_MATCH = (
    TT_HEADER
    + "PLANTED1\tPLANTED1\t0\t3.05173e-05\t3.05173e-05\t6.10347e-05\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
)
# The same query against an unrelated target (q ~ 1): match_count 0.
TT_NO_MATCH = (
    TT_HEADER
    + "PLANTED1\tOTHER1\t0\t0.964685\t0.964685\t0.999992\t8\tTGTCTCTC\tGGGGTTTT\t-\n"
)

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
FIMO_TEXT = (
    FIMO_HEADER
    + "PLANTED1\tplanted\ts1\t5\t12\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    + "PLANTED1\tplanted\ts2\t3\t10\t-\t16\t1.47e-05\t\tTGTCTCTC\n"
)
FIMO_OC_ROWS = (
    FIMO_HEADER
    + "PLANTED1\tplanted\ts1\t5\t12\t+\t16\t1.47e-05\t0.00022\tTGTCTCTC\n"
    + "PLANTED1\tplanted\ts2\t3\t10\t-\t16\t1.47e-05\t0.00022\tTGTCTCTC\n"
)
FIMO_OC_TSV = (
    FIMO_OC_ROWS
    + "\n# FIMO (Find Individual Motif Occurrences): Version 5.5.9\n"
    + "# fimo --oc oc --thresh 1e-4 --max-stored-scores 100000 planted.meme two.fa\n"
)


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------


@pytest.fixture
def meme_bin(tmp_path, monkeypatch) -> Path:
    """A directory holding every MEME tool, each exiting 99 if it ever runs.

    PATH and MEME_BIN hold nothing, so `meme_bin=` is the only way to a tool.
    """
    d = tmp_path / "meme_bin"
    d.mkdir()
    for name in TOOLS:
        exe = d / name
        exe.write_text(
            f"#!/bin/sh\necho 'stub {name} ran: subprocess is not patched' >&2\n"
            "exit 99\n"
        )
        exe.chmod(0o755)
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty_PATH"))
    return d


@dataclass
class FakeRun:
    """`subprocess.run` for every wrapper: records argv, answers as told.

    On a call carrying `oc_flag`, writes `oc_files` into that directory first,
    as the binary would. The wrapper's own keyword arguments go to the REAL
    subprocess.run around a stub process, so capture_output / stdout= / text=
    keep their real meaning. `raises` stands for a binary that never starts
    (OSError from exec) or a run the caller interrupts (KeyboardInterrupt).
    """

    oc_flag: str
    oc_files: dict[str, str] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    raises: BaseException | None = None
    argvs: list[list[str]] = field(default_factory=list)

    def run(self, cmd, **kwargs):
        argv = [str(a) for a in cmd]
        self.argvs.append(argv)
        if self.raises is not None:
            raise self.raises
        if self.oc_flag in argv:
            oc = Path(argv[argv.index(self.oc_flag) + 1])
            oc.mkdir(parents=True, exist_ok=True)
            for name, body in self.oc_files.items():
                (oc / name).write_text(body)
        stub = [sys.executable, "-I", "-S", "-c", _STUB]
        return _REAL_RUN(
            [*stub, self.stdout, self.stderr, str(self.returncode)], **kwargs
        )

    def answer(self, *, oc_files=None, stdout="", stderr="", returncode=0, raises=None):
        self.oc_files = dict(oc_files or {})
        self.stdout, self.stderr = stdout, stderr
        self.returncode, self.raises = returncode, raises


@pytest.fixture
def fake_run(meme_bin, monkeypatch):
    def make(oc_flag: str, **answer) -> FakeRun:
        fake = FakeRun(oc_flag)
        fake.answer(**answer)
        monkeypatch.setattr(subprocess, "run", fake.run)
        return fake

    return make


def _hits(chunk: Path) -> str:
    """What `fimo --text` prints for a chunk: a row per sequence carrying
    PLANTED_MOTIF under the header, or NOTHING at all when none does."""
    rows = []
    for rec in chunk.read_text().split(">")[1:]:
        name, seq = rec.split("\n", 1)
        if PLANTED_MOTIF in seq.replace("\n", ""):
            rows.append(
                f"PLANTED1\tplanted\t{name}\t5\t12\t+\t16\t1.47e-05\t\t{PLANTED_MOTIF}\n"
            )
    return FIMO_HEADER + "".join(rows) if rows else ""


class _InterruptedPopen(_REAL_POPEN):
    """A chunk whose collection the caller interrupts."""

    def communicate(self, *args, **kwargs):
        raise KeyboardInterrupt


@dataclass
class FakePopen:
    """`subprocess.Popen` for run_fimo_parallel.

    By default each chunk answers as `fimo --text` would, at once. With
    `sleep=True` every chunk is a long scan still running when the wrapper
    stops collecting; `fail_at` makes that launch raise `launch_error`, and
    `interrupt_at` makes collecting that chunk raise KeyboardInterrupt.
    Every process and stdout handle is recorded so the test can see whether
    the wrapper reaped and closed them, and the fixture cleans up after it.
    """

    fail: dict[str, tuple[str, int]] = field(default_factory=dict)
    sleep: bool = False
    fail_at: int | None = None
    launch_error: BaseException | None = None
    interrupt_at: int | None = None
    argvs: list[list[str]] = field(default_factory=list)
    procs: list[subprocess.Popen] = field(default_factory=list)
    stdouts: list = field(default_factory=list)

    def popen(self, cmd, **kwargs):
        argv = [str(a) for a in cmd]
        i = len(self.argvs)
        self.argvs.append(argv)
        self.stdouts.append(kwargs["stdout"])
        if i == self.fail_at:
            raise self.launch_error
        if self.sleep:
            cls = _InterruptedPopen if i == self.interrupt_at else _REAL_POPEN
            p = cls(_SLEEPER, **kwargs)
        else:
            chunk = Path(argv[-1])
            stderr, rc = self.fail.get(chunk.name, ("", 0))
            out = "" if rc else _hits(chunk)
            p = _REAL_POPEN(
                [sys.executable, "-I", "-S", "-c", _STUB, out, stderr, str(rc)],
                **kwargs,
            )
        self.procs.append(p)
        return p


@pytest.fixture
def fake_popen(meme_bin, monkeypatch):
    fake = FakePopen()
    monkeypatch.setattr(subprocess, "Popen", fake.popen)
    yield fake
    for p in fake.procs:
        if p.poll() is None:
            p.kill()
        p.wait()
        if p.stderr is not None:
            p.stderr.close()
    for fh in fake.stdouts:
        fh.close()


def _fastas(tmp_path):
    return (
        write_fasta(tmp_path / "p.fa", [("a", "ACGT" * 20)]),
        write_fasta(tmp_path / "c.fa", [("b", "TGCA" * 20)]),
    )


def _motifs(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("MEME version 4\n")
    return path


def _corpus(path: Path, n: int, carriers: set[int]) -> Path:
    path.write_text(
        "".join(
            f">s{i}\nAAAA{PLANTED_MOTIF if i in carriers else 'CCCCCCCC'}GGGG\n"
            for i in range(n)
        )
    )
    return path


def _hit(i: int) -> str:
    return f"PLANTED1\tplanted\ts{i}\t5\t12\t+\t16\t1.47e-05\t\t{PLANTED_MOTIF}\n"


# ==========================================================================
# tools: resolution is re-done on every call, never cached
# ==========================================================================


def _exe(d: Path, name: str = "fimo") -> Path:
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text("#!/bin/sh\nexit 0\n")
    p.chmod(0o755)
    return p


def test_find_tool_follows_meme_bin_and_path_as_they_change_between_calls(
    tmp_path, monkeypatch
):
    a, b, c = _exe(tmp_path / "a"), _exe(tmp_path / "b"), _exe(tmp_path / "c")
    monkeypatch.setenv("PATH", str(c.parent))

    monkeypatch.setenv("MEME_BIN", str(a.parent))
    assert find_tool("fimo") == a
    monkeypatch.setenv("MEME_BIN", str(b.parent))
    assert find_tool("fimo") == b
    # An empty MEME_BIN is unset, not "the current directory" -- which holds
    # a fimo here, so reading "" as "." would be seen.
    monkeypatch.chdir(a.parent)
    monkeypatch.setenv("MEME_BIN", "")
    assert find_tool("fimo") == c
    monkeypatch.delenv("MEME_BIN")
    assert find_tool("fimo") == c

    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("fimo")
    assert str(e.value) == _not_found("fimo", "PATH")

    # Recovers at once: a miss is not remembered.
    monkeypatch.setenv("MEME_BIN", str(a.parent))
    assert find_tool("fimo") == a
    # And the argument beats the environment on the very next call.
    assert find_tool("fimo", b.parent) == b


def test_verify_and_require_tools_track_the_execute_bit_between_calls(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    fimo = _exe(tmp_path / "bin")
    d = fimo.parent

    assert verify_tools(("fimo", "sea"), d) == {"fimo": fimo, "sea": None}
    assert require_tools(("fimo",), d) == {"fimo": fimo}

    fimo.chmod(0o644)
    assert verify_tools(("fimo", "sea"), d) == {"fimo": None, "sea": None}
    with pytest.raises(MemeToolNotFound) as e:
        require_tools(("fimo", "sea"), d)
    assert (
        str(e.value)
        == f"missing MEME-suite tools: ['fimo', 'sea'] (searched {d} then PATH)"
    )

    fimo.chmod(0o755)
    assert verify_tools(("fimo", "sea"), d) == {"fimo": fimo, "sea": None}
    assert require_tools(("fimo",), d) == {"fimo": fimo}


# ==========================================================================
# motifdb: a MotifDb is a frozen snapshot of the file at one moment
# ==========================================================================


def _meme_db(n: int) -> str:
    rows = "\n".join(["0.25 0.25 0.25 0.25"] * 4)
    blocks = "".join(
        f"MOTIF M{i} alt\nletter-probability matrix: alength= 4 w= 4\n{rows}\n\n"
        for i in range(n)
    )
    return "MEME version 5.5.9\n\nALPHABET= ACGT\n\n" + blocks


def test_verify_meme_db_reports_each_state_of_the_file_and_keeps_old_snapshots(
    tmp_path,
):
    p = tmp_path / "db.meme"

    absent = verify_meme_db(p)
    assert absent == MotifDb(path=p, n_motifs=0, meme_version=None, exists=False)
    assert absent.ok is False
    with pytest.raises(FileNotFoundError) as e:
        absent.require()
    assert str(e.value) == f"motif database does not exist: {p}"

    p.write_text("<html><body>404 Not Found</body></html>\n")
    html = verify_meme_db(p)
    assert html == MotifDb(path=p, n_motifs=0, meme_version=None, exists=True)
    assert html.ok is False
    with pytest.raises(ValueError) as e:
        html.require()
    assert str(e.value) == (
        f"{p} has no 'MEME version' header -- it is not a MEME-format "
        f"database. A failed download often lands here as an HTML error page."
    )

    p.write_text(_meme_db(3))
    full = verify_meme_db(p)
    assert full == MotifDb(path=p, n_motifs=3, meme_version="5.5.9", exists=True)
    assert full.ok is True
    assert full.require(3) is full

    p.write_text(_meme_db(1))
    truncated = verify_meme_db(p)
    assert truncated == MotifDb(path=p, n_motifs=1, meme_version="5.5.9", exists=True)
    assert truncated.ok is True
    with pytest.raises(ValueError) as e:
        truncated.require(3)
    assert str(e.value) == (
        f"{p} has 1 motifs, expected at least 3. A truncated download parses "
        f"cleanly and simply finds fewer hits, which reads as a biological result."
    )
    # The earlier snapshot did not follow the file.
    assert full.n_motifs == 3 and full.require(3) is full
    with pytest.raises(dataclasses.FrozenInstanceError):
        full.n_motifs = 1  # type: ignore[misc]

    p.unlink()
    assert verify_meme_db(p) == absent


# ==========================================================================
# STREME
# ==========================================================================


def _streme_argv(meme_bin, p, c, out):
    return [
        str(meme_bin / "streme"),
        *("--p", str(p), "--n", str(c), "--oc", str(out)),
        *("--minw", "8", "--maxw", "15", "--dna"),
    ]


def test_streme_refusals_before_launch_leave_the_earlier_streme_txt(
    tmp_path, meme_bin, fake_run
):
    """'Arguments refused before launch leave outdir as it was.' Each refusal
    in turn, after a good run, with a good run after them as the control."""
    p, c = _fastas(tmp_path)
    out = tmp_path / "out"
    fake = fake_run("--oc", oc_files={"streme.txt": "RUN1\n"})
    assert run_streme(p, c, out, meme_bin=meme_bin) == out / "streme.txt"
    assert (out / "streme.txt").read_text() == "RUN1\n"

    refusals = [
        (ValueError, dict(nmotifs=3, thresh=0.05)),
        (ValueError, dict(nmotifs=0)),
        (ValueError, dict(minw=2)),
        (ValueError, dict(minw=9, maxw=8)),
    ]
    for exc, kw in refusals:
        with pytest.raises(exc):
            run_streme(p, c, out, meme_bin=meme_bin, **kw)
        assert (out / "streme.txt").read_text() == "RUN1\n", kw
    with pytest.raises(FileNotFoundError) as e:
        run_streme(tmp_path / "absent.fa", c, out, meme_bin=meme_bin)
    assert str(e.value) == f"primary FASTA does not exist: {tmp_path / 'absent.fa'}"
    nowhere = tmp_path / "nowhere"
    with pytest.raises(MemeToolNotFound) as e:
        run_streme(p, c, out, meme_bin=nowhere)
    assert str(e.value) == _not_found("streme", nowhere, "PATH")

    assert (out / "streme.txt").read_text() == "RUN1\n"
    assert len(fake.argvs) == 1, "a refused call reached STREME"

    fake.answer(oc_files={"streme.txt": "RUN2\n"})
    assert run_streme(p, c, out, meme_bin=meme_bin).read_text() == "RUN2\n"
    assert fake.argvs == [_streme_argv(meme_bin, p, c, out)] * 2


def test_streme_every_ending_in_turn_over_one_outdir(tmp_path, meme_bin, fake_run):
    """good -> exit 1 -> exit 0 writing nothing -> exec failure -> interrupt
    -> good. After each raise, no streme.txt; STREME's other files untouched."""
    p, c = _fastas(tmp_path)
    out = tmp_path / "out"
    argv = _streme_argv(meme_bin, p, c, out)
    fake = fake_run("--oc", oc_files={"streme.txt": "RUN1\n", "streme.html": "<1>"})
    assert run_streme(p, c, out, meme_bin=meme_bin).read_text() == "RUN1\n"

    # STREME 5.5.9 truncates streme.txt to 0 bytes, then exits 1.
    fake.answer(oc_files={"streme.txt": ""}, stderr="ERROR: bad letter\n", returncode=1)
    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, meme_bin=meme_bin)
    assert str(e.value) == (
        f"streme exited 1\n  command: {' '.join(argv)}\n  stderr: ERROR: bad letter"
    )
    assert sorted(f.name for f in out.iterdir()) == ["streme.html"]

    fake.answer()
    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, meme_bin=meme_bin)
    assert str(e.value) == (
        f"streme exited 0 but wrote no streme.txt in {out} (contents: ['streme.html'])"
    )

    for raised in (OSError(8, "Exec format error"), KeyboardInterrupt()):
        fake.answer(oc_files={"streme.txt": "RUN1\n"})
        run_streme(p, c, out, meme_bin=meme_bin)
        fake.answer(raises=raised)
        with pytest.raises(type(raised)):
            run_streme(p, c, out, meme_bin=meme_bin)
        assert sorted(f.name for f in out.iterdir()) == ["streme.html"], raised

    fake.answer(oc_files={"streme.txt": "RUN2\n"})
    assert run_streme(p, c, out, meme_bin=meme_bin).read_text() == "RUN2\n"
    assert (out / "streme.html").read_text() == "<1>"
    assert fake.argvs == [argv] * 8


# ==========================================================================
# TOMTOM / match_count
# ==========================================================================


def _tt_argv(meme_bin, out, q, t, thresh="0.5", no_ssc=False):
    return [
        str(meme_bin / "tomtom"),
        *("-oc", str(out)),
        *(["-no-ssc"] if no_ssc else []),
        *("-thresh", thresh, "-dist", "ed", "-min-overlap", "4", str(q), str(t)),
    ]


def test_run_tomtom_every_ending_in_turn_then_a_retry(tmp_path, meme_bin, fake_run):
    q = _motifs(tmp_path / "q.meme")
    t = _motifs(tmp_path / "t.meme")
    out = tmp_path / "tt"
    argv = _tt_argv(meme_bin, out, q, t)
    fake = fake_run("-oc", oc_files={"tomtom.tsv": TT_MATCH, "tomtom.html": "<1>"})
    assert run_tomtom(q, t, out, meme_bin=meme_bin).read_text() == TT_MATCH

    # TOMTOM leaves -oc as it found it when it fails.
    fake.answer(
        stderr="FATAL: The query motif you specified was not valid.\n", returncode=1
    )
    with pytest.raises(TomtomError) as e:
        run_tomtom(q, t, out, meme_bin=meme_bin)
    assert str(e.value) == (
        f"tomtom exited 1\n  command: {' '.join(argv)}\n"
        "  stderr: FATAL: The query motif you specified was not valid."
    )
    assert sorted(f.name for f in out.iterdir()) == ["tomtom.html"]

    fake.answer()
    with pytest.raises(TomtomError) as e:
        run_tomtom(q, t, out, meme_bin=meme_bin)
    assert str(e.value) == f"tomtom exited 0 but wrote no tomtom.tsv in {out}"
    assert sorted(f.name for f in out.iterdir()) == ["tomtom.html"]

    fake.answer(oc_files={"tomtom.tsv": TT_NO_MATCH})
    assert run_tomtom(q, t, out, meme_bin=meme_bin).read_text() == TT_NO_MATCH
    assert fake.argvs == [argv] * 4


def _default_outdir(fake: FakeRun, query: Path) -> Path:
    """The -oc match_count chose: beside the query. Its name is not pinned
    here -- test_tomtom does that -- so a renaming fix does not touch this file."""
    auto = Path(fake.argvs[-1][fake.argvs[-1].index("-oc") + 1])
    assert auto.parent == query.parent
    return auto


def test_match_count_repeated_with_the_same_arguments_is_idempotent(
    tmp_path, meme_bin, fake_run
):
    q = _motifs(tmp_path / "run" / "query.meme")
    t = _motifs(tmp_path / "streme_a" / "streme.txt")
    fake = fake_run("-oc", oc_files={"tomtom.tsv": TT_MATCH})

    assert match_count(q, t, meme_bin=meme_bin) == 1
    auto = _default_outdir(fake, q)
    first = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    assert match_count(q, t, meme_bin=meme_bin) == 1
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == first
    assert (auto / "tomtom.tsv").read_text() == TT_MATCH
    argv = _tt_argv(meme_bin, auto, q, t, thresh="1.0", no_ssc=True)
    assert fake.argvs == [argv, argv]


def test_match_count_refusal_leaves_the_previous_comparison_and_launches_nothing(
    tmp_path, meme_bin, fake_run
):
    q = _motifs(tmp_path / "run" / "query.meme")
    t = _motifs(tmp_path / "streme_a" / "streme.txt")
    fake = fake_run("-oc", oc_files={"tomtom.tsv": TT_MATCH})
    assert match_count(q, t, meme_bin=meme_bin) == 1
    auto = _default_outdir(fake, q)

    with pytest.raises(ValueError) as e:
        match_count(q, t, q_thresh=0.2, tomtom_thresh=0.1, meme_bin=meme_bin)
    assert str(e.value) == (
        "tomtom_thresh (0.1) is below q_thresh (0.2): TOMTOM would discard "
        "matches this function is meant to count, and the count would silently "
        "be a floor rather than the answer"
    )
    assert (auto / "tomtom.tsv").read_text() == TT_MATCH
    assert len(fake.argvs) == 1

    # A failed rerun of the same comparison leaves no table to be re-read.
    fake.answer(stderr="FATAL\n", returncode=1)
    with pytest.raises(TomtomError):
        match_count(q, t, meme_bin=meme_bin)
    assert sorted(f.name for f in auto.iterdir()) == []


@pytest.mark.xfail(
    strict=True,
    reason="match_count's default outdir is keyed on the target's parent dir, so "
    "targets sharing a directory overwrite each other's tomtom.tsv",
)
def test_match_count_keeps_each_targets_table_when_targets_share_a_directory(
    tmp_path, meme_bin, fake_run
):
    """The docstring: the default outdir is 'named for the target, so repeated
    calls with one query and many targets do not overwrite each other' -- the
    permutation-test pattern, one observed comparison then nulls."""
    q = _motifs(tmp_path / "run" / "query.meme")
    fake = fake_run("-oc")

    # Positive control: STREME-style targets, one directory each.
    fake.answer(oc_files={"tomtom.tsv": TT_MATCH})
    assert (
        match_count(q, _motifs(tmp_path / "obs" / "streme.txt"), meme_bin=meme_bin) == 1
    )
    fake.answer(oc_files={"tomtom.tsv": TT_NO_MATCH})
    assert (
        match_count(q, _motifs(tmp_path / "null" / "streme.txt"), meme_bin=meme_bin)
        == 0
    )
    assert sorted(p.read_text() for p in q.parent.glob("*/tomtom.tsv")) == sorted(
        [TT_MATCH, TT_NO_MATCH]
    )

    # The same two comparisons with the targets side by side in one directory.
    q2 = _motifs(tmp_path / "run2" / "query.meme")
    fake.answer(oc_files={"tomtom.tsv": TT_MATCH})
    assert (
        match_count(
            q2, _motifs(tmp_path / "targets" / "observed.meme"), meme_bin=meme_bin
        )
        == 1
    )
    fake.answer(oc_files={"tomtom.tsv": TT_NO_MATCH})
    assert (
        match_count(
            q2, _motifs(tmp_path / "targets" / "null_1.meme"), meme_bin=meme_bin
        )
        == 0
    )
    assert fake.argvs[2][2] != fake.argvs[3][2], "both comparisons used one -oc"
    assert sorted(p.read_text() for p in q2.parent.glob("*/tomtom.tsv")) == sorted(
        [TT_MATCH, TT_NO_MATCH]
    )


# ==========================================================================
# FIMO: run_fimo
# ==========================================================================


def _scan_inputs(tmp_path, name="two.fa"):
    fa = tmp_path / name
    fa.write_text(">s1\nCCCCTGTCTCTCGGGG\n")
    return fa, _motifs(tmp_path / "planted.meme")


def _hits_files(d: Path) -> list[str]:
    return sorted(n.name for n in d.iterdir() if "hits" in n.name)


def test_run_fimo_switching_modes_into_one_out_tsv_returns_each_runs_own_table(
    tmp_path, meme_bin, fake_run
):
    fa, db = _scan_inputs(tmp_path)
    out = tmp_path / "hits.tsv"
    fake = fake_run("--oc", oc_files={"fimo.tsv": FIMO_OC_TSV}, stdout=FIMO_TEXT)

    assert run_fimo(fa, db, out, text=True, meme_bin=meme_bin).read_text() == FIMO_TEXT
    assert _hits_files(tmp_path) == ["hits.tsv"]
    assert run_fimo(fa, db, out, meme_bin=meme_bin).read_text() == FIMO_OC_ROWS
    assert _hits_files(tmp_path) == [".hits_fimo_oc", "hits.tsv"]
    assert run_fimo(fa, db, out, text=True, meme_bin=meme_bin).read_text() == FIMO_TEXT
    assert [a[1] for a in fake.argvs] == ["--text", "--oc", "--text"]


def test_run_fimo_text_a_failed_run_then_a_retry(tmp_path, meme_bin, fake_run):
    """FIMO streams some rows, then dies: neither its partial stdout nor the
    hidden .part file it went to survives, and a retry lands normally."""
    fa, db = _scan_inputs(tmp_path)
    out = tmp_path / "hits.tsv"
    argv = [str(meme_bin / "fimo"), "--text", "--thresh", "1e-4", str(db), str(fa)]
    fake = fake_run("--oc", stdout=FIMO_TEXT)
    assert run_fimo(fa, db, out, text=True, meme_bin=meme_bin).read_text() == FIMO_TEXT

    fake.answer(stdout=FIMO_HEADER, stderr="Segmentation fault\n", returncode=139)
    with pytest.raises(FimoError) as e:
        run_fimo(fa, db, out, text=True, meme_bin=meme_bin)
    assert str(e.value) == (
        f"fimo exited 139\n  command: {' '.join(argv)}\n  stderr: Segmentation fault"
    )
    assert _hits_files(tmp_path) == []

    fake.answer(stdout=FIMO_TEXT)
    assert run_fimo(fa, db, out, text=True, meme_bin=meme_bin).read_text() == FIMO_TEXT
    assert _hits_files(tmp_path) == ["hits.tsv"]
    assert fake.argvs == [argv] * 3


def test_run_fimo_oc_interrupted_or_unlaunchable_leaves_no_table(
    tmp_path, meme_bin, fake_run
):
    fa, db = _scan_inputs(tmp_path)
    out = tmp_path / "hits.tsv"
    fake = fake_run("--oc", oc_files={"fimo.tsv": FIMO_OC_TSV})
    for raised in (OSError(8, "Exec format error"), KeyboardInterrupt()):
        fake.answer(oc_files={"fimo.tsv": FIMO_OC_TSV})
        assert run_fimo(fa, db, out, meme_bin=meme_bin).read_text() == FIMO_OC_ROWS
        fake.answer(raises=raised)
        with pytest.raises(type(raised)):
            run_fimo(fa, db, out, meme_bin=meme_bin)
        assert not out.exists(), raised


@pytest.mark.xfail(
    strict=True,
    reason="run_fimo --oc reuses its work dir and never clears fimo.tsv there, so a "
    "zero exit that writes no table returns the PREVIOUS scan's hits",
)
def test_run_fimo_oc_zero_exit_without_a_table_after_an_earlier_scan_is_an_error(
    tmp_path, meme_bin, fake_run
):
    """The wrapper's own postcondition ('fimo exited 0 but wrote no ...') is
    defeated by the earlier run's fimo.tsv in the shared work dir."""
    fa1, db = _scan_inputs(tmp_path, "first.fa")
    fa2, _ = _scan_inputs(tmp_path, "second.fa")
    out = tmp_path / "hits.tsv"
    produced = tmp_path / ".hits_fimo_oc" / "fimo.tsv"

    # Positive control: on a clean directory the postcondition fires.
    fake = fake_run("--oc")
    with pytest.raises(FimoError) as e:
        run_fimo(fa1, db, out, meme_bin=meme_bin)
    assert str(e.value) == (
        f"fimo exited 0 but wrote no {produced}\n  command: {' '.join(fake.argvs[-1])}"
    )

    fake.answer(oc_files={"fimo.tsv": FIMO_OC_TSV})
    assert run_fimo(fa1, db, out, meme_bin=meme_bin).read_text() == FIMO_OC_ROWS

    # A different FASTA; FIMO exits 0 and writes nothing this time.
    fake.answer()
    with pytest.raises(FimoError) as e:
        run_fimo(fa2, db, out, meme_bin=meme_bin)
    assert str(e.value) == (
        f"fimo exited 0 but wrote no {produced}\n  command: {' '.join(fake.argvs[-1])}"
    )
    assert not out.exists()


@pytest.mark.xfail(
    strict=True,
    reason="run_fimo(text=True) leaves its .<out>.part file behind when FIMO "
    "cannot be started or the run is interrupted",
)
@pytest.mark.parametrize(
    "raised",
    [OSError(8, "Exec format error"), KeyboardInterrupt()],
    ids=["exec-fails", "interrupted"],
)
def test_run_fimo_text_a_run_that_dies_in_launch_leaves_nothing_named_for_out(
    tmp_path, meme_bin, fake_run, raised
):
    """A FimoError leaves no file named for out_tsv (see the test above); a
    run that dies before FIMO's exit status exists should leave the same."""
    fa, db = _scan_inputs(tmp_path)
    out = tmp_path / "hits.tsv"
    fake = fake_run("--oc", stdout=FIMO_TEXT)
    assert run_fimo(fa, db, out, text=True, meme_bin=meme_bin).read_text() == FIMO_TEXT
    assert _hits_files(tmp_path) == ["hits.tsv"]

    fake.answer(raises=raised)
    with pytest.raises(type(raised)):
        run_fimo(fa, db, out, text=True, meme_bin=meme_bin)
    assert _hits_files(tmp_path) == []


# ==========================================================================
# FIMO: run_fimo_parallel -- the chunk processes' lifecycle
# ==========================================================================


def test_parallel_a_rerun_with_fewer_chunks_merges_only_its_own_chunks(
    tmp_path, fake_popen, meme_bin
):
    db = _motifs(tmp_path / "planted.meme")
    out = tmp_path / "scan"
    big = _corpus(tmp_path / "big.fa", 8, {1, 2, 3, 5, 6, 7})
    with pytest.warns(UserWarning, match="^fimo --text streams hits"):
        merged = run_fimo_parallel(big, db, out, n_chunks=4, meme_bin=meme_bin)
    # Chunk i holds s_i and s_{i+4}.
    assert merged.read_text() == FIMO_HEADER + "".join(
        _hit(i) for i in (1, 5, 2, 6, 3, 7)
    )

    small = _corpus(tmp_path / "small.fa", 2, {0})
    with pytest.warns(UserWarning) as w:
        merged = run_fimo_parallel(small, db, out, n_chunks=4, meme_bin=meme_bin)
    assert [str(x.message) for x in w] == [NO_QVALUES_IN_TEXT_MODE]
    assert merged.read_text() == FIMO_HEADER + _hit(0)
    # The first run's chunks 2 and 3 are still on disk; none of them was merged.
    assert (out / "fimo_3.txt").read_text() == FIMO_HEADER + _hit(3) + _hit(7)
    assert [Path(a[-1]).name for a in fake_popen.argvs[4:]] == [
        "chunk_0.fa",
        "chunk_1.fa",
    ]


def test_parallel_a_failed_scan_then_a_retry(tmp_path, fake_popen, meme_bin):
    db = _motifs(tmp_path / "planted.meme")
    out = tmp_path / "scan"
    fa = _corpus(tmp_path / "in.fa", 4, {0, 1, 2, 3})
    with pytest.warns(UserWarning):
        good = run_fimo_parallel(fa, db, out, n_chunks=2, meme_bin=meme_bin)
    assert good.read_text() == FIMO_HEADER + _hit(0) + _hit(2) + _hit(1) + _hit(3)

    fake_popen.fail = {"chunk_0.fa": ("FATAL: a\n", 1), "chunk_1.fa": ("FATAL: b\n", 2)}
    with pytest.warns(UserWarning), pytest.raises(FimoError) as e:
        run_fimo_parallel(fa, db, out, n_chunks=2, meme_bin=meme_bin)
    assert str(e.value) == (
        "FIMO chunk(s) failed:\n  fimo_0.txt (rc=1): FATAL: a\n  fimo_1.txt (rc=2): FATAL: b"
    )
    assert not good.exists()
    assert [p.returncode for p in fake_popen.procs[2:]] == [1, 2]

    fake_popen.fail = {}
    with pytest.warns(UserWarning):
        again = run_fimo_parallel(fa, db, out, n_chunks=2, meme_bin=meme_bin)
    assert again.read_text() == FIMO_HEADER + _hit(0) + _hit(2) + _hit(1) + _hit(3)
    assert all(fh.closed for fh in fake_popen.stdouts)


def _launched_state(fake: FakePopen) -> tuple[list[bool], list[bool]]:
    """(each started process reaped?, each opened stdout closed?)"""
    return (
        [p.poll() is not None for p in fake.procs],
        [fh.closed for fh in fake.stdouts],
    )


@pytest.mark.xfail(
    strict=True,
    reason="run_fimo_parallel: when launching chunk k raises, chunks 0..k-1 are "
    "left running unwaited and every opened stdout file is leaked",
)
def test_parallel_a_launch_failure_reaps_the_chunks_already_started(
    tmp_path, fake_popen, meme_bin
):
    db = _motifs(tmp_path / "planted.meme")
    fa = _corpus(tmp_path / "in.fa", 3, {0, 1, 2})
    # Positive control: the same scan with every launch succeeding.
    with pytest.warns(UserWarning):
        ok = run_fimo_parallel(fa, db, tmp_path / "ok", n_chunks=3, meme_bin=meme_bin)
    assert ok.read_text() == FIMO_HEADER + _hit(0) + _hit(1) + _hit(2)
    assert _launched_state(fake_popen) == ([True] * 3, [True] * 3)

    # Long scans; the third launch fails (EMFILE: each chunk holds two fds).
    fake_popen.procs.clear(), fake_popen.stdouts.clear()
    fake_popen.sleep = True
    fake_popen.fail_at = 5  # the 6th Popen call overall: chunk 2 of this run
    fake_popen.launch_error = OSError(24, "Too many open files")
    with pytest.warns(UserWarning), pytest.raises(OSError) as e:
        run_fimo_parallel(fa, db, tmp_path / "bad", n_chunks=3, meme_bin=meme_bin)
    assert e.value.errno == 24
    assert len(fake_popen.procs) == 2
    assert _launched_state(fake_popen) == ([True, True], [True, True, True])


@pytest.mark.xfail(
    strict=True,
    reason="run_fimo_parallel: an interrupt while collecting chunk 0 leaves every "
    "chunk process unwaited and every opened stdout file leaked",
)
def test_parallel_an_interrupt_while_collecting_reaps_every_chunk(
    tmp_path, fake_popen, meme_bin
):
    db = _motifs(tmp_path / "planted.meme")
    fa = _corpus(tmp_path / "in.fa", 3, {0, 1, 2})
    with pytest.warns(UserWarning):
        ok = run_fimo_parallel(fa, db, tmp_path / "ok", n_chunks=3, meme_bin=meme_bin)
    assert ok.read_text() == FIMO_HEADER + _hit(0) + _hit(1) + _hit(2)

    fake_popen.procs.clear(), fake_popen.stdouts.clear()
    fake_popen.sleep = True
    fake_popen.interrupt_at = 3  # chunk 0 of this run
    with pytest.warns(UserWarning), pytest.raises(KeyboardInterrupt):
        run_fimo_parallel(fa, db, tmp_path / "bad", n_chunks=3, meme_bin=meme_bin)
    assert not (tmp_path / "bad" / "fimo.tsv").exists()
    assert _launched_state(fake_popen) == ([True] * 3, [True] * 3)


def test_merging_twice_into_one_file_replaces_it(tmp_path):
    a = tmp_path / "a.txt"
    a.write_text(FIMO_HEADER + _hit(0))
    b = tmp_path / "b.txt"
    b.write_text(FIMO_HEADER + _hit(1))
    merged = tmp_path / "m.tsv"
    assert merge_fimo_tsvs([a, b], merged).read_text() == FIMO_HEADER + _hit(0) + _hit(
        1
    )
    assert merge_fimo_tsvs([b], merged).read_text() == FIMO_HEADER + _hit(1)
    assert merge_fimo_tsvs([], merged).read_text() == ""


# ==========================================================================
# SEA
# ==========================================================================


def test_sea_refusals_before_launch_leave_the_earlier_table(
    tmp_path, meme_bin, fake_run
):
    p, c = _fastas(tmp_path)
    db = _motifs(tmp_path / "db.meme")
    out = tmp_path / "sea"
    fake = fake_run("--oc", stdout=SEA_RUN1)
    assert run_sea(p, db, out, control=c, meme_bin=meme_bin).read_text() == SEA_RUN1

    refusals = [
        (ValueError, dict(threshold_on="fdr"), "threshold_on must be one of ['evalue', 'pvalue', 'qvalue'], got 'fdr'"),
        (ValueError, dict(thresh=0), "thresh must be positive, got 0"),
        (ValueError, dict(thresh=2, threshold_on="qvalue"), "thresh must be in (0, 1] when threshold_on='qvalue', got 2; only an E-value threshold may exceed 1"),
        (FileNotFoundError, dict(control=tmp_path / "x.fa"), f"control FASTA does not exist: {tmp_path / 'x.fa'}"),
        (ValueError, dict(motifs=[]), "no motif files given"),
        (MemeToolNotFound, dict(meme_bin=tmp_path / "nowhere"), _not_found("sea", tmp_path / "nowhere", "PATH")),
    ]  # fmt: skip
    for exc, kw, msg in refusals:
        args = {"control": c, "meme_bin": meme_bin, **kw}
        motifs = args.pop("motifs", db)
        with pytest.raises(exc) as e:
            run_sea(p, motifs, out, **args)
        assert str(e.value) == msg
        assert (out / "sea.tsv").read_text() == SEA_RUN1, kw
    assert len(fake.argvs) == 1

    fake.answer(stdout=SEA_RUN2)
    assert run_sea(p, db, out, control=c, meme_bin=meme_bin).read_text() == SEA_RUN2


def test_sea_every_ending_in_turn_over_one_outdir(tmp_path, meme_bin, fake_run):
    p, c = _fastas(tmp_path)
    db = _motifs(tmp_path / "db.meme")
    out = tmp_path / "sea"
    tsv = out / "sea.tsv"
    argv = [
        str(meme_bin / "sea"),
        "--text",
        "--p",
        str(p),
        "--n",
        str(c),
        "--m",
        str(db),
    ]
    cmd = " ".join(argv)
    fake = fake_run("--oc", stdout=SEA_RUN1)
    assert run_sea(p, db, out, control=c, meme_bin=meme_bin).read_text() == SEA_RUN1

    fake.answer(stdout=SEA_RUN2, stderr="FATAL: boom\n", returncode=1)
    with pytest.raises(SeaError) as e:
        run_sea(p, db, out, control=c, meme_bin=meme_bin)
    assert str(e.value) == f"sea exited 1\n  command: {cmd}\n  stderr: FATAL: boom"
    assert not tsv.exists()

    # A header behind a blank line parses as a table; it must not be kept.
    fake.answer(stdout="\n" + SEA_HEADER, stderr="odd\n")
    with pytest.raises(SeaError) as e:
        run_sea(p, db, out, control=c, meme_bin=meme_bin)
    assert str(e.value) == (
        f"sea exited 0 but produced no results table at {tsv}\n"
        f"  command: {cmd}\n  stderr: odd"
    )
    assert not tsv.exists()

    for raised in (OSError(8, "Exec format error"), KeyboardInterrupt()):
        fake.answer(stdout=SEA_RUN1)
        run_sea(p, db, out, control=c, meme_bin=meme_bin)
        fake.answer(raises=raised)
        with pytest.raises(type(raised)):
            run_sea(p, db, out, control=c, meme_bin=meme_bin)
        assert not tsv.exists(), raised

    # --oc: SEA writes the table itself.
    fake.answer(oc_files={"sea.tsv": SEA_RUN2, "sequences.tsv": "x\n"})
    assert run_sea(p, db, out, control=c, text=False, meme_bin=meme_bin) == tsv
    assert list(read_sea(tsv)["ID"]) == ["DECOY1"]
    fake.answer(stdout=SEA_RUN1)
    assert run_sea(p, db, out, control=c, meme_bin=meme_bin).read_text() == SEA_RUN1
    assert fake.argvs[-2][1:3] == ["--oc", str(out)]


# ==========================================================================
# AME
# ==========================================================================


def _ame_argv(meme_bin, control, seqs, db, mode=("--text",)):
    return [str(meme_bin / "ame"), *mode, "--control", str(control), str(seqs), str(db)]


def test_ame_every_ending_in_turn_over_one_outdir(tmp_path, meme_bin, fake_run):
    s, c = _fastas(tmp_path)
    db = _motifs(tmp_path / "db.meme")
    out = tmp_path / "ame"
    tsv = out / "ame.tsv"
    cmd = " ".join(_ame_argv(meme_bin, c, s, db))
    fake = fake_run("--oc", stdout=AME_RUN1)
    assert run_ame(s, db, out, control=c, meme_bin=meme_bin).read_text() == AME_RUN1

    # Refused before launch: the table stays.
    with pytest.raises(FileNotFoundError) as e:
        run_ame(s, db, out, control=tmp_path / "x.fa", meme_bin=meme_bin)
    assert str(e.value) == f"control FASTA does not exist: {tmp_path / 'x.fa'}"
    with pytest.raises(MemeToolNotFound):
        run_ame(s, db, out, control=c, meme_bin=tmp_path / "nowhere")
    assert tsv.read_text() == AME_RUN1
    assert len(fake.argvs) == 1

    fake.answer(stdout=AME_RUN2, stderr="FATAL: boom\n", returncode=1)
    with pytest.raises(AmeError) as e:
        run_ame(s, db, out, control=c, meme_bin=meme_bin)
    assert str(e.value) == f"ame exited 1\n  command: {cmd}\n  stderr: FATAL: boom"
    assert not tsv.exists()

    for raised in (OSError(8, "Exec format error"), KeyboardInterrupt()):
        fake.answer(stdout=AME_RUN1)
        run_ame(s, db, out, control=c, meme_bin=meme_bin)
        fake.answer(raises=raised)
        with pytest.raises(type(raised)):
            run_ame(s, db, out, control=c, meme_bin=meme_bin)
        assert not tsv.exists(), raised

    fake.answer(oc_files={"ame.tsv": AME_RUN2})
    assert (
        run_ame(s, db, out, control=AME_SHUFFLE, text=False, meme_bin=meme_bin) == tsv
    )
    assert list(read_ame(tsv)["motif_ID"]) == ["DECOY1"]
    assert fake.argvs[-1] == _ame_argv(meme_bin, AME_SHUFFLE, s, db, ("--oc", str(out)))
    fake.answer(stdout=AME_RUN1)
    assert run_ame(s, db, out, control=c, meme_bin=meme_bin).read_text() == AME_RUN1


@pytest.mark.xfail(
    strict=True,
    reason="run_ame(text=True) writes AME's stdout to ame.tsv BEFORE checking it "
    "is a table, so a zero exit without one raises AmeError but leaves the file",
)
@pytest.mark.parametrize(
    "stdout", ["", "\n" + AME_HEADER], ids=["empty", "header-behind-blank-line"]
)
def test_ame_zero_exit_without_a_table_leaves_no_ame_tsv(
    tmp_path, meme_bin, fake_run, stdout
):
    """run_sea had this bug and was fixed (CHANGELOG, Unreleased); run_ame,
    which shares the shape, was not. The blank-line case is the bad one: the
    file it leaves reads with read_ame as 'no motif enriched'."""
    s, c = _fastas(tmp_path)
    db = _motifs(tmp_path / "db.meme")
    out = tmp_path / "ame"
    tsv = out / "ame.tsv"
    fake = fake_run("--oc", stdout=AME_RUN1)
    assert run_ame(s, db, out, control=c, meme_bin=meme_bin).read_text() == AME_RUN1

    fake.answer(stdout=stdout, stderr="odd\n")
    with pytest.raises(AmeError) as e:
        run_ame(s, db, out, control=c, meme_bin=meme_bin)
    assert str(e.value) == (
        f"ame exited 0 but produced no results table at {tsv}\n"
        f"  command: {' '.join(_ame_argv(meme_bin, c, s, db))}\n  stderr: odd"
    )
    assert not tsv.exists()
