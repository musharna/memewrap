"""Error-path audit: every raise reachable from memewrap's public entry points.

Each test drives a public function into one of its error paths and asserts the
exception TYPE, the WHOLE message where the wrapper writes it (so the bad input
is named), that nothing was launched or left behind that the caller could read
as a result, and -- in the same test -- that the legitimate call succeeds.

Tests marked `xfail(strict=True)` reproduce a bug that is still in the source.
Each one fails today for the reason in its `reason=`, and `raises=` pins the
failure to the assertion that observes the bug, so an unrelated breakage is a
real failure, not an expected one. When the bug is fixed the test XPASSes,
strict turns that into a failure, and the marker comes off.

## The MEME binaries are replaced, the subprocess module is not

`subprocess.run` / `subprocess.Popen` are swapped for a recorder that notes the
argv the wrapper built and then runs a tiny Python stub through the REAL
`run`/`Popen`, with the wrapper's own keyword arguments. So `capture_output`,
`text`, `check` and `stdout=fh` keep their real meaning. The stub prints the
stdout and stderr it is handed and exits with the status it is handed.

Every reply string below was captured from bioconda MEME 5.5.9 (the version the
rest of the suite and CI use) on 2026-12-15, for the command named beside it,
run on a corpus built with `conftest.make_corpus` exactly as the fixtures build
it. Where a test pins what a real binary does on an error path (SEA's and
AME's `--oc` failure leaving a table behind, AME's `--version` exit 0), that
behaviour was observed on that install, not assumed.
"""

from __future__ import annotations

import errno
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from conftest import write_fasta
from memewrap import (
    AmeError,
    FimoError,
    MemeToolNotFound,
    SeaError,
    StremeError,
    TomtomError,
    build_feature_matrix,
    find_tool,
    match_count,
    read_ame,
    read_sea,
    require_tools,
    run_ame,
    run_fimo,
    run_fimo_parallel,
    run_sea,
    run_streme,
    run_tomtom,
    verify_meme_db,
    verify_tools,
)

# --------------------------------------------------------------------------
# Replies captured from MEME 5.5.9
# --------------------------------------------------------------------------

# `sea --text --p p.fa --n c.fa --m db.meme`, stdout.
SEA_HEADER = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
)
SEA_TSV = (
    SEA_HEADER
    + "1\tdb.meme\tPLANTED1\tplanted\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16\t"
    "1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23\n"
    "2\tdb.meme\tDECOY1\tdecoy\tGATTACAG\t12\t6.67\t24\t13.33\t0.52\t-1e-06\t"
    "9.89e-1\t-0.01\t1.98e0\t0.68\t9.89e-1\t-0.01\n"
    "\n"
    "# SEA (Simple Enrichment Analysis): Version 5.5.9 compiled on May 27 2026 at 12:41:20\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/sea-output-format.html.\n"
    "# sea --text --p p.fa --n c.fa --m db.meme\n"
)
# `ame --text --control c.fa p.fa db.meme`, stdout.
AME_HEADER = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
)
AME_TSV = (
    AME_HEADER
    + "1\tdb.meme\tPLANTED1\tplanted\tTGTCTCTC\t4.37e-97\t8.08e-95\t1.62e-94\t"
    "185\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
    "2\tdb.meme\tDECOY1\tdecoy\tGATTACAG\t1.00e0\t1.00e0\t2.00e0\t"
    "1\t200\t200\t200\t224\t0\t0.00\t1\t0.50\n"
    "\n"
    "# AME (Analysis of Motif Enrichment): Version 5.5.9 compiled on May 27 2026 at 12:40:54\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/ame-output-format.html.\n"
    "# ame --text --control c.fa p.fa db.meme\n"
)
# `tomtom -oc tt -no-ssc -thresh 1.0 -dist ed -min-overlap 4 db.meme db.meme`,
# tt/tomtom.tsv.
TOMTOM_TSV = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\tOverlap\t"
    "Query_consensus\tTarget_consensus\tOrientation\n"
    "PLANTED1\tPLANTED1\t0\t2.86543e-05\t5.73085e-05\t0.000114617\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
    "PLANTED1\tDECOY1\t1\t0.964283\t1.92857\t0.999992\t7\tTGTCTCTC\tCTGTAATC\t-\n"
    "DECOY1\tDECOY1\t0\t3.68411e-05\t7.36822e-05\t0.000147364\t8\tGATTACAG\tGATTACAG\t+\n"
    "DECOY1\tPLANTED1\t1\t0.975457\t1.95091\t0.999997\t7\tGATTACAG\tGAGAGACA\t-\n"
    "\n"
    "# Tomtom (Motif Comparison Tool): Version 5.5.9 compiled on May 27 2026 at 12:41:21\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/tomtom-output-format.html.\n"
    "# tomtom -oc tt -no-ssc -thresh 1.0 -dist ed -min-overlap 4 db.meme db.meme\n"
)
FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
# `fimo --text --thresh 1e-4 db.meme two.fa` (s1 carries the motif, s2 not).
FIMO_TEXT = FIMO_HEADER + "PLANTED1\tplanted\ts1\t5\t12\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
# `fimo --oc foc --thresh 1e-4 --max-stored-scores 100000 db.meme two.fa`,
# foc/fimo.tsv; run_fimo copies it to out_tsv without the blank and # lines.
FIMO_OC_ROWS = (
    FIMO_HEADER + "PLANTED1\tplanted\ts1\t5\t12\t+\t16\t1.47e-05\t0.000528\tTGTCTCTC\n"
)
FIMO_OC_TSV = (
    FIMO_OC_ROWS + "\n"
    "# FIMO (Find Individual Motif Occurrences): Version 5.5.9 compiled on May 27 2026 at 12:41:17\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/fimo-output-format.html#tsv_results.\n"
    "# fimo --oc foc --thresh 1e-4 --max-stored-scores 100000 db.meme two.fa\n"
)
# streme.txt is opaque to run_streme (it checks only that this run wrote it),
# so its content here is a marker, not a capture.
STREME_TXT = "MEME version 5.5.9\n\nMOTIF 1-TGTCTCTC STREME-1\n"

# Failure stderr, each from a command that exits 1.
# `sea --text ... --m p.fa` (a FASTA given as the motif file):
SEA_FAIL_STDERR = (
    "# Checking alphabets in 1 motif files.\n"
    "There were no convincing matches to any MEME Suite motif format.\n"
    "FATAL: No alphabet found in motif file(s).\n\n"
)
# `ame --text --control c.fa p.fa p.fa`:
AME_FAIL_STDERR = (
    "E-value threshold for reporting results: 10\n"
    "Checking alphabets in 1 motif files.\n"
    "There were no convincing matches to any MEME Suite motif format.\n"
    "FATAL: No alphabet found in motif file(s).\n\n"
)
# `sea --oc DIR ...` and `ame --oc DIR ...` on the bioconda 5.5.9 build, whose
# HTML template has no data section. The last lines of stderr; SEA leaves
# DIR/sea.tsv holding SEA_HEADER, AME leaves DIR/ame.tsv at 0 bytes.
TEMPLATE_STDERR = (
    "Bad file name.\nBad file name.\nBad file name.\n"
    "FATAL: Template does not contain data section.\n\n"
)
# `tomtom -oc tt2 -thresh 0.5 -dist ed -min-overlap 4 p.fa db.meme`:
TOMTOM_FAIL_STDERR = (
    "There were no convincing matches to any MEME Suite motif format.\n"
    "Warning: Motif file 'p.fa' contains no valid motifs.\n"
    "Warning: Motif file 'p.fa' contains no loadable motifs.\n"
    "FATAL: The query motif you specified was not valid.\n"
)
# `fimo --text --thresh 1e-4 two.fa two.fa` (a FASTA given as the motif file):
FIMO_FAIL_STDERR = (
    "Warning: text mode turns off computation of q-values\n"
    "There were no convincing matches to any MEME Suite motif format.\n"
    "FATAL: An error occurred reading the motif file.\n\n"
)
# `streme ... --bogus`: STREME prints its own argv[0] first, then the usage
# text; the first line is kept, with argv[0] shortened to the tool name.
STREME_FAIL_STDERR = "streme: unrecognized option '--bogus'\n\n"
# `streme --p short.fa ...` with one 4-bp sequence: exit 1, and STREME has
# already truncated --oc's streme.txt to 0 bytes (an earlier one included).
STREME_SHORT_STDERR = (
    "# Warning: Ignoring sequence '>x' because it is too short (4 < 8).\n"
    "ERROR: No (valid) sequences in multiple FASTA file.\n"
    "ERROR: There was a problem reading the primary sequence file 'short.fa'.\n"
)

# A minimal MEME database. The binaries are replaced, so nothing reads it but
# verify_meme_db; the wrappers only check that it is a file.
DB_TEXT = (
    "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
    "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
    "MOTIF PLANTED1 planted\n"
    "letter-probability matrix: alength= 4 w= 2 nsites= 100 E= 1e-30\n"
    "0.001 0.001 0.001 0.997\n0.001 0.001 0.997 0.001\n"
)

MISSING_TOOL_HINT = (
    "Point at the install with the MEME_BIN environment variable or the "
    "meme_bin= argument, e.g. MEME_BIN=~/miniconda3/envs/meme-suite/bin"
)

# --------------------------------------------------------------------------
# The stand-in binaries
# --------------------------------------------------------------------------

_REAL_RUN = subprocess.run
_REAL_POPEN = subprocess.Popen
_STUB = (
    "import sys; sys.stdout.write(sys.argv[1]); sys.stderr.write(sys.argv[2]); "
    "sys.exit(int(sys.argv[3]))"
)
TOOLS = ("streme", "tomtom", "fimo", "sea", "ame")


@dataclass
class Reply:
    """What one binary invocation prints, exits with, and leaves in its -oc dir."""

    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    oc_files: dict[str, str] = field(default_factory=dict)


class FakeMeme:
    """Records each argv a wrapper launches and answers with `reply`."""

    def __init__(self, bindir: Path) -> None:
        self.bindir = bindir
        self.reply = Reply()
        # run_fimo_parallel: chunk file name -> Reply; others get `reply`.
        self.chunk_replies: dict[str, Reply] = {}
        self.argvs: list[list[str]] = []

    def exe(self, tool: str) -> str:
        return str(self.bindir / tool)

    def _stub(self, r: Reply) -> list[str]:
        return [
            sys.executable,
            "-I",
            "-S",
            "-c",
            _STUB,
            r.stdout,
            r.stderr,
            str(r.returncode),
        ]

    def run(self, cmd, **kwargs):
        argv = [str(a) for a in cmd]
        self.argvs.append(argv)
        for flag in ("--oc", "-oc"):
            if flag in argv and self.reply.oc_files:
                oc = Path(argv[argv.index(flag) + 1])
                oc.mkdir(parents=True, exist_ok=True)
                for name, text in self.reply.oc_files.items():
                    (oc / name).write_text(text)
        return _REAL_RUN(self._stub(self.reply), **kwargs)

    def popen(self, cmd, **kwargs):
        argv = [str(a) for a in cmd]
        self.argvs.append(argv)
        r = self.chunk_replies.get(Path(argv[-1]).name, self.reply)
        return _REAL_POPEN(self._stub(r), **kwargs)


@pytest.fixture
def meme(tmp_path, monkeypatch) -> FakeMeme:
    """All five tools as executables in one meme_bin; none on PATH or MEME_BIN.

    The executables exist so the REAL find_tool resolves them. They exit 99 if
    anything runs them: a patch that stopped binding fails loud.
    """
    bindir = tmp_path / "meme_bin"
    bindir.mkdir()
    for tool in TOOLS:
        exe = bindir / tool
        exe.write_text(
            f"#!/bin/sh\necho 'audit stub {tool} ran: subprocess is not patched' >&2\nexit 99\n"
        )
        exe.chmod(0o755)
    empty = tmp_path / "empty_PATH"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.delenv("MEME_BIN", raising=False)
    fake = FakeMeme(bindir)
    monkeypatch.setattr(subprocess, "run", fake.run)
    return fake


@pytest.fixture
def meme_popen(meme, monkeypatch) -> FakeMeme:
    """`meme`, for run_fimo_parallel. Popen is patched only here: the real
    subprocess.run the stub goes through is itself built on Popen."""
    monkeypatch.setattr(subprocess, "Popen", meme.popen)
    return meme


@dataclass
class Inputs:
    p: Path  # primary FASTA: s1 carries the motif, s2 does not
    c: Path  # control FASTA
    db: Path  # MEME motif database


def _inputs(tmp_path: Path) -> Inputs:
    return Inputs(
        p=write_fasta(
            tmp_path / "p.fa", [("s1", "AAAATGTCTCTCAAAA"), ("s2", "C" * 16)]
        ),
        c=write_fasta(tmp_path / "c.fa", [("b", "TGCA" * 4)]),
        db=_write(tmp_path / "db.meme", DB_TEXT),
    )


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


# Each wrapper's simplest successful call, and the reply that makes it succeed.
CALLS = {
    "streme": (
        lambda i, out, mb, **kw: run_streme(i.p, i.c, out, meme_bin=mb, **kw),
        Reply(oc_files={"streme.txt": STREME_TXT}),
    ),
    "tomtom": (
        lambda i, out, mb, **kw: run_tomtom(i.db, i.db, out, meme_bin=mb, **kw),
        Reply(oc_files={"tomtom.tsv": TOMTOM_TSV}),
    ),
    "fimo": (
        lambda i, out, mb, **kw: run_fimo(
            i.p, i.db, out / "hits.tsv", text=True, meme_bin=mb, **kw
        ),
        Reply(stdout=FIMO_TEXT),
    ),
    "sea": (
        lambda i, out, mb, **kw: run_sea(
            i.p, i.db, out, control=i.c, meme_bin=mb, **kw
        ),
        Reply(stdout=SEA_TSV),
    ),
    "ame": (
        lambda i, out, mb, **kw: run_ame(
            i.p, i.db, out, control=i.c, meme_bin=mb, **kw
        ),
        Reply(stdout=AME_TSV),
    ),
}
# The file each CALLS entry returns, relative to the `out` it is handed.
RESULT = {
    "streme": "streme.txt",
    "tomtom": "tomtom.tsv",
    "fimo": "hits.tsv",
    "sea": "sea.tsv",
    "ame": "ame.tsv",
}


# --------------------------------------------------------------------------
# Cross-cutting: every wrapper
# --------------------------------------------------------------------------


@pytest.mark.parametrize("tool", TOOLS)
def test_a_missing_binary_is_MemeToolNotFound_naming_it_and_where_searched(
    tmp_path, meme, tool
):
    call, ok = CALLS[tool]
    i = _inputs(tmp_path)
    nobin = tmp_path / "nobin"
    nobin.mkdir()
    out = tmp_path / "out"
    with pytest.raises(MemeToolNotFound) as e:
        call(i, out, nobin)
    assert str(e.value) == (
        f"MEME-suite tool {tool!r} not found (searched: {nobin}, PATH). "
        + MISSING_TOOL_HINT
    )
    assert meme.argvs == [], "a binary was launched after the lookup failed"
    # Every wrapper creates `out` before the lookup (only run_streme promises
    # not to; see the xfail below). What must not be there is a result.
    assert not (out / RESULT[tool]).exists()

    # Positive control: the same call, pointed at the install.
    meme.reply = ok
    assert call(i, out, meme.bindir) == out / RESULT[tool]
    assert (out / RESULT[tool]).is_file()
    assert meme.argvs[0][0] == meme.exe(tool)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "run_streme creates outdir before looking up streme, so a missing binary "
        "leaves a new outdir, against its docstring's 'Arguments refused before "
        "launch leave outdir as it was'"
    ),
)
def test_a_missing_streme_leaves_outdir_as_it_was(tmp_path, meme):
    """streme.py:94 promises it; streme.py:118 makes outdir and :121 then
    looks streme up. Raised by the review job on #46. The other wrappers make
    no such promise, so for them a new empty outdir is not claimed as a bug."""
    i = _inputs(tmp_path)
    nobin = tmp_path / "nobin"
    nobin.mkdir()
    out = tmp_path / "out"

    # Positive controls: a good run makes outdir; an argument refusal does not.
    meme.reply = CALLS["streme"][1]
    assert run_streme(i.p, i.c, tmp_path / "good", meme_bin=meme.bindir).is_file()
    with pytest.raises(ValueError):
        run_streme(i.p, i.c, out, nmotifs=0, meme_bin=meme.bindir)
    assert not out.exists()

    with pytest.raises(MemeToolNotFound):
        run_streme(i.p, i.c, out, meme_bin=nobin)
    assert len(meme.argvs) == 1
    assert not out.exists(), f"a call refused before launch created {out}"


STALE_ON_LOOKUP = {
    "tomtom": (
        "run_tomtom looks tomtom up (tomtom.py:89) before removing an earlier "
        "tomtom.tsv (:106), so a missing binary raises and leaves the earlier "
        "run's table, against 'A run that raises leaves no tomtom.tsv'"
    ),
    "fimo": (
        "run_fimo looks fimo up (fimo.py:167) before removing an earlier out_tsv "
        "(:171), so a missing binary raises and leaves the earlier run's table, "
        "against 'A run that raises leaves nothing at out_tsv'"
    ),
}


@pytest.mark.parametrize(
    "tool",
    [
        pytest.param(
            t,
            marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=why),
        )
        for t, why in STALE_ON_LOOKUP.items()
    ],
)
def test_a_missing_binary_does_not_leave_an_earlier_table_in_place(
    tmp_path, meme, tool
):
    """The leave-no-table class LESSONS.md records four times, on the one
    raising path that runs before the cleanup: tomtom.py:68 and fimo.py:157
    promise it for every run that raises. (run_streme scopes its promise to a
    launched STREME; run_sea and run_ame state it only in comments, so they
    are not claimed here.)"""
    call, ok = CALLS[tool]
    i = _inputs(tmp_path)
    out = tmp_path / "out"
    meme.reply = ok
    table = call(i, out, meme.bindir)  # positive control, and the earlier table
    assert table == out / RESULT[tool]
    assert table.is_file()

    nobin = tmp_path / "nobin"
    nobin.mkdir()
    with pytest.raises(MemeToolNotFound) as e:
        call(i, out, nobin)
    assert str(e.value) == (
        f"MEME-suite tool {tool!r} not found (searched: {nobin}, PATH). "
        + MISSING_TOOL_HINT
    )
    assert len(meme.argvs) == 1
    assert not table.exists(), f"the earlier run's {table.name} outlived a raise"


@pytest.mark.parametrize("tool", TOOLS)
def test_an_outdir_that_is_a_file_is_refused_naming_it_before_launch(
    tmp_path, meme, tool
):
    call, ok = CALLS[tool]
    i = _inputs(tmp_path)
    meme.reply = ok
    blocker = _write(tmp_path / "blocker", "not a directory\n")
    with pytest.raises(FileExistsError) as e:
        call(i, blocker, meme.bindir)
    assert e.value.errno == errno.EEXIST
    assert e.value.filename == str(blocker)
    assert blocker.read_text() == "not a directory\n"
    assert meme.argvs == []

    # Positive control: a directory there instead.
    assert call(i, tmp_path / "out", meme.bindir).is_file()


EXTRA_CALLS = {
    "streme": lambda i, out, mb, extra: run_streme(
        i.p, i.c, out, extra=extra, meme_bin=mb
    ),
    "sea": lambda i, out, mb, extra: run_sea(
        i.p, i.db, out, control=i.c, extra=extra, meme_bin=mb
    ),
    "ame": lambda i, out, mb, extra: run_ame(
        i.p, i.db, out, control=i.c, extra=extra, meme_bin=mb
    ),
}
EXTRA_BUG = (
    "extra given as a str is exploded into one argv entry per character "
    "(`cmd += list(extra)`); real AME 5.5.9 exits 1 on extra='--seed 7' with "
    "its usage text, and real SEA (fixed on main by d78ef47) exited 0 with the "
    "seed never applied"
)
# The refusal main's d78ef47 gave run_sea, whole. STREME and AME have none yet,
# so for them the test asks only for a TypeError that names `extra`.
EXTRA_REFUSAL = {
    "sea": (
        "extra must be a list of arguments, got a str: '--seed 7'; "
        "pass ['--seed 7'], or split it into separate items"
    ),
}


@pytest.mark.parametrize(
    "tool",
    [
        pytest.param(
            t,
            marks=()
            if t in EXTRA_REFUSAL
            else pytest.mark.xfail(
                strict=True, raises=pytest.fail.Exception, reason=EXTRA_BUG
            ),
        )
        for t in EXTRA_CALLS
    ],
)
def test_extra_given_as_one_string_is_refused_not_split_into_characters(
    tmp_path, meme, tool
):
    """Open: streme.py:141-142, ame.py:144-145. Fixed: sea.py:164-171."""
    i = _inputs(tmp_path)
    meme.reply = CALLS[tool][1]
    call = EXTRA_CALLS[tool]

    # Positive control: a list reaches the end of the argv as given.
    call(i, tmp_path / "out", meme.bindir, ["--seed", "7"])
    argv = meme.argvs[-1]
    assert argv.count("--seed") == 1
    assert argv[argv.index("--seed") + 1] == "7"

    with pytest.raises(TypeError, match="extra") as e:
        call(i, tmp_path / "out", meme.bindir, "--seed 7")
    assert len(meme.argvs) == 1, f"launched with {meme.argvs[-1]}"
    if tool in EXTRA_REFUSAL:
        assert str(e.value) == EXTRA_REFUSAL[tool]


# --------------------------------------------------------------------------
# tools: find_tool / verify_tools / require_tools
# --------------------------------------------------------------------------


def test_verify_tools_swallows_only_MemeToolNotFound(tmp_path, monkeypatch):
    """verify_tools is the "does not raise" call, but only for a tool that is
    not there. Any other error from the lookup is a real fault and must reach
    the caller of verify_tools and of require_tools."""
    found = tmp_path / "streme"

    def lookup(name, meme_bin=None):
        if name == "tomtom":
            raise MemeToolNotFound("no tomtom")
        if name == "fimo":
            raise PermissionError(f"[Errno 13] Permission denied: '{tmp_path}/fimo'")
        return found

    monkeypatch.setattr("memewrap.tools.find_tool", lookup)
    # Positive control: absent -> None, present -> its path.
    assert verify_tools(("streme", "tomtom")) == {"streme": found, "tomtom": None}

    for f in (verify_tools, require_tools):
        with pytest.raises(PermissionError) as e:
            f(("streme", "fimo"))
        assert str(e.value) == f"[Errno 13] Permission denied: '{tmp_path}/fimo'"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "find_tool returns a relative path for a relative meme_bin; meme_bin='.' "
        "gives bare 'streme', which subprocess looks up on PATH, not in '.'"
    ),
)
def test_a_relative_meme_bin_runs_the_binary_find_tool_checked(
    tmp_path, monkeypatch, meme
):
    """tools.py:84-86. find_tool's docstring promises an ABSOLUTE path.
    Path('.') / 'streme' is Path('streme'), and subprocess on POSIX searches
    PATH for a program name without a slash (execvp). Against real STREME
    5.5.9, run_streme(meme_bin='.') from inside the bin directory, with PATH
    lacking streme, raised FileNotFoundError: 'streme' at the point of use --
    the late OSError tools.py exists to prevent -- and with another streme on
    PATH it would run that one instead."""
    i = _inputs(tmp_path)
    exe = Path(meme.exe("streme"))
    meme.reply = CALLS["streme"][1]

    # Positive control: an absolute meme_bin resolves and runs that file.
    assert find_tool("streme", meme.bindir) == exe
    run_streme(i.p, i.c, tmp_path / "a", meme_bin=meme.bindir)
    assert meme.argvs[-1][0] == str(exe)

    monkeypatch.chdir(meme.bindir)
    run_streme(i.p, i.c, tmp_path / "b", meme_bin=".")
    argv0 = meme.argvs[-1][0]
    assert argv0 == str(exe), (
        f"argv[0] is {argv0!r}; subprocess resolves a slash-free name on PATH"
    )


# --------------------------------------------------------------------------
# motifdb: MotifDb.require
# --------------------------------------------------------------------------


def test_require_names_the_database_in_each_of_its_three_refusals(tmp_path):
    missing = tmp_path / "absent.meme"
    with pytest.raises(FileNotFoundError) as e:
        verify_meme_db(missing).require()
    assert str(e.value) == f"motif database does not exist: {missing}"

    html = _write(tmp_path / "jaspar.meme", "<html><body>404 Not Found</body></html>\n")
    with pytest.raises(ValueError) as e:
        verify_meme_db(html).require()
    assert str(e.value) == (
        f"{html} has no 'MEME version' header -- it is not a MEME-format "
        f"database. A failed download often lands here as an HTML error page."
    )

    db = _write(tmp_path / "db.meme", DB_TEXT)
    with pytest.raises(ValueError) as e:
        verify_meme_db(db).require(expect_min=2)
    assert str(e.value) == (
        f"{db} has 1 motifs, expected at least 2. A truncated download parses "
        f"cleanly and simply finds fewer hits, which reads as a biological result."
    )

    # Positive control: the same database at the count it holds.
    checked = verify_meme_db(db)
    assert checked.require(expect_min=1) is checked


# --------------------------------------------------------------------------
# STREME
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {"nmotifs": 3, "thresh": 0.05},
            "nmotifs and thresh are mutually exclusive: STREME's --nmotifs "
            "overrides --thresh when > 0, so passing both makes thresh inert "
            "and the run stops at a fixed count regardless of significance. "
            "Pass one.",
        ),
        ({"nmotifs": 0}, "nmotifs must be positive, got 0"),
        ({"nmotifs": -2}, "nmotifs must be positive, got -2"),
        ({"minw": 2}, "minw must be >= 3 (STREME's floor), got 2"),
        ({"minw": 8, "maxw": 7}, "maxw (7) is below minw (8)"),
    ],
)
def test_streme_argument_errors_name_the_argument_and_launch_nothing(
    tmp_path, meme, kwargs, message
):
    i = _inputs(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(ValueError) as e:
        run_streme(i.p, i.c, out, meme_bin=meme.bindir, **kwargs)
    assert str(e.value) == message
    assert meme.argvs == []
    assert not out.exists(), "a refused call created outdir"

    # Positive control: boundary values that are legal.
    meme.reply = CALLS["streme"][1]
    assert run_streme(
        i.p, i.c, out, minw=3, maxw=3, nmotifs=1, meme_bin=meme.bindir
    ) == (out / "streme.txt")


def test_streme_names_whichever_fasta_is_missing(tmp_path, meme):
    i = _inputs(tmp_path)
    absent = tmp_path / "absent.fa"
    out = tmp_path / "out"
    for label, args in (("primary", (absent, i.c)), ("control", (i.p, absent))):
        with pytest.raises(FileNotFoundError) as e:
            run_streme(*args, out, meme_bin=meme.bindir)
        assert str(e.value) == f"{label} FASTA does not exist: {absent}"
    assert meme.argvs == []
    assert not out.exists()

    meme.reply = CALLS["streme"][1]
    assert run_streme(i.p, i.c, out, meme_bin=meme.bindir).read_text() == STREME_TXT


def test_streme_failures_carry_the_command_and_what_streme_said(tmp_path, meme):
    i = _inputs(tmp_path)
    out = tmp_path / "out"
    meme.reply = CALLS["streme"][1]
    good = run_streme(i.p, i.c, out, meme_bin=meme.bindir)  # positive control
    assert good.read_text() == STREME_TXT

    meme.reply = Reply(stderr=STREME_FAIL_STDERR, returncode=1)
    with pytest.raises(StremeError) as e:
        run_streme(i.p, i.c, out, extra=["--bogus"], meme_bin=meme.bindir)
    cmd = " ".join(meme.argvs[-1])
    assert meme.argvs[-1][-1] == "--bogus"
    assert str(e.value) == (
        f"streme exited 1\n  command: {cmd}\n  stderr: streme: unrecognized option '--bogus'"
    )
    assert not good.exists()

    # A bad sequence: STREME truncates streme.txt to 0 bytes, then exits 1.
    # That empty file reads as "no motifs found", so it must not survive.
    short = write_fasta(tmp_path / "short.fa", [("x", "ACGT")])
    meme.reply = Reply(
        stderr=STREME_SHORT_STDERR, returncode=1, oc_files={"streme.txt": ""}
    )
    with pytest.raises(StremeError) as e:
        run_streme(short, i.c, out, meme_bin=meme.bindir)
    cmd = " ".join(meme.argvs[-1])
    assert str(e.value) == (
        f"streme exited 1\n  command: {cmd}\n  stderr: {STREME_SHORT_STDERR.strip()}"
    )
    assert not good.exists(), "the 0-byte streme.txt STREME left survived"

    # Exit 0 having written only its HTML: the listing says what IS there.
    meme.reply = Reply(oc_files={"streme.html": "<html/>\n"})
    with pytest.raises(StremeError) as e:
        run_streme(i.p, i.c, out, meme_bin=meme.bindir)
    assert str(e.value) == (
        f"streme exited 0 but wrote no streme.txt in {out} (contents: ['streme.html'])"
    )


# --------------------------------------------------------------------------
# TOMTOM
# --------------------------------------------------------------------------


def test_tomtom_names_each_bad_input_and_launches_nothing(tmp_path, meme):
    i = _inputs(tmp_path)
    absent = tmp_path / "absent.meme"
    out = tmp_path / "out"

    with pytest.raises(FileNotFoundError) as e:
        run_tomtom(absent, i.db, out, meme_bin=meme.bindir)
    assert str(e.value) == f"query motif file does not exist: {absent}"
    # The SECOND target is the missing one: every target is checked.
    with pytest.raises(FileNotFoundError) as e:
        run_tomtom(i.db, [i.db, absent], out, meme_bin=meme.bindir)
    assert str(e.value) == f"target motif file does not exist: {absent}"
    with pytest.raises(ValueError) as e:
        run_tomtom(i.db, [], out, meme_bin=meme.bindir)
    assert str(e.value) == "no target motif files given"
    with pytest.raises(ValueError) as e:
        match_count(i.db, i.db, q_thresh=0.1, tomtom_thresh=0.05, meme_bin=meme.bindir)
    assert str(e.value) == (
        "tomtom_thresh (0.05) is below q_thresh (0.1): TOMTOM would discard "
        "matches this function is meant to count, and the count would silently "
        "be a floor rather than the answer"
    )
    assert meme.argvs == []
    assert not out.exists()

    # Positive control: two targets, both present.
    meme.reply = CALLS["tomtom"][1]
    assert run_tomtom(i.db, [i.db, i.db], out, meme_bin=meme.bindir) == (
        out / "tomtom.tsv"
    )
    assert meme.argvs[-1][-3:] == [str(i.db)] * 3


def test_tomtom_failures_raise_and_match_count_does_not_turn_them_into_zero(
    tmp_path, meme
):
    i = _inputs(tmp_path)
    out = tmp_path / "out"

    # Positive control: both distinct query motifs match below q = 0.1.
    meme.reply = CALLS["tomtom"][1]
    assert match_count(i.db, i.db, outdir=out, meme_bin=meme.bindir) == 2

    meme.reply = Reply(stderr=TOMTOM_FAIL_STDERR, returncode=1)
    for f in (
        lambda: run_tomtom(i.p, i.db, out, meme_bin=meme.bindir),
        lambda: match_count(i.p, i.db, outdir=out, meme_bin=meme.bindir),
    ):
        with pytest.raises(TomtomError) as e:
            f()
        cmd = " ".join(meme.argvs[-1])
        assert str(e.value) == (
            f"tomtom exited 1\n  command: {cmd}\n  stderr: {TOMTOM_FAIL_STDERR.strip()}"
        )
        assert not (out / "tomtom.tsv").exists()

    meme.reply = Reply(oc_files={"tomtom.html": "<html/>\n"})
    for f in (
        lambda: run_tomtom(i.db, i.db, out, meme_bin=meme.bindir),
        lambda: match_count(i.db, i.db, outdir=out, meme_bin=meme.bindir),
    ):
        with pytest.raises(TomtomError) as e:
            f()
        assert str(e.value) == f"tomtom exited 0 but wrote no tomtom.tsv in {out}"


# --------------------------------------------------------------------------
# FIMO
# --------------------------------------------------------------------------


def test_a_failed_text_scan_names_the_command_and_leaves_no_file(tmp_path, meme):
    i = _inputs(tmp_path)
    out = tmp_path / "hits.tsv"
    meme.reply = Reply(stdout=FIMO_TEXT)
    assert run_fimo(i.p, i.db, out, text=True, meme_bin=meme.bindir).read_text() == (
        FIMO_TEXT
    )  # positive control, and an earlier table at out

    meme.reply = Reply(stderr=FIMO_FAIL_STDERR, returncode=1)
    with pytest.raises(FimoError) as e:
        run_fimo(i.p, i.p, out, text=True, meme_bin=meme.bindir)
    assert meme.argvs[-1] == [
        meme.exe("fimo"), "--text", "--thresh", "1e-4", str(i.p), str(i.p),
    ]  # fmt: skip
    cmd = " ".join(meme.argvs[-1])
    assert str(e.value) == (
        f"fimo exited 1\n  command: {cmd}\n  stderr: {FIMO_FAIL_STDERR.strip()}"
    )
    assert sorted(p.name for p in tmp_path.iterdir() if "hits" in p.name) == [], (
        "the failed scan left a table or its .part file"
    )


@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason=(
        "run_fimo --oc never clears <parent>/.<stem>_fimo_oc/fimo.tsv, so after a "
        "good run its 'exited 0 but wrote no fimo.tsv' check is unreachable and "
        "the earlier run's hits come back as this run's"
    ),
)
def test_an_oc_rerun_that_writes_no_table_raises_rather_than_returning_the_old_one(
    tmp_path, meme
):
    """fimo.py:187-207 -- the stale-output class LESSONS.md records for
    run_sea, run_fimo's out_tsv, run_tomtom and run_streme, still open in the
    --oc work directory. No real FIMO 5.5.9 invocation with run_fimo's fixed
    argv was found that exits 0 without writing fimo.tsv (an empty motif file
    and a bad option both exit 1), so this is latent: the defect is that the
    postcondition cannot tell this run's table from the last one's."""
    i = _inputs(tmp_path)
    out = tmp_path / "hits.tsv"
    meme.reply = Reply(oc_files={"fimo.tsv": FIMO_OC_TSV})
    assert run_fimo(i.p, i.db, out, meme_bin=meme.bindir).read_text() == FIMO_OC_ROWS

    meme.reply = Reply()  # exit 0, no fimo.tsv written
    with pytest.raises(FimoError) as e:
        run_fimo(i.p, i.db, out, meme_bin=meme.bindir)
    produced = tmp_path / ".hits_fimo_oc" / "fimo.tsv"
    cmd = " ".join(meme.argvs[-1])
    assert str(e.value) == f"fimo exited 0 but wrote no {produced}\n  command: {cmd}"
    assert not out.exists()


@pytest.mark.filterwarnings("ignore:fimo --text streams hits:UserWarning")
def test_parallel_input_errors_are_named_and_launch_nothing(tmp_path, meme_popen):
    meme = meme_popen
    i = _inputs(tmp_path)
    out = tmp_path / "out"

    with pytest.raises(ValueError) as e:
        run_fimo_parallel(i.p, i.db, out, n_chunks=0, meme_bin=meme.bindir)
    assert str(e.value) == "n_chunks must be >= 1, got 0"

    blank = _write(tmp_path / "blank.fa", "\n\n")
    with pytest.raises(ValueError) as e:
        run_fimo_parallel(blank, i.db, out, meme_bin=meme.bindir)
    assert str(e.value) == f"no FASTA records in {blank}"

    absent = tmp_path / "absent.fa"
    with pytest.raises(FileNotFoundError) as e:
        run_fimo_parallel(absent, i.db, out, meme_bin=meme.bindir)
    assert e.value.filename == str(absent)

    nobin = tmp_path / "nobin"
    nobin.mkdir()
    with pytest.raises(MemeToolNotFound) as e:
        run_fimo_parallel(i.p, i.db, out, meme_bin=nobin)
    assert str(e.value) == (
        f"MEME-suite tool 'fimo' not found (searched: {nobin}, PATH). "
        + MISSING_TOOL_HINT
    )
    assert meme.argvs == []
    # split_fasta has already dealt the chunks (fimo.py:278 runs before the
    # lookup at :280). They are inputs, not a result; no table may be there.
    assert sorted(p.name for p in out.iterdir()) == ["chunk_0.fa", "chunk_1.fa"]

    # Positive control: two records, two chunks, s1's hit merged under one header.
    meme.chunk_replies = {"chunk_0.fa": Reply(stdout=FIMO_TEXT)}
    merged = run_fimo_parallel(i.p, i.db, out, n_chunks=2, meme_bin=meme.bindir)
    assert merged.read_text() == FIMO_TEXT
    assert [a[-1] for a in meme.argvs] == [
        str(out / "chunk_0.fa"),
        str(out / "chunk_1.fa"),
    ]


@pytest.mark.filterwarnings("ignore:fimo --text streams hits:UserWarning")
def test_one_failed_chunk_fails_the_scan_instead_of_merging_the_rest(
    tmp_path, meme_popen
):
    meme = meme_popen
    i = _inputs(tmp_path)
    out = tmp_path / "out"
    meme.chunk_replies = {"chunk_0.fa": Reply(stdout=FIMO_TEXT)}
    run_fimo_parallel(i.p, i.db, out, n_chunks=2, meme_bin=meme.bindir)
    assert (out / "fimo.tsv").read_text() == FIMO_TEXT  # positive control

    meme.chunk_replies["chunk_1.fa"] = Reply(stderr=FIMO_FAIL_STDERR, returncode=1)
    with pytest.raises(FimoError) as e:
        run_fimo_parallel(i.p, i.db, out, n_chunks=2, meme_bin=meme.bindir)
    assert str(e.value) == (
        f"FIMO chunk(s) failed:\n  fimo_1.txt (rc=1): {FIMO_FAIL_STDERR.strip()}"
    )
    assert not (out / "fimo.tsv").exists(), "the good chunk's hits were kept"


def test_build_feature_matrix_names_a_missing_table(tmp_path):
    absent = tmp_path / "absent.tsv"
    with pytest.raises(FileNotFoundError) as e:
        build_feature_matrix(absent, ["s1"], ["PLANTED1"])
    assert str(absent) in str(e.value)

    tsv = _write(tmp_path / "hits.tsv", FIMO_TEXT)
    assert build_feature_matrix(tsv, ["s1", "s2"], ["PLANTED1"]).tolist() == [
        [16.0],
        [0.0],
    ]


def test_numeric_sequence_names_keep_their_hits(tmp_path):
    """Regression (fixed on main by 098aff8/c158c5d, fimo.py:339-352). FIMO
    writes FASTA names verbatim; real FIMO 5.5.9 on `>1001` and `>007` printed
    both names, and build_feature_matrix on run_fimo's real table returned
    [[0.], [0.]] before the fix. Entrez gene IDs are numeric."""
    row = "PLANTED1\tplanted\t{}\t5\t12\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    named = _write(
        tmp_path / "named.tsv", FIMO_HEADER + row.format("s1") + row.format("s2")
    )
    assert build_feature_matrix(named, ["s1", "s2"], ["PLANTED1"]).tolist() == [
        [16.0],
        [16.0],
    ]  # positive control

    numeric = _write(
        tmp_path / "numeric.tsv", FIMO_HEADER + row.format("1001") + row.format("007")
    )
    X = build_feature_matrix(numeric, ["1001", "007"], ["PLANTED1"])
    assert X.tolist() == [[16.0], [16.0]], f"hits lost: {X.tolist()}"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "build_feature_matrix with a repeated gene_id leaves the earlier row "
        "all-zero (the index dict keeps only the last position), with no error"
    ),
)
def test_a_repeated_gene_id_is_refused_or_filled_not_silently_zeroed(tmp_path):
    """fimo.py:339. Rows are promised to "follow gene_ids exactly"; a repeated
    id gets a zero row that reads as "no hit". Either refusing the list or
    filling both rows would be correct; returning a zero row is not."""
    tsv = _write(tmp_path / "hits.tsv", FIMO_TEXT)
    assert build_feature_matrix(tsv, ["s1", "s2"], ["PLANTED1"]).tolist() == [
        [16.0],
        [0.0],
    ]  # positive control

    try:
        X = build_feature_matrix(tsv, ["s1", "s1"], ["PLANTED1"])
    except ValueError as e:
        assert "s1" in str(e)
    else:
        assert X.tolist() == [[16.0], [16.0]], f"repeated id gave {X.tolist()}"


# --------------------------------------------------------------------------
# SEA
# --------------------------------------------------------------------------


def test_sea_argument_errors_name_the_input_and_launch_nothing(tmp_path, meme):
    i = _inputs(tmp_path)
    absent = tmp_path / "absent"
    out = tmp_path / "out"
    cases = [
        (
            {"threshold_on": "fdr"},
            ValueError,
            "threshold_on must be one of ['evalue', 'pvalue', 'qvalue'], got 'fdr'",
        ),
        ({"thresh": 0}, ValueError, "thresh must be positive, got 0"),
        (
            {"thresh": 2, "threshold_on": "qvalue"},
            ValueError,
            "thresh must be in (0, 1] when threshold_on='qvalue', got 2; "
            "only an E-value threshold may exceed 1",
        ),
        ({"primary": absent}, FileNotFoundError, f"primary FASTA does not exist: {absent}"),
        ({"control": absent}, FileNotFoundError, f"control FASTA does not exist: {absent}"),
        ({"motifs": [i.db, absent]}, FileNotFoundError, f"motif file does not exist: {absent}"),
        ({"motifs": []}, ValueError, "no motif files given"),
    ]  # fmt: skip
    for kw, exc, message in cases:
        args = {"primary": i.p, "motifs": i.db, "control": i.c, **kw}
        with pytest.raises(exc) as e:
            run_sea(
                args.pop("primary"),
                args.pop("motifs"),
                out,
                meme_bin=meme.bindir,
                **args,
            )
        assert str(e.value) == message, kw
    assert meme.argvs == []
    assert not out.exists()

    # Positive control: the boundary threshold for a q-value is legal.
    meme.reply = Reply(stdout=SEA_TSV)
    run_sea(
        i.p,
        i.db,
        out,
        control=i.c,
        thresh=1,
        threshold_on="qvalue",
        meme_bin=meme.bindir,
    )
    assert meme.argvs[-1][-3:] == ["--thresh", "1", "--qvalue"]


def test_sea_failures_carry_the_command_and_seas_complaint(tmp_path, meme):
    i = _inputs(tmp_path)
    out = tmp_path / "out"
    meme.reply = Reply(stdout=SEA_TSV)
    assert read_sea(run_sea(i.p, i.db, out, control=i.c, meme_bin=meme.bindir))[
        "ID"
    ].tolist() == ["PLANTED1", "DECOY1"]  # positive control

    meme.reply = Reply(stderr=SEA_FAIL_STDERR, returncode=1)
    with pytest.raises(SeaError) as e:
        run_sea(i.p, i.p, out, control=i.c, meme_bin=meme.bindir)
    cmd = " ".join(meme.argvs[-1])
    assert str(e.value) == (
        f"sea exited 1\n  command: {cmd}\n  stderr: {SEA_FAIL_STDERR.strip()}"
    )
    assert not (out / "sea.tsv").exists()

    # `sea --version` prints 5.5.9 and exits 0 (observed on the real binary).
    meme.reply = Reply(stdout="5.5.9\n")
    with pytest.raises(SeaError) as e:
        run_sea(i.p, i.db, out, control=i.c, extra=["--version"], meme_bin=meme.bindir)
    cmd = " ".join(meme.argvs[-1])
    assert str(e.value) == (
        f"sea exited 0 but produced no results table at {out / 'sea.tsv'}\n"
        f"  command: {cmd}\n  stderr: "
    )
    assert not (out / "sea.tsv").exists()


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "run_sea(text=False): when SEA exits non-zero it raises but leaves the "
        "header-only sea.tsv SEA wrote, which read_sea reads as 'nothing enriched'"
    ),
)
def test_a_failed_oc_run_of_sea_leaves_no_table(tmp_path, meme):
    """sea.py:223-228. Observed on bioconda MEME 5.5.9: `sea --oc` exits 1 with
    the broken-template FATAL and leaves sea.tsv = SEA_HEADER (116 bytes). The
    module docstring names that file as indistinguishable from "nothing was
    enriched"; run_streme removes the file STREME leaves on failure, run_sea
    does not."""
    i = _inputs(tmp_path)
    out = tmp_path / "out"
    meme.reply = Reply(oc_files={"sea.tsv": SEA_TSV})  # an intact install
    assert run_sea(
        i.p, i.db, out, control=i.c, text=False, meme_bin=meme.bindir
    ).is_file()

    meme.reply = Reply(
        stderr=TEMPLATE_STDERR, returncode=1, oc_files={"sea.tsv": SEA_HEADER}
    )
    with pytest.raises(SeaError) as e:
        run_sea(i.p, i.db, out, control=i.c, text=False, meme_bin=meme.bindir)
    cmd = " ".join(meme.argvs[-1])
    assert str(e.value) == (
        f"sea exited 1\n  command: {cmd}\n  stderr: {TEMPLATE_STDERR.strip()}"
    )
    left = out / "sea.tsv"
    assert not left.exists(), f"a failed run left {left}: {read_sea(left).shape}"


@pytest.mark.parametrize(
    ("reader", "wrong", "tool", "missing", "found"),
    [
        (
            read_sea,
            AME_TSV,
            "SEA",
            ["RANK", "DB", "ID", "ALT_ID", "CONSENSUS", "TP%", "FP%", "ENR_RATIO",
             "SCORE_THR", "PVALUE", "LOG_PVALUE", "EVALUE", "LOG_EVALUE", "QVALUE",
             "LOG_QVALUE"],
            AME_HEADER.rstrip("\n").split("\t"),
        ),
        (
            read_ame,
            SEA_TSV,
            "AME",
            ["rank", "motif_DB", "motif_ID", "motif_alt_ID", "consensus", "p-value",
             "adj_p-value", "E-value", "tests"],
            SEA_HEADER.rstrip("\n").split("\t"),
        ),
    ],
)  # fmt: skip
def test_the_wrong_tools_table_is_refused_naming_file_and_columns(
    tmp_path, reader, wrong, tool, missing, found
):
    bad = _write(tmp_path / "wrong.tsv", wrong)
    with pytest.raises(ValueError) as e:
        reader(bad)
    assert str(e.value) == (
        f"{bad} is not a {tool} results table: missing column(s) {missing}; "
        f"found {found}"
    )

    # Positive control: the reader's own tool's table.
    right = _write(tmp_path / "right.tsv", AME_TSV if tool == "AME" else SEA_TSV)
    assert len(reader(right)) == 2


@pytest.mark.parametrize(
    ("reader", "header"),
    [
        pytest.param(read_sea, SEA_HEADER, id="read_sea"),
        pytest.param(read_ame, AME_HEADER, id="read_ame"),
    ],
)
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "read_sea/read_ame on a 0-byte file leak pandas' EmptyDataError "
        "'No columns to parse from file', which does not name the file"
    ),
)
def test_an_empty_file_is_refused_naming_it(tmp_path, reader, header):
    """sea.py:265 -> _table.py:75-77. Every other refusal of
    read_enrichment_tsv names the file; a 0-byte table (what `ame --oc` leaves
    on the broken-template build) is the one shape that reaches the caller
    without a path."""
    ok = _write(tmp_path / "header_only.tsv", header)
    assert reader(ok).empty  # positive control: a header-only table is a result

    empty = _write(tmp_path / "empty.tsv", "")
    with pytest.raises(ValueError) as e:
        reader(empty)
    assert str(empty) in str(e.value), f"message: {e.value}"


# --------------------------------------------------------------------------
# AME
# --------------------------------------------------------------------------


def test_ame_names_each_missing_input_and_launches_nothing(tmp_path, meme):
    i = _inputs(tmp_path)
    absent = tmp_path / "absent"
    out = tmp_path / "out"
    cases = [
        ((absent, i.db), i.c, FileNotFoundError, f"sequence FASTA does not exist: {absent}"),
        ((i.p, i.db), absent, FileNotFoundError, f"control FASTA does not exist: {absent}"),
        ((i.p, [i.db, absent]), i.c, FileNotFoundError, f"motif file does not exist: {absent}"),
        ((i.p, []), i.c, ValueError, "no motif files given"),
    ]  # fmt: skip
    for args, control, exc, message in cases:
        with pytest.raises(exc) as e:
            run_ame(*args, out, control=control, meme_bin=meme.bindir)
        assert str(e.value) == message
    assert meme.argvs == []
    assert not out.exists()

    meme.reply = Reply(stdout=AME_TSV)
    assert read_ame(run_ame(i.p, i.db, out, control=i.c, meme_bin=meme.bindir))[
        "motif_ID"
    ].tolist() == ["PLANTED1", "DECOY1"]  # positive control


def test_a_failed_ame_run_carries_the_command_and_ames_complaint(tmp_path, meme):
    i = _inputs(tmp_path)
    out = tmp_path / "out"
    meme.reply = Reply(stdout=AME_TSV)
    good = run_ame(i.p, i.db, out, control=i.c, meme_bin=meme.bindir)
    assert good.read_text() == AME_TSV  # positive control

    meme.reply = Reply(stderr=AME_FAIL_STDERR, returncode=1)
    with pytest.raises(AmeError) as e:
        run_ame(i.p, i.p, out, control=i.c, meme_bin=meme.bindir)
    cmd = " ".join(meme.argvs[-1])
    assert str(e.value) == (
        f"ame exited 1\n  command: {cmd}\n  stderr: {AME_FAIL_STDERR.strip()}"
    )
    assert not good.exists()


def test_an_ame_exit_zero_without_a_table_leaves_no_ame_tsv(tmp_path, meme):
    """Regression (fixed on main by 2950673, ame.py:155-160). Before the fix,
    run_ame wrote stdout to ame.tsv before checking it was a table: against
    real AME 5.5.9, run_ame(extra=['--version']) raised AmeError and left
    ame.tsv containing '5.5.9\\n'."""
    i = _inputs(tmp_path)
    out = tmp_path / "out"
    meme.reply = Reply(stdout=AME_TSV)
    assert run_ame(i.p, i.db, out, control=i.c, meme_bin=meme.bindir).is_file()

    meme.reply = Reply(stdout="5.5.9\n")
    with pytest.raises(AmeError) as e:
        run_ame(i.p, i.db, out, control=i.c, extra=["--version"], meme_bin=meme.bindir)
    cmd = " ".join(meme.argvs[-1])
    assert str(e.value) == (
        f"ame exited 0 but produced no results table at {out / 'ame.tsv'}\n"
        f"  command: {cmd}\n  stderr: "
    )
    left = out / "ame.tsv"
    assert not left.exists(), f"a run that raised left ame.tsv = {left.read_text()!r}"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "run_ame(text=False): when AME exits non-zero it raises but leaves the "
        "0-byte ame.tsv AME wrote in outdir"
    ),
)
def test_a_failed_oc_run_of_ame_leaves_no_table(tmp_path, meme):
    """ame.py:149-154. Observed on bioconda MEME 5.5.9: `ame --oc` exits 1 with
    the broken-template FATAL and leaves a 0-byte ame.tsv (plus ame.html)."""
    i = _inputs(tmp_path)
    out = tmp_path / "out"
    meme.reply = Reply(oc_files={"ame.tsv": AME_TSV})  # an intact install
    assert run_ame(
        i.p, i.db, out, control=i.c, text=False, meme_bin=meme.bindir
    ).is_file()

    meme.reply = Reply(stderr=TEMPLATE_STDERR, returncode=1, oc_files={"ame.tsv": ""})
    with pytest.raises(AmeError) as e:
        run_ame(i.p, i.db, out, control=i.c, text=False, meme_bin=meme.bindir)
    cmd = " ".join(meme.argvs[-1])
    assert str(e.value) == (
        f"ame exited 1\n  command: {cmd}\n  stderr: {TEMPLATE_STDERR.strip()}"
    )
    assert not (out / "ame.tsv").exists(), "a failed run left a 0-byte ame.tsv"
