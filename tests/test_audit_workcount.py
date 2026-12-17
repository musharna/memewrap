"""Work-count guards for memewrap's hot paths.

Each test counts the work a call does -- binary launches, tool lookups, PATH
searches, files opened, characters read and written, table parses -- and
asserts the exact count, never a wall-clock time. A timing budget cannot tell a
slow CI host from a wrapper that launches FIMO twice; a launch counter can.

Every MEME binary is replaced at `subprocess.run` / `subprocess.Popen` by
`FakeMeme`, which records each argv and answers with output captured from MEME
5.5.9 (the captures and the real-binary checks of these argvs live in the
per-module test files). No child process is started at all, so a count here is
the wrapper's own decision. Every socket connect is refused and counted: none
of these paths may touch the network.

Each test carries its positive control: the valid call runs, and its counts
are asserted, in the same test as the bound it guards.

Defects are kept as `xfail(strict=True, raises=BoundExceeded)`. `BoundExceeded`
is raised only by `exceeds()`, at the point where the defect's extra work is
observed, so a broken fixture or a failed positive control (a plain
AssertionError) fails the test instead of passing as the expected failure.
"""

from __future__ import annotations

import os
import socket
import subprocess
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import completed

from memewrap import _table as table_module
from memewrap import ame as ame_module
from memewrap import fimo as fimo_module
from memewrap import sea as sea_module
from memewrap import streme as streme_module
from memewrap import tomtom as tomtom_module
from memewrap import tools as tools_module
from memewrap.ame import read_ame, run_ame
from memewrap.fimo import (
    FimoError,
    build_feature_matrix,
    merge_fimo_tsvs,
    run_fimo,
    run_fimo_parallel,
    split_fasta,
)
from memewrap.motifdb import MotifDb, verify_meme_db
from memewrap.sea import read_sea, run_sea
from memewrap.streme import run_streme
from memewrap.tomtom import match_count, run_tomtom
from memewrap.tools import MemeToolNotFound, find_tool, require_tools, verify_tools

PLANTED = "TGTCTCTC"

# --------------------------------------------------------------------------
# MEME 5.5.9 output, as captured in the per-module test files
# --------------------------------------------------------------------------

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
FIMO_OC_ROWS = (
    FIMO_HEADER
    + "PLANTED1\tplanted\ts1\t5\t12\t+\t16\t1.47e-05\t0.00022\tTGTCTCTC\n"
    + "PLANTED1\tplanted\ts2\t3\t10\t-\t16\t1.47e-05\t0.00022\tTGTCTCTC\n"
)
FIMO_OC_TSV = FIMO_OC_ROWS + (
    "\n"
    "# FIMO (Find Individual Motif Occurrences): Version 5.5.9 compiled on May 27 2026 at 12:41:17\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/fimo-output-format.html#tsv_results.\n"
    "# fimo --oc oc --thresh 1e-3 --max-stored-scores 100000 planted.meme two.fa\n"
)
SEA_TSV = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
    "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16\t"
    "1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23\n"
    "2\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t12\t6.67\t24\t13.33\t0.52\t-1e-06\t"
    "9.89e-1\t-0.01\t1.98e0\t0.68\t9.89e-1\t-0.01\n"
    "\n"
    "# SEA (Simple Enrichment Analysis): Version 5.5.9 compiled on May 27 2026 at 12:41:20\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/sea-output-format.html.\n"
    "# sea --text --p p.fa --n c.fa --m db.meme\n"
)
AME_TSV = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
    "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t4.37e-97\t8.08e-95\t1.62e-94\t"
    "185\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
    "2\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t1.00e0\t1.00e0\t2.00e0\t"
    "1\t200\t200\t200\t224\t0\t0.00\t1\t0.50\n"
    "\n"
    "# AME (Analysis of Motif Enrichment): Version 5.5.9 compiled on May 27 2026 at 12:40:54\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/ame-output-format.html.\n"
    "# ame --text --control c.fa p.fa db.meme\n"
)
TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)
TT_SELF_TSV = (
    TT_HEADER
    + "PLANTED1\tPLANTED1\t0\t3.05173e-05\t3.05173e-05\t6.10347e-05\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
    + "\n"
    "# Tomtom (Motif Comparison Tool): Version 5.5.9 compiled on May 27 2026 at 12:41:21\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/tomtom-output-format.html.\n"
    "# tomtom -oc self -thresh 0.5 -dist ed -min-overlap 4 planted.meme planted.meme\n"
)
STREME_TXT = (
    "*" * 80 + "\n"
    "STREME - Sensitive, Thorough, Rapid, Enriched Motif Elicitation\n"
    + "*"
    * 80
    + "\n"
    "MEME version 5.5.9 (Release date: Fri Nov 21 15:33:51 2025 -0800)\n"
)
MEME_DB = (
    "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
    "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
)


def _motif(name: str) -> str:
    return (
        f"MOTIF {name} planted\n"
        "letter-probability matrix: alength= 4 w= 2 nsites= 20 E= 1e-10\n"
        "0.9 0.1 0.0 0.0\n0.0 0.0 0.9 0.1\n\n"
    )


def _text_row(seq: str) -> str:
    """One `fimo --text` 5.5.9 row (q-value empty) for a carrier sequence."""
    return f"PLANTED1\tplanted\t{seq}\t5\t12\t+\t16\t1.47e-05\t\t{PLANTED}\n"


# --------------------------------------------------------------------------
# The meter
# --------------------------------------------------------------------------


class BoundExceeded(AssertionError):
    """A call did more work than its bound. Raised only by `exceeds`."""


def exceeds(what: str, observed, bound) -> None:
    raise BoundExceeded(f"{what}: observed {observed!r}, bound {bound!r}")


@dataclass
class FakeProc:
    """A finished `fimo --text` child: its stdout already written to the
    caller's file, its stderr handed back by communicate()."""

    meter: Meter
    returncode: int
    stderr: str

    def communicate(self):
        self.meter.communicates += 1
        return None, self.stderr


@dataclass
class Meter:
    """Counts the work a wrapper call does at every boundary it crosses."""

    bindir: Path
    runs: list[list[str]] = field(default_factory=list)
    popens: list[list[str]] = field(default_factory=list)
    communicates: int = 0
    lookups: list[str] = field(default_factory=list)
    which: list[str] = field(default_factory=list)
    connects: int = 0
    # open() as fimo.py and _table.py call it: (file name, mode) per call,
    # chars per file name.
    opens: list[tuple[str, str]] = field(default_factory=list)
    chars_read: Counter = field(default_factory=Counter)
    chars_written: Counter = field(default_factory=Counter)
    closes: int = 0
    # Whole-file reads through Path.read_text / Path.read_bytes, by file name.
    file_reads: list[str] = field(default_factory=list)
    # Table parses: the file name for a path, "<buffer>" for an in-memory
    # buffer (_table.read_meme_table reads the file, then parses a StringIO).
    read_csvs: list[str] = field(default_factory=list)

    def reset(self) -> None:
        for name in ("runs", "popens", "lookups", "which", "opens"):
            getattr(self, name).clear()
        self.file_reads.clear()
        self.read_csvs.clear()
        self.chars_read.clear()
        self.chars_written.clear()
        self.communicates = self.closes = 0

    def tool(self, name: str) -> str:
        return str(self.bindir / name)

    # ---- subprocess.run, answering as MEME 5.5.9 does -------------------
    def run(self, cmd, **kwargs):
        argv = [str(a) for a in cmd]
        self.runs.append(argv)
        tool = Path(argv[0]).name
        stdout = ""
        if tool == "fimo":
            oc = Path(argv[argv.index("--oc") + 1])
            oc.mkdir(parents=True, exist_ok=True)
            (oc / "fimo.tsv").write_text(FIMO_OC_TSV)
        elif tool == "streme":
            (Path(argv[argv.index("--oc") + 1]) / "streme.txt").write_text(STREME_TXT)
        elif tool == "tomtom":
            oc = Path(argv[argv.index("-oc") + 1])
            oc.mkdir(parents=True, exist_ok=True)
            (oc / "tomtom.tsv").write_text(TT_SELF_TSV)
        elif tool == "sea":
            stdout = SEA_TSV
        elif tool == "ame":
            stdout = AME_TSV
        else:
            raise AssertionError(f"unexpected binary launched: {argv}")
        return completed(argv, 0, stdout, "", kwargs)

    # ---- subprocess.Popen, for run_fimo_parallel's `fimo --text` -------
    def popen(self, cmd, stdout=None, stderr=None, text=None):
        argv = [str(a) for a in cmd]
        self.popens.append(argv)
        assert Path(argv[0]).name == "fimo" and argv[1] == "--text", argv
        motifs, chunk = Path(argv[-2]), Path(argv[-1])
        if not motifs.is_file():
            # Not a capture: FIMO fails a missing motif file with exit 1 and a
            # FATAL line; only the non-zero exit matters to the wrapper.
            return FakeProc(self, 1, f"FATAL: (fake) cannot open {motifs}")
        rows = [
            _text_row(rec.split("\n", 1)[0])
            for rec in chunk.read_text().split(">")[1:]
            if PLANTED in rec
        ]
        # FIMO --text writes nothing, not even its header, for a no-hit chunk.
        stdout.write(FIMO_HEADER + "".join(rows) if rows else "")
        return FakeProc(self, 0, "")


class _CountedFile:
    """Proxy for a file fimo.py opens: counts characters through it."""

    def __init__(self, fh, meter: Meter, name: str):
        self._fh, self._meter, self._name = fh, meter, name

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __iter__(self):
        for line in self._fh:
            self._meter.chars_read[self._name] += len(line)
            yield line

    def readlines(self):
        lines = self._fh.readlines()
        self._meter.chars_read[self._name] += sum(map(len, lines))
        return lines

    def write(self, s):
        self._meter.chars_written[self._name] += len(s)
        return self._fh.write(s)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def close(self):
        if not self._fh.closed:
            self._meter.closes += 1
        self._fh.close()


@pytest.fixture
def meter(tmp_path, monkeypatch):
    bindir = tmp_path / "meme-bin"
    bindir.mkdir()
    for name in ("streme", "fimo", "tomtom", "sea", "ame"):
        exe = bindir / name
        # Never executed: subprocess is replaced below. Exit 99 if it ever is.
        exe.write_text("#!/bin/sh\nexit 99\n")
        exe.chmod(0o755)
    m = Meter(bindir)

    monkeypatch.setattr(subprocess, "run", m.run)
    monkeypatch.setattr(subprocess, "Popen", m.popen)

    real_which = tools_module.shutil.which

    def which(name, *a, **k):
        m.which.append(name)
        return real_which(name, *a, **k)

    monkeypatch.setattr(tools_module.shutil, "which", which)

    real_find = tools_module.find_tool

    def find(name, meme_bin=None):
        m.lookups.append(name)
        return real_find(name, meme_bin)

    for mod in (fimo_module, streme_module, tomtom_module, sea_module, ame_module):
        monkeypatch.setattr(mod, "find_tool", find)

    def counted_open(file, mode="r", *a, **k):
        name = Path(file).name
        m.opens.append((name, mode))
        return _CountedFile(open(file, mode, *a, **k), m, name)

    # fimo.py, _table.py and tomtom.py call the builtin by name; a module
    # global shadows it in that module only. (read_tomtom opens its table
    # itself, to keep rows whose motif ID starts with "#".)
    for mod in (fimo_module, table_module, tomtom_module):
        monkeypatch.setattr(mod, "open", counted_open, raising=False)

    # Either API reads the whole file; which one a wrapper uses is its own
    # choice (run_sea moved from read_text to read_bytes), the count is not.
    # `depth` keeps one call from counting twice should one method ever be
    # built on the other.
    depth = [0]

    def whole_read(real):
        def read(self, *a, **k):
            if depth[0] == 0:
                m.file_reads.append(self.name)
            depth[0] += 1
            try:
                return real(self, *a, **k)
            finally:
                depth[0] -= 1

        return read

    monkeypatch.setattr(Path, "read_text", whole_read(Path.read_text))
    monkeypatch.setattr(Path, "read_bytes", whole_read(Path.read_bytes))

    # A wrapper's own Path.open is an open like the builtin's: run_ame peeks at
    # ame.tsv's header through it. The opens that Path's read_*/write_* make
    # internally are not counted again; writes are not reads.
    def nested(real):
        def call(self, *a, **k):
            depth[0] += 1
            try:
                return real(self, *a, **k)
            finally:
                depth[0] -= 1

        return call

    monkeypatch.setattr(Path, "write_text", nested(Path.write_text))
    monkeypatch.setattr(Path, "write_bytes", nested(Path.write_bytes))

    real_path_open = Path.open

    def path_open(self, mode="r", *a, **k):
        if depth[0] == 0:
            m.opens.append((self.name, mode))
        return real_path_open(self, mode, *a, **k)

    monkeypatch.setattr(Path, "open", path_open)

    real_read_csv = pd.read_csv

    def read_csv(source, *a, **k):
        is_path = isinstance(source, (str, os.PathLike))
        m.read_csvs.append(Path(source).name if is_path else "<buffer>")
        return real_read_csv(source, *a, **k)

    monkeypatch.setattr(pd, "read_csv", read_csv)

    # A PATH holding no MEME binary, and no MEME_BIN: every lookup that finds a
    # tool found it through the meme_bin= argument these tests pass.
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    monkeypatch.delenv("MEME_BIN", raising=False)
    return m


@pytest.fixture(autouse=True)
def _no_network(monkeypatch, request):
    """Refuse and count every socket connect. These paths are local only."""
    attempts: list = []

    def refuse(self, address, *a, **k):
        attempts.append(address)
        raise OSError(f"network refused in test_audit_workcount: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    yield attempts
    if request.node.name != "test_the_network_guard_refuses_and_counts_a_connect":
        assert attempts == [], f"network touched: {attempts}"


def _fasta(path: Path, n: int, carriers: set[int]) -> Path:
    path.write_text(
        "".join(
            f">s{i}\nAAAA{PLANTED if i in carriers else 'CCCCCCCC'}GGGG\n"
            for i in range(n)
        )
    )
    return path


def _db(path: Path, names=("PLANTED1",)) -> Path:
    path.write_text(MEME_DB + "".join(_motif(n) for n in names))
    return path


# --------------------------------------------------------------------------
# The guards' own controls
# --------------------------------------------------------------------------


def test_the_network_guard_refuses_and_counts_a_connect(_no_network):
    """The autouse guard must be able to fail: a connect is refused and seen."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(OSError, match="network refused"):
            s.connect(("127.0.0.1", 9))
    finally:
        s.close()
    assert _no_network == [("127.0.0.1", 9)]


def test_the_meter_sees_a_launch_and_refuses_an_unknown_binary(meter):
    """Positive and negative control for the subprocess fake itself."""
    proc = subprocess.run([meter.tool("sea"), "--text"], capture_output=True)
    assert proc.stdout == SEA_TSV.encode()  # bytes, as the real call returns
    proc = subprocess.run([meter.tool("sea"), "--text"], capture_output=True, text=True)
    assert proc.stdout == SEA_TSV
    with pytest.raises(AssertionError, match="unexpected binary"):
        subprocess.run(["/bin/true"])
    assert meter.runs == [[meter.tool("sea"), "--text"]] * 2 + [["/bin/true"]]


# --------------------------------------------------------------------------
# tools: lookups and PATH searches
# --------------------------------------------------------------------------


def test_a_tool_found_in_meme_bin_costs_no_PATH_search(meter, tmp_path):
    assert find_tool("fimo", meter.bindir) == meter.bindir / "fimo"
    assert meter.which == []

    # Control: absent from meme_bin, the lookup searches PATH exactly once.
    other = tmp_path / "other-bin"
    other.mkdir()
    with pytest.raises(MemeToolNotFound):
        find_tool("fimo", other)
    assert meter.which == ["fimo"]


def test_verify_tools_searches_PATH_once_per_name(meter, tmp_path, monkeypatch):
    path_dir = tmp_path / "on-path"
    path_dir.mkdir()
    for name in ("streme", "sea"):
        (path_dir / name).write_bytes((meter.bindir / name).read_bytes())
        (path_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(path_dir))
    names = ("streme", "fimo", "tomtom", "sea", "ame")

    found = verify_tools(names)

    assert found == {
        "streme": path_dir / "streme",
        "fimo": None,
        "tomtom": None,
        "sea": path_dir / "sea",
        "ame": None,
    }
    assert meter.which == list(names)

    # With meme_bin holding all five, PATH is never searched.
    meter.reset()
    assert verify_tools(names, meter.bindir) == {n: meter.bindir / n for n in names}
    assert meter.which == []


def test_require_tools_reports_every_missing_tool_after_one_pass(meter):
    names = ("streme", "fimo", "tomtom", "sea", "ame")
    with pytest.raises(MemeToolNotFound) as e:
        require_tools(names)
    assert str(e.value) == (
        "missing MEME-suite tools: ['streme', 'fimo', 'tomtom', 'sea', 'ame'] "
        "(searched PATH)"
    )
    # One search per name -- not one per name per retry, and no second pass
    # to build the message.
    assert meter.which == list(names)

    meter.reset()
    assert require_tools(names, meter.bindir) == {n: meter.bindir / n for n in names}
    assert meter.which == []


# --------------------------------------------------------------------------
# motifdb: one read
# --------------------------------------------------------------------------


def test_verify_meme_db_reads_the_file_once_however_many_motifs(meter, tmp_path):
    big = _db(tmp_path / "big.meme", [f"M{i}" for i in range(5000)])

    db = verify_meme_db(big)

    assert db == MotifDb(path=big, n_motifs=5000, meme_version="4", exists=True)
    assert meter.file_reads == ["big.meme"]

    # Control: a missing file is reported without being read.
    meter.reset()
    gone = tmp_path / "gone.meme"
    assert verify_meme_db(gone) == MotifDb(
        path=gone, n_motifs=0, meme_version=None, exists=False
    )
    assert meter.file_reads == []


# --------------------------------------------------------------------------
# fimo: split, merge, scan, parallel scan, matrix
# --------------------------------------------------------------------------


def test_split_fasta_reads_once_and_writes_each_record_once(meter, tmp_path):
    fa = _fasta(tmp_path / "in.fa", 10, carriers=set())
    size = len(fa.read_text())

    chunks = split_fasta(fa, tmp_path / "c", 4)

    assert [p.name for p in chunks] == [f"chunk_{i}.fa" for i in range(4)]
    assert meter.opens == [("in.fa", "r")] + [(f"chunk_{i}.fa", "w") for i in range(4)]
    assert meter.chars_read == Counter({"in.fa": size})
    # Every record lands in exactly one chunk, so the chunks hold the input's
    # characters exactly once between them.
    assert sum(meter.chars_written.values()) == size
    headers = sorted(
        ln for p in chunks for ln in p.read_text().splitlines() if ln.startswith(">")
    )
    assert headers == sorted(f">s{i}" for i in range(10))


def test_split_fasta_writes_no_more_files_than_records(meter, tmp_path):
    fa = _fasta(tmp_path / "in.fa", 3, carriers=set())

    chunks = split_fasta(fa, tmp_path / "c", 1000)

    assert [p.name for p in chunks] == ["chunk_0.fa", "chunk_1.fa", "chunk_2.fa"]
    assert [m for _, m in meter.opens] == ["r", "w", "w", "w"]
    assert sorted(p.name for p in (tmp_path / "c").iterdir()) == [
        "chunk_0.fa",
        "chunk_1.fa",
        "chunk_2.fa",
    ]


def test_merge_reads_each_part_once(meter, tmp_path):
    parts = [tmp_path / f"fimo_{i}.txt" for i in range(3)]
    parts[0].write_text("")  # a no-hit chunk: FIMO writes nothing
    parts[1].write_text(FIMO_HEADER + _text_row("s1"))
    parts[2].write_text(FIMO_HEADER + _text_row("s2") + _text_row("s5"))

    merged = merge_fimo_tsvs(parts, tmp_path / "fimo.tsv")

    assert merged.read_text() == (
        FIMO_HEADER + _text_row("s1") + _text_row("s2") + _text_row("s5")
    )
    assert meter.opens == [
        ("fimo_0.txt", "r"),
        ("fimo_1.txt", "r"),
        ("fimo_2.txt", "r"),
        ("fimo.tsv", "w"),
    ]
    assert meter.chars_read == Counter({p.name: len(p.read_text()) for p in parts})
    assert meter.chars_written == Counter({"fimo.tsv": len(merged.read_text())})


def test_run_fimo_text_is_one_launch_and_one_lookup(meter, tmp_path, monkeypatch):
    fa = _fasta(tmp_path / "in.fa", 2, carriers={0, 1})
    db = _db(tmp_path / "db.meme")
    calls = []

    def run_text(cmd, stdout, **kwargs):
        calls.append(list(cmd))
        stdout.write(FIMO_HEADER + _text_row("s0") + _text_row("s1"))
        return subprocess.CompletedProcess(cmd, 0, None, "")

    monkeypatch.setattr(subprocess, "run", run_text)

    out = run_fimo(
        fa, db, tmp_path / "o" / "hits.tsv", text=True, meme_bin=meter.bindir
    )

    assert out.read_text() == FIMO_HEADER + _text_row("s0") + _text_row("s1")
    assert calls == [
        [meter.tool("fimo"), "--text", "--thresh", "1e-4", str(db), str(fa)]
    ]
    assert meter.lookups == ["fimo"]
    assert meter.popens == []

    # Control: a missing motif file is refused before the lookup or a launch.
    meter.reset()
    calls.clear()
    with pytest.raises(FileNotFoundError):
        run_fimo(
            fa,
            tmp_path / "gone.meme",
            tmp_path / "o2.tsv",
            text=True,
            meme_bin=meter.bindir,
        )
    assert calls == []
    assert meter.lookups == []


def test_run_fimo_oc_reads_fimo_tsv_once_and_writes_out_tsv_once(meter, tmp_path):
    fa = _fasta(tmp_path / "in.fa", 2, carriers={0, 1})
    db = _db(tmp_path / "db.meme")

    out = run_fimo(fa, db, tmp_path / "hits.tsv", meme_bin=meter.bindir)

    assert out.read_text() == FIMO_OC_ROWS
    assert len(meter.runs) == 1
    assert meter.lookups == ["fimo"]
    assert meter.opens == [("fimo.tsv", "r"), ("hits.tsv", "w")]
    assert meter.chars_read == Counter({"fimo.tsv": len(FIMO_OC_TSV)})
    assert meter.chars_written == Counter({"hits.tsv": len(FIMO_OC_ROWS)})


@pytest.mark.parametrize(
    ("n_records", "n_chunks", "launches"),
    [(10, 4, 4), (3, 50, 3), (5, 1, 1)],
)
def test_run_fimo_parallel_launches_one_fimo_per_chunk_and_looks_it_up_once(
    meter, tmp_path, n_records, n_chunks, launches
):
    fa = _fasta(tmp_path / "in.fa", n_records, carriers={0, 1, 2})
    db = _db(tmp_path / "db.meme")
    out = tmp_path / "scan"

    with pytest.warns(UserWarning, match="q-value"):
        merged = run_fimo_parallel(
            fa, db, out, n_chunks=n_chunks, meme_bin=meter.bindir
        )

    assert meter.popens == [
        [
            meter.tool("fimo"),
            "--text",
            "--thresh",
            "1e-4",
            str(db),
            str(out / f"chunk_{i}.fa"),
        ]
        for i in range(launches)
    ]
    assert meter.lookups == ["fimo"]
    assert meter.runs == []
    # Every launched child is waited on once, and its stdout file closed once.
    assert meter.communicates == launches
    assert [m for _, m in meter.opens].count("w") == 2 * launches + 1
    assert meter.closes == len(meter.opens)
    rows = sorted(merged.read_text().splitlines()[1:])
    assert merged.read_text().startswith(FIMO_HEADER)
    assert rows == sorted(_text_row(f"s{i}").rstrip("\n") for i in (0, 1, 2))


@pytest.mark.xfail(
    strict=True,
    raises=BoundExceeded,
    reason="run_fimo_parallel never checks that the motif file exists, so a "
    "missing one launches n_chunks FIMO processes that all fail (run_fimo "
    "refuses it with FileNotFoundError and launches none)",
)
def test_run_fimo_parallel_launches_nothing_for_a_missing_motif_file(meter, tmp_path):
    fa = _fasta(tmp_path / "in.fa", 8, carriers={1})
    db = _db(tmp_path / "db.meme")

    # Positive control: the valid scan launches its four chunks.
    with pytest.warns(UserWarning):
        run_fimo_parallel(fa, db, tmp_path / "ok", meme_bin=meter.bindir)
    assert len(meter.popens) == 4

    meter.reset()
    gone = tmp_path / "gone.meme"
    # Not pytest.warns: a fix that refuses before warning must not fail here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        try:
            run_fimo_parallel(fa, gone, tmp_path / "bad", meme_bin=meter.bindir)
        except FileNotFoundError:
            pass
        except FimoError as e:
            exceeds(
                f"FIMO launches for a missing motif file ({e})", len(meter.popens), 0
            )
    if meter.popens:
        exceeds("FIMO launches for a missing motif file", len(meter.popens), 0)
    # Fixed, the refusal is the same as run_fimo's, before any work.
    assert meter.lookups == []


@pytest.mark.xfail(
    strict=True,
    raises=BoundExceeded,
    reason="run_fimo_parallel splits and writes the whole FASTA into chunk files "
    "before looking fimo up, so a missing binary costs a full copy of the input "
    "on disk before MemeToolNotFound",
)
def test_run_fimo_parallel_writes_nothing_before_a_missing_fimo_is_reported(
    meter, tmp_path
):
    fa = _fasta(tmp_path / "in.fa", 8, carriers={1})
    db = _db(tmp_path / "db.meme")

    # Positive control: with fimo present, the scan writes its four chunks.
    with pytest.warns(UserWarning):
        run_fimo_parallel(fa, db, tmp_path / "ok", meme_bin=meter.bindir)
    assert [n for n, m in meter.opens if n.startswith("chunk_")] == [
        f"chunk_{i}.fa" for i in range(4)
    ]

    meter.reset()
    nowhere = tmp_path / "nowhere"
    with warnings.catch_warnings(), pytest.raises(MemeToolNotFound) as e:
        warnings.simplefilter("ignore", UserWarning)
        run_fimo_parallel(fa, db, tmp_path / "bad", meme_bin=nowhere)
    assert str(e.value).startswith("MEME-suite tool 'fimo' not found")
    assert meter.popens == []
    written = {n: c for n, c in meter.chars_written.items() if n.startswith("chunk_")}
    if written:
        exceeds(
            "chars of chunk FASTA written before the missing-fimo error",
            sum(written.values()),
            0,
        )


def test_build_feature_matrix_parses_the_table_once(meter, tmp_path):
    tsv = tmp_path / "hits.tsv"
    tsv.write_text(
        FIMO_HEADER
        + "M1\tm\tg1\t1\t8\t+\t12.5\t1e-05\t\tAAAA\n"
        + "M1\tm\tg1\t9\t16\t+\t14.0\t1e-05\t\tAAAA\n"
        + "M2\tm\tg3\t1\t8\t-\t9.0\t1e-05\t\tAAAA\n"
        + "M9\tm\tg1\t1\t8\t+\t99.0\t1e-05\t\tAAAA\n"
    )
    genes = [f"g{i}" for i in range(500)]

    X = build_feature_matrix(tsv, genes, ["M1", "M2"])

    assert meter.read_csvs == ["hits.tsv"]
    expected = np.zeros((500, 2))
    expected[1, 0] = 14.0
    expected[3, 1] = 9.0
    np.testing.assert_array_equal(X, expected)

    # Control: an empty (no-hit) table is parsed once too, all zeros.
    meter.reset()
    empty = tmp_path / "empty.tsv"
    empty.write_text("")
    np.testing.assert_array_equal(
        build_feature_matrix(empty, genes, ["M1"]), np.zeros((500, 1))
    )
    assert meter.read_csvs == ["empty.tsv"]


# --------------------------------------------------------------------------
# streme, tomtom, sea, ame: one launch per call, none for a refused call
# --------------------------------------------------------------------------


def test_run_streme_is_one_launch_and_a_refusal_is_none(meter, tmp_path):
    p = _fasta(tmp_path / "p.fa", 4, carriers={0, 1, 2, 3})
    c = _fasta(tmp_path / "c.fa", 4, carriers=set())
    out = tmp_path / "streme"

    assert run_streme(p, c, out, nmotifs=3, meme_bin=meter.bindir) == out / "streme.txt"
    assert meter.runs == [
        [
            meter.tool("streme"),
            "--p",
            str(p),
            "--n",
            str(c),
            "--oc",
            str(out),
            "--minw",
            "8",
            "--maxw",
            "15",
            "--dna",
            "--nmotifs",
            "3",
        ]
    ]
    assert meter.lookups == ["streme"]

    meter.reset()
    with pytest.raises(ValueError, match="mutually exclusive"):
        run_streme(
            p, c, tmp_path / "refused", nmotifs=3, thresh=0.05, meme_bin=meter.bindir
        )
    assert meter.runs == []
    assert meter.lookups == []
    assert not (tmp_path / "refused").exists()


def test_run_tomtom_compares_every_target_in_one_launch(meter, tmp_path):
    q = _db(tmp_path / "q.meme")
    targets = [_db(tmp_path / f"t{i}.meme") for i in range(3)]
    out = tmp_path / "tt"

    assert run_tomtom(q, targets, out, meme_bin=meter.bindir) == out / "tomtom.tsv"
    assert meter.runs == [
        [
            meter.tool("tomtom"),
            "-oc",
            str(out),
            "-thresh",
            "0.5",
            "-dist",
            "ed",
            "-min-overlap",
            "4",
            str(q),
            *map(str, targets),
        ]
    ]
    assert meter.lookups == ["tomtom"]

    meter.reset()
    with pytest.raises(FileNotFoundError):
        run_tomtom(q, [*targets, tmp_path / "gone.meme"], out, meme_bin=meter.bindir)
    assert meter.runs == []
    assert meter.lookups == []


def test_match_count_is_one_launch_and_one_parse_per_target(meter, tmp_path):
    q = _db(tmp_path / "q.meme")
    targets = []
    for i in range(10):
        d = tmp_path / f"null_{i}"
        d.mkdir()
        targets.append(_db(d / "streme.txt"))

    counts = [match_count(q, t, meme_bin=meter.bindir) for t in targets]

    assert counts == [1] * 10
    assert [r[r.index("-oc") + 1] for r in meter.runs] == [
        str(tmp_path / f"tomtom_vs_null_{i}") for i in range(10)
    ]
    assert meter.lookups == ["tomtom"] * 10
    # Each call opens its tomtom.tsv once and parses the read lines once.
    assert meter.opens == [("tomtom.tsv", "r")] * 10
    assert meter.read_csvs == ["<buffer>"] * 10

    meter.reset()
    with pytest.raises(ValueError, match="below q_thresh"):
        match_count(
            q, targets[0], q_thresh=0.5, tomtom_thresh=0.1, meme_bin=meter.bindir
        )
    assert meter.runs == []
    assert meter.opens == []
    assert meter.read_csvs == []


def test_run_sea_takes_every_motif_file_in_one_launch_and_reads_back_once(
    meter, tmp_path
):
    p = _fasta(tmp_path / "p.fa", 4, carriers={0, 1})
    c = _fasta(tmp_path / "c.fa", 4, carriers=set())
    dbs = [_db(tmp_path / f"db{i}.meme") for i in range(3)]
    out = tmp_path / "sea"

    tsv = run_sea(p, dbs, out, control=c, meme_bin=meter.bindir)

    assert meter.runs == [
        [
            meter.tool("sea"),
            "--text",
            "--p",
            str(p),
            "--n",
            str(c),
            "--m",
            str(dbs[0]),
            "--m",
            str(dbs[1]),
            "--m",
            str(dbs[2]),
        ]
    ]
    assert meter.lookups == ["sea"]
    # The table is written once from stdout and read back once to check it.
    assert meter.file_reads == ["sea.tsv"]
    assert meter.opens == []
    assert meter.read_csvs == []

    # Parsing it is one open of sea.tsv and one parse of the lines read.
    assert list(read_sea(tsv)["ID"]) == ["PLANTED1", "DECOY1"]
    assert meter.opens == [("sea.tsv", "r")]
    assert meter.read_csvs == ["<buffer>"]

    meter.reset()
    with pytest.raises(ValueError, match="threshold_on"):
        run_sea(
            p, dbs, tmp_path / "refused", threshold_on="evalues", meme_bin=meter.bindir
        )
    assert meter.runs == []
    assert meter.lookups == []
    assert meter.file_reads == []


def test_run_ame_takes_every_motif_file_in_one_launch_and_reads_back_once(
    meter, tmp_path
):
    s = _fasta(tmp_path / "s.fa", 4, carriers={0, 1})
    c = _fasta(tmp_path / "c.fa", 4, carriers=set())
    dbs = [_db(tmp_path / f"db{i}.meme") for i in range(2)]
    out = tmp_path / "ame"

    tsv = run_ame(s, dbs, out, control=c, meme_bin=meter.bindir)

    assert meter.runs == [
        [
            meter.tool("ame"),
            "--text",
            "--control",
            str(c),
            str(s),
            str(dbs[0]),
            str(dbs[1]),
        ]
    ]
    assert meter.lookups == ["ame"]
    # Read back once: one open of ame.tsv, to check its header, and no
    # whole-file read.
    assert meter.file_reads == []
    assert meter.opens == [("ame.tsv", "rb")]
    assert meter.read_csvs == []

    # Parsing it is one open of ame.tsv and one parse of the lines read.
    meter.opens.clear()
    assert list(read_ame(tsv)["motif_ID"]) == ["PLANTED1", "DECOY1"]
    assert meter.opens == [("ame.tsv", "r")]
    assert meter.read_csvs == ["<buffer>"]

    meter.reset()
    with pytest.raises(FileNotFoundError, match="control FASTA"):
        run_ame(
            s,
            dbs,
            tmp_path / "refused",
            control=tmp_path / "gone.fa",
            meme_bin=meter.bindir,
        )
    assert meter.runs == []
    assert meter.lookups == []


def test_every_wrapper_launches_its_binary_exactly_once_per_call(meter, tmp_path):
    """One call per wrapper, back to back: one launch each, nothing retried,
    and the launch is the binary the lookup resolved."""
    p = _fasta(tmp_path / "p.fa", 4, carriers={0, 1})
    c = _fasta(tmp_path / "c.fa", 4, carriers=set())
    db = _db(tmp_path / "db.meme")

    run_streme(p, c, tmp_path / "st", meme_bin=meter.bindir)
    run_tomtom(db, db, tmp_path / "tt", meme_bin=meter.bindir)
    run_fimo(p, db, tmp_path / "fimo.tsv", meme_bin=meter.bindir)
    run_sea(p, db, tmp_path / "sea", meme_bin=meter.bindir)
    run_ame(p, db, tmp_path / "ame", control=c, meme_bin=meter.bindir)

    tools = ["streme", "tomtom", "fimo", "sea", "ame"]
    assert [r[0] for r in meter.runs] == [meter.tool(t) for t in tools]
    assert meter.lookups == tools
    assert meter.popens == []
    assert meter.which == []
    assert os.environ.get("MEME_BIN") is None
