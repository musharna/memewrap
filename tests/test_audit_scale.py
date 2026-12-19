"""Scale audit: many items, long files, many chunks/targets.

Every bound here is a WORK COUNT (calls made, files written, rows read back,
distinct directories used) or a MEMORY bound (tracemalloc peak), never wall-clock
time: a timing budget cannot tell a slow host from a regression.

Every MEME binary is replaced at the subprocess boundary by an in-process fake
(no child process is started), so these run wherever MEME is absent. The real-
binary checks of the argv these fakes accept live in the per-module test files.

Tests marked `xfail(strict=True)` reproduce a bug found by this audit. Each one
first runs its positive control (the same path at a size or shape that works)
and then asserts the behaviour the docstring promises, which the current code
does not deliver. `strict=True` turns a fix into an XPASS failure, so the mark
has to be removed with the fix. Three of the audit's five bugs were fixed on
main while this file was in review (the two pandas-block miscounts and the
launch-failure leak); their tests stay, unmarked, as regression guards.
"""

from __future__ import annotations

import errno
import os
import resource
import shutil
import subprocess
import tracemalloc
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from memewrap.ame import AmeError, read_ame, run_ame
from memewrap.fimo import (
    FimoError,
    _read_fasta_records,
    build_feature_matrix,
    merge_fimo_tsvs,
    run_fimo,
    run_fimo_parallel,
    split_fasta,
)
from memewrap.motifdb import verify_meme_db
from memewrap.sea import SeaError, read_sea, run_sea
from memewrap.streme import StremeError, run_streme
from memewrap.tomtom import TomtomError, match_count, read_tomtom, run_tomtom

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)

# pandas' C parser (low_memory=True, the default) infers dtypes per block of
# this many rows. A column whose first block is all numeric-looking and whose
# later blocks are not comes back MIXED: ints in the first block, strs after.
# Measured on pandas 3.0.5: 70_000 rows split at row 65_536.
PANDAS_BLOCK_ROWS = 65_536


def _fimo_row(motif: str, seq: str, score: float) -> str:
    return f"{motif}\tplanted\t{seq}\t1\t8\t+\t{score}\t1e-05\t\tTGTCTCTC\n"


def _tt_row(q: str, t: str, q_value: float) -> str:
    return f"{q}\t{t}\t0\t1e-06\t1e-04\t{q_value}\t8\tTGTCTCTC\tTGTCTCTC\t+\n"


def _fake_exe(tmp_path: Path, name: str) -> Path:
    """An executable `name` in its own bin dir, so find_tool(meme_bin=) resolves.

    Exits 99 if anything ever runs it: a fake that failed to bind fails loud.
    """
    bindir = tmp_path / "meme_bin"
    bindir.mkdir(exist_ok=True)
    exe = bindir / name
    exe.write_text("#!/bin/sh\necho 'unpatched MEME stub ran' >&2\nexit 99\n")
    exe.chmod(0o755)
    return bindir


@pytest.fixture
def no_tools_elsewhere(tmp_path, monkeypatch):
    """Only meme_bin= can resolve a tool: no MEME_BIN, an empty PATH."""
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty_PATH"))


# --------------------------------------------------------------------------
# FASTA splitting: many records, many chunks
# --------------------------------------------------------------------------


def test_split_fasta_with_a_billion_chunks_writes_one_file_per_record(tmp_path):
    """n_chunks is clamped to the record count before any loop runs over it.

    Work count: the files written. An unclamped `range(n_chunks)` would loop a
    billion times here (and, before the clamp, write empty chunk files).
    """
    fa = tmp_path / "in.fa"
    fa.write_text("".join(f">r{i}\nACGT{i}\n" for i in range(5)))
    out = tmp_path / "chunks"

    paths = split_fasta(fa, out, 10**9)

    assert paths == [out / f"chunk_{i}.fa" for i in range(5)]
    assert sorted(p.name for p in out.iterdir()) == [f"chunk_{i}.fa" for i in range(5)]
    assert [p.read_text() for p in paths] == [f">r{i}\nACGT{i}\n" for i in range(5)]
    # Negative half: the guard that makes the clamp safe still refuses 0.
    with pytest.raises(ValueError, match=r"^n_chunks must be >= 1, got 0$"):
        split_fasta(fa, tmp_path / "zero", 0)


def test_split_fasta_deals_ten_thousand_records_round_robin_exactly(tmp_path):
    n, k = 10_007, 7  # a prime count, so the chunks are not all one size
    fa = tmp_path / "in.fa"
    fa.write_text("".join(f">r{i} desc {i}\nAC\nGT\n" for i in range(n)))

    paths = split_fasta(fa, tmp_path / "chunks", k)

    assert len(paths) == k
    for i, p in enumerate(paths):
        recs = _read_fasta_records(p)
        expect = [(f"r{j} desc {j}", "ACGT") for j in range(i, n, k)]
        assert recs == expect
    sizes = [len(_read_fasta_records(p)) for p in paths]
    assert sizes == [1430, 1430, 1430, 1430, 1429, 1429, 1429]  # 10_007 = 7*1429 + 4
    assert sum(sizes) == n


def test_read_fasta_records_joins_a_long_wrapped_sequence_exactly(tmp_path):
    """A 6 Mb chromosome-sized record, wrapped at 60, and a 2 Mb single line."""
    rng = np.random.default_rng(0)
    long_seq = "".join(rng.choice(list("ACGT"), size=6_000_000))
    single = "".join(rng.choice(list("ACGT"), size=2_000_000))
    wrapped = "\n".join(long_seq[i : i + 60] for i in range(0, len(long_seq), 60))
    fa = tmp_path / "big.fa"
    fa.write_text(f">chr1\n{wrapped}\n\n>chr2\n{single}\n>empty\n")

    recs = _read_fasta_records(fa)

    assert [h for h, _ in recs] == ["chr1", "chr2", "empty"]
    assert recs[0][1] == long_seq
    assert recs[1][1] == single
    assert recs[2][1] == ""


# --------------------------------------------------------------------------
# Merging FIMO chunk outputs: many parts, large parts
# --------------------------------------------------------------------------


def test_merge_of_two_thousand_parts_keeps_one_header_and_every_row(tmp_path):
    """Every even part is empty -- part 0 included, the source's header bug."""
    parts, expect_rows = [], []
    for i in range(2000):
        p = tmp_path / f"fimo_{i}.txt"
        if i % 2:
            rows = [_fimo_row("M1", f"s{i}_{j}", float(j)) for j in range(3)]
            p.write_text(FIMO_HEADER + "".join(rows))
            expect_rows += rows
        else:
            p.write_text("")
        parts.append(p)

    merged = merge_fimo_tsvs(parts, tmp_path / "fimo.tsv")

    assert merged.read_text() == FIMO_HEADER + "".join(expect_rows)
    assert len(expect_rows) == 3000


def _write_big_parts(tmp_path: Path, n_parts: int, rows_per_part: int):
    parts, expect = [], [FIMO_HEADER]
    for i in range(n_parts):
        rows = "".join(
            _fimo_row(f"M{j % 50}", f"chunk{i}_seq{j}", j / 10)
            for j in range(rows_per_part)
        )
        p = tmp_path / f"fimo_{i}.txt"
        p.write_text(FIMO_HEADER + rows)
        parts.append(p)
        expect.append(rows)
    return parts, "".join(expect)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="merge_fimo_tsvs holds every part's lines in memory at once (O(total output), not O(one line))",
)
def test_merge_memory_does_not_grow_with_the_merged_size(tmp_path):
    """`fimo --text` has no hit cap, so a parallel scan's merged table is
    unbounded. Concatenation needs one buffer at a time; the merge keeps every
    part's `readlines()` in one `body` list until it writes.

    Bound: 1/8 of the merged size (~1.9 MB of a 15 MB merge). A streaming copy
    peaks at its read buffer (KBs); this one peaks above the merged size.
    """
    parts, expect = _write_big_parts(tmp_path, n_parts=8, rows_per_part=35_000)
    total = sum(p.stat().st_size for p in parts)
    assert total > 15_000_000

    tracemalloc.start()
    try:
        merged = merge_fimo_tsvs(parts, tmp_path / "fimo.tsv")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Positive control: the merge is exactly right.
    assert merged.read_text() == expect
    assert peak < total // 8, f"merge peaked at {peak} bytes for {total} bytes of input"


# --------------------------------------------------------------------------
# run_fimo_parallel: many chunks, launched concurrently
# --------------------------------------------------------------------------


@dataclass
class FakeChild:
    """A finished FIMO child: its stdout is written to `stdout=` at launch."""

    stdout_fh: object
    stderr_text: str
    returncode: int
    communicated: int = 0
    waited: int = 0
    killed: int = 0

    @property
    def reaped(self) -> bool:
        return bool(self.communicated or self.waited)

    def communicate(self):
        self.communicated += 1
        return None, self.stderr_text

    def wait(self, timeout=None):
        self.waited += 1
        return self.returncode

    def kill(self):
        self.killed += 1

    def terminate(self):
        pass


@dataclass
class FakePopen:
    """`subprocess.Popen` for run_fimo_parallel, in-process.

    One hit per record in the chunk, so the merged table can be predicted
    exactly. `fail` maps a chunk file name to (stderr, returncode).
    """

    fail: dict[str, tuple[str, int]] = field(default_factory=dict)
    children: list[FakeChild] = field(default_factory=list)
    argvs: list[list[str]] = field(default_factory=list)

    def __call__(self, cmd, **kwargs):
        argv = list(cmd)
        self.argvs.append(argv)
        assert kwargs == {
            "stdout": kwargs["stdout"],
            "stderr": subprocess.PIPE,
            "text": True,
        }
        chunk = Path(argv[-1])
        stderr, rc = self.fail.get(chunk.name, ("", 0))
        fh = kwargs["stdout"]
        if rc == 0:
            recs = _read_fasta_records(chunk)
            fh.write(FIMO_HEADER + "".join(_fimo_row("M1", h, 9.0) for h, _ in recs))
            fh.flush()
        child = FakeChild(fh, stderr, rc)
        self.children.append(child)
        return child


def _corpus(path: Path, n: int) -> Path:
    path.write_text("".join(f">s{i}\nACGTACGTAC\n" for i in range(n)))
    return path


def test_parallel_scan_over_256_chunks_launches_and_reaps_each_once(
    tmp_path, monkeypatch, no_tools_elsewhere
):
    bindir = _fake_exe(tmp_path, "fimo")
    fake = FakePopen()
    monkeypatch.setattr("memewrap.fimo.subprocess.Popen", fake)
    fa = _corpus(tmp_path / "in.fa", 2048)
    motifs = tmp_path / "db.meme"
    motifs.write_text("MEME version 4\n")
    out = tmp_path / "out"

    with pytest.warns(UserWarning, match="q-value column is present but EMPTY"):
        merged = run_fimo_parallel(fa, motifs, out, n_chunks=256, meme_bin=bindir)

    # Work count: one launch per chunk, each reaped once, each handle closed.
    assert len(fake.argvs) == 256
    assert [c.communicated for c in fake.children] == [1] * 256
    assert all(c.stdout_fh.closed for c in fake.children)
    assert fake.argvs[0] == [
        str(bindir / "fimo"), "--text", "--thresh", "1e-4", str(motifs),
        str(out / "chunk_0.fa"),
    ]  # fmt: skip
    # Chunk i holds s{i}, s{i+256}, ...; the merge keeps chunk order.
    expect = [f"s{j}" for i in range(256) for j in range(i, 2048, 256)]
    df = pd.read_csv(merged, sep="\t", dtype={"sequence_name": "string"})
    assert df["sequence_name"].tolist() == expect
    assert merged.read_text().count("motif_id\t") == 1


def test_parallel_scan_with_every_chunk_failing_bounds_each_stderr(
    tmp_path, monkeypatch, no_tools_elsewhere
):
    """300 failing chunks, 50 kB of stderr each: every failure is reported, each
    clipped to its last 400 characters, and no fimo.tsv is left behind."""
    bindir = _fake_exe(tmp_path, "fimo")
    n = 300
    stderrs = {
        f"chunk_{i}.fa": (f"chunk{i}:" + "x" * 50_000 + f"END{i}\n", 1)
        for i in range(n)
    }
    fake = FakePopen(fail=stderrs)
    monkeypatch.setattr("memewrap.fimo.subprocess.Popen", fake)
    fa = _corpus(tmp_path / "in.fa", n)
    motifs = tmp_path / "db.meme"
    motifs.write_text("MEME version 4\n")
    out = tmp_path / "out"
    out.mkdir()
    (out / "fimo.tsv").write_text("stale table from an earlier run\n")

    with (
        pytest.warns(UserWarning),
        pytest.raises(FimoError) as e,
    ):
        run_fimo_parallel(fa, motifs, out, n_chunks=n, meme_bin=bindir)

    expect = "FIMO chunk(s) failed:\n  " + "\n  ".join(
        f"fimo_{i}.txt (rc=1): {stderrs[f'chunk_{i}.fa'][0].strip()[-400:]}"
        for i in range(n)
    )
    assert str(e.value) == expect
    assert [c.communicated for c in fake.children] == [1] * n
    assert not (out / "fimo.tsv").exists()


def test_a_launch_failure_at_large_n_chunks_reaps_the_children_already_started(
    tmp_path, monkeypatch, no_tools_elsewhere
):
    """Every chunk's output file and child are opened before any is waited on,
    so the descriptors in use grow with n_chunks. Past RLIMIT_NOFILE the next
    `open()` raises EMFILE. Every child already launched must then be reaped
    (communicated or waited, after a kill) and its output file closed. Found by
    this audit as a leak (no child reaped, no file closed) and fixed on main by
    `_stop`; seen to fail on the pre-fix fimo.py, pass after.

    The limit is lowered here to (descriptors open now + 24) so a 64-chunk scan
    reaches it; at the usual soft limit of 1024 a ~1000-chunk scan does.
    """
    bindir = _fake_exe(tmp_path, "fimo")
    fake = FakePopen()
    monkeypatch.setattr("memewrap.fimo.subprocess.Popen", fake)
    fa = _corpus(tmp_path / "in.fa", 64)
    motifs = tmp_path / "db.meme"
    motifs.write_text("MEME version 4\n")

    # Positive control: the same 64-chunk scan under the normal limit.
    with pytest.warns(UserWarning):
        merged = run_fimo_parallel(
            fa, motifs, tmp_path / "ok", n_chunks=64, meme_bin=bindir
        )
    assert merged.read_text().count("\n") == 65  # header + 64 hits
    assert [c.communicated for c in fake.children] == [1] * 64
    fake.children.clear()
    fake.argvs.clear()

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    in_use = len(os.listdir("/proc/self/fd"))
    resource.setrlimit(resource.RLIMIT_NOFILE, (in_use + 24, hard))
    try:
        with (
            warnings.catch_warnings(),
            pytest.raises(OSError) as e,
        ):
            warnings.simplefilter("ignore")
            run_fimo_parallel(
                fa, motifs, tmp_path / "big", n_chunks=64, meme_bin=bindir
            )
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))

    assert e.value.errno == errno.EMFILE
    launched = fake.children
    assert 0 < len(launched) < 64
    try:
        assert [c.reaped for c in launched] == [True] * len(launched), (
            f"{sum(not c.reaped for c in launched)} launched children were never waited"
        )
        assert all(c.stdout_fh.closed for c in launched), "chunk outputs left open"
    finally:
        for c in launched:
            c.stdout_fh.close()


# --------------------------------------------------------------------------
# run_fimo (--oc): a long table copied out
# --------------------------------------------------------------------------


def test_run_fimo_copies_a_long_oc_table_streaming_and_exactly(
    tmp_path, monkeypatch, no_tools_elsewhere
):
    """200k hits plus FIMO's comment trailer: copied line by line, so the copy's
    memory peak is a small fraction of the table it copies."""
    bindir = _fake_exe(tmp_path, "fimo")
    rows = "".join(_fimo_row(f"M{i % 7}", f"s{i}", i / 3) for i in range(200_000))
    trailer = (
        "\n# FIMO (Find Individual Motif Occurrences): Version 5.5.9\n# fimo ...\n"
    )
    # Written before tracing starts and copied by the OS inside the fake, so the
    # traced peak is run_fimo's own copy and nothing of the fake's.
    produced = tmp_path / "fimo_oc_table.tsv"
    produced.write_text(FIMO_HEADER + rows + trailer)
    table_size = produced.stat().st_size
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        argv = list(cmd)
        calls.append(argv)
        oc = Path(argv[argv.index("--oc") + 1])
        oc.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(produced, oc / "fimo.tsv")
        return subprocess.CompletedProcess(argv, 0, None, "")

    monkeypatch.setattr("memewrap.fimo.subprocess.run", fake_run)
    fa = _corpus(tmp_path / "in.fa", 2)
    motifs = tmp_path / "db.meme"
    motifs.write_text("MEME version 4\n")
    out_tsv = tmp_path / "res" / "hits.tsv"

    tracemalloc.start()
    try:
        got = run_fimo(fa, motifs, out_tsv, meme_bin=bindir)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert got == out_tsv
    assert out_tsv.read_text() == FIMO_HEADER + rows
    assert len(calls) == 1
    # A line-by-line copy peaks at its read buffer; one that read the table
    # whole (read(), readlines()) peaks above table_size.
    assert peak < table_size // 16, (
        f"copy peaked at {peak} for a {table_size}-byte table"
    )


# --------------------------------------------------------------------------
# build_feature_matrix: long scan tables
# --------------------------------------------------------------------------


def test_feature_matrix_from_a_200k_row_scan_is_exact(tmp_path):
    """Many hits per (gene, motif) pair: the max wins, absent pairs stay 0,
    and genes/motifs outside the label vectors are ignored."""
    rows = []
    for i in range(200_000):
        g, m = f"AT{i % 500:04d}", f"MA{i % 40:04d}.1"
        rows.append(_fimo_row(m, g, float(i % 997)))
    rows.append(_fimo_row("MA9999.1", "AT0000", 1e6))  # motif not asked for
    rows.append(_fimo_row("MA0000.1", "ZZ_not_asked", 1e6))  # gene not asked for
    tsv = tmp_path / "fimo.tsv"
    tsv.write_text(FIMO_HEADER + "".join(rows))
    genes = [f"AT{i:04d}" for i in range(500)] + ["AT_absent"]
    motifs = [f"MA{j:04d}.1" for j in range(40)]

    X = build_feature_matrix(tsv, genes, motifs)

    expect = np.zeros((501, 40))
    for i in range(200_000):
        g, m = i % 500, i % 40
        expect[g, m] = max(expect[g, m], float(i % 997))
    assert X.shape == (501, 40)
    np.testing.assert_array_equal(X, expect)
    assert X[500].tolist() == [0.0] * 40


def test_feature_matrix_keeps_numeric_looking_names_past_the_pandas_block(tmp_path):
    """Read without a dtype, pandas infers sequence_name per block of 65,536
    rows: a first block of names like "17" becomes int64, a later block holding
    "GX" stays str, and `isin(idx)` against str gene ids dropped every row of
    the int block (65,536 of 70,001 genes came back all-zero). Found by this
    audit; fixed on main by reading the ID columns as text.

    Positive control: the same mix in a short table (one block) is exact.
    """

    def scan(n_numeric: int) -> tuple[Path, list[str]]:
        tsv = tmp_path / f"fimo_{n_numeric}.tsv"
        tsv.write_text(
            FIMO_HEADER
            + "".join(_fimo_row("M1", str(i), 5.0) for i in range(n_numeric))
            + _fimo_row("M1", "GX", 5.0)
        )
        return tsv, [str(i) for i in range(n_numeric)] + ["GX"]

    small, small_genes = scan(1_000)
    assert build_feature_matrix(small, small_genes, ["M1"])[:, 0].tolist() == (
        [5.0] * 1_001
    )

    big, big_genes = scan(PANDAS_BLOCK_ROWS + 4_464)
    X = build_feature_matrix(big, big_genes, ["M1"])
    zeroed = int((X[:, 0] == 0.0).sum())
    assert zeroed == 0, f"{zeroed} of {len(big_genes)} genes with a hit came back 0"


# --------------------------------------------------------------------------
# TOMTOM: many targets, long comparison tables
# --------------------------------------------------------------------------


@dataclass
class FakeTomtom:
    """`subprocess.run` for TOMTOM: writes `table(query, targets)` to -oc."""

    table: object
    ocs: list[Path] = field(default_factory=list)

    def run(self, cmd, **kwargs):
        argv = list(cmd)
        assert kwargs == {
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "backslashreplace",
            "check": False,
        }
        oc = Path(argv[argv.index("-oc") + 1])
        self.ocs.append(oc)
        oc.mkdir(parents=True, exist_ok=True)
        query, targets = argv[-2], argv[-1:]
        (oc / "tomtom.tsv").write_text(self.table(query, targets))
        return subprocess.CompletedProcess(argv, 0, "", "")


def _motif_file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("MEME version 4\n")
    return path


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="match_count's default outdir is keyed on the target's PARENT dir, so many null targets in one directory all overwrite one tomtom.tsv",
)
def test_match_count_over_many_targets_in_one_dir_keeps_each_comparison(
    tmp_path, monkeypatch, no_tools_elsewhere
):
    """A permutation test: one observed target and 40 nulls. The docstring
    promises that "repeated calls with one query and many targets do not
    overwrite each other". That holds when each target is its own STREME
    `<dir>/streme.txt`; for null sets saved as `nulls/null_000.meme ...` every
    call resolves to `tomtom_vs_nulls`, and the observed comparison's detail is
    overwritten by each null in turn -- the collision the module docstring
    describes as fixed.
    """
    bindir = _fake_exe(tmp_path, "tomtom")

    def table(query, targets):
        return TT_HEADER + _tt_row("Q1", Path(targets[0]).stem, 0.01)

    fake = FakeTomtom(table)
    monkeypatch.setattr("memewrap.tomtom.subprocess.run", fake.run)
    query = _motif_file(tmp_path / "q" / "streme.txt")

    # Positive control: targets that are each a STREME run's streme.txt.
    own_dirs = [_motif_file(tmp_path / f"run{i}" / "streme.txt") for i in range(40)]
    counts = [match_count(query, t, meme_bin=bindir) for t in own_dirs]
    assert counts == [1] * 40
    assert len(set(fake.ocs)) == 40
    fake.ocs.clear()

    # 40 null target files in one directory.
    nulls = [_motif_file(tmp_path / "nulls" / f"null_{i:03d}.meme") for i in range(40)]
    counts = [match_count(query, t, meme_bin=bindir) for t in nulls]
    assert counts == [1] * 40  # the count is read before the next call
    first = read_tomtom(fake.ocs[0] / "tomtom.tsv")
    assert len(set(fake.ocs)) == 40, (
        f"40 comparisons shared {len(set(fake.ocs))} outdir(s)"
    )
    assert first["Target_ID"].tolist() == ["null_000"]


def _numeric_query_table(n_queries: int, targets_per_query: int) -> str:
    """TOMTOM's row order: grouped by query. Queries "1".."n" (numeric-looking
    IDs, as some databases use), each vs `targets_per_query` targets, then one
    query "QX" whose ID is not numeric."""
    rows = [
        _tt_row(str(q), f"T{t}", 0.01)
        for q in range(1, n_queries + 1)
        for t in range(targets_per_query)
    ]
    rows.append(_tt_row("QX", "T0", 0.01))
    return TT_HEADER + "".join(rows)


def test_match_count_over_a_long_table_counts_each_query_once(
    tmp_path, monkeypatch, no_tools_elsewhere
):
    """match_count runs TOMTOM at thresh 1.0 by design, so its table is every
    query x target pair: 100 queries x 700 targets = 70,001 rows. Inferred per
    block, query "94" (rows on both sides of row 65,536) came back as int 94
    and str "94", and `nunique()` counted it twice (102, not 101). Found by this
    audit; fixed on main by reading the ID columns as text.

    Positive control: 50 x 700 rows (one block) counts exactly 51.
    """
    bindir = _fake_exe(tmp_path, "tomtom")
    query = _motif_file(tmp_path / "q" / "query.meme")

    small = FakeTomtom(lambda q, t: _numeric_query_table(50, 700))
    monkeypatch.setattr("memewrap.tomtom.subprocess.run", small.run)
    target = _motif_file(tmp_path / "small" / "streme.txt")
    assert match_count(query, target, meme_bin=bindir) == 51

    big = FakeTomtom(lambda q, t: _numeric_query_table(100, 700))
    monkeypatch.setattr("memewrap.tomtom.subprocess.run", big.run)
    target = _motif_file(tmp_path / "big" / "streme.txt")
    assert match_count(query, target, meme_bin=bindir) == 101


def test_run_tomtom_against_500_target_files_passes_each_once(
    tmp_path, monkeypatch, no_tools_elsewhere
):
    bindir = _fake_exe(tmp_path, "tomtom")
    argvs: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        argv = list(cmd)
        argvs.append(argv)
        oc = Path(argv[argv.index("-oc") + 1])
        oc.mkdir(parents=True, exist_ok=True)
        (oc / "tomtom.tsv").write_text(TT_HEADER)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr("memewrap.tomtom.subprocess.run", fake_run)
    query = _motif_file(tmp_path / "q.meme")
    targets = [_motif_file(tmp_path / "db" / f"t{i}.meme") for i in range(500)]

    tsv = run_tomtom(query, targets, tmp_path / "oc", meme_bin=bindir)

    assert len(argvs) == 1
    assert argvs[0][-501:] == [str(query), *map(str, targets)]
    assert read_tomtom(tsv).empty
    # Negative half: one missing target among 500 is named, nothing is run.
    (tmp_path / "db" / "t250.meme").unlink()
    with pytest.raises(FileNotFoundError) as e:
        run_tomtom(query, targets, tmp_path / "oc2", meme_bin=bindir)
    assert str(e.value) == f"target motif file does not exist: {targets[250]}"
    assert len(argvs) == 1


# --------------------------------------------------------------------------
# stderr in error messages stays bounded however much the binary writes
# --------------------------------------------------------------------------

HUGE_STDERR = "START-" + ("noise " * 1_000_000) + "\nFATAL: the actual reason\n\n"
CLIPPED = HUGE_STDERR.strip()[-2000:]
assert CLIPPED.endswith("FATAL: the actual reason") and len(CLIPPED) == 2000


def _failing_run(argvs):
    """A MEME tool that writes HUGE_STDERR and exits 1.

    Like the real subprocess.run, it hands back str only when the caller asked
    for text (`text=`, `encoding=`, `errors=` or `universal_newlines=`), bytes
    otherwise: run_ame reads AME's output as bytes.
    """

    def fake_run(cmd, **kwargs):
        argv = list(cmd)
        argvs.append(argv)
        text = any(
            kwargs.get(k) for k in ("text", "encoding", "errors", "universal_newlines")
        )
        out = kwargs.get("stdout")
        if out is not None and out not in (subprocess.DEVNULL, subprocess.PIPE):
            out.write("partial output\n" if "b" not in out.mode else b"partial\n")
        if text:
            return subprocess.CompletedProcess(argv, 1, "", HUGE_STDERR)
        return subprocess.CompletedProcess(argv, 1, b"", HUGE_STDERR.encode())

    return fake_run


def _inputs(tmp_path):
    fa = _corpus(tmp_path / "in.fa", 3)
    ctl = _corpus(tmp_path / "ctl.fa", 3)
    db = _motif_file(tmp_path / "db.meme")
    return fa, ctl, db


@pytest.mark.parametrize(
    ("tool", "err", "call"),
    [
        (
            "sea",
            SeaError,
            lambda fa, ctl, db, out, b: run_sea(fa, db, out, control=ctl, meme_bin=b),
        ),
        (
            "ame",
            AmeError,
            lambda fa, ctl, db, out, b: run_ame(fa, db, out, control=ctl, meme_bin=b),
        ),
        (
            "tomtom",
            TomtomError,
            lambda fa, ctl, db, out, b: run_tomtom(db, db, out, meme_bin=b),
        ),
        (
            "streme",
            StremeError,
            lambda fa, ctl, db, out, b: run_streme(fa, ctl, out, meme_bin=b),
        ),
        (
            "fimo",
            FimoError,
            lambda fa, ctl, db, out, b: run_fimo(fa, db, out / "hits.tsv", meme_bin=b),
        ),
        (
            "fimo",
            FimoError,
            lambda fa, ctl, db, out, b: run_fimo(
                fa, db, out / "hits.tsv", text=True, meme_bin=b
            ),
        ),
    ],
    ids=["sea", "ame", "tomtom", "streme", "fimo-oc", "fimo-text"],
)
def test_six_megabytes_of_stderr_is_clipped_to_its_last_2000_chars(
    tmp_path, monkeypatch, no_tools_elsewhere, tool, err, call
):
    bindir = _fake_exe(tmp_path, tool)
    argvs: list[list[str]] = []
    monkeypatch.setattr(f"memewrap.{tool}.subprocess.run", _failing_run(argvs))
    fa, ctl, db = _inputs(tmp_path)
    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises(err) as e:
        call(fa, ctl, db, out, bindir)

    assert len(argvs) == 1
    assert str(e.value) == (
        f"{tool} exited 1\n  command: {' '.join(argvs[0])}\n  stderr: {CLIPPED}"
    )
    # Positive control on the same fake: nothing it wrote is left as a result.
    assert sorted(p.name for p in out.iterdir()) == []


# --------------------------------------------------------------------------
# Enrichment and motif-database readers: many motifs
# --------------------------------------------------------------------------

SEA_HEADER = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
)


def test_read_sea_keeps_numeric_looking_ids_as_strings_past_the_pandas_block(
    tmp_path,
):
    """The declared-dtype path is immune to the block-inference bug above:
    80,001 motif IDs, the first 80,000 numeric-looking ("00017"), stay exact
    strings, leading zeros and all."""
    n = 80_000
    rows = [
        f"{i + 1}\tdb.meme\t{i:05d}\t{i:05d}\tACGT\t5\t50.0\t1\t10.0\t5.0\t7.1\t"
        f"1e-05\t-11.5\t0.01\t-4.6\t0.02\t-3.9\n"
        for i in range(n)
    ]
    rows.append(
        f"{n + 1}\tdb.meme\tMA0001.1\tAGL3\tACGT\t5\t50.0\t1\t10.0\t5.0\t7.1\t"
        "1e-05\t-11.5\t0.01\t-4.6\t0.02\t-3.9\n"
    )
    tsv = tmp_path / "sea.tsv"
    tsv.write_text(
        SEA_HEADER + "".join(rows) + "\n# SEA (Simple Enrichment Analysis)\n"
    )

    df = read_sea(tsv)

    assert len(df) == n + 1
    assert df["ID"].tolist() == [f"{i:05d}" for i in range(n)] + ["MA0001.1"]
    assert str(df["ID"].dtype) == "string"
    assert df["RANK"].tolist() == list(range(1, n + 2))
    assert str(df["RANK"].dtype) == "int64"


def test_read_ame_over_fifty_thousand_motifs_is_exact(tmp_path):
    header = (
        "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\t"
        "adj_p-value\tE-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
    )
    n = 50_000
    rows = "".join(
        f"{i + 1}\tdb.meme\t{i}\talt{i}\tACGT\t1e-05\t2e-05\t0.5\t3\t1.0\t"
        f"200\t200\t5.0\t100\t50.0\t10\t5.0\n"
        for i in range(n)
    )
    tsv = tmp_path / "ame.tsv"
    tsv.write_text(header + rows + "\n# AME (Analysis of Motif Enrichment)\n")

    df = read_ame(tsv)

    assert len(df) == n
    assert df["motif_ID"].tolist() == [str(i) for i in range(n)]
    assert df["tests"].sum() == 3 * n
    assert str(df["pos"].dtype) == "int64"


def test_verify_meme_db_counts_twenty_thousand_motifs_exactly(tmp_path):
    body = "".join(
        f"MOTIF M{i} alt{i}\nletter-probability matrix: alength= 4 w= 1\n"
        "0.25 0.25 0.25 0.25\n\n"
        for i in range(20_000)
    )
    p = tmp_path / "big.meme"
    p.write_text("MEME version 5\n\nALPHABET= ACGT\n\n" + body)

    db = verify_meme_db(p)

    assert db.n_motifs == 20_000
    assert db.meme_version == "5"
    assert db.require(expect_min=20_000) is db
    with pytest.raises(
        ValueError, match=r"has 20000 motifs, expected at least 20001\."
    ):
        db.require(expect_min=20_001)
