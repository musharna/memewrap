"""Numerics audit: float precision, rounding, integer arithmetic, NaN guards,
and identifier-to-number coercion in every numeric computation memewrap does.

Every MEME binary is replaced at `subprocess.run`; the stand-ins answer with
tables in MEME 5.5.9's own format (the same rows the per-module tests replay).
Nothing here touches the network; the benchmark module's network guard is
replaced by a stub before `bench/run_bench.py` is imported, so importing it
does not patch `socket` for the rest of the session.

Tests marked `xfail(strict=True)` reproduce a bug in the current code. Each
asserts its positive control FIRST, so the xfail is reached only after the
legitimate path has been shown to work, and each names `raises=AssertionError`
so a crash for another reason does not count as the expected failure.
"""

from __future__ import annotations

import importlib
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from memewrap import (
    build_feature_matrix,
    match_count,
    read_ame,
    read_sea,
    read_tomtom,
    run_ame,
    run_fimo,
    run_sea,
    run_streme,
    run_tomtom,
)
from memewrap.fimo import split_fasta

REPO = Path(__file__).resolve().parent.parent

# Headers byte for byte as MEME 5.5.9 writes them (see test_fimo / test_tomtom).
FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)
TT_TRAILER = (
    "\n"
    "# Tomtom (Motif Comparison Tool): Version 5.5.9 compiled on May 27 2026 at 12:41:21\n"
    "# tomtom -oc out -no-ssc -thresh 1.0 -dist ed -min-overlap 4 q.meme t.meme\n"
)
# `sea --text` 5.5.9 on the fixture corpus (test_sea.REAL_SEA_TSV).
SEA_HEADER = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
)
SEA_TSV = (
    SEA_HEADER
    + "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16\t"
    "1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23\n"
    "2\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t12\t6.67\t24\t13.33\t0.52\t-1e-06\t"
    "9.89e-1\t-0.01\t1.98e0\t0.68\t9.89e-1\t-0.01\n"
    "\n"
    "# SEA (Simple Enrichment Analysis): Version 5.5.9 compiled on May 27 2026 at 12:41:20\n"
)
# `ame --text --control c.fa p.fa db.meme` 5.5.9 (test_ame.REAL_AME_TSV).
AME_TSV = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
    "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t4.37e-97\t8.08e-95\t1.62e-94\t"
    "185\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
    "2\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t1.00e0\t1.00e0\t2.00e0\t"
    "1\t200\t200\t200\t224\t0\t0.00\t1\t0.50\n"
    "\n"
    "# AME (Analysis of Motif Enrichment): Version 5.5.9 compiled on May 27 2026 at 12:40:54\n"
)


def _fimo_row(motif: str, seq: str, score: str) -> str:
    return f"{motif}\talt\t{seq}\t3\t10\t+\t{score}\t1.47e-05\t\tTGTCTCTC\n"


def _tt_row(query: str, target: str, q: str) -> str:
    return f"{query}\t{target}\t0\t3.05e-05\t3.05e-05\t{q}\t8\tTGTCTCTC\tTGTCTCTC\t+\n"


# --------------------------------------------------------------------------
# One stand-in for every MEME binary, at subprocess.run
# --------------------------------------------------------------------------


class FakeMeme:
    """`subprocess.run` for every wrapper: records each argv, writes what the
    named tool would write for it, and returns a zero exit.

    `tomtom_table` is written to <-oc>/tomtom.tsv; STREME gets a minimal
    streme.txt in --oc; FIMO (--oc mode) a one-row fimo.tsv; SEA and AME
    (--text) their 5.5.9 table on stdout.
    """

    def __init__(self) -> None:
        self.argvs: list[list[str]] = []
        self.tomtom_table = TT_HEADER + _tt_row("PLANTED1", "PLANTED1", "6.1e-05")

    def run(self, cmd, **kwargs):
        argv = [str(a) for a in cmd]
        self.argvs.append(argv)
        tool = Path(argv[0]).name
        stdout = ""
        if tool == "tomtom":
            oc = Path(argv[argv.index("-oc") + 1])
            (oc / "tomtom.tsv").write_text(self.tomtom_table)
        elif tool == "streme":
            oc = Path(argv[argv.index("--oc") + 1])
            (oc / "streme.txt").write_text("MEME version 5.5.9\n")
        elif tool == "fimo":
            oc = Path(argv[argv.index("--oc") + 1])
            oc.mkdir(exist_ok=True)
            (oc / "fimo.tsv").write_text(FIMO_HEADER + _fimo_row("M1", "s1", "16"))
        elif tool == "sea":
            stdout = SEA_TSV
        elif tool == "ame":
            stdout = AME_TSV
        else:  # pragma: no cover - a wrapper launched something unexpected
            raise AssertionError(f"unexpected command {argv}")
        if kwargs.get("text"):
            return subprocess.CompletedProcess(argv, 0, stdout, "")
        return subprocess.CompletedProcess(argv, 0, stdout.encode(), b"")

    def flag(self, name: str) -> str:
        """The value after `name` in the one recorded argv."""
        assert len(self.argvs) == 1, self.argvs
        argv = self.argvs[0]
        return argv[argv.index(name) + 1]


@pytest.fixture
def meme(tmp_path, monkeypatch):
    """A bin dir of executables that exit 99 if ever run, and FakeMeme bound at
    every wrapper's subprocess.run. meme_bin= is the only way to these tools."""
    bindir = tmp_path / "meme_bin"
    bindir.mkdir()
    for tool in ("streme", "tomtom", "fimo", "sea", "ame"):
        exe = bindir / tool
        exe.write_text("#!/bin/sh\necho 'subprocess.run is not patched' >&2\nexit 99\n")
        exe.chmod(0o755)
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty_PATH"))
    fake = FakeMeme()
    for mod in ("streme", "tomtom", "fimo", "sea", "ame"):
        monkeypatch.setattr(f"memewrap.{mod}.subprocess.run", fake.run)
    fake.bindir = bindir
    return fake


@pytest.fixture
def inputs(tmp_path):
    """Input files that have to exist; the fake never reads them."""
    fa = tmp_path / "p.fa"
    fa.write_text(">s1\nACGTACGTACGT\n")
    ctl = tmp_path / "c.fa"
    ctl.write_text(">c1\nTTTTACGTACGT\n")
    db = tmp_path / "db.meme"
    db.write_text("MEME version 4\n\nMOTIF M1\n")
    return types.SimpleNamespace(fa=fa, ctl=ctl, db=db)


# --------------------------------------------------------------------------
# Thresholds reach the binary exactly: no rounding on the way to argv
# --------------------------------------------------------------------------

# 17 significant digits: any `%g`/`.6g`/`round()` on the way to argv changes it.
EXACT = 1.2345678901234567e-05


def _streme(meme, inputs, tmp_path, v):
    run_streme(inputs.fa, inputs.ctl, tmp_path / "s", thresh=v, meme_bin=meme.bindir)
    return meme.flag("--thresh")


def _tomtom(meme, inputs, tmp_path, v):
    run_tomtom(inputs.db, inputs.db, tmp_path / "t", thresh=v, meme_bin=meme.bindir)
    return meme.flag("-thresh")


def _fimo(meme, inputs, tmp_path, v):
    run_fimo(inputs.fa, inputs.db, tmp_path / "f.tsv", thresh=v, meme_bin=meme.bindir)
    return meme.flag("--thresh")


def _sea(meme, inputs, tmp_path, v):
    run_sea(inputs.fa, inputs.db, tmp_path / "e", thresh=v, meme_bin=meme.bindir)
    return meme.flag("--thresh")


def _ame(meme, inputs, tmp_path, v):
    run_ame(
        inputs.fa,
        inputs.db,
        tmp_path / "a",
        control=inputs.ctl,
        evalue_report_threshold=v,
        meme_bin=meme.bindir,
    )
    return meme.flag("--evalue-report-threshold")


@pytest.mark.parametrize(
    "launch", [_streme, _tomtom, _fimo, _sea, _ame], ids=lambda f: f.__name__[1:]
)
def test_a_float_threshold_reaches_argv_as_its_exact_shortest_repr(
    meme, inputs, tmp_path, launch
):
    """The text in argv parses back to the very float the caller passed. A
    wrapper that formatted with `%g` would hand the binary 1.23457e-05 -- a
    different threshold, silently. The control is a short value, which must
    also not grow digits (`%.17g` would send 0.050000000000000003)."""
    sent = launch(meme, inputs, tmp_path, EXACT)
    assert sent == "1.2345678901234568e-05"  # repr(EXACT)
    assert float(sent) == EXACT

    meme.argvs.clear()
    assert launch(meme, inputs, tmp_path, 0.05) == "0.05"


# --------------------------------------------------------------------------
# build_feature_matrix
# --------------------------------------------------------------------------


def test_the_max_of_all_negative_scores_is_kept_not_clamped_to_zero(tmp_path):
    """FIMO scores can be negative. 0 means "no hit", so a pair whose hits all
    scored below 0 must carry its best (least negative) score, not the 0 it was
    initialised with -- `max(X[i, j], s)` would lose it. The positive control is
    a pair with a positive best score beside it."""
    tsv = tmp_path / "f.tsv"
    tsv.write_text(
        FIMO_HEADER
        + _fimo_row("M1", "g1", "-3.5")
        + _fimo_row("M1", "g1", "-1.25")
        + _fimo_row("M1", "g1", "-7.0")
        + _fimo_row("M2", "g2", "-2.0")
        + _fimo_row("M2", "g2", "4.75")
    )
    X = build_feature_matrix(tsv, ["g1", "g2"], ["M1", "M2"])
    assert X.dtype == np.float64
    assert X.tolist() == [[-1.25, 0.0], [0.0, 4.75]]


def test_scores_are_read_to_the_last_printed_digit(tmp_path):
    """FIMO prints scores to 5-6 significant digits; each must arrive as the
    float the text denotes, not a float32 or a rounded value."""
    scores = ["15.2913", "-0.0909091", "1e-06", "20.3818"]
    tsv = tmp_path / "f.tsv"
    tsv.write_text(
        FIMO_HEADER + "".join(_fimo_row("M1", f"g{i}", s) for i, s in enumerate(scores))
    )
    X = build_feature_matrix(tsv, [f"g{i}" for i in range(4)], ["M1"])
    assert X[:, 0].tolist() == [float(s) for s in scores]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="build_feature_matrix reads sequence_name/motif_id with dtype "
    "inference, so numeric-looking ids ('101', '007') become ints and match "
    "none of the caller's string ids: every hit is dropped, all-zero matrix",
)
def test_numeric_looking_sequence_names_keep_their_hits(tmp_path):
    """FIMO's sequence_name is the FASTA header's first word, so peaks named
    >101, >102 are routine. pandas infers the whole column as int64; the
    caller's ids are the header strings; `isin` matches nothing and the matrix
    reads as "no hits". The positive control is the same table with alphabetic
    names, which gives the exact matrix."""
    alpha = tmp_path / "alpha.tsv"
    alpha.write_text(
        FIMO_HEADER + _fimo_row("M1", "g101", "12.5") + _fimo_row("M1", "g007", "7.25")
    )
    assert build_feature_matrix(alpha, ["g101", "g007"], ["M1"]).tolist() == [
        [12.5],
        [7.25],
    ]

    numeric = tmp_path / "numeric.tsv"
    numeric.write_text(
        FIMO_HEADER + _fimo_row("M1", "101", "12.5") + _fimo_row("M1", "007", "7.25")
    )
    assert build_feature_matrix(numeric, ["101", "007"], ["M1"]).tolist() == [
        [12.5],
        [7.25],
    ]


# --------------------------------------------------------------------------
# split_fasta: integer arithmetic of the round-robin deal
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_records", "n_chunks", "sizes"),
    [
        (10, 4, [3, 3, 2, 2]),  # ceil((10 - i) / 4)
        (10, 1, [10]),
        (10, 10, [1] * 10),
        (3, 25, [1, 1, 1]),  # bounded by the record count, no empty chunk
        (7, 3, [3, 2, 2]),
    ],
)
def test_round_robin_chunk_sizes_are_exact_and_conserve_every_record(
    tmp_path, n_records, n_chunks, sizes
):
    fa = tmp_path / "in.fa"
    fa.write_text("".join(f">r{i}\nACGT\n" for i in range(n_records)))
    chunks = split_fasta(fa, tmp_path / "chunks", n_chunks)
    got = [p.read_text().count(">") for p in chunks]
    assert got == sizes
    assert sum(got) == n_records
    # Record i lands in chunk i % n_chunks, at position i // n_chunks.
    first = [p.read_text().splitlines()[0] for p in chunks]
    assert first == [f">r{i}" for i in range(len(sizes))]


# --------------------------------------------------------------------------
# match_count / read_tomtom
# --------------------------------------------------------------------------


def test_match_count_counts_distinct_queries_strictly_below_q_thresh(
    tmp_path, meme, inputs
):
    """q exactly AT the threshold is out (strict <), one ulp below is in. The
    q-values are printed as TOMTOM prints them; each must parse to the float the
    text denotes for the boundary to fall where the caller put it."""
    below = repr(math.nextafter(0.05, 0.0))  # 0.049999999999999996
    meme.tomtom_table = (
        TT_HEADER
        + _tt_row("A", "T1", "0.05")
        + _tt_row("B", "T1", below)
        + _tt_row("B", "T2", "1e-300")
        + _tt_row("C", "T1", "0.0500001")
        + TT_TRAILER
    )
    n = match_count(
        inputs.db, inputs.db, q_thresh=0.05, outdir=tmp_path / "o", meme_bin=meme.bindir
    )
    assert n == 1  # B only, counted once
    assert meme.flag("-thresh") == "1.0"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="read_tomtom infers dtypes, so numeric-looking motif ids collapse "
    "('1.1' and '1.10' both parse to 1.1) and match_count undercounts "
    "distinct query motifs",
)
def test_match_count_counts_numeric_looking_query_ids_as_distinct(
    tmp_path, meme, inputs
):
    """Motif ids are any non-blank token; '1.1' and '1.10' are two motifs.
    When every Query_ID in the table looks numeric, pandas parses the column as
    float and both become 1.1, so nunique() reports one. Positive control: the
    same two motifs with a letter prefix count as two."""
    meme.tomtom_table = (
        TT_HEADER + _tt_row("m1.1", "T", "1e-4") + _tt_row("m1.10", "T", "1e-4")
    )
    kw = {"q_thresh": 0.05, "meme_bin": meme.bindir}
    assert match_count(inputs.db, inputs.db, outdir=tmp_path / "a", **kw) == 2

    meme.tomtom_table = (
        TT_HEADER + _tt_row("1.1", "T", "1e-4") + _tt_row("1.10", "T", "1e-4")
    )
    assert match_count(inputs.db, inputs.db, outdir=tmp_path / "b", **kw) == 2


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="read_tomtom returns numeric-looking motif ids as numbers: "
    "Query_ID '007' comes back as the int 7",
)
def test_read_tomtom_returns_motif_ids_as_written(tmp_path):
    """The ids are labels, not quantities; a caller looking up "007" in the
    frame must find it. Positive control: the numeric columns ARE numbers, read
    exactly."""
    tsv = tmp_path / "tomtom.tsv"
    tsv.write_text(TT_HEADER + _tt_row("007", "MA0001", "6.10347e-05") + TT_TRAILER)
    df = read_tomtom(tsv)
    assert df["q-value"].tolist() == [6.10347e-05]
    assert df["Optimal_offset"].tolist() == [0]

    assert df["Query_ID"].tolist() == ["007"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="match_count accepts q_thresh=nan (its tomtom_thresh < q_thresh "
    "guard is False for NaN) and returns 0, as if nothing matched",
)
def test_match_count_refuses_a_nan_q_thresh(tmp_path, meme, inputs):
    """A computed threshold that came out NaN (0/0 in numpy, a missing value)
    must not read as "no query motif matched". Positive control: the same table
    at q_thresh=0.05 counts its one match."""
    kw = {"meme_bin": meme.bindir}
    assert (
        match_count(inputs.db, inputs.db, q_thresh=0.05, outdir=tmp_path / "a", **kw)
        == 1
    )

    try:
        n = match_count(
            inputs.db, inputs.db, q_thresh=float("nan"), outdir=tmp_path / "b", **kw
        )
    except ValueError:
        return
    raise AssertionError(f"q_thresh=nan returned a count of {n} instead of raising")


# --------------------------------------------------------------------------
# run_sea's threshold range check
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("threshold_on", "thresh", "ok"),
    [
        ("evalue", 0.0, False),
        ("evalue", -1e-300, False),
        ("evalue", 5e-324, True),  # the smallest positive float is positive
        ("evalue", 10.0, True),
        ("evalue", 1e6, True),  # only an E-value may exceed 1
        ("pvalue", 1.0, True),
        ("pvalue", math.nextafter(1.0, 2.0), False),
        ("qvalue", 1.0, True),
        ("qvalue", math.nextafter(1.0, 2.0), False),
        ("qvalue", float("inf"), False),
    ],
)
def test_sea_threshold_range_boundaries_are_exact(
    tmp_path, meme, inputs, threshold_on, thresh, ok
):
    kw = {"thresh": thresh, "threshold_on": threshold_on, "meme_bin": meme.bindir}
    if ok:
        run_sea(inputs.fa, inputs.db, tmp_path / "e", **kw)
        assert float(meme.flag("--thresh")) == thresh
    else:
        with pytest.raises(ValueError, match="thresh must be"):
            run_sea(inputs.fa, inputs.db, tmp_path / "e", **kw)
        assert meme.argvs == []


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_sea's thresh range check uses <= 0 and > 1, both False for "
    "NaN, so thresh=nan is passed to SEA as '--thresh nan'",
)
@pytest.mark.parametrize("threshold_on", ["evalue", "qvalue", "pvalue"])
def test_sea_refuses_a_nan_threshold(tmp_path, meme, inputs, threshold_on):
    """The docstring promises ValueError for `thresh` out of range; NaN is in
    no range. Positive control: 0.05 runs and reaches argv."""
    kw = {"threshold_on": threshold_on, "meme_bin": meme.bindir}
    run_sea(inputs.fa, inputs.db, tmp_path / "ok", thresh=0.05, **kw)
    assert meme.flag("--thresh") == "0.05"
    meme.argvs.clear()

    try:
        run_sea(inputs.fa, inputs.db, tmp_path / "nan", thresh=float("nan"), **kw)
    except ValueError:
        assert meme.argvs == []
        return
    raise AssertionError(f"thresh=nan was launched: {meme.argvs}")


# --------------------------------------------------------------------------
# read_sea / read_ame: declared dtypes and exact values
# --------------------------------------------------------------------------


def test_read_sea_values_are_exact_float64_and_counts_int64(tmp_path):
    tsv = tmp_path / "sea.tsv"
    tsv.write_text(SEA_TSV)
    df = read_sea(tsv)
    assert {c: str(df[c].dtype) for c in ("RANK", "TP", "FP")} == dict.fromkeys(
        ("RANK", "TP", "FP"), "int64"
    )
    assert df["RANK"].tolist() == [1, 2]
    assert df["TP"].tolist() == [156, 12] and df["FP"].tolist() == [0, 24]
    assert df["PVALUE"].tolist() == [1.08e-76, 0.989]
    assert df["SCORE_THR"].tolist() == [16.0, -1e-06]
    assert df["TP%"].tolist() == [86.67, 6.67]
    assert df["LOG_QVALUE"].tolist() == [-174.23, -0.01]


def test_sea_pvalues_below_double_range_underflow_but_log_columns_still_rank(
    tmp_path,
):
    """A PVALUE printed below the double range reads as 0.0 and ties; LOG_PVALUE
    (natural log, as SEA documents) keeps the order. 1e-310 is subnormal, not
    zero: the read loses nothing a float can hold."""
    rows = [
        ("A", "1.2e-400", "-920.85"),
        ("B", "3.4e-350", "-804.03"),
        ("C", "1e-310", "-713.80"),
    ]
    tsv = tmp_path / "sea.tsv"
    tsv.write_text(
        SEA_HEADER
        + "".join(
            f"{i + 1}\tdb\t{m}\talt\tACGT\t9\t90.0\t0\t0.0\t9\t8\t{p}\t{lp}\t"
            f"{p}\t{lp}\t{p}\t{lp}\n"
            for i, (m, p, lp) in enumerate(rows)
        )
    )
    df = read_sea(tsv)
    assert df["PVALUE"].tolist() == [0.0, 0.0, 1e-310]
    assert df["PVALUE"].iloc[2] > 0.0
    assert df.sort_values("LOG_PVALUE")["ID"].tolist() == ["A", "B", "C"]


def test_read_ame_values_are_exact_and_shared_counts_int64(tmp_path):
    tsv = tmp_path / "ame.tsv"
    tsv.write_text(AME_TSV)
    df = read_ame(tsv)
    assert df["p-value"].tolist() == [4.37e-97, 1.0]
    assert df["adj_p-value"].tolist() == [8.08e-95, 1.0]
    # pandas' default float parser is not correctly rounded far from 1: the
    # printed 1.62e-94 reads one ulp low (1.6199999999999998e-94). One ulp
    # cannot reorder distinct 3-digit values or move a threshold, so it is held
    # to one ulp here, not to equality; every value in threshold range is exact.
    e = df["E-value"].tolist()
    assert abs(e[0] - 1.62e-94) <= math.ulp(1.62e-94) and e[1] == 2.0
    assert df["tests"].tolist() == [185, 1] and df["tests"].dtype == np.int64
    assert df["%TP"].tolist() == [92.5, 0.0] and df["%FP"].dtype == np.float64
    assert df["motif_ID"].tolist() == ["PLANTED1", "DECOY1"]


# --------------------------------------------------------------------------
# bench/run_bench.py: the benchmark's own statistics
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def bench():
    """bench/run_bench.py, imported with its network guard stubbed out.

    run_bench calls `_netguard.install()` at import, which would replace
    `socket.socket.connect` for the rest of the test session. The stub records
    that install() was called and does nothing. The bench modules the import
    adds are removed afterwards.

    mutmut runs the suite inside its `mutants/` copy, which holds the package
    and tests/ but not bench/; there these skip rather than error, so the
    mutation jobs stay green. In a checkout bench/ is always present.
    """
    if not (REPO / "bench" / "run_bench.py").is_file():
        pytest.skip(f"no bench/run_bench.py beside {Path(__file__).parent}")
    calls: list[str] = []
    stub = types.ModuleType("_netguard")
    stub.install = lambda: calls.append("install")
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(REPO / "bench"))
        mp.setitem(sys.modules, "_netguard", stub)
        mod = importlib.import_module("run_bench")
        assert calls == ["install"]
        yield mod
    for name in ("run_bench", "_tools", "_inputs", "_fake_meme_web", "_netguard"):
        sys.modules.pop(name, None)


def test_rank_averages_ties_exactly(bench):
    assert bench._rank([10.0, 20.0, 20.0, 5.0, 20.0]) == [2.0, 4.0, 4.0, 1.0, 4.0]
    assert bench._rank([3.0, 1.0, 2.0]) == [3.0, 1.0, 2.0]
    assert bench._rank([]) == []


def test_spearman_known_values_and_zero_variance(bench):
    assert bench.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0, abs=1e-15)
    assert bench.spearman([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8, abs=1e-15)
    assert math.isnan(bench.spearman([1, 1, 1], [1, 2, 3]))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="spearman divides by sqrt(Sxx)*sqrt(Syy), which rounds below Sxx "
    "for some n: identical rankings of 17 items give rho = 1.0000000000000002",
)
def test_spearman_of_identical_rankings_never_exceeds_one(bench):
    """A correlation outside [-1, 1] is not a correlation. For n = 17 ranks the
    sum of squared deviations is 408 and sqrt(408)**2 rounds to
    407.99999999999994, so cov / (vx * vy) comes out above 1 (computing
    cov / sqrt(Sxx * Syy) gives exactly 1.0). Positive control: n = 3."""
    assert bench.spearman([1, 2, 3], [1, 2, 3]) <= 1.0

    xs = list(range(17))
    rho = bench.spearman(xs, xs)
    assert -1.0 <= rho <= 1.0, rho


def test_judge_vs_reference_jaccard_and_median_log_ratio_are_exact(bench):
    Hit = bench._tools.Hit
    tool = [Hit("M", "s", 1, "+", 1e-5, None), Hit("M", "s", 9, "+", 1e-4, None)]
    ref = [Hit("M", "s", 1, "+", 1e-6, None), Hit("M", "s", 20, "-", 1e-5, None)]
    out = bench.judge_vs_reference(tool, {"x": ref}, {}, {})
    assert out["hits"] == 2
    assert out["jaccard_x"] == 1 / 3  # 1 shared of 3 distinct keys
    assert out["median_dlog10p_x"] == pytest.approx(1.0, abs=1e-12)
    # Nothing shared, nothing in either: Jaccard is defined as 1, no median.
    empty = bench.judge_vs_reference([], {"x": []}, {}, {})
    assert empty["jaccard_x"] == 1.0 and empty["median_dlog10p_x"] is None


def test_run_timing_cold_is_first_and_warm_is_median_of_the_rest(bench):
    r = bench.Run(times=[5.0, 1.0, 3.0, 2.0])
    assert r.timing() == {"cold_s": 5.0, "warm_s": 2.0, "runs": 4}
    one = bench.Run(times=[0.25])  # a single run is both cold and warm
    assert one.timing() == {"cold_s": 0.25, "warm_s": 0.25, "runs": 1}


@pytest.mark.parametrize(
    ("x", "nd", "text"),
    [
        (None, 2, "n/a"),
        (0.0, 2, "0"),
        (-0.0, 2, "0"),
        (0.001, 2, "0.00"),  # 1e-3 is the fixed-point floor, inclusive
        (0.000999, 2, "1.0e-03"),
        (9999.0, 2, "9999.00"),
        (10000.0, 2, "1.0e+04"),
        (0.98765, 3, "0.988"),
        (7, 2, "7"),  # ints print as themselves
    ],
)
def test_report_number_formatting_thresholds(bench, x, nd, text):
    assert bench._f(x, nd) == text


def test_tomtom_judge_divides_streme_evalues_by_motif_count(
    bench, tmp_path, monkeypatch
):
    """STREME's E= is the test p-value times the motif count, so p = E / n;
    with n = 2, E = 0.1 is p = 0.05 (significant, <=) and E = 0.1000001 is not.
    MEME's "e" stat is compared as written: neither E is <= 0.05."""
    meme_file = tmp_path / "d.meme"
    meme_file.write_text(
        "MEME version 5\n\n"
        "MOTIF 1-AAA STREME-1\nletter-probability matrix: alength= 4 w= 1 nsites= 9 E= 0.1\n"
        "1 0 0 0\n\n"
        "MOTIF 2-CCC STREME-2\nletter-probability matrix: alength= 4 w= 1 nsites= 9 E= 0.1000001\n"
        "0 1 0 0\n"
    )
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, TT_HEADER, "")

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    streme = bench.tomtom_judge(tmp_path, meme_file, meme_file, bool, stat="streme")
    assert streme == {
        "motifs": 2,
        "significant": 1,
        "first_true_rank": None,
        "significant_unmatched": 1,
    }
    e = bench.tomtom_judge(tmp_path, meme_file, meme_file, bool, stat="e")
    assert e["significant"] == 0
    assert len(seen) == 2 and seen[0][seen[0].index("-thresh") + 1] == "0.05"
