"""API-misuse audit: wrong types, wrong order, a second call, a path reused.

Each test asks one question of a public entry point -- what happens when the
caller gets the call wrong -- and holds the answer to "a clear error, or the
right result", never "silently something else". Every test also drives the
legitimate call beside the misuse, so a test that fails because the valid path
broke cannot pass for one that caught the bug.

Tests marked `xfail(strict=True)` reproduce a defect present at the commit
they were written against; the reason names it. Strict, so a fix turns the
test XPASS and fails the suite until the marker comes off.

Every MEME binary is replaced at `subprocess.run` / `subprocess.Popen`; the
executables `find_tool` resolves are shell stubs that exit 99 if a patch ever
fails to bind. Nothing here touches the network.
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

import pytest

from memewrap import (
    AME_SHUFFLE,
    AmeError,
    FimoError,
    StremeError,
    build_feature_matrix,
    match_count,
    read_ame,
    read_sea,
    require_tools,
    run_ame,
    run_fimo,
    run_fimo_parallel,
    run_sea,
    run_streme,
    verify_tools,
)

# --------------------------------------------------------------------------
# Shared fakes
# --------------------------------------------------------------------------

TOOLS = ("streme", "fimo", "tomtom", "sea", "ame")


@pytest.fixture
def bindir(tmp_path, monkeypatch) -> Path:
    """A meme_bin directory holding a stub of every tool, and nothing on PATH.

    The stubs exit 99 if anything runs them: every test patches the subprocess
    call, and a patch that did not bind fails loudly instead of reaching a real
    binary.
    """
    d = tmp_path / "meme_bin"
    d.mkdir()
    for name in TOOLS:
        exe = d / name
        exe.write_text(f"#!/bin/sh\necho 'stub {name} ran: not patched' >&2\nexit 99\n")
        exe.chmod(0o755)
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty_PATH"))
    return d


@dataclass
class FakeRun:
    """`subprocess.run` stand-in: records argv, runs `effect(argv)`, answers.

    `answers` is consumed one per call, so a test can script a good run then a
    bad one into the same directory.
    """

    answers: list[tuple[int, str, str]] = field(default_factory=list)
    effect: object = None
    argvs: list[list[str]] = field(default_factory=list)

    def __call__(self, cmd, **kwargs):
        argv = [str(a) for a in cmd]
        self.argvs.append(argv)
        rc, out, err = self.answers.pop(0) if self.answers else (0, "", "")
        if self.effect is not None:
            self.effect(argv, len(self.argvs) - 1)
        return subprocess.CompletedProcess(argv, rc, out, err)


def _patch_run(monkeypatch, module: str, fake: FakeRun) -> FakeRun:
    monkeypatch.setattr(f"memewrap.{module}.subprocess.run", fake)
    return fake


def _raised(fn):
    """The exception `fn()` raises, or None. Lets a test assert what the call
    left on disk BEFORE asserting the exception type, so a strict xfail fails
    on the defect it names and not on a type mismatch."""
    try:
        fn()
    except Exception as e:  # returned, then asserted by type by the caller
        return e
    return None


def _write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


FASTA = ">s1\nCCCCTGTCTCTCGGGG\n>s2\nAAAATGTCTCTCAAAA\n"
MEME_DB = "MEME version 4\n\nMOTIF PLANTED1 planted\n"

# A single argv token. Its meaning is irrelevant: it never reaches a binary.
EXTRA_TOKEN = "--verbosity=1"


# --------------------------------------------------------------------------
# tools: a bare string where a tuple of names is expected
# --------------------------------------------------------------------------


def test_verify_tools_with_a_tuple_resolves_each_name(bindir):
    """Positive control for the str-for-tuple xfails below."""
    assert verify_tools(("fimo", "sea"), meme_bin=bindir) == {
        "fimo": bindir / "fimo",
        "sea": bindir / "sea",
    }


@pytest.mark.xfail(
    strict=True,
    reason="verify_tools('fimo') iterates the string: returns {'f': None, 'i': None, "
    "'m': None, 'o': None} instead of resolving fimo or refusing the type",
)
def test_verify_tools_with_a_bare_string_does_not_split_it_into_letters(bindir):
    assert verify_tools(("fimo",), meme_bin=bindir) == {"fimo": bindir / "fimo"}
    err = _raised(lambda: verify_tools("fimo", meme_bin=bindir))
    if err is None:
        assert verify_tools("fimo", meme_bin=bindir) == {"fimo": bindir / "fimo"}
    else:
        assert isinstance(err, (TypeError, ValueError))


@pytest.mark.xfail(
    strict=True,
    reason="require_tools('fimo') with fimo INSTALLED raises MemeToolNotFound "
    "\"missing MEME-suite tools: ['f', 'i', 'm', 'o']\"",
)
def test_require_tools_with_a_bare_string_does_not_report_its_letters_missing(bindir):
    assert require_tools(("fimo",), meme_bin=bindir) == {"fimo": bindir / "fimo"}
    err = _raised(lambda: require_tools("fimo", meme_bin=bindir))
    if err is None:
        assert require_tools("fimo", meme_bin=bindir) == {"fimo": bindir / "fimo"}
    else:
        assert isinstance(err, (TypeError, ValueError)), repr(err)


# --------------------------------------------------------------------------
# `extra` given as one string instead of a list of argv tokens
# --------------------------------------------------------------------------


def _streme_call(tmp_path, bindir, extra):
    p = _write(tmp_path / "p.fa", FASTA)
    n = _write(tmp_path / "n.fa", FASTA)
    out = tmp_path / "streme_out"

    def writes_streme_txt(argv, i):
        _write(Path(argv[argv.index("--oc") + 1]) / "streme.txt", MEME_DB)

    return (
        lambda: run_streme(p, n, out, extra=extra, meme_bin=bindir),
        writes_streme_txt,
        "streme",
    )


def _sea_call(tmp_path, bindir, extra):
    p = _write(tmp_path / "p.fa", FASTA)
    m = _write(tmp_path / "db.meme", MEME_DB)
    out = tmp_path / "sea_out"
    return (lambda: run_sea(p, m, out, extra=extra, meme_bin=bindir), None, "sea")


def _ame_call(tmp_path, bindir, extra):
    p = _write(tmp_path / "p.fa", FASTA)
    m = _write(tmp_path / "db.meme", MEME_DB)
    out = tmp_path / "ame_out"
    return (
        lambda: run_ame(p, m, out, control=AME_SHUFFLE, extra=extra, meme_bin=bindir),
        None,
        "ame",
    )


_SEA_TABLE = "RANK\tDB\tID\n"
_AME_TABLE = "rank\tmotif_DB\tmotif_ID\n"
_STDOUT = {"streme": "", "sea": _SEA_TABLE, "ame": _AME_TABLE}


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(
            _streme_call,
            id="streme",
            marks=pytest.mark.xfail(
                strict=True,
                reason="run_streme(extra='--verbosity=1') appends list(extra): "
                "13 one-character argv entries reach STREME",
            ),
        ),
        pytest.param(
            _sea_call,
            id="sea",
            marks=pytest.mark.xfail(
                strict=True,
                reason="run_sea(extra='--verbosity=1') appends list(extra): "
                "13 one-character argv entries reach SEA",
            ),
        ),
        pytest.param(
            _ame_call,
            id="ame",
            marks=pytest.mark.xfail(
                strict=True,
                reason="run_ame(extra='--verbosity=1') splices list(extra): "
                "13 one-character argv entries reach AME before the inputs",
            ),
        ),
    ],
)
def test_extra_as_one_string_is_refused_or_kept_as_one_token(
    tmp_path, bindir, monkeypatch, make
):
    # Positive control: a list reaches the binary as the tokens given.
    call, effect, tool = make(tmp_path, bindir, [EXTRA_TOKEN])
    fake = _patch_run(monkeypatch, tool, FakeRun(effect=effect))
    fake.answers = [(0, _STDOUT[tool], "")]
    call()
    assert fake.argvs[0].count(EXTRA_TOKEN) == 1

    call, _, _ = make(tmp_path, bindir, EXTRA_TOKEN)
    fake.answers = [(0, _STDOUT[tool], "")]
    err = _raised(call)
    # The defect: the string's characters, as separate argv entries.
    if len(fake.argvs) == 2:
        assert "-" not in fake.argvs[1] and "v" not in fake.argvs[1], fake.argvs[1]
        assert fake.argvs[1].count(EXTRA_TOKEN) == 1
        assert err is None
    else:
        assert isinstance(err, (TypeError, ValueError)), repr(err)


# --------------------------------------------------------------------------
# streme: a refused call after a good one
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"nmotifs": 3, "thresh": 0.05},
        {"nmotifs": 0},
        {"minw": 2},
        {"minw": 9, "maxw": 8},
    ],
    ids=["nmotifs+thresh", "nmotifs=0", "minw<3", "maxw<minw"],
)
def test_a_refused_streme_rerun_leaves_the_good_runs_output_alone(
    tmp_path, bindir, monkeypatch, bad
):
    """The docstring promises that arguments refused before launch leave outdir
    as it was. A caller who reruns with a typo must not lose the good result."""
    call, effect, _ = _streme_call(tmp_path, bindir, None)
    fake = _patch_run(monkeypatch, "streme", FakeRun(effect=effect))
    good = call()
    assert good == tmp_path / "streme_out" / "streme.txt"
    assert good.read_text() == MEME_DB

    p, n = tmp_path / "p.fa", tmp_path / "n.fa"
    with pytest.raises(ValueError):
        run_streme(p, n, tmp_path / "streme_out", meme_bin=bindir, **bad)
    assert len(fake.argvs) == 1
    assert good.read_text() == MEME_DB


def test_a_streme_rerun_that_fails_raises_and_removes_only_streme_txt(
    tmp_path, bindir, monkeypatch
):
    """Second call into one outdir, STREME exits 1: StremeError carrying its
    stderr, the earlier streme.txt gone, STREME's other files untouched."""
    call, effect, _ = _streme_call(tmp_path, bindir, None)
    fake = _patch_run(monkeypatch, "streme", FakeRun(effect=effect))
    call()
    side = _write(tmp_path / "streme_out" / "streme.html", "<html/>")

    fake.effect = None
    fake.answers = [(1, "", "FATAL: alphabet mismatch\n")]
    with pytest.raises(
        StremeError, match=r"(?s)^streme exited 1\n.*alphabet mismatch$"
    ):
        call()
    assert sorted(p.name for p in (tmp_path / "streme_out").iterdir()) == [
        "streme.html"
    ]
    assert side.read_text() == "<html/>"


# --------------------------------------------------------------------------
# sea: thresholds of the wrong kind
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="run_sea(thresh=nan) passes both range checks (nan <= 0 and nan > 1 are "
    "False) and sends '--thresh nan' to SEA instead of raising ValueError",
)
@pytest.mark.parametrize("threshold_on", ["evalue", "qvalue", "pvalue"])
def test_a_nan_sea_threshold_is_refused_before_launch(
    tmp_path, bindir, monkeypatch, threshold_on
):
    call_args = (
        _write(tmp_path / "p.fa", FASTA),
        _write(tmp_path / "db.meme", MEME_DB),
    )
    fake = _patch_run(monkeypatch, "sea", FakeRun())
    # Both calls answered with a table, as SEA would: a header-only one is what
    # a threshold that nothing passes looks like, which is how nan would read.
    fake.answers = [(0, _SEA_TABLE, ""), (0, _SEA_TABLE, "")]
    run_sea(
        *call_args,
        tmp_path / "o",
        thresh=0.05,
        threshold_on=threshold_on,
        meme_bin=bindir,
    )
    assert fake.argvs[0][fake.argvs[0].index("--thresh") + 1] == "0.05"

    err = _raised(
        lambda: run_sea(
            *call_args,
            tmp_path / "o",
            thresh=math.nan,
            threshold_on=threshold_on,
            meme_bin=bindir,
        )
    )
    assert len(fake.argvs) == 1, f"SEA launched with {fake.argvs[-1][-3:]}"
    assert isinstance(err, ValueError), repr(err)


def test_threshold_on_is_case_sensitive_and_says_what_it_takes(
    tmp_path, bindir, monkeypatch
):
    p, m = _write(tmp_path / "p.fa", FASTA), _write(tmp_path / "db.meme", MEME_DB)
    fake = _patch_run(monkeypatch, "sea", FakeRun())
    fake.answers = [(0, _SEA_TABLE, "")]
    assert run_sea(
        p, m, tmp_path / "o", threshold_on="qvalue", thresh=0.1, meme_bin=bindir
    ) == (tmp_path / "o" / "sea.tsv")
    with pytest.raises(ValueError) as e:
        run_sea(p, m, tmp_path / "o", threshold_on="QValue", meme_bin=bindir)
    assert str(e.value) == (
        "threshold_on must be one of ['evalue', 'pvalue', 'qvalue'], got 'QValue'"
    )
    assert len(fake.argvs) == 1


def test_an_empty_motif_list_is_refused_and_a_single_path_is_not_iterated(
    tmp_path, bindir, monkeypatch
):
    """A str motif path is ONE file (it must not be iterated per character); an
    empty list is refused by name, before SEA is looked up."""
    p, m = _write(tmp_path / "p.fa", FASTA), _write(tmp_path / "db.meme", MEME_DB)
    fake = _patch_run(monkeypatch, "sea", FakeRun())
    fake.answers = [(0, _SEA_TABLE, "")]
    run_sea(str(p), str(m), tmp_path / "o", meme_bin=bindir)
    argv = fake.argvs[0]
    assert argv[argv.index("--m") + 1] == str(m)
    assert argv.count("--m") == 1

    with pytest.raises(ValueError) as e:
        run_sea(p, [], tmp_path / "o", meme_bin=bindir)
    assert str(e.value) == "no motif files given"
    assert len(fake.argvs) == 1


# --------------------------------------------------------------------------
# Reading one tool's table with the other tool's reader
# --------------------------------------------------------------------------

REAL_SEA_HEADER = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
)
REAL_AME_HEADER = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
)


def test_read_sea_on_an_ame_table_names_every_missing_column(tmp_path):
    sea = _write(tmp_path / "sea.tsv", REAL_SEA_HEADER)
    assert list(read_sea(sea).columns) == REAL_SEA_HEADER.rstrip("\n").split("\t")

    ame = _write(tmp_path / "ame.tsv", REAL_AME_HEADER)
    with pytest.raises(ValueError) as e:
        read_sea(ame)
    missing = [
        "RANK", "DB", "ID", "ALT_ID", "CONSENSUS", "TP%", "FP%", "ENR_RATIO",
        "SCORE_THR", "PVALUE", "LOG_PVALUE", "EVALUE", "LOG_EVALUE", "QVALUE",
        "LOG_QVALUE",
    ]  # fmt: skip
    assert str(e.value) == (
        f"{ame} is not a SEA results table: missing column(s) {missing}; "
        f"found {REAL_AME_HEADER.rstrip(chr(10)).split(chr(9))}"
    )


# --------------------------------------------------------------------------
# ame: control given as the wrong type; a rerun that fails
# --------------------------------------------------------------------------


def test_ame_shuffle_must_be_the_string_not_a_path_to_it(tmp_path, bindir, monkeypatch):
    """`AME_SHUFFLE` is an AME keyword. Wrapped in a Path it is a file name, and
    that file does not exist: refused by name, AME never launched."""
    s, m = _write(tmp_path / "s.fa", FASTA), _write(tmp_path / "db.meme", MEME_DB)
    fake = _patch_run(monkeypatch, "ame", FakeRun())
    fake.answers = [(0, _AME_TABLE, "")]
    run_ame(s, m, tmp_path / "o", control=AME_SHUFFLE, meme_bin=bindir)
    argv = fake.argvs[0]
    assert argv[argv.index("--control") + 1] == "--shuffle--"

    with pytest.raises(FileNotFoundError) as e:
        run_ame(s, m, tmp_path / "o", control=Path(AME_SHUFFLE), meme_bin=bindir)
    assert str(e.value) == "control FASTA does not exist: --shuffle--"
    assert len(fake.argvs) == 1


@pytest.mark.xfail(
    strict=True,
    reason="run_ame(text=True) writes AME's stdout to ame.tsv BEFORE checking it is "
    "a table; a zero exit without one raises AmeError but leaves that ame.tsv, "
    "which read_ame parses as an empty result",
)
def test_a_zero_exit_ame_rerun_without_a_table_leaves_no_ame_tsv(
    tmp_path, bindir, monkeypatch
):
    s, m = _write(tmp_path / "s.fa", FASTA), _write(tmp_path / "db.meme", MEME_DB)
    out = tmp_path / "o"
    fake = _patch_run(monkeypatch, "ame", FakeRun())
    row = "1\tdb.meme\tPLANTED1\tplanted\tTGTCTCTC\t1e-9\t1e-8\t1e-8\t5\t1\t2\t2\t1\t2\t100\t0\t0\n"
    fake.answers = [(0, REAL_AME_HEADER + row, "")]
    tsv = run_ame(s, m, out, control=AME_SHUFFLE, meme_bin=bindir)
    assert list(read_ame(tsv)["motif_ID"]) == ["PLANTED1"]

    # Header behind a blank line: not a table by run_ame's own startswith check,
    # but read_ame (comment='#', skip_blank_lines) parses it as zero rows.
    fake.answers = [(0, "\n" + REAL_AME_HEADER, "")]
    with pytest.raises(
        AmeError, match=r"^ame exited 0 but produced no results table at "
    ):
        run_ame(s, m, out, control=AME_SHUFFLE, meme_bin=bindir)
    assert not (out / "ame.tsv").exists(), read_ame(out / "ame.tsv")


# --------------------------------------------------------------------------
# tomtom / match_count
# --------------------------------------------------------------------------

TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)


def _tt_writer(rows_for_target):
    """TOMTOM stand-in: writes <-oc>/tomtom.tsv from the target's file name."""

    def effect(argv, i):
        oc = Path(argv[argv.index("-oc") + 1])
        target = Path(argv[-1]).name
        _write(oc / "tomtom.tsv", TT_HEADER + rows_for_target[target])

    return effect


def _tt_row(q, t, qv):
    return f"{q}\t{t}\t0\t1e-06\t1e-04\t{qv}\t8\tTGTCTCTC\tTGTCTCTC\t+\n"


def test_match_count_into_separate_target_dirs_keeps_both_tables(
    tmp_path, bindir, monkeypatch
):
    """Positive control for the same-directory xfail below: STREME layout, one
    streme.txt per run directory."""
    q = _write(tmp_path / "q" / "query.meme", MEME_DB)
    a = _write(tmp_path / "run_a" / "streme.txt", MEME_DB)
    b = _write(tmp_path / "run_b" / "streme.txt", MEME_DB)
    rows = {"streme.txt": _tt_row("Q1", "T1", 0.01)}
    _patch_run(monkeypatch, "tomtom", FakeRun(effect=_tt_writer(rows)))
    assert match_count(q, a, meme_bin=bindir) == 1
    assert match_count(q, b, meme_bin=bindir) == 1
    assert sorted(p.name for p in q.parent.iterdir()) == [
        "query.meme",
        "tomtom_vs_run_a",
        "tomtom_vs_run_b",
    ]


@pytest.mark.xfail(
    strict=True,
    reason="match_count's default outdir is named for target.parent.name, so "
    "nulls/null_1.meme and nulls/null_2.meme both write q/tomtom_vs_nulls and the "
    "second comparison overwrites the first's tomtom.tsv",
)
def test_match_count_against_two_targets_in_one_dir_does_not_overwrite(
    tmp_path, bindir, monkeypatch
):
    q = _write(tmp_path / "q" / "query.meme", MEME_DB)
    t1 = _write(tmp_path / "nulls" / "null_1.meme", MEME_DB)
    t2 = _write(tmp_path / "nulls" / "null_2.meme", MEME_DB)
    rows = {
        "null_1.meme": _tt_row("Q1", "N1", 0.01),
        "null_2.meme": _tt_row("Q1", "N2", 0.5),
    }
    fake = _patch_run(monkeypatch, "tomtom", FakeRun(effect=_tt_writer(rows)))
    assert match_count(q, t1, meme_bin=bindir) == 1
    assert match_count(q, t2, meme_bin=bindir) == 0

    oc1 = Path(fake.argvs[0][fake.argvs[0].index("-oc") + 1])
    oc2 = Path(fake.argvs[1][fake.argvs[1].index("-oc") + 1])
    assert oc1 != oc2, f"both comparisons wrote {oc1}"
    assert (oc1 / "tomtom.tsv").read_text() == TT_HEADER + rows["null_1.meme"]


@pytest.mark.xfail(
    strict=True,
    reason="match_count(q_thresh=nan) passes the tomtom_thresh < q_thresh check "
    "(a comparison with nan is False), runs TOMTOM, and returns 0 because no "
    "q-value is < nan",
)
def test_match_count_refuses_a_nan_q_threshold(tmp_path, bindir, monkeypatch):
    q = _write(tmp_path / "q" / "query.meme", MEME_DB)
    t = _write(tmp_path / "run_a" / "streme.txt", MEME_DB)
    rows = {"streme.txt": _tt_row("Q1", "T1", 0.01) + _tt_row("Q2", "T1", 0.02)}
    fake = _patch_run(monkeypatch, "tomtom", FakeRun(effect=_tt_writer(rows)))
    assert match_count(q, t, q_thresh=0.1, meme_bin=bindir) == 2

    err = _raised(lambda: match_count(q, t, q_thresh=math.nan, meme_bin=bindir))
    assert isinstance(err, ValueError), (
        f"returned silently; TOMTOM ran {len(fake.argvs)}x"
    )
    assert len(fake.argvs) == 1


def test_match_count_refuses_q_thresh_above_tomtom_thresh_before_launch(
    tmp_path, bindir, monkeypatch
):
    q = _write(tmp_path / "q" / "query.meme", MEME_DB)
    t = _write(tmp_path / "run_a" / "streme.txt", MEME_DB)
    rows = {"streme.txt": _tt_row("Q1", "T1", 0.9)}
    fake = _patch_run(monkeypatch, "tomtom", FakeRun(effect=_tt_writer(rows)))
    assert match_count(q, t, q_thresh=1.0, tomtom_thresh=1.0, meme_bin=bindir) == 1

    with pytest.raises(ValueError) as e:
        match_count(q, t, q_thresh=0.5, tomtom_thresh=0.1, meme_bin=bindir)
    assert str(e.value) == (
        "tomtom_thresh (0.1) is below q_thresh (0.5): TOMTOM would discard matches "
        "this function is meant to count, and the count would silently be a floor "
        "rather than the answer"
    )
    assert len(fake.argvs) == 1


# --------------------------------------------------------------------------
# fimo: run_fimo with an output path that is an input
# --------------------------------------------------------------------------

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)


def _fimo_row(seq, score, motif="PLANTED1"):
    return f"{motif}\tplanted\t{seq}\t5\t12\t+\t{score}\t1.47e-05\t\tTGTCTCTC\n"


def _fimo_oc_writer(table):
    def effect(argv, i):
        if "--oc" in argv and table is not None:
            _write(Path(argv[argv.index("--oc") + 1]) / "fimo.tsv", table)

    return effect


@pytest.mark.xfail(
    strict=True,
    reason="run_fimo unlinks out_tsv before FIMO starts without checking it is not "
    "an input: out_tsv == fasta (or == motifs) deletes the caller's input file",
)
@pytest.mark.parametrize("which", ["fasta", "motifs"])
@pytest.mark.parametrize("text", [False, True], ids=["oc", "text"])
def test_run_fimo_with_out_tsv_equal_to_an_input_leaves_the_input_intact(
    tmp_path, bindir, monkeypatch, which, text
):
    fa = _write(tmp_path / "in.fa", FASTA)
    db = _write(tmp_path / "db.meme", MEME_DB)
    fake = _patch_run(
        monkeypatch,
        "fimo",
        FakeRun(effect=_fimo_oc_writer(FIMO_HEADER + _fimo_row("s1", 16))),
    )
    # Positive control: a distinct out_tsv; inputs untouched.
    out = run_fimo(fa, db, tmp_path / "hits.tsv", meme_bin=bindir, text=text)
    assert out == tmp_path / "hits.tsv"
    assert (fa.read_text(), db.read_text()) == (FASTA, MEME_DB)

    victim = fa if which == "fasta" else db
    original = victim.read_text()
    # What real FIMO does once its input has gone: exit 1.
    fake.answers = [(1, "", "FATAL: Could not open input file.\n")]
    err = _raised(lambda: run_fimo(fa, db, victim, meme_bin=bindir, text=text))
    assert victim.is_file() and victim.read_text() == original, (
        f"{which} deleted; caller saw {err!r}"
    )
    assert isinstance(err, ValueError), repr(err)
    assert len(fake.argvs) == 1


@pytest.mark.xfail(
    strict=True,
    reason="run_fimo's --oc work dir keeps the previous run's fimo.tsv, so a "
    "second call whose FIMO exits 0 without writing one returns the FIRST run's "
    "hits instead of raising 'fimo exited 0 but wrote no ...'",
)
def test_a_second_run_fimo_that_writes_no_table_does_not_return_the_first_runs(
    tmp_path, bindir, monkeypatch
):
    fa = _write(tmp_path / "in.fa", FASTA)
    db = _write(tmp_path / "db.meme", MEME_DB)
    first = FIMO_HEADER + _fimo_row("s1", 16)
    fake = _patch_run(monkeypatch, "fimo", FakeRun(effect=_fimo_oc_writer(first)))
    out = run_fimo(fa, db, tmp_path / "hits.tsv", meme_bin=bindir)
    assert out.read_text() == first

    # Without a prior run into the same path this is refused (the module's own
    # postcondition): shown on a fresh out_tsv first.
    fake.effect = _fimo_oc_writer(None)
    with pytest.raises(FimoError, match=r"^fimo exited 0 but wrote no "):
        run_fimo(fa, db, tmp_path / "fresh.tsv", meme_bin=bindir)

    err = _raised(lambda: run_fimo(fa, db, tmp_path / "hits.tsv", meme_bin=bindir))
    assert isinstance(err, FimoError), (
        f"returned {(tmp_path / 'hits.tsv').read_text()!r} as the second run's hits"
    )
    assert not (tmp_path / "hits.tsv").exists()


# --------------------------------------------------------------------------
# fimo: run_fimo_parallel called twice, and a launch that fails part-way
# --------------------------------------------------------------------------


def _carriers_fasta(tmp_path, n, carriers):
    return _write(
        tmp_path / "in.fa",
        "".join(
            f">s{i}\nAAAA{'TGTCTCTC' if i in carriers else 'CCCCCCCC'}GGGG\n"
            for i in range(n)
        ),
    )


_REAL_POPEN = subprocess.Popen


class FakePopen:
    """`subprocess.Popen` for run_fimo_parallel: writes the chunk's `--text`
    output into the stdout handle it is given (nothing for a no-hit chunk, as
    FIMO 5.5.9 does) and returns a process mock that has already exited 0.
    `fail_at` makes that call raise OSError, as Popen does on EMFILE/ENOEXEC."""

    def __init__(self, fail_at: int | None = None):
        self.fail_at = fail_at
        self.calls: list[tuple[list[str], object, mock.Mock]] = []

    def __call__(self, cmd, stdout=None, **kwargs):
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise OSError(24, "Too many open files")
        argv = [str(a) for a in cmd]
        rows = [
            _fimo_row(name, 16)
            for name, seq in (
                rec.split("\n", 1) for rec in Path(argv[-1]).read_text().split(">")[1:]
            )
            if "TGTCTCTC" in seq
        ]
        if rows:
            stdout.write(FIMO_HEADER + "".join(rows))
        proc = mock.Mock(spec=_REAL_POPEN)
        proc.communicate.return_value = (None, "")
        proc.wait.return_value = 0
        proc.returncode = 0
        self.calls.append((argv, stdout, proc))
        return proc


def test_a_second_parallel_scan_with_fewer_chunks_merges_only_its_own(
    tmp_path, bindir, monkeypatch
):
    """Rerun into one outdir with fewer chunks: the first run's chunk_3.fa and
    fimo_3.txt are still there, and must not reach the merged table."""
    db = _write(tmp_path / "db.meme", MEME_DB)
    out = tmp_path / "scan"
    monkeypatch.setattr("memewrap.fimo.subprocess.Popen", FakePopen())
    fa = _carriers_fasta(tmp_path, 8, carriers={3, 7})
    with pytest.warns(UserWarning):
        first = run_fimo_parallel(fa, db, out, n_chunks=4, meme_bin=bindir)
    assert first.read_text() == FIMO_HEADER + _fimo_row("s3", 16) + _fimo_row("s7", 16)

    fa = _carriers_fasta(tmp_path, 8, carriers={0})
    fake = FakePopen()
    monkeypatch.setattr("memewrap.fimo.subprocess.Popen", fake)
    with pytest.warns(UserWarning):
        second = run_fimo_parallel(fa, db, out, n_chunks=2, meme_bin=bindir)
    assert second == out / "fimo.tsv"
    assert second.read_text() == FIMO_HEADER + _fimo_row("s0", 16)
    assert [Path(argv[-1]).name for argv, _, _ in fake.calls] == [
        "chunk_0.fa",
        "chunk_1.fa",
    ]


@pytest.mark.xfail(
    strict=True,
    reason="run_fimo_parallel: when Popen raises for chunk k, the processes already "
    "launched for chunks < k are never waited and their stdout files never closed",
)
def test_a_launch_failure_part_way_reaps_the_chunks_already_started(
    tmp_path, bindir, monkeypatch
):
    db = _write(tmp_path / "db.meme", MEME_DB)
    fa = _carriers_fasta(tmp_path, 4, carriers={0})

    ok = FakePopen()
    monkeypatch.setattr("memewrap.fimo.subprocess.Popen", ok)
    with pytest.warns(UserWarning):
        run_fimo_parallel(fa, db, tmp_path / "ok", n_chunks=3, meme_bin=bindir)
    assert all(fh.closed for _, fh, _ in ok.calls)
    assert all(proc.communicate.call_count == 1 for _, _, proc in ok.calls)

    bad = FakePopen(fail_at=2)
    monkeypatch.setattr("memewrap.fimo.subprocess.Popen", bad)
    with pytest.warns(UserWarning), pytest.raises((OSError, FimoError)):
        run_fimo_parallel(fa, db, tmp_path / "bad", n_chunks=3, meme_bin=bindir)
    assert len(bad.calls) == 2
    assert [fh.closed for _, fh, _ in bad.calls] == [True, True]
    assert [
        proc.communicate.called or proc.wait.called for _, _, proc in bad.calls
    ] == [True, True]


# --------------------------------------------------------------------------
# build_feature_matrix: ids of the wrong shape or type
# --------------------------------------------------------------------------


def test_build_feature_matrix_places_scores_by_the_callers_ids(tmp_path):
    """Positive control for the xfails below."""
    t = _write(
        tmp_path / "f.tsv",
        FIMO_HEADER + _fimo_row("g1", 16) + _fimo_row("g2", 12) + _fimo_row("g1", 9),
    )
    X = build_feature_matrix(t, ["g2", "g1", "g3"], ["PLANTED1"])
    assert X.tolist() == [[12.0], [16.0], [0.0]]


@pytest.mark.xfail(
    strict=True,
    reason="build_feature_matrix lets pandas infer sequence_name's dtype: names "
    "'100287102' and '007' are read as int64 100287102 and 7, match no str id, "
    "and the matrix comes back all zeros",
)
def test_numeric_looking_sequence_names_are_matched_as_the_strings_fimo_wrote(tmp_path):
    t = _write(
        tmp_path / "f.tsv",
        FIMO_HEADER + _fimo_row("100287102", 16) + _fimo_row("007", 12),
    )
    X = build_feature_matrix(t, ["100287102", "007"], ["PLANTED1"])
    assert X.tolist() == [[16.0], [12.0]]


@pytest.mark.xfail(
    strict=True,
    reason="build_feature_matrix with a duplicate gene id maps it to its LAST "
    "position only: ['g1', 'g2', 'g1'] gives row 0 all zeros, row 2 the score",
)
def test_a_duplicate_gene_id_is_refused_or_fills_every_row_it_labels(tmp_path):
    t = _write(tmp_path / "f.tsv", FIMO_HEADER + _fimo_row("g1", 16))
    assert build_feature_matrix(t, ["g1", "g2"], ["PLANTED1"]).tolist() == [
        [16.0],
        [0.0],
    ]

    err = _raised(lambda: build_feature_matrix(t, ["g1", "g2", "g1"], ["PLANTED1"]))
    if err is None:
        X = build_feature_matrix(t, ["g1", "g2", "g1"], ["PLANTED1"])
        assert X.tolist() == [[16.0], [0.0], [16.0]]
    else:
        assert isinstance(err, ValueError), repr(err)


@pytest.mark.xfail(
    strict=True,
    reason="build_feature_matrix('g1', ...) iterates the string: a (2, n) all-zero "
    "matrix labelled 'g' and '1' instead of g1's row or a refusal",
)
def test_a_single_gene_id_string_is_not_split_into_letters(tmp_path):
    t = _write(tmp_path / "f.tsv", FIMO_HEADER + _fimo_row("g1", 16))
    assert build_feature_matrix(t, ["g1"], ["PLANTED1"]).tolist() == [[16.0]]

    err = _raised(lambda: build_feature_matrix(t, "g1", ["PLANTED1"]))
    if err is None:
        assert build_feature_matrix(t, "g1", ["PLANTED1"]).tolist() == [[16.0]]
    else:
        assert isinstance(err, (TypeError, ValueError)), repr(err)
