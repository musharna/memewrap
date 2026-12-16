"""Guards for the AME wrapper. Same corpus and same two-sided assertions as
`test_sea.py`: PLANTED1 is enriched, DECOY1 is not."""

from __future__ import annotations

import subprocess
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from conftest import requires_enrichment, write_fasta
from memewrap import AME_SHUFFLE, AmeError, MemeToolNotFound, read_ame, run_ame
from memewrap.ame import AME_DTYPES

# Verbatim from `ame --text --control c.fa p.fa db.meme` 5.5.9 (method=fisher).
REAL_AME_TSV = (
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
HEADER = REAL_AME_TSV.splitlines(keepends=True)[0]


# --------------------------------------------------------------------------
# Parsing and validation -- no binary needed
# --------------------------------------------------------------------------


def test_the_three_significance_columns_are_read_from_their_own_columns(tmp_path):
    p = tmp_path / "ame.tsv"
    p.write_text(REAL_AME_TSV)
    df = read_ame(p)
    assert list(df["motif_ID"]) == ["PLANTED1", "DECOY1"]
    assert {c: str(df[c].dtype) for c in AME_DTYPES} == AME_DTYPES

    # All three differ on the planted row, so a shifted column is caught. abs=0
    # because pytest.approx's default ABSOLUTE tolerance is 1e-12, under which
    # every p-value on this row equals every other.
    planted = df.iloc[0]
    assert planted["p-value"] == pytest.approx(4.37e-97, rel=1e-9, abs=0)
    assert planted["adj_p-value"] == pytest.approx(8.08e-95, rel=1e-9, abs=0)
    assert planted["E-value"] == pytest.approx(1.62e-94, rel=1e-9, abs=0)
    assert planted["tests"] == 185
    assert df["%TP"].dtype == "float64" and df["TP"].dtype == "int64"


def test_a_header_only_table_is_an_empty_typed_frame(tmp_path):
    p = tmp_path / "ame.tsv"
    p.write_text(HEADER + "\n# AME (Analysis of Motif Enrichment): Version 5.5.9\n")
    df = read_ame(p)
    assert df.empty
    assert {c: str(df[c].dtype) for c in AME_DTYPES} == AME_DTYPES
    assert df[df["adj_p-value"] < 0.05].empty


def test_a_sea_table_is_not_an_ame_table(tmp_path):
    good = tmp_path / "ame.tsv"
    good.write_text(REAL_AME_TSV)
    assert len(read_ame(good)) == 2  # positive control

    bad = tmp_path / "sea.tsv"
    bad.write_text("RANK\tDB\tID\tPVALUE\n1\tdb\tM1\t0.5\n")
    with pytest.raises(ValueError, match="adj_p-value"):
        read_ame(bad)


def test_control_has_no_default(tmp_path, motif_db):
    """AME without --control ranks by input order -- see the module docstring.
    That mode is reachable with an explicit None, never by omission."""
    s = write_fasta(tmp_path / "s.fa", [("a", "ACGT" * 20)])
    with pytest.raises(TypeError, match="control"):
        run_ame(s, motif_db, tmp_path / "o")  # type: ignore[call-arg]


def test_each_missing_input_is_named(tmp_path, motif_db):
    s = write_fasta(tmp_path / "s.fa", [("a", "ACGT" * 20)])
    absent = tmp_path / "absent"
    with pytest.raises(FileNotFoundError, match="sequence"):
        run_ame(absent, motif_db, tmp_path / "o", control=s)
    with pytest.raises(FileNotFoundError, match="control"):
        run_ame(s, motif_db, tmp_path / "o", control=absent)
    with pytest.raises(FileNotFoundError, match="motif"):
        run_ame(s, absent, tmp_path / "o", control=s)


# --------------------------------------------------------------------------
# The command line and the failure contract -- AME mocked at subprocess.run
# --------------------------------------------------------------------------
#
# The real-execution tests below are the ones that say the wrapper works, and
# they skip where MEME is absent. The nightly mutation job is such a place:
# with nothing reaching past find_tool, 91 of run_ame's 113 mutants survived
# (issue #15). These tests pin what the WRAPPER decides -- the exact argv, where
# the table lands, the exception and message for each failure -- so a mutant
# there is caught with or without the binaries. Each argv pinned here also
# meets the real binary below; every option at once in
# test_ame_receives_the_command_line_the_mocked_tests_pin, --oc in
# test_oc_mode_agrees_with_text_mode_or_fails_out_loud.

_REAL_RUN = subprocess.run

# The stand-in for AME: prints the stdout and stderr it is handed, exits with
# the status it is handed.
_STUB = (
    "import sys; sys.stdout.write(sys.argv[1]); sys.stderr.write(sys.argv[2]); "
    "sys.exit(int(sys.argv[3]))"
)

# What AME 5.5.9 printed last when handed a FASTA as its motif file.
AME_FATAL = "FATAL: No alphabet found in motif file(s)."
# 2001 characters once stripped. An AmeError carries the LAST 2000 -- the end is
# where AME says what went wrong -- so of these only the leading "#" is dropped.
LONG_STDERR = "\n#" + "." * (1999 - len(AME_FATAL)) + "\n" + AME_FATAL + "\n\n"
STDERR_TAIL = LONG_STDERR.strip()[1:]
assert len(STDERR_TAIL) == 2000

# Every optional keyword, and the flags it must become, in order. This argv
# (paths aside) was run against AME 5.5.9: exit 0, "Using maximum odds
# scoring", "E-value threshold for reporting results: 0.5".
EVERY_OPTION = {
    "method": "ranksum",
    "scoring": "max",
    "evalue_report_threshold": 0.5,
    "seed": 0,  # 0, not None: a truthiness test would drop it
    "extra": ["--kmer", "2"],
}
EVERY_OPTION_FLAGS = [
    *("--method", "ranksum"),
    *("--scoring", "max"),
    *("--evalue-report-threshold", "0.5"),
    *("--seed", "0"),
    *("--kmer", "2"),
]


@dataclass
class FakeAme:
    """`subprocess.run` for run_ame: records each argv and answers as AME would.

    The call's own keyword arguments go to the REAL subprocess.run, around a
    stub process. So capture_output, text and check keep their real meaning:
    drop one and the wrapper gets None, bytes or CalledProcessError, exactly as
    it would from AME -- the fake does not have to believe anything about them.
    """

    exe: Path
    # By default a successful run on an intact install: the table goes to
    # stdout under --text, and AME writes it to <oc>/ame.tsv itself under --oc.
    stdout: str = REAL_AME_TSV
    oc_table: str | None = REAL_AME_TSV
    stderr: str = ""
    returncode: int = 0
    argvs: list[list[str]] = field(default_factory=list)

    def run(self, cmd, **kwargs):
        argv = list(cmd)
        self.argvs.append(argv)
        if self.oc_table is not None and "--oc" in argv:
            oc = Path(argv[argv.index("--oc") + 1])
            (oc / "ame.tsv").write_text(self.oc_table)
        stub = [sys.executable, "-I", "-S", "-c", _STUB]
        stub += [self.stdout, self.stderr, str(self.returncode)]
        return _REAL_RUN(stub, **kwargs)


@pytest.fixture
def fake_ame(tmp_path, monkeypatch):
    bindir = tmp_path / "meme_bin"
    bindir.mkdir()
    exe = bindir / "ame"
    # An executable file, so the real find_tool resolves it through meme_bin=.
    # It exits 99 if anything ever runs it: a patch that did not bind fails loud.
    exe.write_text(
        "#!/bin/sh\necho 'stub ame ran: subprocess.run is not patched' >&2\nexit 99\n"
    )
    exe.chmod(0o755)
    fake = FakeAme(exe)
    monkeypatch.setattr(subprocess, "run", fake.run)
    return fake


def _argv(fake: FakeAme, *args) -> list[str]:
    """The argv run_ame must hand to subprocess.run: the resolved ame, then args."""
    return [str(fake.exe), *(str(a) for a in args)]


def _fastas(tmp_path):
    """A primary and a control FASTA. They have to exist; nothing reads them."""
    return (
        write_fasta(tmp_path / "p.fa", [("a", "ACGT" * 20)]),
        write_fasta(tmp_path / "c.fa", [("b", "TGCA" * 20)]),
    )


def test_the_default_run_is_text_mode_and_writes_ames_table_verbatim(
    tmp_path, fake_ame, enrichment_db
):
    """The command REAL_AME_TSV's provenance line records, on a database with
    the same two motifs, so the fixture stands for what this run prints."""
    p, c = _fastas(tmp_path)
    out = tmp_path / "ame"
    tsv = run_ame(p, enrichment_db, out, control=c, meme_bin=fake_ame.exe.parent)

    assert fake_ame.argvs == [
        _argv(fake_ame, "--text", "--control", c, p, enrichment_db)
    ]
    assert tsv == out / "ame.tsv"
    assert tsv.read_text() == REAL_AME_TSV
    df = read_ame(tsv)
    assert list(df["motif_ID"]) == ["PLANTED1", "DECOY1"]
    assert list(df["tests"]) == [185, 1]
    # abs=0 for the reason given in the parsing test above.
    exact = {"rel": 1e-9, "abs": 0}
    assert list(df["p-value"]) == pytest.approx([4.37e-97, 1.0], **exact)
    assert list(df["adj_p-value"]) == pytest.approx([8.08e-95, 1.0], **exact)
    assert list(df["E-value"]) == pytest.approx([1.62e-94, 2.0], **exact)


def test_each_form_of_control_is_spelled_as_ame_expects(tmp_path, fake_ame, motif_db):
    """A path, AME_SHUFFLE (AME's own keyword, not a file), or None (no flag).
    All three into one outdir: a second run there is routine, not an error."""
    p, c = _fastas(tmp_path)
    for control in (c, AME_SHUFFLE, None):
        run_ame(
            p, motif_db, tmp_path / "o", control=control, meme_bin=fake_ame.exe.parent
        )

    assert fake_ame.argvs == [
        _argv(fake_ame, "--text", "--control", c, p, motif_db),
        _argv(fake_ame, "--text", "--control", "--shuffle--", p, motif_db),
        _argv(fake_ame, "--text", p, motif_db),
    ]


def test_every_option_reaches_the_command_line_once_and_in_order(
    tmp_path, fake_ame, motif_db, enrichment_db
):
    p, c = _fastas(tmp_path)
    out = tmp_path / "absent" / "ame"  # its parent does not exist either
    tsv = run_ame(
        p,
        [motif_db, enrichment_db],
        out,
        control=c,
        **EVERY_OPTION,
        meme_bin=fake_ame.exe.parent,
    )

    assert fake_ame.argvs == [
        _argv(
            fake_ame,
            *("--text", "--control", c),
            *EVERY_OPTION_FLAGS,
            *(p, motif_db, enrichment_db),
        )
    ]
    assert tsv == out / "ame.tsv"
    assert tsv.read_text() == REAL_AME_TSV


def test_a_control_given_as_a_str_is_checked_like_a_path(tmp_path, fake_ame, motif_db):
    """AME_SHUFFLE is a str, and only that exact str skips the file check."""
    p, c = _fastas(tmp_path)
    run_ame(p, motif_db, tmp_path / "o", control=str(c), meme_bin=fake_ame.exe.parent)
    assert fake_ame.argvs == [_argv(fake_ame, "--text", "--control", c, p, motif_db)]

    missing = str(tmp_path / "absent.fa")
    with pytest.raises(FileNotFoundError) as e:
        run_ame(
            p, motif_db, tmp_path / "o", control=missing, meme_bin=fake_ame.exe.parent
        )
    assert str(e.value) == f"control FASTA does not exist: {missing}"
    assert len(fake_ame.argvs) == 1, (
        "AME was launched with a control that does not exist"
    )


def test_text_false_runs_oc_and_returns_the_table_ame_wrote_there(
    tmp_path, fake_ame, motif_db
):
    """Under --oc the table is AME's file, not its stdout (empty under --oc on
    5.5.9). The success half is a belief about an INTACT install -- the bioconda
    5.5.9 build cannot show it -- so it pins only what the wrapper decides."""
    p, c = _fastas(tmp_path)
    out = tmp_path / "ame"
    fake_ame.stdout = ""
    tsv = run_ame(p, motif_db, out, control=c, text=False, meme_bin=fake_ame.exe.parent)

    oc_argv = _argv(fake_ame, "--oc", out, "--control", c, p, motif_db)
    assert fake_ame.argvs == [oc_argv]
    assert tsv == out / "ame.tsv"
    assert tsv.read_text() == REAL_AME_TSV

    # What bioconda MEME 5.5.9 (pl5321he99cc7f_1) does under --oc, observed on
    # 2026-12-09: a 0-byte ame.tsv, the template error, exit 1.
    fake_ame.oc_table = ""
    fake_ame.returncode = 1
    fake_ame.stderr = (
        "Bad file name.\nFATAL: Template does not contain data section.\n\n"
    )
    with pytest.raises(AmeError) as e:
        run_ame(p, motif_db, out, control=c, text=False, meme_bin=fake_ame.exe.parent)
    assert str(e.value) == (
        "ame exited 1\n"
        f"  command: {' '.join(oc_argv)}\n"
        "  stderr: Bad file name.\nFATAL: Template does not contain data section."
    )


def test_a_failed_run_raises_with_the_command_and_stderr_tail_and_leaves_no_table(
    tmp_path, fake_ame, motif_db
):
    p, c = _fastas(tmp_path)
    out = tmp_path / "ame"
    good = run_ame(p, motif_db, out, control=c, meme_bin=fake_ame.exe.parent)
    assert good.read_text() == REAL_AME_TSV  # positive control, and the old table

    # A header-only table is what reads as "nothing enriched". The exit status
    # decides, so not even that may be written after a non-zero exit.
    fake_ame.stdout = HEADER
    fake_ame.stderr = LONG_STDERR
    fake_ame.returncode = 1
    with pytest.raises(AmeError) as e:
        run_ame(p, motif_db, out, control=c, meme_bin=fake_ame.exe.parent)

    argv = _argv(fake_ame, "--text", "--control", c, p, motif_db)
    assert str(e.value) == (
        f"ame exited 1\n  command: {' '.join(argv)}\n  stderr: {STDERR_TAIL}"
    )
    assert not good.exists(), "a table survived a failed run"


def test_exit_zero_without_a_table_is_an_error_not_an_empty_result(
    tmp_path, fake_ame, motif_db
):
    p, c = _fastas(tmp_path)
    out = tmp_path / "ame"
    good = run_ame(p, motif_db, out, control=c, meme_bin=fake_ame.exe.parent)
    assert good.read_text() == REAL_AME_TSV  # positive control

    fake_ame.stdout = ""
    fake_ame.stderr = LONG_STDERR
    with pytest.raises(AmeError) as e:
        run_ame(p, motif_db, out, control=c, meme_bin=fake_ame.exe.parent)

    argv = _argv(fake_ame, "--text", "--control", c, p, motif_db)
    assert str(e.value) == (
        f"ame exited 0 but produced no results table at {out / 'ame.tsv'}\n"
        f"  command: {' '.join(argv)}\n"
        f"  stderr: {STDERR_TAIL}"
    )


@pytest.mark.parametrize(
    "stdout",
    ["", "5.5.9\n", "\n" + REAL_AME_TSV],
    ids=["empty", "version", "table_behind_a_blank_line"],
)
def test_a_zero_exit_without_a_table_leaves_no_ame_tsv(
    tmp_path, fake_ame, motif_db, stdout
):
    """AME's stdout is written to ame.tsv only when it is a table. The last
    case is the one that mattered: read_ame parses it as a result."""
    p, c = _fastas(tmp_path)
    out = tmp_path / "ame"
    good = run_ame(p, motif_db, out, control=c, meme_bin=fake_ame.exe.parent)
    assert good.read_text() == REAL_AME_TSV  # positive control, and the stale table

    fake_ame.stdout = stdout
    with pytest.raises(AmeError) as e:
        run_ame(p, motif_db, out, control=c, meme_bin=fake_ame.exe.parent)
    assert str(e.value).startswith(
        f"ame exited 0 but produced no results table at {good}\n"
    )
    assert not good.exists(), f"a run that raised left ame.tsv: {good.read_text()!r}"


# --------------------------------------------------------------------------
# Real execution
# --------------------------------------------------------------------------


def _pvalues(tsv):
    return read_ame(tsv).set_index("motif_ID")


@requires_enrichment
@pytest.mark.meme
def test_ame_finds_the_planted_motif_enriched_and_the_decoy_not(
    tmp_path, primary_fasta, control_fasta, enrichment_db
):
    tsv = run_ame(
        primary_fasta,
        enrichment_db,
        tmp_path / "ame",
        control=control_fasta,
        evalue_report_threshold=100,  # so the decoy is reported, not omitted
    )
    assert tsv == tmp_path / "ame" / "ame.tsv"
    df = _pvalues(tsv)
    assert sorted(df.index) == ["DECOY1", "PLANTED1"]

    planted, decoy = df.loc["PLANTED1"], df.loc["DECOY1"]
    assert planted["rank"] == 1
    assert planted["p-value"] < 1e-20
    assert planted["adj_p-value"] < 1e-20
    assert planted["E-value"] < 1e-20
    # adj_p = p x tests, E = adj_p x motifs(2): the three columns are distinct
    # on real output and each is where the reader says it is.
    assert planted["p-value"] < planted["adj_p-value"] < planted["E-value"]
    assert planted["E-value"] == pytest.approx(
        2 * planted["adj_p-value"], rel=0.02, abs=0
    )

    assert decoy["p-value"] > 0.05
    assert decoy["adj_p-value"] > 0.05
    assert decoy["E-value"] > 0.05


@requires_enrichment
@pytest.mark.meme
def test_the_control_set_reaches_ame_and_omitting_it_is_a_different_test(
    tmp_path, primary_fasta, control_fasta, planted_control_fasta, enrichment_db
):
    def adj_p(name, control):
        tsv = run_ame(
            primary_fasta,
            enrichment_db,
            tmp_path / name,
            control=control,
            evalue_report_threshold=100,
            seed=3,
        )
        return _pvalues(tsv).loc["PLANTED1", "adj_p-value"]

    assert adj_p("clean", control_fasta) < 1e-20
    assert adj_p("shuffled", AME_SHUFFLE) < 1e-20
    # A different seed is a different shuffle. Any two seeds can tie (the
    # p-value depends only on how many shuffled sequences happen to match), so
    # this asks for some disagreement among four rather than between two.
    by_seed = set()
    for seed in (1, 2, 3, 4):
        tsv = run_ame(
            primary_fasta,
            enrichment_db,
            tmp_path / f"seed{seed}",
            control=AME_SHUFFLE,
            seed=seed,
        )
        by_seed.add(_pvalues(tsv).loc["PLANTED1", "p-value"])
    assert len(by_seed) > 1, f"four seeds, one p-value: {by_seed}"
    # The motif is in the control too: not enriched.
    assert adj_p("same", planted_control_fasta) > 0.05
    # The trap the required keyword exists for. A motif in 90% of the sequences,
    # and AME's no-control mode does not find it, exits 0 and says nothing.
    assert adj_p("input_order", None) > 0.05


@requires_enrichment
@pytest.mark.meme
def test_the_report_threshold_reaches_ame(
    tmp_path, primary_fasta, control_fasta, enrichment_db
):
    def ids(name, **kw):
        tsv = run_ame(
            primary_fasta, enrichment_db, tmp_path / name, control=control_fasta, **kw
        )
        return sorted(read_ame(tsv)["motif_ID"])

    assert ids("default") == ["DECOY1", "PLANTED1"]  # decoy E = 2, default <= 10
    assert ids("strict", evalue_report_threshold=1.0) == ["PLANTED1"]


@requires_enrichment
@pytest.mark.meme
def test_the_method_reaches_ame(tmp_path, primary_fasta, control_fasta, enrichment_db):
    """Each method writes its own columns; `U` exists only under ranksum."""
    fisher = read_ame(
        run_ame(primary_fasta, enrichment_db, tmp_path / "f", control=control_fasta)
    )
    ranksum = read_ame(
        run_ame(
            primary_fasta,
            enrichment_db,
            tmp_path / "r",
            control=control_fasta,
            method="ranksum",
        )
    )
    assert "U" not in fisher.columns and "TP" in fisher.columns
    assert "U" in ranksum.columns and "TP" not in ranksum.columns


@requires_enrichment
@pytest.mark.meme
def test_ame_receives_the_command_line_the_mocked_tests_pin(
    tmp_path, primary_fasta, control_fasta, motif_db, enrichment_db
):
    """AME ends its table with the command it ran, program name first: AME's own
    record of the argv that the mocked tests above can only assert was built."""
    tsv = run_ame(
        primary_fasta,
        [motif_db, enrichment_db],
        tmp_path / "o",
        control=control_fasta,
        **EVERY_OPTION,
    )
    argv = [
        *("--text", "--control", control_fasta),
        *EVERY_OPTION_FLAGS,
        *(primary_fasta, motif_db, enrichment_db),
    ]
    assert tsv.read_text().splitlines()[-1] == "# ame " + " ".join(map(str, argv))


@requires_enrichment
@pytest.mark.meme
def test_oc_mode_agrees_with_text_mode_or_fails_out_loud(
    tmp_path, primary_fasta, control_fasta, enrichment_db
):
    """As for SEA. On an intact install `text=False` gives the text-mode table
    plus the side outputs. The bioconda 5.5.9 build exits 1 under --oc (its
    HTML template) after leaving a 0-byte ame.tsv; there, what must hold is
    that the caller gets AmeError with AME's message."""
    text = read_ame(
        run_ame(primary_fasta, enrichment_db, tmp_path / "t", control=control_fasta)
    )
    try:
        tsv = run_ame(
            primary_fasta,
            enrichment_db,
            tmp_path / "oc",
            control=control_fasta,
            text=False,
        )
    except AmeError as e:
        assert "Template does not contain data section" in str(e), (
            f"ame --oc failed for another reason: {e}"
        )
        # Said out loud so the run's summary shows WHICH branch was exercised.
        warnings.warn(
            "this MEME install's ame --oc is broken (HTML template); the "
            "text=False success path was NOT exercised",
            stacklevel=1,
        )
        return
    oc = read_ame(tsv)
    assert list(oc["motif_ID"]) == list(text["motif_ID"]) == ["PLANTED1", "DECOY1"]
    assert list(oc["p-value"]) == list(text["p-value"])
    assert (tmp_path / "oc" / "sequences.tsv").is_file()


@requires_enrichment
@pytest.mark.meme
def test_an_ame_failure_carries_its_stderr_and_leaves_no_table(
    tmp_path, primary_fasta, control_fasta, enrichment_db
):
    out = tmp_path / "out"
    good = run_ame(primary_fasta, enrichment_db, out, control=control_fasta)
    assert good.is_file()  # positive control, and the stale table for below

    with pytest.raises(AmeError) as e:
        run_ame(primary_fasta, primary_fasta, out, control=control_fasta)
    msg = str(e.value)
    assert "ame exited" in msg and "command:" in msg
    assert "motif" in msg.split("stderr:")[1].lower(), "AME's own complaint is absent"
    assert not good.exists(), "the earlier run's ame.tsv survived a failed run"


@requires_enrichment
@pytest.mark.meme
def test_a_real_zero_exit_without_a_table_leaves_no_ame_tsv(
    tmp_path, primary_fasta, control_fasta, enrichment_db
):
    """The mocked `5.5.9\\n` case, checked against the binary: `ame --version`
    exits 0 having printed its version and no table."""
    out = tmp_path / "out"
    good = run_ame(primary_fasta, enrichment_db, out, control=control_fasta)
    assert good.is_file()  # positive control, and the stale table for below

    with pytest.raises(AmeError) as e:
        run_ame(
            primary_fasta,
            enrichment_db,
            out,
            control=control_fasta,
            extra=["--version"],
        )
    assert str(e.value).startswith(
        f"ame exited 0 but produced no results table at {good}\n"
    )
    assert not good.exists(), f"a run that raised left ame.tsv: {good.read_text()!r}"


def test_a_missing_ame_binary_is_a_setup_error(tmp_path, monkeypatch, motif_db):
    s = write_fasta(tmp_path / "s.fa", [("a", "ACGT" * 20)])
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("MEME_BIN", raising=False)
    with pytest.raises(MemeToolNotFound, match="'ame'"):
        run_ame(s, motif_db, tmp_path / "o", control=s)
