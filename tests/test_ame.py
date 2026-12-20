"""Guards for the AME wrapper. Same corpus and same two-sided assertions as
`test_sea.py`: PLANTED1 is enriched, DECOY1 is not."""

from __future__ import annotations

import itertools
import os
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
# the status it is handed. Through the binary buffers, and argv as bytes when
# the fake is handed bytes, so it can print what AME prints for a motif file in
# Latin-1: bytes that are not UTF-8.
_STUB = (
    "import os, sys; sys.stdout.buffer.write(os.fsencode(sys.argv[1])); "
    "sys.stderr.buffer.write(os.fsencode(sys.argv[2])); sys.exit(int(sys.argv[3]))"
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
    stdout: str | bytes = REAL_AME_TSV
    oc_table: str | bytes | None = REAL_AME_TSV
    stderr: str | bytes = ""
    returncode: int = 0
    argvs: list[list[str]] = field(default_factory=list)

    def run(self, cmd, **kwargs):
        argv = list(cmd)
        self.argvs.append(argv)
        if self.oc_table is not None and "--oc" in argv:
            oc = Path(argv[argv.index("--oc") + 1]) / "ame.tsv"
            table = self.oc_table
            oc.write_bytes(table if isinstance(table, bytes) else table.encode())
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


# What AME leaves as <oc>/ame.tsv when it fails under --oc: 0 bytes from the
# bioconda 5.5.9 build (observed, its HTML template), or the header alone,
# which read_ame returns as "nothing was enriched".
OC_FAILURE_TABLES = {"zero_bytes": "", "header_only": HEADER}


@pytest.mark.parametrize("table", OC_FAILURE_TABLES.values(), ids=OC_FAILURE_TABLES)
@pytest.mark.parametrize("returncode", [1, 0])
def test_an_oc_run_is_judged_by_its_exit_status_and_ames_own_file(
    tmp_path, fake_ame, motif_db, table, returncode
):
    """Under --oc AME writes ame.tsv itself, before it fails. A non-zero exit
    raises whatever it wrote, and leaves no ame.tsv: neither the earlier run's
    table nor the file AME wrote before failing (the 0.3.0 CHANGELOG records
    AME writing it; the wrapper removes it). A zero exit with a header-only
    file is a RESULT, nothing enriched, and comes back."""
    p, c = _fastas(tmp_path)
    out = tmp_path / "ame"
    tsv = out / "ame.tsv"
    fake_ame.stdout = ""
    run = {"control": c, "text": False, "meme_bin": fake_ame.exe.parent}
    assert run_ame(p, motif_db, out, **run).read_text() == REAL_AME_TSV  # control

    fake_ame.oc_table = table
    fake_ame.returncode = returncode
    if returncode == 0 and table == HEADER:
        assert run_ame(p, motif_db, out, **run) == tsv
        assert read_ame(tsv).empty
        return
    with pytest.raises(AmeError):
        run_ame(p, motif_db, out, **run)
    left = tsv.read_text() if tsv.exists() else None
    assert left is None, f"a failed run left ame.tsv: {left!r}"


def test_arguments_ame_cannot_use_are_refused_before_it_starts(
    tmp_path, fake_ame, motif_db
):
    """A str `extra` would reach AME one character per argument (AME 5.5.9
    exits 1 with its usage); a report threshold <= 0 or NaN makes AME report
    nothing, exit 0. Both are refused before launch, saying what was given."""
    p, c = _fastas(tmp_path)
    out = tmp_path / "ame"
    run = {"control": c, "meme_bin": fake_ame.exe.parent}
    # Positive control: the list form and a positive threshold reach AME.
    run_ame(p, motif_db, out, extra=["--seed", "7"], evalue_report_threshold=0.5, **run)
    assert fake_ame.argvs == [
        _argv(fake_ame, "--text", "--control", c, "--evalue-report-threshold", "0.5",
              "--seed", "7", p, motif_db)
    ]  # fmt: skip

    for extra in ("--seed 7", b"--seed 7"):
        with pytest.raises(TypeError) as e:
            run_ame(p, motif_db, out, extra=extra, **run)
        kind = type(extra).__name__
        assert str(e.value) == (
            f"extra must be a list of arguments, got a {kind}: {extra!r}; "
            f"pass [{extra!r}], or split it into separate items"
        )
    for bad in (0, -1.0, float("nan")):
        with pytest.raises(ValueError) as e:
            run_ame(p, motif_db, out, evalue_report_threshold=bad, **run)
        assert str(e.value) == f"evalue_report_threshold must be positive, got {bad}"
    assert len(fake_ame.argvs) == 1, f"launched with {fake_ame.argvs[1:]}"


# What AME 5.5.9 prints when no motif passes --evalue-report-threshold: no
# header, a blank line and its provenance trailer, exit 0.
NONE_PASSED = "\n" + "".join(REAL_AME_TSV.splitlines(keepends=True)[-3:])


@pytest.mark.parametrize("text", [True, False], ids=["text", "oc"])
def test_no_motif_passing_is_an_empty_result_in_either_mode(
    tmp_path, fake_ame, motif_db, text
):
    """Under --text AME prints NONE_PASSED; under --oc it writes it as ame.tsv.
    Either way the call returns a table read_ame reads as empty, with the
    columns every method emits and AME's trailer kept. Output that is only
    LIKE it -- no trailer, or a line that is not a comment -- still raises."""
    p, c = _fastas(tmp_path)
    out = tmp_path / "ame"
    tsv = out / "ame.tsv"
    run = {"control": c, "text": text, "meme_bin": fake_ame.exe.parent}
    assert list(read_ame(run_ame(p, motif_db, out, **run))["motif_ID"]) == [
        "PLANTED1",
        "DECOY1",
    ]  # positive control: motifs passed

    # Each mode's output in its own channel only: --text reads stdout, --oc
    # the file AME wrote, and neither may be judged by the other's.
    fake_ame.stdout, fake_ame.oc_table = (
        (NONE_PASSED, None) if text else ("", NONE_PASSED)
    )
    assert run_ame(p, motif_db, out, **run) == tsv
    df = read_ame(tsv)
    assert len(df) == 0
    assert list(df.columns) == list(AME_DTYPES)
    assert tsv.read_text().endswith(NONE_PASSED)

    for not_a_result in ("", "\n", "5.5.9\n", NONE_PASSED + "5.5.9\n"):
        other = NONE_PASSED  # a none-passed in the channel this mode ignores
        fake_ame.stdout, fake_ame.oc_table = (
            (not_a_result, other) if text else (other, not_a_result)
        )
        with pytest.raises(AmeError, match=r"^ame exited 0 but produced no results"):
            run_ame(p, motif_db, out, **run)
        assert not tsv.exists(), (not_a_result, tsv.read_text())


def test_a_path_that_starts_with_a_dash_is_not_read_as_an_option(
    tmp_path, fake_ame, motif_db, monkeypatch
):
    """AME takes its inputs positionally and has no `--`: a sequence file
    called `-p.fa` was parsed as options (5.5.9 printed its usage and exited
    1). `./-p.fa` is the same file and cannot be. Path() drops a leading `./`,
    so a caller who wrote it themselves was not spared either."""
    monkeypatch.chdir(tmp_path)
    p, _ = _fastas(tmp_path)
    for name in ("-p.fa", "-c.fa", "-db.meme"):
        (tmp_path / name).write_bytes(
            (motif_db if name.endswith(".meme") else p).read_bytes()
        )
    (tmp_path / "-dir").mkdir()
    (tmp_path / "-dir" / "p.fa").write_bytes(p.read_bytes())
    run = {"control": "-c.fa", "meme_bin": fake_ame.exe.parent}

    run_ame("-p.fa", "-db.meme", "o", **run)
    run_ame(Path("./-p.fa"), [Path("-db.meme")], "o", **run)
    run_ame("-dir/p.fa", "-db.meme", "o", **run)
    # Positive control: names that cannot be options go through untouched,
    # relative or absolute; --control and --oc take the next word whatever it is.
    run_ame(
        "p.fa", motif_db, "-o", control="c.fa", text=False, meme_bin=fake_ame.exe.parent
    )

    assert fake_ame.argvs == [
        _argv(fake_ame, "--text", "--control", "-c.fa", "./-p.fa", "./-db.meme"),
        _argv(fake_ame, "--text", "--control", "-c.fa", "./-p.fa", "./-db.meme"),
        _argv(fake_ame, "--text", "--control", "-c.fa", "./-dir/p.fa", "./-db.meme"),
        _argv(fake_ame, "--oc", "-o", "--control", "c.fa", "p.fa", motif_db),
    ]


# PLANTED1 renamed PLANTÉ1 in a motif file saved as Latin-1: É is the single
# byte 0xC9, which is not UTF-8. AME 5.5.9 copies motif IDs into its table
# byte for byte, and echoes file names on stderr the same way.
LATIN1_TSV = REAL_AME_TSV.replace(
    "PLANTED1", "PLANT\N{LATIN CAPITAL LETTER E WITH ACUTE}1"
).encode("latin-1")


def test_a_table_that_is_not_utf8_is_returned_byte_for_byte(
    tmp_path, fake_ame, motif_db
):
    """run_ame copies AME's table; it has no reason to decode it, so a table it
    cannot decode is not an error. Before, AME's run succeeded and run_ame
    raised UnicodeDecodeError, in both modes."""
    p, c = _fastas(tmp_path)
    fake_ame.stdout = LATIN1_TSV
    tsv = run_ame(p, motif_db, tmp_path / "t", control=c, meme_bin=fake_ame.exe.parent)
    assert tsv.read_bytes() == LATIN1_TSV

    fake_ame.stdout = ""
    fake_ame.oc_table = LATIN1_TSV
    oc = run_ame(
        p,
        motif_db,
        tmp_path / "oc",
        control=c,
        text=False,
        meme_bin=fake_ame.exe.parent,
    )
    assert oc.read_bytes() == LATIN1_TSV

    # Positive control: a UTF-8 table, non-ASCII included, is unchanged too.
    utf8 = LATIN1_TSV.decode("latin-1")
    fake_ame.stdout = utf8
    tsv = run_ame(p, motif_db, tmp_path / "u", control=c, meme_bin=fake_ame.exe.parent)
    assert tsv.read_text(encoding="utf-8") == utf8
    assert list(read_ame(tsv)["motif_ID"]) == [
        "PLANT\N{LATIN CAPITAL LETTER E WITH ACUTE}1",
        "DECOY1",
    ]


@pytest.mark.parametrize("returncode", [1, 0])
def test_stderr_that_is_not_utf8_still_raises_ameerror(
    tmp_path, fake_ame, motif_db, returncode
):
    """AME echoes motif file names on stderr, and a Linux file name need not be
    UTF-8. That reached the caller as UnicodeDecodeError, not AmeError, and on
    a SUCCESSFUL run too: stderr is decoded whether or not it is used."""
    p, c = _fastas(tmp_path)
    out = tmp_path / "ame"
    fake_ame.stderr = b"Loading motifs from file 'caf\xe9.meme'\n"
    # Positive control: on a good run, stderr is not the caller's concern.
    assert run_ame(p, motif_db, out, control=c, meme_bin=fake_ame.exe.parent).is_file()

    fake_ame.stdout = "" if returncode == 0 else REAL_AME_TSV
    fake_ame.returncode = returncode
    with pytest.raises(AmeError) as e:
        run_ame(p, motif_db, out, control=c, meme_bin=fake_ame.exe.parent)
    assert str(e.value).endswith("  stderr: Loading motifs from file 'caf�.meme'")
    assert not (out / "ame.tsv").exists()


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
    # Planted E = 1.62e-94: none passes. AME prints no header then, and the
    # call is an empty result with the shared columns, not an AmeError.
    assert ids("none", evalue_report_threshold=1e-300) == []
    none = read_ame(tmp_path / "none" / "ame.tsv")
    assert set(AME_DTYPES) <= set(none.columns)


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
    HTML template) after writing a 0-byte ame.tsv; there, what must hold is
    that the caller gets AmeError with AME's message, and no ame.tsv."""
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
        assert not (tmp_path / "oc" / "ame.tsv").exists(), "failed --oc left ame.tsv"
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


@requires_enrichment
@pytest.mark.meme
def test_ame_reads_a_sequence_file_whose_name_starts_with_a_dash(
    tmp_path, monkeypatch, primary_fasta, control_fasta, enrichment_db
):
    """Before, AME 5.5.9 parsed `-primary.fa` as options, printed its usage
    and exited 1."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "-primary.fa").write_bytes(primary_fasta.read_bytes())
    (tmp_path / "-db.meme").write_bytes(enrichment_db.read_bytes())
    tsv = run_ame("-primary.fa", "-db.meme", "out", control=control_fasta)
    df = read_ame(tsv)
    assert list(df["motif_ID"]) == ["PLANTED1", "DECOY1"]
    assert df["p-value"].iloc[0] < 1e-20
    assert tsv.read_text().splitlines()[-1].endswith(" ./-primary.fa ./-db.meme")


@requires_enrichment
@pytest.mark.meme
def test_ame_output_that_is_not_utf8_is_not_a_crash(
    tmp_path, primary_fasta, control_fasta, enrichment_db
):
    """A Latin-1 motif file, under a Latin-1 file name. AME copies the motif
    ID into its table and the file name onto stderr byte for byte; run_ame
    used to raise UnicodeDecodeError on both, after AME had succeeded."""
    name = os.fsdecode(b"caf\xe9.meme")
    db = tmp_path / name
    try:
        db.write_bytes(
            enrichment_db.read_text()
            .replace("PLANTED1", "PLANT\xc91")
            .encode("latin-1")
        )
    except (OSError, UnicodeEncodeError):
        pytest.skip("this filesystem refuses a file name that is not UTF-8")

    tsv = run_ame(primary_fasta, db, tmp_path / "ok", control=control_fasta)
    rows = tsv.read_bytes().splitlines()
    assert rows[1].split(b"\t")[2] == b"PLANT\xc91"

    # And a failure under that name is still AmeError, carrying AME's stderr.
    bad = tmp_path / os.fsdecode(b"caf\xe9.fa")
    bad.write_bytes(primary_fasta.read_bytes())
    with pytest.raises(AmeError) as e:
        run_ame(primary_fasta, bad, tmp_path / "bad", control=control_fasta)
    assert "caf�.fa" in str(e.value).split("stderr:")[1]
    assert not (tmp_path / "bad" / "ame.tsv").exists()


def test_a_missing_ame_binary_is_a_setup_error(tmp_path, monkeypatch, motif_db):
    s = write_fasta(tmp_path / "s.fa", [("a", "ACGT" * 20)])
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("MEME_BIN", raising=False)
    with pytest.raises(MemeToolNotFound, match="'ame'"):
        run_ame(s, motif_db, tmp_path / "o", control=s)


# --------------------------------------------------------------------------
# Invariants, table-driven over cross products. hypothesis is not a dev
# dependency, so the input space is enumerated rather than sampled.
# --------------------------------------------------------------------------
#
# These hold whatever AME does, so AME here is an in-process fake answering
# with a CompletedProcess: no process per case, and hundreds of cases in well
# under a second. The keyword arguments it is called with are pinned by the
# FakeAme tests above, which go through the real subprocess.run.


@dataclass
class InstantAme:
    """subprocess.run for run_ame, answering at once with a CompletedProcess."""

    returncode: int = 0
    stdout: bytes = REAL_AME_TSV.encode()
    oc_table: bytes | None = None  # what AME writes to <oc>/ame.tsv, if anything
    argvs: list[list[str]] = field(default_factory=list)

    def run(self, cmd, **kwargs):
        assert kwargs == {"capture_output": True, "check": False}
        argv = list(cmd)
        self.argvs.append(argv)
        if "--oc" in argv and self.oc_table is not None:
            oc = Path(argv[argv.index("--oc") + 1]) / "ame.tsv"
            with open(oc, "wb") as fh:  # not Path.write_bytes: see the outcome test
                fh.write(self.oc_table)
        stdout = b"" if "--oc" in argv else self.stdout
        return subprocess.CompletedProcess(argv, self.returncode, stdout, b"")


@pytest.fixture
def instant_ame(fake_ame, monkeypatch):
    """`fake_ame`'s executable, with subprocess.run replaced by InstantAme."""
    fake = InstantAme()
    monkeypatch.setattr(subprocess, "run", fake.run)
    return fake, fake_ame.exe


_OPTION_VALUES = {
    "method": [None, "fisher", "ranksum"],
    "scoring": [None, "avg"],
    "evalue_report_threshold": [None, 0.5, 1e-300, 10],
    "seed": [None, 0, 7],
    "extra": [None, [], ["--verbose", "1"]],
}
_FLAGS = {
    "method": "--method",
    "scoring": "--scoring",
    "evalue_report_threshold": "--evalue-report-threshold",
    "seed": "--seed",
}


def test_every_option_combination_builds_one_well_formed_argv(
    tmp_path, instant_ame, motif_db, enrichment_db
):
    """For all 2 x 3 x 2 x 3 x 2 x 4 x 3 x 3 = 2592 combinations of mode,
    control and options: the mode flag first, each option's flag present
    exactly when the option is not None and followed by its value, `extra`
    verbatim, and the inputs last, in order, none of them readable as a flag."""
    fake, exe = instant_ame
    p, c = _fastas(tmp_path)
    names = list(_OPTION_VALUES)
    for text, control, motifs, *values in itertools.product(
        (True, False),
        (c, AME_SHUFFLE, None),
        ([motif_db], [motif_db, enrichment_db]),
        *_OPTION_VALUES.values(),
    ):
        opts = dict(zip(names, values, strict=True))
        out = tmp_path / "o"
        fake.oc_table = REAL_AME_TSV.encode()
        assert (
            run_ame(
                p, motifs, out, control=control, text=text, meme_bin=exe.parent, **opts
            )
            == out / "ame.tsv"
        )
        argv = fake.argvs.pop()
        case = f"text={text} control={control} motifs={motifs} {opts}"

        expected = [str(exe), *(["--text"] if text else ["--oc", str(out)])]
        if control is not None:
            expected += ["--control", str(control)]
        for name, flag in _FLAGS.items():
            if opts[name] is not None:
                expected += [flag, str(opts[name])]
        expected += opts["extra"] or []
        positionals = [str(p), *map(str, motifs)]
        assert argv == expected + positionals, case
        for name, flag in _FLAGS.items():
            assert argv.count(flag) == (opts[name] is not None), case
        assert not any(a.startswith("-") for a in argv[-len(positionals) :]), case


# (relative name, what AME must be handed). A name that cannot be read as a
# flag is handed over as str(Path(name)); one that can gets "./" in front.
POSITIONAL_NAMES = [
    ("p.fa", "p.fa"),
    ("sub/p.fa", "sub/p.fa"),
    (
        "caf\N{LATIN SMALL LETTER E WITH ACUTE} p.fa",
        "caf\N{LATIN SMALL LETTER E WITH ACUTE} p.fa",
    ),
    ("p-.fa", "p-.fa"),
    ("-p.fa", "./-p.fa"),
    ("./-p.fa", "./-p.fa"),
    ("--p.fa", "./--p.fa"),
    ("-", "./-"),
    ("--", "./--"),
    ("--version", "./--version"),
    ("--shuffle--", "./--shuffle--"),
    ("-d/p.fa", "./-d/p.fa"),
]


def _ascii_id(name: str) -> str:
    """A test id pytest keeps as written. A non-ASCII id is escaped in the node
    id (`caf\\xe9`), and that escaped id selects nothing when handed back to
    pytest.main -- which mutmut does with every id it recorded, so one such id
    aborted the whole mutation run (exit 4, 0 mutants checked)."""
    return "".join(c if c.isascii() else f"U+{ord(c):04X}" for c in name)


@pytest.mark.parametrize(
    ("name", "handed"),
    POSITIONAL_NAMES,
    ids=[_ascii_id(n) for n, _ in POSITIONAL_NAMES],
)
def test_every_input_name_reaches_ame_as_the_same_file_and_never_as_a_flag(
    tmp_path, instant_ame, monkeypatch, name, handed
):
    """The name AME is handed opens the very file the caller named. `-` and
    `--version` included: as a positional AME would read stdin, or print its
    version and exit 0."""
    fake, exe = instant_ame
    monkeypatch.chdir(tmp_path)
    for f in (Path(name), Path("m") / name):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f">{f}\nACGT\n")
    run_ame(name, Path("m") / name, "o", control=None, meme_bin=exe.parent)

    seq, motif = fake.argvs.pop()[-2:]
    assert seq == handed
    assert motif == str(Path("m") / name)  # cannot start with "-": starts with "m"
    assert Path(seq).read_text() == Path(name).read_text()


_STDOUTS = {
    "table": REAL_AME_TSV.encode(),
    "latin1_table": LATIN1_TSV,
    "header_only": HEADER.encode(),
    "empty": b"",
    "version": b"5.5.9\n",
    "blank_then_table": b"\n" + REAL_AME_TSV.encode(),
}
_OC_TABLES = {
    "absent": None,
    "table": REAL_AME_TSV.encode(),
    "latin1_table": LATIN1_TSV,
    "header_only": HEADER.encode(),
    "empty": b"",
    "blank_then_table": b"\n" + REAL_AME_TSV.encode(),
}
STALE = REAL_AME_TSV.replace("PLANTED1", "STALE1").encode()


def test_a_run_returns_this_runs_table_or_raises_and_keeps_no_earlier_one(
    tmp_path, instant_ame, motif_db, monkeypatch
):
    """For all 2 x 5 x 6 x 6 x 2 = 720 ways a run can end -- mode, exit status
    (0, 1, 2, a signal, 255), stdout, what --oc left, and whether an earlier
    run's table was there -- exactly one of:

    - it returns <outdir>/ame.tsv, AME exited 0, and the file holds exactly the
      table AME produced in this run;
    - it raises AmeError, and <outdir>/ame.tsv is absent, in both modes: not
      an earlier run's, and not the file AME itself wrote under --oc.

    Never an earlier run's table, never a non-table at the returned path. And
    the wrapper itself writes ame.tsv only with a table after a zero exit:
    removing a bad write afterwards leaves it visible in the meantime, and a
    write that fails (a full disk) would surface as OSError, not AmeError."""
    fake, exe = instant_ame
    p, c = _fastas(tmp_path)
    writes: list[tuple[str, int, bytes]] = []  # (case, exit status, data)
    case = ""
    real_write_bytes = Path.write_bytes

    def recording_write_bytes(self, data):
        # InstantAme and the stale-table setup write with open(), not this.
        writes.append((case, fake.returncode, bytes(data)))
        return real_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", recording_write_bytes)
    outcomes = {"returned": 0, "raised": 0}
    for i, (text, rc, (so_id, so), (oc_id, oc), stale) in enumerate(
        itertools.product(
            (True, False),
            (0, 1, 2, -9, 255),
            _STDOUTS.items(),
            _OC_TABLES.items(),
            (True, False),
        )
    ):
        case = f"text={text} rc={rc} stdout={so_id} oc={oc_id} stale={stale}"
        out = tmp_path / str(i)
        tsv = out / "ame.tsv"
        if stale:
            out.mkdir()
            with open(tsv, "wb") as fh:
                fh.write(STALE)
        fake.returncode, fake.stdout, fake.oc_table = rc, so, oc
        produced = so if text else oc

        try:
            got = run_ame(p, motif_db, out, control=c, text=text, meme_bin=exe.parent)
        except AmeError as e:
            outcomes["raised"] += 1
            assert not tsv.exists(), case
            first = f"ame exited {rc}" if rc else "ame exited 0 but produced no"
            assert str(e).startswith(first), case
            continue
        outcomes["returned"] += 1
        assert got == tsv, case
        assert rc == 0, case
        assert produced is not None and produced.startswith(b"rank\t"), case
        assert tsv.read_bytes() == produced, case

    # Both halves were reached, so neither block above is vacuous. Returned:
    # exit 0 with a table in THIS run's channel -- 3 tables (UTF-8, Latin-1,
    # header-only) x 6 of the other channel x 2 stale, per mode.
    assert outcomes == {"returned": 72, "raised": 648}
    for w_case, w_rc, data in writes:
        assert w_rc == 0 and data.startswith(b"rank\t"), (w_case, data[:20])
    # Text mode, exit 0, a table on stdout: 3 x 6 x 2. No other write.
    assert len(writes) == 36


_IDS = [
    "PLANTED1",
    "007",
    "1e5",
    "TRUE",
    "MA0001.1",
    "PLANT\N{LATIN CAPITAL LETTER E WITH ACUTE}1",
    "a b",
    # Read as syntax by pandas' defaults until main's memewrap._table (12-14).
    "NA",
    "null",
    "MA#1",
    '"quoted',
]
_PVALUES = [0.0, 5e-324, 1e-300, 4.37e-97, 0.05, 1.0]


@pytest.mark.parametrize("n", [0, 1, 2, 11])
def test_read_ame_returns_every_row_typed_and_ids_as_written(tmp_path, n):
    """Rows in, rows out, in order: every shared column typed per AME_DTYPES,
    IDs that look like numbers, booleans, missing values or syntax kept as
    the strings they are, and
    p-values -- denormals included -- as printed, to within pandas' parser,
    which is not exact to the last bit (6e-300 reads as 5.999999999999999e-300;
    AME prints three significant digits)."""
    rows = []
    for i in range(n):
        motif_id = _IDS[i % len(_IDS)]
        pv = _PVALUES[i % len(_PVALUES)]
        rows.append(
            [
                i + 1,
                "db.meme",
                motif_id,
                f"alt_{motif_id}",
                "TGTCTCTC",
                repr(pv),
                repr(min(pv * 3, 1.0)),
                repr(min(pv * 6, 1.0)),
                i,
            ]
        )
    header = "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\tE-value\ttests\n"
    body = "".join("\t".join(map(str, r)) + "\n" for r in rows)
    p = tmp_path / "ame.tsv"
    p.write_text(
        header + body + "\n# AME 5.5.9\n# ame --text x.fa y.meme\n", encoding="utf-8"
    )

    df = read_ame(p)
    assert {c: str(df[c].dtype) for c in AME_DTYPES} == AME_DTYPES
    assert len(df) == n
    assert list(df["rank"]) == [r[0] for r in rows]
    assert list(df["motif_ID"]) == [r[2] for r in rows]
    assert list(df["motif_alt_ID"]) == [r[3] for r in rows]
    exact = {"rel": 1e-12, "abs": 0}  # abs=0: see the first parsing test
    assert list(df["p-value"]) == pytest.approx([float(r[5]) for r in rows], **exact)
    assert list(df["E-value"]) == pytest.approx([float(r[7]) for r in rows], **exact)
    assert list(df["tests"]) == [r[8] for r in rows]
