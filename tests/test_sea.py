"""Guards for the SEA wrapper.

The real-execution tests share one corpus with a known answer: PLANTED1 sits in
90% of the primary sequences and none of the controls, DECOY1 is planted
nowhere. Every enrichment assertion has both halves -- the planted motif IS
significant and the decoy IS NOT -- because a reader that mislabelled a column,
or a wrapper that lost the control set, tends to break only one of them.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from conftest import requires_enrichment, write_fasta
from memewrap import MemeToolNotFound, SeaError, read_sea, run_sea
from memewrap.sea import SEA_DTYPES

# Verbatim from `sea --text` 5.5.9 on the fixture corpus, provenance block and
# the blank line before it included.
REAL_SEA_TSV = (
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
HEADER = REAL_SEA_TSV.splitlines(keepends=True)[0]


# --------------------------------------------------------------------------
# Parsing -- no binary needed
# --------------------------------------------------------------------------


def test_the_statistics_land_in_their_own_columns_with_their_own_dtypes(tmp_path):
    p = tmp_path / "sea.tsv"
    p.write_text(REAL_SEA_TSV)
    df = read_sea(p)

    assert list(df["ID"]) == ["PLANTED1", "DECOY1"], (
        "the trailing comment block or its blank separator became a row"
    )
    assert {c: str(t) for c, t in df.dtypes.items()} == SEA_DTYPES

    # The three differ on the decoy row (p=0.989, E=1.98, q=0.989 -- and E != p),
    # so reading any one from a neighbouring column is caught here.
    decoy = df.iloc[1]
    assert decoy["PVALUE"] == pytest.approx(0.989)
    assert decoy["EVALUE"] == pytest.approx(1.98)
    assert decoy["QVALUE"] == pytest.approx(0.989)
    assert decoy["LOG_EVALUE"] == pytest.approx(0.68)
    # abs=0: pytest.approx's default absolute tolerance (1e-12) makes
    # 1.08e-76 "equal" 2.16e-76, and a PVALUE/QVALUE swap survived that.
    assert df.iloc[0]["PVALUE"] == pytest.approx(1.08e-76, rel=1e-9, abs=0)
    assert df.iloc[0]["QVALUE"] == pytest.approx(2.16e-76, rel=1e-9, abs=0)
    # ENR_RATIO and SCORE_THR print as bare integers on this row; they are
    # floats, and inference from this row alone would say int64.
    assert df.iloc[0]["ENR_RATIO"] == 157.0 and df["SCORE_THR"].dtype == "float64"
    assert df.iloc[0]["TP"] == 156 and df["TP"].dtype == "int64"


def test_a_header_only_table_is_an_empty_frame_with_typed_columns(tmp_path):
    """No motif passing the threshold is a result. It has to survive the filter
    a caller will apply next, which an all-`object` empty frame does not
    promise."""
    p = tmp_path / "sea.tsv"
    p.write_text(HEADER + "\n# SEA (Simple Enrichment Analysis): Version 5.5.9\n")
    df = read_sea(p)
    assert df.empty
    assert {c: str(t) for c, t in df.dtypes.items()} == SEA_DTYPES
    assert df[df["QVALUE"] < 0.05].empty


def test_a_numeric_looking_motif_id_stays_a_string(tmp_path):
    p = tmp_path / "sea.tsv"
    row = REAL_SEA_TSV.splitlines(keepends=True)[1].replace("PLANTED1", "007", 1)
    assert "\t007\t" in row  # the fixture edit took
    p.write_text(HEADER + row)
    assert list(read_sea(p)["ID"]) == ["007"]


def test_a_table_missing_a_declared_column_is_refused_by_name(tmp_path):
    good = tmp_path / "good.tsv"
    good.write_text(REAL_SEA_TSV)
    assert len(read_sea(good)) == 2  # positive control: the intact table reads

    bad = tmp_path / "bad.tsv"
    bad.write_text(REAL_SEA_TSV.replace("\tQVALUE\t", "\tQ_VALUE\t", 1))
    with pytest.raises(ValueError, match="QVALUE") as e:
        read_sea(bad)
    assert "SEA" in str(e.value)


# --------------------------------------------------------------------------
# `sea` stood in for at the subprocess boundary -- no binary needed
# --------------------------------------------------------------------------
#
# The real-execution tests at the bottom show that SEA accepts what run_sea
# sends. They skip wherever MEME is not installed -- the nightly mutation job
# included -- and that left everything run_sea does after validating its
# arguments unobserved there: 92 of its 132 mutants survived (issue #15).
#
# What is replaced here is the binary, not the subprocess module. Each argv
# run_sea builds is recorded and pinned exactly, and the reply -- SEA 5.5.9's
# own output -- comes back through the REAL subprocess.run, called with
# run_sea's own keyword arguments. Capturing, decoding and `check` are the
# stdlib's behaviour, not a model of it.

_REAL_RUN = subprocess.run
# The reply travels as files of BYTES, not as argv strings: SEA copies motif
# names and file paths into its output byte for byte, and those bytes need not
# be UTF-8 -- which argv cannot carry. A negative status is a signal, as
# subprocess reports one.
_REPLAY = (
    "import os, sys; out, err, rc = sys.argv[1:]; "
    "sys.stdout.buffer.write(open(out, 'rb').read()); sys.stdout.flush(); "
    "sys.stderr.buffer.write(open(err, 'rb').read()); sys.stderr.flush(); "
    "rc = int(rc); os.kill(os.getpid(), -rc) if rc < 0 else sys.exit(rc)"
)


def _as_bytes(reply: str | bytes) -> bytes:
    return reply if isinstance(reply, bytes) else reply.encode("utf-8")


# SEA 5.5.9's whole stderr, exit status 1, for `sea --text ... --m <a FASTA>`.
REAL_SEA_STDERR_NOT_A_MOTIF_FILE = (
    "# Checking alphabets in 1 motif files.\n"
    "There were no convincing matches to any MEME Suite motif format.\n"
    "FATAL: No alphabet found in motif file(s).\n\n"
)


class FakeSea:
    """Records each command run_sea launches; replays a canned SEA reply."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path  # the only place this fake writes
        self.bin_dir = tmp_path / "bin"
        self.exe = str(self.bin_dir / "sea")
        self.argvs: list[list[str]] = []
        # The reply. Default: `sea --text` succeeding on the fixture corpus.
        self.stdout: str | bytes = REAL_SEA_TSV
        self.stderr: str | bytes = ""
        self.returncode = 0
        # What `sea --oc DIR` leaves as DIR/sea.tsv; None leaves nothing.
        self.oc_table: str | bytes | None = None

    def __call__(self, cmd, **kwargs):
        self.argvs.append(list(cmd))
        if self.oc_table is not None:
            assert "--oc" in cmd, f"expected `sea --oc DIR ...`, got {cmd}"
            oc_dir = Path(cmd[cmd.index("--oc") + 1])
            assert oc_dir.is_relative_to(self.tmp_path), (
                f"--oc {oc_dir} escapes the test"
            )
            (oc_dir / "sea.tsv").write_bytes(_as_bytes(self.oc_table))
        out, err = self.tmp_path / "reply.out", self.tmp_path / "reply.err"
        out.write_bytes(_as_bytes(self.stdout))
        err.write_bytes(_as_bytes(self.stderr))
        reply = [sys.executable, "-I", "-c", _REPLAY]
        reply += [str(out), str(err), str(self.returncode)]
        return _REAL_RUN(reply, **kwargs)


@pytest.fixture
def fake_sea(tmp_path, monkeypatch) -> FakeSea:
    fake = FakeSea(tmp_path)
    # find_tool resolves this for real: an executable regular file. Nothing
    # runs it while the patch below binds; if the patch ever stops binding,
    # this runs instead and the failure names the cause.
    fake.bin_dir.mkdir()
    exe = Path(fake.exe)
    exe.write_text(
        "#!/bin/sh\necho 'fake_sea: subprocess.run is not patched' >&2\nexit 97\n"
    )
    exe.chmod(0o755)
    monkeypatch.setattr("memewrap.sea.subprocess.run", fake)
    return fake


# --------------------------------------------------------------------------
# Argument validation -- no binary needed
# --------------------------------------------------------------------------


def _tiny(tmp_path):
    p = write_fasta(tmp_path / "p.fa", [("a", "ACGT" * 20)])
    c = write_fasta(tmp_path / "c.fa", [("b", "TGCA" * 20)])
    return p, c


def test_an_unknown_threshold_statistic_is_refused(tmp_path, motif_db, fake_sea):
    p, c = _tiny(tmp_path)
    out, kw = tmp_path / "o", {"control": c, "meme_bin": fake_sea.bin_dir}
    with pytest.raises(ValueError, match="threshold_on"):
        run_sea(p, motif_db, out, threshold_on="fdr", **kw)
    assert fake_sea.argvs == [], "SEA was launched before the refusal"
    # Positive control: each legal value launches SEA with its own flag after
    # the threshold it qualifies -- none for the E-value, SEA's default.
    base = [fake_sea.exe, "--text", "--p", str(p), "--n", str(c), "--m", str(motif_db)]
    legal = {"evalue": [], "qvalue": ["--qvalue"], "pvalue": ["--pvalue"]}
    for statistic, flag in legal.items():
        run_sea(p, motif_db, out, thresh=0.5, threshold_on=statistic, **kw)
        assert fake_sea.argvs[-1] == [*base, "--thresh", "0.5", *flag]


@pytest.mark.parametrize(
    ("refused", "legal", "sent"),
    [
        ({"thresh": 0}, {"thresh": 0.05}, ["--thresh", "0.05"]),
        # An E-value threshold may exceed 1 ...
        ({"thresh": -1.0}, {"thresh": 1.5}, ["--thresh", "1.5"]),
        # ... a q- or p-value threshold may not, but may BE 1: SEA 5.5.9 accepts
        # `--thresh 1 --qvalue` and exits 1 on `--thresh 1.0000001 --pvalue`.
        (
            {"thresh": 1.5, "threshold_on": "qvalue"},
            {"thresh": 1, "threshold_on": "qvalue"},
            ["--thresh", "1", "--qvalue"],
        ),
        (
            {"thresh": 1.5, "threshold_on": "pvalue"},
            {"thresh": 1, "threshold_on": "pvalue"},
            ["--thresh", "1", "--pvalue"],
        ),
        # NaN fails every comparison, so it passed both range checks. SEA 5.5.9
        # takes `--thresh nan` as no threshold at all: it reports every motif,
        # the decoy at q = 0.99 included, and exits 0.
        ({"thresh": float("nan")}, {"thresh": 10}, ["--thresh", "10"]),
        (
            {"thresh": float("nan"), "threshold_on": "qvalue"},
            {"thresh": 0.05, "threshold_on": "qvalue"},
            ["--thresh", "0.05", "--qvalue"],
        ),
    ],
    ids=[
        "zero",
        "negative",
        "qvalue-above-1",
        "pvalue-above-1",
        "nan",
        "nan-qvalue",
    ],
)
def test_an_out_of_range_threshold_is_refused_before_launching(
    tmp_path, motif_db, fake_sea, refused, legal, sent
):
    p, c = _tiny(tmp_path)
    out, kw = tmp_path / "o", {"control": c, "meme_bin": fake_sea.bin_dir}
    with pytest.raises(ValueError, match="thresh"):
        run_sea(p, motif_db, out, **refused, **kw)
    assert fake_sea.argvs == [], "SEA was launched before the refusal"
    # Positive control: its legal counterpart is launched, threshold and all.
    run_sea(p, motif_db, out, **legal, **kw)
    base = [fake_sea.exe, "--text", "--p", str(p), "--n", str(c), "--m", str(motif_db)]
    assert fake_sea.argvs == [[*base, *sent]]


def test_each_missing_input_is_named(tmp_path, motif_db):
    p, c = _tiny(tmp_path)
    absent = tmp_path / "absent"
    with pytest.raises(FileNotFoundError, match="primary"):
        run_sea(absent, motif_db, tmp_path / "o", control=c)
    with pytest.raises(FileNotFoundError, match="control"):
        run_sea(p, motif_db, tmp_path / "o", control=absent)
    with pytest.raises(FileNotFoundError, match="motif"):
        run_sea(p, [motif_db, absent], tmp_path / "o", control=c)
    with pytest.raises(ValueError, match="no motif files"):
        run_sea(p, [], tmp_path / "o", control=c)


# --------------------------------------------------------------------------
# The command line, the table and the exit status -- no binary needed
# --------------------------------------------------------------------------


def test_by_default_sea_runs_in_text_mode_and_its_stdout_is_the_table(
    tmp_path, motif_db, fake_sea
):
    p, c = _tiny(tmp_path)
    out = tmp_path / "out"

    tsv = run_sea(p, motif_db, out, control=c, meme_bin=fake_sea.bin_dir)

    assert fake_sea.argvs == [
        [fake_sea.exe, "--text", "--p", str(p), "--n", str(c), "--m", str(motif_db)]
    ]
    assert tsv == out / "sea.tsv"
    assert tsv.read_text() == REAL_SEA_TSV  # byte for byte, provenance block included
    df = read_sea(tsv)
    assert list(df["ID"]) == ["PLANTED1", "DECOY1"]
    exact = {"rel": 1e-12, "abs": 0}
    assert list(df["PVALUE"]) == pytest.approx([1.08e-76, 0.989], **exact)
    assert list(df["EVALUE"]) == pytest.approx([2.16e-76, 1.98], **exact)
    assert list(df["QVALUE"]) == pytest.approx([2.16e-76, 0.989], **exact)


# Every option run_sea has, each at a value SEA 5.5.9 accepts. The mocked test
# below pins the command line they make; the real-execution test sends them to
# SEA and pins what it sent.
EVERY_OPTION = {
    "thresh": 0.05,
    "threshold_on": "qvalue",
    "order": 1,
    "seed": 7,
    "extra": ["--noseqs", "--verbosity", "1"],
}


def test_every_option_reaches_the_command_line(
    tmp_path, motif_db, enrichment_db, fake_sea
):
    p, _ = _tiny(tmp_path)
    out = tmp_path / "two" / "levels" / "down"  # parents created too
    # `sea --oc` prints nothing on stdout and writes the table into the directory.
    fake_sea.stdout, fake_sea.oc_table = "", REAL_SEA_TSV

    tsv = run_sea(
        p,
        [motif_db, enrichment_db],
        out,
        text=False,
        meme_bin=fake_sea.bin_dir,
        **EVERY_OPTION,
    )

    # No control: no `--n` at all, so SEA shuffles the primary under --seed.
    assert fake_sea.argvs == [
        [
            fake_sea.exe,
            *("--oc", str(out), "--p", str(p)),
            *("--m", str(motif_db), "--m", str(enrichment_db)),
            *("--thresh", "0.05", "--qvalue", "--order", "1", "--seed", "7"),
            *("--noseqs", "--verbosity", "1"),
        ]
    ]
    assert tsv == out / "sea.tsv"
    assert tsv.read_text() == REAL_SEA_TSV, "SEA's own table was overwritten"


@pytest.mark.parametrize("extra", ["--noseqs", b"--noseqs"], ids=["str", "bytes"])
def test_extra_given_as_one_string_is_refused_not_split_into_characters(
    tmp_path, motif_db, fake_sea, extra
):
    """`list("--noseqs")` is eight one-character arguments, and SEA 5.5.9
    ignores stray positional arguments and exits 0: the flag was dropped and
    the run looked fine (see test_sea_ignores_stray_positional_arguments)."""
    p, c = _tiny(tmp_path)
    out, kw = tmp_path / "o", {"control": c, "meme_bin": fake_sea.bin_dir}
    with pytest.raises(TypeError, match="extra") as e:
        run_sea(p, motif_db, out, extra=extra, **kw)
    assert "a list of arguments" in str(e.value)
    assert fake_sea.argvs == [], "SEA was launched before the refusal"
    # Positive control: any sequence of strings reaches the command line whole.
    base = [fake_sea.exe, "--text", "--p", str(p), "--n", str(c), "--m", str(motif_db)]
    for legal in (["--noseqs"], ("--noseqs",)):
        run_sea(p, motif_db, out, extra=legal, **kw)
        assert fake_sea.argvs[-1] == [*base, "--noseqs"]
    # ... and an empty one, or None, adds nothing, as before.
    for nothing in ("", b"", [], None):
        run_sea(p, motif_db, out, extra=nothing, **kw)
        assert fake_sea.argvs[-1] == base


def test_a_nonzero_exit_is_sea_error_carrying_seas_complaint_and_no_table(
    tmp_path, motif_db, fake_sea
):
    p, c = _tiny(tmp_path)
    out = tmp_path / "out"
    good = run_sea(p, motif_db, out, control=c, meme_bin=fake_sea.bin_dir)
    assert good.read_text() == REAL_SEA_TSV  # positive control, and a stale table

    fake_sea.stdout, fake_sea.returncode = "", 1
    fake_sea.stderr = REAL_SEA_STDERR_NOT_A_MOTIF_FILE
    with pytest.raises(SeaError) as e:
        run_sea(p, motif_db, out, control=c, meme_bin=fake_sea.bin_dir)

    assert str(e.value) == (
        "sea exited 1\n"
        f"  command: {fake_sea.exe} --text --p {p} --n {c} --m {motif_db}\n"
        "  stderr: # Checking alphabets in 1 motif files.\n"
        "There were no convincing matches to any MEME Suite motif format.\n"
        "FATAL: No alphabet found in motif file(s)."
    )
    assert not good.exists(), "the first run's table outlived the failed second run"


@pytest.mark.parametrize("text", [True, False])
def test_a_zero_exit_without_a_table_is_sea_error_not_a_result(
    tmp_path, motif_db, fake_sea, text
):
    """`--version` anywhere on the line makes SEA 5.5.9 print `5.5.9` and exit
    0, having written no table in either mode. The run raises and leaves no
    sea.tsv behind: neither the earlier run's table nor SEA's stdout."""
    p, c = _tiny(tmp_path)
    out = tmp_path / "out"
    if not text:
        fake_sea.stdout, fake_sea.oc_table = "", REAL_SEA_TSV
    good = run_sea(p, motif_db, out, control=c, text=text, meme_bin=fake_sea.bin_dir)
    assert good.read_text() == REAL_SEA_TSV  # positive control, and a stale table

    fake_sea.stdout, fake_sea.oc_table = "5.5.9\n", None
    with pytest.raises(SeaError) as e:
        run_sea(
            p,
            motif_db,
            out,
            control=c,
            text=text,
            extra=["--version"],
            meme_bin=fake_sea.bin_dir,
        )

    mode = "--text" if text else f"--oc {out}"
    assert str(e.value) == (
        f"sea exited 0 but produced no results table at {out / 'sea.tsv'}\n"
        f"  command: {fake_sea.exe} {mode} --p {p} --n {c} --m {motif_db} --version\n"
        "  stderr: "
    )
    # The error says there is no table at that path, so no file may be there.
    assert not good.exists(), f"a run that raised left sea.tsv: {good.read_text()!r}"


@pytest.mark.parametrize("returncode", [1, 0])
def test_only_the_last_2000_characters_of_stderr_are_carried(
    tmp_path, motif_db, fake_sea, returncode
):
    """SEA's FATAL line comes last, after any amount of progress output. Both
    raise sites (non-zero exit; zero exit with no table) keep the end of it."""
    p, c = _tiny(tmp_path)
    out = tmp_path / "out"
    assert run_sea(p, motif_db, out, control=c, meme_bin=fake_sea.bin_dir) == (
        out / "sea.tsv"
    )  # positive control

    fatal = "FATAL: No alphabet found in motif file(s)."
    kept = "#" * (2000 - len(fatal) - 1) + "\n" + fatal
    assert len(kept) == 2000
    fake_sea.stdout, fake_sea.returncode = "", returncode
    fake_sea.stderr = "# further than 2000 characters from the end\n" * 50 + kept + "\n"
    with pytest.raises(SeaError) as e:
        run_sea(p, motif_db, out, control=c, meme_bin=fake_sea.bin_dir)

    first = (
        "sea exited 1"
        if returncode
        else f"sea exited 0 but produced no results table at {out / 'sea.tsv'}"
    )
    assert str(e.value) == (
        f"{first}\n"
        f"  command: {fake_sea.exe} --text --p {p} --n {c} --m {motif_db}\n"
        f"  stderr: {kept}"
    )


# What SEA 5.5.9 prints for a motif file at `lat\xb5/db.meme` (a Linux path is
# bytes, and this one is latin-1 'µ'), and for a motif whose alt ID is latin-1
# `Sox\xb5`: both copied byte for byte, neither one UTF-8.
LATIN1_PATH_STDERR = b"# Loading motifs from file 'lat\xb5/db.meme'\n"
LATIN1_ALT_ID_TABLE = _as_bytes(REAL_SEA_TSV).replace(
    b"\talt_PLANTED1\t", b"\tSox\xb5\t"
)


def test_sea_output_that_is_not_utf8_is_kept_not_raised(tmp_path, motif_db, fake_sea):
    """SEA's stdout and stderr are bytes, and it copies motif names and paths
    into both unchanged. run_sea decoded them as the locale's text, strictly,
    so one latin-1 byte in a motif name or a path raised UnicodeDecodeError
    from a run SEA had completed -- having written no table -- and from a run
    that failed, in place of SeaError and SEA's complaint."""
    assert b"\xb5" in LATIN1_ALT_ID_TABLE  # the fixture edit took
    p, c = _tiny(tmp_path)
    out = tmp_path / "out"
    kw = {"control": c, "meme_bin": fake_sea.bin_dir}
    # Positive control: a UTF-8 reply is the table, byte for byte.
    assert run_sea(p, motif_db, out, **kw).read_bytes() == _as_bytes(REAL_SEA_TSV)

    fake_sea.stdout, fake_sea.stderr = LATIN1_ALT_ID_TABLE, LATIN1_PATH_STDERR
    tsv = run_sea(p, motif_db, out, **kw)
    assert tsv.read_bytes() == LATIN1_ALT_ID_TABLE, "SEA's table was not kept as-is"
    # `--oc`: SEA writes that table itself, and run_sea's check reads it.
    fake_sea.stdout, fake_sea.oc_table = b"", LATIN1_ALT_ID_TABLE
    assert run_sea(p, motif_db, out, text=False, **kw) == tsv
    assert tsv.read_bytes() == LATIN1_ALT_ID_TABLE

    fake_sea.oc_table, fake_sea.returncode = None, 1
    fake_sea.stderr = (
        LATIN1_PATH_STDERR + b"FATAL: No alphabet found in motif file(s).\n"
    )
    with pytest.raises(SeaError) as e:
        run_sea(p, motif_db, out, **kw)
    assert str(e.value) == (
        "sea exited 1\n"
        f"  command: {fake_sea.exe} --text --p {p} --n {c} --m {motif_db}\n"
        # The byte SEA echoed, spelled out rather than lost.
        "  stderr: # Loading motifs from file 'lat\\xb5/db.meme'\n"
        "FATAL: No alphabet found in motif file(s)."
    )
    assert not tsv.exists()


# --------------------------------------------------------------------------
# Properties (hypothesis) -- no binary needed
# --------------------------------------------------------------------------
#
# tests/test_properties.py holds the package-wide properties: read_sea's round
# trip of awkward names, and run_sea's "a table or SeaError, never a stale
# one" over every exit. These two are run_sea's own: the whole command line as
# a function of its arguments, and SEA's output as arbitrary bytes.

PROPS = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    # Each example makes its own output directory; the fixtures it shares
    # (inputs, the fake's bin directory) are read-only to run_sea.
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


def _legal(thresh, threshold_on) -> bool:
    """The documented rule, written independently of run_sea's: a threshold is
    positive, and only an E-value threshold may exceed 1."""
    if thresh is None:
        return True
    if math.isnan(thresh) or thresh <= 0:
        return False
    return threshold_on == "evalue" or thresh <= 1


class _RecordArgv:
    """subprocess.run answering at once, as SEA succeeding: a process per
    example would make a 200-example search slow. FakeSea, above, replays
    through a real process, and the real-execution tests check the argv."""

    def __init__(self) -> None:
        self.argvs: list[list[str]] = []

    def __call__(self, cmd, **kwargs):
        self.argvs.append(list(cmd))
        if "--oc" in cmd:
            (Path(cmd[cmd.index("--oc") + 1]) / "sea.tsv").write_text(REAL_SEA_TSV)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, REAL_SEA_TSV, "")


def _after(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


_EXTRA_ARG = st.text(
    st.characters(min_codepoint=33, max_codepoint=126), min_size=1, max_size=6
)


@PROPS
@given(
    with_control=st.booleans(),
    thresh=st.one_of(
        st.none(),
        st.floats(allow_nan=True, allow_infinity=True),
        # Edges a draw can miss: NaN, which fails every comparison,
        # the infinities, the smallest subnormal, 1 and the float after it.
        st.sampled_from(
            [math.nan, math.inf, -math.inf, 5e-324, 1.0, math.nextafter(1.0, 2.0), -0.0]
        ),
    ),
    threshold_on=st.sampled_from(["evalue", "qvalue", "pvalue"]),
    order=st.one_of(st.none(), st.integers(0, 5)),
    seed=st.one_of(st.none(), st.integers(0, 2**31 - 1)),
    text=st.booleans(),
    picks=st.lists(st.integers(0, 1), min_size=1, max_size=4),
    extra=st.one_of(st.none(), st.lists(_EXTRA_ARG, max_size=4)),
)
def test_the_command_line_is_exactly_what_was_asked_for(
    tmp_path,
    motif_db,
    enrichment_db,
    fake_sea,
    monkeypatch,
    with_control,
    thresh,
    threshold_on,
    order,
    seed,
    text,
    picks,
    extra,
):
    """One output mode; each input after its flag, the motif files in the
    order given (a duplicate stays one -- see the PR's owner-decision note);
    each option present iff passed, carrying its value; the statistic's flag
    iff it is not the default; `extra` as the verbatim tail; and nothing else.
    A threshold the documented rule refuses -- NaN, zero, negative, a q- or
    p-value above 1 -- raises ValueError and launches nothing."""
    rec = _RecordArgv()
    monkeypatch.setattr("memewrap.sea.subprocess.run", rec)
    p, c = _tiny(tmp_path)
    control = c if with_control else None
    motifs = [(motif_db, enrichment_db)[i] for i in picks]
    out = Path(tempfile.mkdtemp(dir=tmp_path)) / "out"
    kw = dict(control=control, thresh=thresh, threshold_on=threshold_on)
    kw |= dict(order=order, seed=seed, text=text, extra=extra)
    if not _legal(thresh, threshold_on):
        with pytest.raises(ValueError, match="thresh"):
            run_sea(p, motifs, out, meme_bin=fake_sea.bin_dir, **kw)
        assert rec.argvs == [] and not out.exists()
        return

    assert run_sea(p, motifs, out, meme_bin=fake_sea.bin_dir, **kw) == out / "sea.tsv"
    [argv] = rec.argvs
    assert argv[0] == fake_sea.exe
    assert ("--text" in argv) is text
    assert _after(argv, "--oc") == ([] if text else [str(out)])
    assert _after(argv, "--p") == [str(p)]
    assert _after(argv, "--n") == ([] if control is None else [str(c)])
    assert _after(argv, "--m") == [str(m) for m in motifs]
    sent = _after(argv, "--thresh")
    assert sent == ([] if thresh is None else [str(thresh)])
    assert [float(t) for t in sent] == ([] if thresh is None else [thresh])
    assert ("--qvalue" in argv) is (threshold_on == "qvalue")
    assert ("--pvalue" in argv) is (threshold_on == "pvalue")
    assert _after(argv, "--order") == ([] if order is None else [str(order)])
    assert _after(argv, "--seed") == ([] if seed is None else [str(seed)])
    tail = extra or []
    assert argv[len(argv) - len(tail) :] == tail
    size = [1, 1 if text else 2, 2, 0 if control is None else 2, 2 * len(motifs)]
    size += [0 if thresh is None else 2, 0 if threshold_on == "evalue" else 1]
    size += [0 if order is None else 2, 0 if seed is None else 2, len(tail)]
    assert len(argv) == sum(size), f"unaccounted arguments in {argv}"


# SEA writes no carriage returns, and run_sea reads its output in text mode,
# which folds them into newlines: outside what is claimed here.
_SEA_BYTES = st.binary(max_size=60).map(lambda b: b.replace(b"\r", b""))


@PROPS
@given(
    returncode=st.sampled_from([0, 0, 0, 1, 2, -9]),
    head=st.sampled_from([b"RANK\t", b"", b"rank\t", b"\nRANK\t"]),
    body=_SEA_BYTES,
    stderr=_SEA_BYTES,
)
def test_any_bytes_sea_prints_come_back_as_its_table_or_as_sea_error(
    tmp_path, motif_db, fake_sea, returncode, head, body, stderr
):
    """Whatever bytes SEA prints, UTF-8 or not, through a real process:
    run_sea returns iff SEA exited 0 with a table on stdout, and sea.tsv is
    then those bytes exactly; otherwise it raises SeaError -- never a decoding
    error -- quoting SEA's stderr with each byte that is not UTF-8 spelled out,
    and leaves no sea.tsv."""
    p, c = _tiny(tmp_path)
    out = Path(tempfile.mkdtemp(dir=tmp_path))
    stdout = head + body
    fake_sea.stdout, fake_sea.stderr, fake_sea.returncode = stdout, stderr, returncode
    kw = {"control": c, "meme_bin": fake_sea.bin_dir}
    # By stdout, not head: an empty head before a body that starts RANK\t is
    # a table too.
    if returncode == 0 and stdout.startswith(b"RANK\t"):
        assert run_sea(p, motif_db, out, **kw).read_bytes() == stdout
        return
    with pytest.raises(SeaError) as e:
        run_sea(p, motif_db, out, **kw)
    quoted = stderr.decode("utf-8", "backslashreplace").strip()[-2000:]
    assert str(e.value).endswith(f"  stderr: {quoted}")
    assert not (out / "sea.tsv").exists()


# --------------------------------------------------------------------------
# Real execution
# --------------------------------------------------------------------------


@requires_enrichment
@pytest.mark.meme
def test_sea_finds_the_planted_motif_enriched_and_the_decoy_not(
    tmp_path, primary_fasta, control_fasta, enrichment_db
):
    # thresh=100 (an E-value) so that the decoy is REPORTED: at a strict
    # threshold its absence would be read here as "not significant" whether or
    # not it had been tested at all.
    tsv = run_sea(
        primary_fasta,
        enrichment_db,
        tmp_path / "sea",
        control=control_fasta,
        thresh=100,
    )
    assert tsv == tmp_path / "sea" / "sea.tsv"
    df = read_sea(tsv).set_index("ID")
    assert sorted(df.index) == ["DECOY1", "PLANTED1"]

    planted, decoy = df.loc["PLANTED1"], df.loc["DECOY1"]
    assert planted["RANK"] == 1
    assert planted["PVALUE"] < 1e-20
    assert planted["EVALUE"] < 1e-20
    assert planted["QVALUE"] < 1e-20
    assert planted["TP%"] > 70 and planted["FP%"] < 5

    assert decoy["PVALUE"] > 0.05
    assert decoy["QVALUE"] > 0.05
    assert decoy["EVALUE"] > 0.05
    # E-value = p-value x number of motifs (2). Distinguishes the two columns on
    # real output, not only on the fixture above.
    assert decoy["EVALUE"] == pytest.approx(2 * decoy["PVALUE"], rel=0.02)


@requires_enrichment
@pytest.mark.meme
def test_the_control_set_reaches_sea(
    tmp_path, primary_fasta, control_fasta, planted_control_fasta, enrichment_db
):
    """Against a control carrying the same motif, it is not enriched.

    If `control` were dropped SEA would shuffle the primary sequences instead,
    and the motif would come back at p ~ 1e-79 in BOTH runs.
    """
    same = run_sea(
        primary_fasta,
        enrichment_db,
        tmp_path / "same",
        control=planted_control_fasta,
        thresh=100,
    )
    p_same = read_sea(same).set_index("ID").loc["PLANTED1", "PVALUE"]
    assert p_same > 1e-3, f"motif present in both sets came back enriched: {p_same}"

    clean = run_sea(
        primary_fasta, enrichment_db, tmp_path / "clean", control=control_fasta
    )
    assert read_sea(clean).set_index("ID").loc["PLANTED1", "PVALUE"] < 1e-20


@requires_enrichment
@pytest.mark.meme
def test_sea_without_a_control_shuffles_the_primary_under_the_given_seed(
    tmp_path, primary_fasta, enrichment_db
):
    def run(name, seed):
        tsv = run_sea(
            primary_fasta, enrichment_db, tmp_path / name, seed=seed, thresh=100
        )
        return read_sea(tsv).set_index("ID")

    df = run("a", 1)
    assert df.loc["PLANTED1", "QVALUE"] < 1e-20
    assert df.loc["DECOY1", "QVALUE"] > 0.05
    # The shuffle differs by seed and the p-value with it (3.69e-75 vs 4.85e-81
    # on 5.5.9), so a dropped `seed` shows as two seeds agreeing.
    p1, p1_again, p2 = (
        df.loc["PLANTED1", "PVALUE"],
        run("b", 1).loc["PLANTED1", "PVALUE"],
        run("c", 2).loc["PLANTED1", "PVALUE"],
    )
    assert p1 == p1_again
    assert p1 != p2


@requires_enrichment
@pytest.mark.meme
def test_the_threshold_and_its_statistic_reach_sea(
    tmp_path, primary_fasta, control_fasta, enrichment_db
):
    """The decoy has p ~ 0.99 and E ~ 1.98, so a threshold of 1.0 admits it as a
    p-value and omits it as an E-value. One value, two outcomes: that separates
    "thresh was passed" from "threshold_on was passed"."""

    def ids(name, **kw):
        tsv = run_sea(
            primary_fasta, enrichment_db, tmp_path / name, control=control_fasta, **kw
        )
        return sorted(read_sea(tsv)["ID"])

    assert ids("default") == ["DECOY1", "PLANTED1"]  # SEA's default: E <= 10
    assert ids("as_evalue", thresh=1.0) == ["PLANTED1"]
    assert ids("as_pvalue", thresh=1.0, threshold_on="pvalue") == ["DECOY1", "PLANTED1"]
    assert ids("none_pass", thresh=1e-300) == []


@requires_enrichment
@pytest.mark.meme
def test_sea_accepts_every_option_run_sea_sends(
    tmp_path, monkeypatch, primary_fasta, motif_db, enrichment_db
):
    """The options and motif files test_every_option_reaches_the_command_line
    pins, sent to SEA -- with `--text` where that test has `--oc`, because the
    bioconda build fails `--oc` (module docstring); `--oc` reaches the binary in
    test_oc_mode_agrees_with_text_mode_or_fails_out_loud. SEA exits 1 on a flag
    it does not know, so a misspelt `--order` -- which no other test here sends
    to the real binary -- fails here instead of being pinned as correct."""
    sent = []

    def run_and_record(cmd, **kwargs):
        sent.append(cmd[1:])  # all but the executable's path
        return _REAL_RUN(cmd, **kwargs)

    monkeypatch.setattr("memewrap.sea.subprocess.run", run_and_record)
    tsv = run_sea(
        primary_fasta, [motif_db, enrichment_db], tmp_path / "every", **EVERY_OPTION
    )

    assert sent == [
        [
            *("--text", "--p", str(primary_fasta)),
            *("--m", str(motif_db), "--m", str(enrichment_db)),
            *("--thresh", "0.05", "--qvalue", "--order", "1", "--seed", "7"),
            *("--noseqs", "--verbosity", "1"),
        ]
    ]
    df = read_sea(tsv)
    # Each file's PLANTED1 is reported, so SEA read both; q <= 0.05 omits the
    # decoy (q ~ 0.99).
    assert sorted(df["DB"]) == sorted([str(motif_db), str(enrichment_db)])
    assert list(df["ID"]) == ["PLANTED1", "PLANTED1"]


@requires_enrichment
@pytest.mark.meme
def test_a_motif_path_that_is_not_utf8_reaches_sea_and_its_table_comes_back(
    tmp_path, primary_fasta, control_fasta, enrichment_db
):
    """The mocked replies above, checked against the binary: SEA echoes the
    motif path into stderr and into the table's DB column as the bytes it was
    given. The run succeeds, so run_sea returns its table."""
    good = run_sea(primary_fasta, enrichment_db, tmp_path / "a", control=control_fasta)
    assert good.read_bytes().startswith(b"RANK\t")  # positive control

    db = tmp_path / os.fsdecode(b"lat\xb5") / "db.meme"
    db.parent.mkdir()
    db.write_bytes(enrichment_db.read_bytes())
    tsv = run_sea(primary_fasta, db, tmp_path / "b", control=control_fasta)
    rows = tsv.read_bytes().splitlines()
    assert rows[0] == good.read_bytes().splitlines()[0]
    assert rows[1].split(b"\t")[1:3] == [os.fsencode(db), b"PLANTED1"]


@requires_enrichment
@pytest.mark.meme
def test_sea_ignores_stray_positional_arguments(
    tmp_path, primary_fasta, control_fasta, enrichment_db
):
    """Why run_sea refuses `extra` as one string: what `list(extra)` made of
    one reaches SEA as single characters, which it accepts and ignores. If this
    starts failing, SEA has begun to reject them, and the refusal is merely
    early rather than the only thing standing between a typo and a result."""
    plain = run_sea(primary_fasta, enrichment_db, tmp_path / "a", control=control_fasta)
    stray = run_sea(
        primary_fasta,
        enrichment_db,
        tmp_path / "b",
        control=control_fasta,
        extra=list("--noseqs"),
    )
    # Same table; only the provenance line (the command) differs.
    rows = [t.read_text().split("\n\n#")[0] for t in (plain, stray)]
    assert rows[0] == rows[1] and rows[0].count("\n") == 2


@requires_enrichment
@pytest.mark.meme
def test_a_sea_failure_carries_its_stderr_and_leaves_no_table(
    tmp_path, primary_fasta, control_fasta, enrichment_db
):
    out = tmp_path / "out"
    good = run_sea(primary_fasta, enrichment_db, out, control=control_fasta)
    assert good.is_file()  # positive control, and the stale table for below

    # A FASTA is not a motif file.
    with pytest.raises(SeaError) as e:
        run_sea(primary_fasta, primary_fasta, out, control=control_fasta)
    msg = str(e.value)
    assert "sea exited" in msg and "command:" in msg
    assert "motif" in msg.split("stderr:")[1].lower(), "SEA's own complaint is absent"
    assert not good.exists(), (
        "the earlier run's sea.tsv survived a failed run in the same directory"
    )


@requires_enrichment
@pytest.mark.meme
def test_a_zero_exit_without_a_table_leaves_no_sea_tsv(
    tmp_path, primary_fasta, control_fasta, enrichment_db
):
    """The fake's `--version` reply, checked against the binary: SEA exits 0
    having printed its version and no table. That is SeaError, and the version
    string is not left behind as sea.tsv."""
    out = tmp_path / "out"
    good = run_sea(primary_fasta, enrichment_db, out, control=control_fasta)
    assert good.is_file()  # positive control, and the stale table for below

    with pytest.raises(SeaError) as e:
        run_sea(
            primary_fasta,
            enrichment_db,
            out,
            control=control_fasta,
            extra=["--version"],
        )
    assert str(e.value).startswith(
        f"sea exited 0 but produced no results table at {good}\n"
    )
    assert not good.exists(), f"a run that raised left sea.tsv: {good.read_text()!r}"


# SEA's message when its HTML template has no data section, as the bioconda
# 5.5.9 build `pl5321he99cc7f_1` ships it.
BROKEN_TEMPLATE = "Template does not contain data section"


@requires_enrichment
@pytest.mark.meme
def test_oc_mode_agrees_with_text_mode_or_fails_out_loud(
    tmp_path, primary_fasta, control_fasta, enrichment_db
):
    """`text=False` on an intact install yields the same table plus the side
    outputs. On an install with the broken template `sea --oc` exits 1 and
    leaves a header-only sea.tsv; what must hold there is that the caller gets
    SeaError with SEA's message, not that file."""
    text = read_sea(
        run_sea(primary_fasta, enrichment_db, tmp_path / "t", control=control_fasta)
    )
    try:
        tsv = run_sea(
            primary_fasta,
            enrichment_db,
            tmp_path / "oc",
            control=control_fasta,
            text=False,
        )
    except SeaError as e:
        assert BROKEN_TEMPLATE in str(e), f"sea --oc failed for another reason: {e}"
        # Said out loud so the run's summary shows WHICH branch was exercised.
        warnings.warn(
            "this MEME install's sea --oc is broken (HTML template); the "
            "text=False success path was NOT exercised",
            stacklevel=1,
        )
        return
    oc = read_sea(tsv)
    assert list(oc["ID"]) == list(text["ID"]) == ["PLANTED1", "DECOY1"]
    assert list(oc["QVALUE"]) == list(text["QVALUE"])
    # sequences.tsv, not sites.tsv: SEA 5.4.1 does not write the latter.
    assert (tmp_path / "oc" / "sequences.tsv").is_file()


def test_a_missing_sea_binary_is_a_setup_error_and_writes_nothing(
    tmp_path, monkeypatch, motif_db
):
    p, c = _tiny(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("MEME_BIN", raising=False)
    with pytest.raises(MemeToolNotFound, match="'sea'"):
        run_sea(p, motif_db, tmp_path / "o", control=c)
    assert not (tmp_path / "o" / "sea.tsv").exists()


@requires_enrichment
@pytest.mark.meme
def test_a_failed_oc_run_leaves_no_header_only_table(
    tmp_path, primary_fasta, control_fasta, enrichment_db
):
    """The bioconda 5.5.9 build's `sea --oc` writes a header-only sea.tsv, then
    exits 1 on its HTML template. That file reads as "nothing enriched", so a
    run that raises must not leave it. On an intact install the run succeeds
    and the table is SEA's, which is checked instead."""
    out = tmp_path / "oc"
    good = run_sea(primary_fasta, enrichment_db, out, control=control_fasta)
    # Positive control. SEA's default threshold (E <= 10) reports the decoy too.
    assert read_sea(good)["ID"].tolist() == ["PLANTED1", "DECOY1"]

    try:
        tsv = run_sea(
            primary_fasta, enrichment_db, out, control=control_fasta, text=False
        )
    except SeaError as e:
        assert BROKEN_TEMPLATE in str(e), f"sea --oc failed for another reason: {e}"
        assert not good.exists(), f"a run that raised left {good.read_text()!r}"
        return
    assert read_sea(tsv)["ID"].tolist() == ["PLANTED1", "DECOY1"]


@requires_enrichment
@pytest.mark.meme
def test_a_control_whose_relative_name_starts_with_a_dash_reaches_sea(
    tmp_path, monkeypatch, primary_fasta, control_fasta, enrichment_db
):
    """SEA passes the control on to fasta-get-markov, which on 5.5.9 rejects a
    bare `-c.fa` as "unrecognized option" and SEA exits 1. The same file under a
    plain name is the positive control."""
    monkeypatch.chdir(tmp_path)
    Path("c.fa").write_bytes(control_fasta.read_bytes())
    Path("-c.fa").write_bytes(control_fasta.read_bytes())

    plain = run_sea(primary_fasta, enrichment_db, "plain", control=Path("c.fa"))
    dash = run_sea(primary_fasta, enrichment_db, "dash", control=Path("-c.fa"))
    assert dash == Path("dash/sea.tsv")
    p_plain, p_dash = (
        read_sea(t).set_index("ID").loc["PLANTED1", "PVALUE"] for t in (plain, dash)
    )
    assert p_plain < 1e-20
    assert p_dash == p_plain
