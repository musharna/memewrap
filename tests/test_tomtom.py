"""Guards for the TOMTOM wrapper and the match-count statistic."""

from __future__ import annotations

import random
import subprocess
import sys
from dataclasses import dataclass, field
import os
from pathlib import Path

import pandas as pd
import pytest

from conftest import requires_meme
from memewrap.tomtom import _default_outdir
from memewrap.tomtom import TomtomError, match_count, read_tomtom, run_tomtom
from memewrap.tools import MemeToolNotFound, find_tool

TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)


def _tt_row(q, t, q_value):
    return f"{q}\t{t}\t0\t1e-06\t1e-04\t{q_value}\t8\tTGTCTCTC\tTGTCTCTC\t+\n"


# OTHER1 (AAAACCCC): a motif unrelated to conftest's PLANTED1.
REAL_OTHER_MEME = (
    "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
    "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
    "MOTIF OTHER1 other\n"
    "letter-probability matrix: alength= 4 w= 8 nsites= 100 E= 1e-30\n"
    + "\n".join(
        " ".join("0.997" if b == base else "0.001" for b in "ACGT")
        for base in "AAAACCCC"
    )
    + "\n"
)


# What TOMTOM 5.5.9 (bioconda) wrote to <oc>/tomtom.tsv for the command in each
# trailer. planted.meme is conftest's `motif_db` (PLANTED1, TGTCTCTC); other.meme
# holds OTHER1 (AAAACCCC); two.meme holds PLANTED1 and DECOY1 (GATTACAG). TT_HEADER
# above is TOMTOM's header byte for byte.
def _tt_trailer(command: str) -> str:
    return (
        "\n"
        "# Tomtom (Motif Comparison Tool): Version 5.5.9 compiled on May 27 2026 at 12:41:21\n"
        "# The format of this file is described at https://meme-suite.org/meme/doc/tomtom-output-format.html.\n"
        f"# tomtom {command}\n"
    )


# A query motif matching a target set that holds it twice, plus DECOY1: six rows,
# two query motifs, each matching PLANTED1 twice or once.
REAL_TT_MULTI_ROWS = (
    TT_HEADER
    + "PLANTED1\tPLANTED1\t0\t2.96784e-05\t8.90353e-05\t8.90353e-05\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
    + "PLANTED1\tPLANTED1\t0\t2.96784e-05\t8.90353e-05\t8.90353e-05\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
    + "PLANTED1\tDECOY1\t1\t0.964507\t2.89352\t0.999992\t7\tTGTCTCTC\tCTGTAATC\t-\n"
    + "DECOY1\tDECOY1\t0\t3.50745e-05\t0.000105223\t0.000210447\t8\tGATTACAG\tGATTACAG\t+\n"
    + "DECOY1\tPLANTED1\t1\t0.972272\t2.91682\t0.999995\t7\tGATTACAG\tGAGAGACA\t-\n"
    + "DECOY1\tPLANTED1\t1\t0.972272\t2.91682\t0.999995\t7\tGATTACAG\tGAGAGACA\t-\n"
)
REAL_TT_MULTI_TSV = REAL_TT_MULTI_ROWS + _tt_trailer(
    "-oc multi -no-ssc -thresh 1.0 -dist ed -min-overlap 4 two.meme planted.meme two.meme"
)
# planted.meme against itself: the one self-match.
REAL_TT_SELF_ROWS = (
    TT_HEADER
    + "PLANTED1\tPLANTED1\t0\t3.05173e-05\t3.05173e-05\t6.10347e-05\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
)
REAL_TT_SELF_TSV = REAL_TT_SELF_ROWS + _tt_trailer(
    "-oc self -thresh 0.5 -dist ed -min-overlap 4 planted.meme planted.meme"
)
# planted.meme against other.meme: TOMTOM reports the comparison, at q ~ 1.
REAL_TT_UNRELATED_ROWS = (
    TT_HEADER
    + "PLANTED1\tOTHER1\t0\t0.964685\t0.964685\t0.999992\t8\tTGTCTCTC\tGGGGTTTT\t-\n"
)
REAL_TT_UNRELATED_TSV = REAL_TT_UNRELATED_ROWS + _tt_trailer(
    "-oc none -no-ssc -thresh 1.0 -dist ed -min-overlap 4 planted.meme other.meme"
)
# planted.meme against itself under a -thresh nothing passes: the header, then
# the trailer. No row.
REAL_TT_EMPTY_TSV = TT_HEADER + _tt_trailer(
    "-oc strict -no-ssc -thresh 1e-9 -dist ed -min-overlap 4 planted.meme planted.meme"
)


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def test_the_trailing_comment_block_is_dropped(tmp_path):
    """TOMTOM appends free-text provenance after a blank line. Read naively, the
    blank line becomes a row of NaNs and the file has one phantom motif."""
    p = tmp_path / "tomtom.tsv"
    p.write_text(
        TT_HEADER
        + _tt_row("M1", "T1", 0.01)
        + "\n"
        + "# Tomtom (Motif Comparison Tool): Version 5.5.9\n"
        + "# Command line: tomtom -oc out query.meme target.meme\n"
    )
    df = read_tomtom(p)
    assert len(df) == 1
    assert df.iloc[0]["Query_ID"] == "M1"


def test_tomtoms_no_match_table_reads_as_no_rows_under_its_columns(tmp_path):
    p = tmp_path / "tomtom.tsv"
    p.write_text(REAL_TT_EMPTY_TSV)
    df = read_tomtom(p)
    assert df.empty
    assert list(df.columns) == TT_HEADER.rstrip("\n").split("\t")


def test_tomtoms_real_table_reads_whole_with_numeric_columns(tmp_path):
    """Every row and value of a real tomtom.tsv, numeric columns as numbers --
    match_count compares q-value against a float, so a q-value read as text
    would raise, or worse, compare as text."""
    p = tmp_path / "tomtom.tsv"
    p.write_text(REAL_TT_MULTI_TSV)
    expected = pd.DataFrame(
        {
            "Query_ID": ["PLANTED1"] * 3 + ["DECOY1"] * 3,
            "Target_ID": [
                "PLANTED1",
                "PLANTED1",
                "DECOY1",
                "DECOY1",
                "PLANTED1",
                "PLANTED1",
            ],
            "Optimal_offset": [0, 0, 1, 0, 1, 1],
            "p-value": [
                2.96784e-05,
                2.96784e-05,
                0.964507,
                3.50745e-05,
                0.972272,
                0.972272,
            ],
            "E-value": [
                8.90353e-05,
                8.90353e-05,
                2.89352,
                0.000105223,
                2.91682,
                2.91682,
            ],
            "q-value": [
                8.90353e-05,
                8.90353e-05,
                0.999992,
                0.000210447,
                0.999995,
                0.999995,
            ],
            "Overlap": [8, 8, 7, 8, 7, 7],
            "Query_consensus": ["TGTCTCTC"] * 3 + ["GATTACAG"] * 3,
            "Target_consensus": [
                "TGTCTCTC",
                "TGTCTCTC",
                "CTGTAATC",
                "GATTACAG",
                "GAGAGACA",
                "GAGAGACA",
            ],
            "Orientation": ["+", "+", "-", "+", "-", "-"],
        }
    )
    pd.testing.assert_frame_equal(read_tomtom(p), expected)


# --------------------------------------------------------------------------
# Real execution
# --------------------------------------------------------------------------


@requires_meme
@pytest.mark.meme
def test_a_motif_matches_ITSELF(tmp_path, motif_db):
    """The positive control for the whole comparison path: a motif compared
    against itself must match. If this fails nothing else about match_count
    means anything, because zero is also what a broken invocation returns."""
    assert match_count(motif_db, motif_db, q_thresh=0.5, outdir=tmp_path / "self") == 1


@requires_meme
@pytest.mark.meme
def test_an_unrelated_motif_does_NOT_match(tmp_path, motif_db):
    """The negative half. Without it, match_count could return 1 unconditionally
    -- or the q-value filter could be inert -- and the self-match test above
    would still pass."""
    other = tmp_path / "other.meme"
    other.write_text(REAL_OTHER_MEME)
    n = match_count(motif_db, other, q_thresh=0.001, outdir=tmp_path / "cross")
    assert n == 0, f"an unrelated motif matched at q<0.001 ({n} matches)"


@requires_meme
@pytest.mark.meme
def test_the_default_outdir_does_not_collide_across_targets(tmp_path, motif_db):
    """A permutation test runs one query against many targets. Keying the output
    directory on the query alone -- which the source's comment records as an
    already-fixed bug -- has every null run overwrite the observed run's detail.
    The COUNT stays right, so nothing fails; the evidence on disk is just wrong.
    """
    a = tmp_path / "targ_a"
    b = tmp_path / "targ_b"
    a.mkdir()
    b.mkdir()
    (a / "streme.txt").write_bytes(motif_db.read_bytes())
    (b / "streme.txt").write_bytes(motif_db.read_bytes())
    query = tmp_path / "query.meme"
    query.write_bytes(motif_db.read_bytes())

    match_count(query, a / "streme.txt", q_thresh=0.5)
    match_count(query, b / "streme.txt", q_thresh=0.5)

    outs = {_default_outdir(query, d / "streme.txt") for d in (a, b)}
    assert len(outs) == 2
    assert all((o / "tomtom.tsv").is_file() for o in outs)


@requires_meme
@pytest.mark.meme
def test_the_q_threshold_is_applied_HERE_not_only_by_tomtom(tmp_path, motif_db):
    """The filter must be able to remove something.

    The source passed q_thresh as TOMTOM's own -thresh and then re-filtered at
    the same value, so the second filter could never drop a row -- mutation
    testing confirmed deleting it changed no result. This asserts the
    python-side filter is load-bearing: the self-match sits at q ~ 6.1e-05,
    TOMTOM reports it under the permissive default, and a stricter q_thresh
    must still exclude it.
    """
    permissive = match_count(
        motif_db, motif_db, q_thresh=0.5, outdir=tmp_path / "loose"
    )
    assert permissive == 1, "precondition: the match is reported at all"

    strict = match_count(motif_db, motif_db, q_thresh=1e-9, outdir=tmp_path / "strict")
    assert strict == 0, (
        "a q_thresh far below the observed q-value did not exclude the match; "
        "the python-side filter is inert"
    )


@requires_meme
@pytest.mark.meme
def test_the_written_tsv_keeps_matches_beyond_the_q_threshold(tmp_path, motif_db):
    """The point of running TOMTOM permissively: the detail file stays complete,
    so a stricter threshold can be applied later without re-running."""
    match_count(motif_db, motif_db, q_thresh=1e-9, outdir=tmp_path / "kept")
    df = read_tomtom(tmp_path / "kept" / "tomtom.tsv")
    assert len(df) == 1, (
        "the match was excluded from the file as well as the count; "
        "re-thresholding would require re-running every comparison"
    )


# --------------------------------------------------------------------------
# run_tomtom -- TOMTOM mocked at subprocess.run
# --------------------------------------------------------------------------
#
# The real-execution tests skip where MEME is absent -- the nightly mutation job
# included, where 65 of run_tomtom's 78 mutants survived (issue #15). These pin
# what the WRAPPER decides: the exact argv, the returned path, and each error,
# whole. The tables replayed are TOMTOM 5.5.9's own (above), and
# test_tomtom_receives_the_command_line_the_mocked_tests_pin shows the real
# binary accepting the argv pinned here and failing as the failure fixture says.

_REAL_RUN = subprocess.run

# The stand-in for TOMTOM: prints the stderr it is handed, exits with the status
# it is handed. TOMTOM prints nothing to stdout with -oc.
_STUB = "import sys; sys.stderr.write(sys.argv[1]); sys.exit(int(sys.argv[2]))"


def _tt_fail_stderr(query: str) -> str:
    """TOMTOM 5.5.9's stderr, exit 1, for `tomtom -oc fail -thresh 0.5 -dist ed
    -min-overlap 4 <query> planted.meme` with a FASTA file as <query>."""
    return (
        "There were no convincing matches to any MEME Suite motif format.\n"
        f"Warning: Motif file '{query}' contains no valid motifs.\n"
        f"Warning: Motif file '{query}' contains no loadable motifs.\n"
        "FATAL: The query motif you specified was not valid.\n"
    )


TT_FATAL = "FATAL: The query motif you specified was not valid."
# 2001 characters once stripped. A TomtomError carries the LAST 2000 -- the end
# is where TOMTOM says what went wrong -- so of these only the leading "#" goes.
LONG_STDERR = "\n#" + "." * (1999 - len(TT_FATAL)) + "\n" + TT_FATAL + "\n"
STDERR_TAIL = LONG_STDERR.strip()[1:]
assert len(LONG_STDERR.strip()) == 2001 and len(STDERR_TAIL) == 2000


@dataclass
class FakeTomtom:
    """`subprocess.run` for run_tomtom: records each argv and answers as TOMTOM
    would, writing `table` to <-oc>/tomtom.tsv (nothing if it is None).

    The call's own keyword arguments go to the REAL subprocess.run, around a
    stub process, so capture_output=, text= and check= keep their real meaning:
    drop one and the wrapper gets None, bytes or a CalledProcessError, exactly
    as it would from TOMTOM.
    """

    exe: Path
    table: str | None = REAL_TT_SELF_TSV
    stderr: str = ""
    returncode: int = 0
    argvs: list[list[str]] = field(default_factory=list)

    def run(self, cmd, **kwargs):
        argv = list(cmd)
        self.argvs.append(argv)
        if self.table is not None and "-oc" in argv:
            oc = Path(argv[argv.index("-oc") + 1])
            # TOMTOM makes the -oc directory but not its parents: given a
            # missing parent it exits 1, "Unable to create output directory".
            oc.mkdir(exist_ok=True)
            (oc / "tomtom.tsv").write_text(self.table)
        stub = [sys.executable, "-I", "-S", "-c", _STUB, self.stderr]
        return _REAL_RUN([*stub, str(self.returncode)], **kwargs)


@pytest.fixture
def fake_tomtom(tmp_path, monkeypatch):
    bindir = tmp_path / "meme_bin"
    bindir.mkdir()
    exe = bindir / "tomtom"
    # An executable file, so the real find_tool resolves it through meme_bin=.
    # It exits 99 if anything ever runs it: a patch that did not bind fails loud.
    exe.write_text(
        "#!/bin/sh\necho 'stub tomtom ran: subprocess.run is not patched' >&2\nexit 99\n"
    )
    exe.chmod(0o755)
    # Nothing else to find: meme_bin= is the only way to this tomtom.
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty_PATH"))
    fake = FakeTomtom(exe)
    monkeypatch.setattr("memewrap.tomtom.subprocess.run", fake.run)
    return fake


def _motif_files(tmp_path, *names):
    """Motif files. They have to exist; nothing reads them."""
    paths = []
    for name in names:
        p = tmp_path / name
        p.write_text("MEME version 4\n")
        paths.append(p)
    return paths


def test_the_default_run_sends_tomtoms_defaults_and_returns_its_table(
    tmp_path, fake_tomtom
):
    q, t = _motif_files(tmp_path, "query.meme", "target.meme")
    bindir = fake_tomtom.exe.parent
    # Two missing levels above -oc: TOMTOM would not make them.
    out = tmp_path / "new" / "nested" / "out"

    tsv = run_tomtom(q, t, out, meme_bin=bindir)
    assert tsv == out / "tomtom.tsv"
    assert tsv.read_text() == REAL_TT_SELF_TSV
    argv = [
        *(str(fake_tomtom.exe), "-oc", str(out), "-thresh", "0.5"),
        *("-dist", "ed", "-min-overlap", "4", str(q), str(t)),
    ]
    assert fake_tomtom.argvs == [argv]

    # A permutation test reruns into the directory the first run made, and
    # passes plain strings.
    assert run_tomtom(str(q), str(t), str(out), meme_bin=str(bindir)) == tsv
    assert fake_tomtom.argvs == [argv, argv]


def test_every_option_and_every_target_reach_tomtom(tmp_path, fake_tomtom):
    q, t1, t2 = _motif_files(tmp_path, "query.meme", "t1.meme", "t2.meme")
    out = tmp_path / "out"
    fake_tomtom.table = REAL_TT_MULTI_TSV
    tsv = run_tomtom(
        q,
        [t1, str(t2)],
        out,
        thresh=1.0,
        dist="pearson",
        min_overlap=5,
        no_ssc=True,
        meme_bin=fake_tomtom.exe.parent,
    )
    assert tsv == out / "tomtom.tsv"
    assert tsv.read_text() == REAL_TT_MULTI_TSV
    assert fake_tomtom.argvs == [
        [
            *(str(fake_tomtom.exe), "-oc", str(out), "-no-ssc", "-thresh", "1.0"),
            *("-dist", "pearson", "-min-overlap", "5", str(q), str(t1), str(t2)),
        ]
    ]


@pytest.mark.parametrize("long", [False, True], ids=["real_stderr", "long_stderr"])
def test_a_failed_run_raises_TomtomError_with_the_command_and_stderr(
    tmp_path, fake_tomtom, long
):
    q, t = _motif_files(tmp_path, "query.meme", "target.meme")
    bindir = fake_tomtom.exe.parent
    out = tmp_path / "out"
    stderr = LONG_STDERR if long else _tt_fail_stderr(str(q))
    carried = STDERR_TAIL if long else _tt_fail_stderr(str(q)).strip()
    fake_tomtom.table, fake_tomtom.returncode, fake_tomtom.stderr = None, 1, stderr

    with pytest.raises(TomtomError) as e:
        run_tomtom(q, t, out, meme_bin=bindir)
    cmd = " ".join(fake_tomtom.argvs[-1])
    assert str(e.value) == f"tomtom exited 1\n  command: {cmd}\n  stderr: {carried}"

    # The same call, once TOMTOM succeeds, returns its table.
    fake_tomtom.table, fake_tomtom.returncode, fake_tomtom.stderr = (
        REAL_TT_SELF_TSV,
        0,
        "",
    )
    assert run_tomtom(q, t, out, meme_bin=bindir).read_text() == REAL_TT_SELF_TSV


def test_a_zero_exit_without_a_table_is_an_error(tmp_path, fake_tomtom):
    q, t = _motif_files(tmp_path, "query.meme", "target.meme")
    bindir = fake_tomtom.exe.parent
    out = tmp_path / "out"
    fake_tomtom.table = None
    with pytest.raises(TomtomError) as e:
        run_tomtom(q, t, out, meme_bin=bindir)
    assert str(e.value) == (
        f"tomtom exited 0 but wrote no tomtom.tsv in {out}\n"
        f"  command: {' '.join(fake_tomtom.argvs[-1])}\n  stderr: "
    )

    fake_tomtom.table = REAL_TT_SELF_TSV
    assert run_tomtom(q, t, out, meme_bin=bindir) == out / "tomtom.tsv"


def test_a_run_that_raises_leaves_no_table_in_outdir(tmp_path, fake_tomtom):
    """Between two good runs into one outdir, as a permutation test reruns. An
    earlier run's tomtom.tsv left there after a failure reads as this run's
    matches -- and it would answer run_tomtom's own "wrote no tomtom.tsv" check
    for a run that wrote none."""
    q, t = _motif_files(tmp_path, "query.meme", "target.meme")
    bindir = fake_tomtom.exe.parent
    out = tmp_path / "out"
    assert run_tomtom(q, t, out, meme_bin=bindir).read_text() == REAL_TT_SELF_TSV

    fake_tomtom.table, fake_tomtom.returncode = None, 1
    fake_tomtom.stderr = _tt_fail_stderr(str(q))
    with pytest.raises(TomtomError, match=r"^tomtom exited 1\n"):
        run_tomtom(q, t, out, meme_bin=bindir)
    assert sorted(p.name for p in out.iterdir()) == []

    # A good run puts a table back; then one that exits 0 and writes none.
    fake_tomtom.table, fake_tomtom.returncode, fake_tomtom.stderr = (
        REAL_TT_MULTI_TSV,
        0,
        "",
    )
    assert run_tomtom(q, t, out, meme_bin=bindir).read_text() == REAL_TT_MULTI_TSV
    fake_tomtom.table = None
    with pytest.raises(TomtomError) as e:
        run_tomtom(q, t, out, meme_bin=bindir)
    assert str(e.value) == (
        f"tomtom exited 0 but wrote no tomtom.tsv in {out}\n"
        f"  command: {' '.join(fake_tomtom.argvs[-1])}\n  stderr: "
    )
    assert sorted(p.name for p in out.iterdir()) == []


def test_missing_inputs_are_refused_before_tomtom_is_looked_up(tmp_path, fake_tomtom):
    """No meme_bin= and an empty PATH: had any refusal waited for find_tool, it
    would be MemeToolNotFound. Nothing is created and nothing is run."""
    q, t = _motif_files(tmp_path, "query.meme", "target.meme")
    absent = tmp_path / "absent.meme"
    out = tmp_path / "out"

    with pytest.raises(FileNotFoundError) as e:
        run_tomtom(absent, t, out)
    assert str(e.value) == f"query motif file does not exist: {absent}"
    with pytest.raises(FileNotFoundError) as e:
        run_tomtom(q, [t, absent], out)
    assert str(e.value) == f"target motif file does not exist: {absent}"
    with pytest.raises(ValueError) as e:
        run_tomtom(q, [], out)
    assert str(e.value) == "no target motif files given"
    assert fake_tomtom.argvs == []
    assert not out.exists()

    assert run_tomtom(q, [t], out, meme_bin=fake_tomtom.exe.parent) == (
        out / "tomtom.tsv"
    )


def test_meme_bin_decides_which_tomtom_runs(tmp_path, fake_tomtom):
    q, t = _motif_files(tmp_path, "query.meme", "target.meme")
    with pytest.raises(MemeToolNotFound):
        run_tomtom(q, t, tmp_path / "out")
    assert fake_tomtom.argvs == []

    run_tomtom(q, t, tmp_path / "out", meme_bin=fake_tomtom.exe.parent)
    assert [argv[0] for argv in fake_tomtom.argvs] == [str(fake_tomtom.exe)]


@requires_meme
@pytest.mark.meme
def test_tomtom_receives_the_command_line_the_mocked_tests_pin(
    tmp_path, monkeypatch, motif_db
):
    """The argv shapes the mocked run_tomtom tests assert, each handed to the REAL
    tomtom, recorded on the way through and asserted, so the pinned command is
    shown to be one TOMTOM accepts and answers as the fixtures say."""
    argvs = []

    def run_and_record(cmd, **kwargs):
        argvs.append(list(cmd))
        return _REAL_RUN(cmd, **kwargs)

    monkeypatch.setattr("memewrap.tomtom.subprocess.run", run_and_record)
    exe = str(find_tool("tomtom"))

    # Defaults, into an -oc whose parents do not exist yet.
    out = tmp_path / "new" / "self"
    tsv = run_tomtom(motif_db, motif_db, out)
    assert argvs == [
        [
            *(exe, "-oc", str(out), "-thresh", "0.5", "-dist", "ed"),
            *("-min-overlap", "4", str(motif_db), str(motif_db)),
        ]
    ]
    assert tsv == out / "tomtom.tsv"
    # The rows; the trailer names the build and this run's paths.
    assert tsv.read_text().split("\n# Tomtom", 1)[0] == REAL_TT_SELF_ROWS

    # Every option, and two targets.
    other = tmp_path / "other.meme"
    other.write_text(REAL_OTHER_MEME)
    tsv = run_tomtom(
        motif_db,
        [motif_db, other],
        tmp_path / "every",
        thresh=1.0,
        dist="pearson",
        min_overlap=5,
        no_ssc=True,
    )
    assert argvs[-1] == [
        *(exe, "-oc", str(tmp_path / "every"), "-no-ssc", "-thresh", "1.0"),
        *("-dist", "pearson", "-min-overlap", "5", str(motif_db)),
        *(str(motif_db), str(other)),
    ]
    assert sorted(read_tomtom(tsv)["Target_ID"]) == ["OTHER1", "PLANTED1"]

    # The failure the mocked tests replay: a FASTA as the query.
    fa = tmp_path / "two.fa"
    fa.write_text(">s1\nACGT\n")
    with pytest.raises(TomtomError) as e:
        run_tomtom(fa, motif_db, tmp_path / "fail")
    cmd = " ".join(argvs[-1])
    stderr = _tt_fail_stderr(str(fa)).strip()
    assert str(e.value) == f"tomtom exited 1\n  command: {cmd}\n  stderr: {stderr}"

    # Into the directory of the good run above: TOMTOM itself leaves that
    # run's files there; the table is not left to read as this run's.
    with pytest.raises(TomtomError, match=r"^tomtom exited 1\n"):
        run_tomtom(fa, motif_db, out)
    assert sorted(p.name for p in out.iterdir()) == ["tomtom.html", "tomtom.xml"]


# --------------------------------------------------------------------------
# match_count -- TOMTOM mocked at subprocess.run
# --------------------------------------------------------------------------
#
# 35 of match_count's 36 mutants survived the nightly (#15): every test that
# reached past its threshold check ran the real TOMTOM, and skipped. These run
# it through FakeTomtom on TOMTOM 5.5.9's own tables, and pin the argv it
# hands run_tomtom, the outdir it picks, and the count, exactly.


def _count_argv(exe, outdir, query, target, thresh="1.0"):
    """The argv match_count has run_tomtom send: TOMTOM at `thresh`, -no-ssc."""
    return [
        *(str(exe), "-oc", str(outdir), "-no-ssc", "-thresh", thresh),
        *("-dist", "ed", "-min-overlap", "4", str(query), str(target)),
    ]


def test_the_count_is_of_distinct_query_motifs_strictly_below_q_thresh(
    tmp_path, fake_tomtom
):
    """REAL_TT_MULTI_TSV: PLANTED1 matches at q 8.90353e-05 (twice) and 0.999992;
    DECOY1 at 0.000210447 and 0.999995 (twice)."""
    q, t = _motif_files(tmp_path, "query.meme", "target.meme")
    bindir, out = fake_tomtom.exe.parent, tmp_path / "out"
    fake_tomtom.table = REAL_TT_MULTI_TSV

    def count(**kw):
        return match_count(q, t, outdir=out, meme_bin=bindir, **kw)

    assert count() == 2  # default q_thresh 0.1: three rows, two query motifs
    assert count(q_thresh=1e-4) == 1  # PLANTED1's two rows count once
    assert count(q_thresh=0.000210447) == 1  # DECOY1's q is not below itself
    assert count(q_thresh=0.00021045) == 2
    assert fake_tomtom.argvs == [_count_argv(fake_tomtom.exe, out, q, t)] * 4


def test_matches_at_or_above_q_thresh_count_zero(tmp_path, fake_tomtom):
    """The real comparison with an unrelated motif: TOMTOM reports it, at q
    0.999992. The default q_thresh (0.1) and anything up to that q exclude it;
    only a q_thresh above it counts it."""
    q, t = _motif_files(tmp_path, "query.meme", "target.meme")
    bindir, out = fake_tomtom.exe.parent, tmp_path / "out"
    fake_tomtom.table = REAL_TT_UNRELATED_TSV
    assert match_count(q, t, outdir=out, meme_bin=bindir) == 0
    assert match_count(q, t, q_thresh=0.999992, outdir=out, meme_bin=bindir) == 0
    assert match_count(q, t, q_thresh=1.0, outdir=out, meme_bin=bindir) == 1

    # And TOMTOM's no-match table, header and trailer only, is zero too.
    fake_tomtom.table = REAL_TT_EMPTY_TSV
    assert match_count(q, t, outdir=out, meme_bin=bindir) == 0
    assert match_count(q, t, q_thresh=1.0, outdir=out, meme_bin=bindir) == 0


def test_tomtom_thresh_is_what_tomtom_runs_at(tmp_path, fake_tomtom):
    q, t = _motif_files(tmp_path, "query.meme", "target.meme")
    bindir, out = fake_tomtom.exe.parent, tmp_path / "out"
    assert match_count(q, t, tomtom_thresh=0.5, outdir=out, meme_bin=bindir) == 1
    assert fake_tomtom.argvs == [_count_argv(fake_tomtom.exe, out, q, t, "0.5")]


def test_a_tomtom_threshold_below_the_q_threshold_is_refused(tmp_path, fake_tomtom):
    """Otherwise TOMTOM discards rows this function is supposed to count, and the
    returned number is a floor rather than the answer -- with nothing to
    distinguish 'no matches' from 'matches thrown away upstream'. Equal
    thresholds discard nothing the count would keep, so they run."""
    q, t = _motif_files(tmp_path, "query.meme", "target.meme")
    bindir, out = fake_tomtom.exe.parent, tmp_path / "out"
    with pytest.raises(ValueError) as e:
        match_count(q, t, q_thresh=0.5, tomtom_thresh=0.1, outdir=out, meme_bin=bindir)
    assert str(e.value) == (
        "tomtom_thresh (0.1) is below q_thresh (0.5): TOMTOM would discard "
        "matches this function is meant to count, and the count would silently "
        "be a floor rather than the answer"
    )
    assert fake_tomtom.argvs == []
    assert not out.exists()

    n = match_count(q, t, q_thresh=0.5, tomtom_thresh=0.5, outdir=out, meme_bin=bindir)
    assert n == 1
    assert fake_tomtom.argvs == [_count_argv(fake_tomtom.exe, out, q, t, "0.5")]


def test_the_default_outdir_is_beside_the_query_named_for_the_targets_dir(
    tmp_path, fake_tomtom, monkeypatch
):
    """STREME always writes `streme.txt`, so the target's DIRECTORY names the
    comparison; a target with no directory part falls back to its stem. A
    given outdir is used as given."""
    bindir = fake_tomtom.exe.parent
    (tmp_path / "q").mkdir()
    (tmp_path / "targ_a").mkdir()
    (q,) = _motif_files(tmp_path / "q", "query.meme")
    (t,) = _motif_files(tmp_path / "targ_a", "streme.txt")

    assert match_count(q, t, meme_bin=bindir) == 1
    auto = _default_outdir(q, t)
    assert fake_tomtom.argvs[-1] == _count_argv(fake_tomtom.exe, auto, q, t)
    assert (auto / "tomtom.tsv").read_text() == REAL_TT_SELF_TSV

    # A bare relative filename: its parent's name is "".
    monkeypatch.chdir(tmp_path)
    _motif_files(tmp_path, "null_7.meme")
    assert match_count(q, "null_7.meme", meme_bin=str(bindir)) == 1
    stem = _default_outdir(q, Path("null_7.meme"))
    assert fake_tomtom.argvs[-1] == _count_argv(fake_tomtom.exe, stem, q, "null_7.meme")

    given = tmp_path / "given"
    assert match_count(str(q), str(t), outdir=str(given), meme_bin=bindir) == 1
    assert fake_tomtom.argvs[-1] == _count_argv(fake_tomtom.exe, given, q, t)
    assert {p.name for p in (tmp_path / "q").iterdir()} == {
        "query.meme",
        stem.name,
        auto.name,
    }


@requires_meme
@pytest.mark.meme
def test_the_replayed_tables_are_what_real_tomtom_writes(
    tmp_path, motif_db, enrichment_db
):
    """Each table the mocked tests replay, regenerated by the real TOMTOM with
    match_count's argv (-no-ssc, -thresh 1.0) and compared row for row. The
    trailer is left out: it names the build and this run's paths."""
    other = tmp_path / "other.meme"
    other.write_text(REAL_OTHER_MEME)

    def rows(tsv):
        return tsv.read_text().split("\n# Tomtom", 1)[0]

    def run(query, targets, name, thresh=1.0):
        return run_tomtom(query, targets, tmp_path / name, thresh=thresh, no_ssc=True)

    assert rows(run(enrichment_db, [motif_db, enrichment_db], "multi")) == (
        REAL_TT_MULTI_ROWS
    )
    assert rows(run(motif_db, motif_db, "self")) == REAL_TT_SELF_ROWS
    assert rows(run(motif_db, other, "unrelated")) == REAL_TT_UNRELATED_ROWS
    assert rows(run(motif_db, motif_db, "none", thresh=1e-9)) == TT_HEADER


# --------------------------------------------------------------------------
# Motif IDs pandas would misread -- TOMTOM writes them verbatim
# --------------------------------------------------------------------------
#
# A motif ID is any non-blank token its motif file gives it. TOMTOM 5.5.9
# (bioconda) writes it to tomtom.tsv as given: each table below is what it wrote
# for the command in its trailer, comparing a file of motifs with itself. The
# IDs are ones pandas does not read back as written: `#` started a comment
# mid-row (`comment='#'`), "NA" is in pandas' default NA strings, and IDs that
# all parse as numbers become floats, where "1.1" and "1.10" are one value.


def _hash_rows(qid):
    return (
        TT_HEADER
        + f"{qid}\t{qid}\t0\t3.05173e-05\t3.05173e-05\t6.10347e-05\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
    )


REAL_TT_HASH_TSV = _hash_rows("M#1") + _tt_trailer(
    "-oc o_hash -no-ssc -thresh 1.0 -dist ed -min-overlap 4 hash.meme hash.meme"
)
# An ID may START with "#": TOMTOM 5.5.9 reads `MOTIF #1 alt` and writes "#1".
REAL_TT_LEADING_HASH_TSV = _hash_rows("#1") + _tt_trailer(
    "-oc o_lead -no-ssc -thresh 1.0 -dist ed -min-overlap 4 lead.meme lead.meme"
)
REAL_TT_NA_TSV = (
    TT_HEADER
    + "NA\tNA\t0\t3.92898e-05\t3.92898e-05\t7.85796e-05\t8\tGATTACAG\tGATTACAG\t+\n"
    + _tt_trailer(
        "-oc o_na -no-ssc -thresh 1.0 -dist ed -min-overlap 4 na.meme na.meme"
    )
)
REAL_TT_NUMERIC_TSV = (
    TT_HEADER
    + "1.1\t1.1\t0\t3.05173e-05\t6.10347e-05\t0.000122069\t8\tAAAACCCC\tAAAACCCC\t+\n"
    + "1.1\t1.10\t0\t0.53526\t1.07052\t1\t8\tAAAACCCC\tAATTCCGG\t-\n"
    + "1.10\t1.10\t0\t3.05173e-05\t6.10347e-05\t0.000122069\t8\tCCGGAATT\tCCGGAATT\t+\n"
    + "1.10\t1.1\t0\t0.53526\t1.07052\t0.71368\t8\tCCGGAATT\tGGGGTTTT\t-\n"
    + _tt_trailer(
        "-oc o_num -no-ssc -thresh 1.0 -dist ed -min-overlap 4 num.meme num.meme"
    )
)


@pytest.mark.parametrize(
    ("table", "qid", "q_value"),
    [
        (REAL_TT_SELF_TSV, "PLANTED1", 6.10347e-05),  # positive control
        (REAL_TT_HASH_TSV, "M#1", 6.10347e-05),
        (REAL_TT_LEADING_HASH_TSV, "#1", 6.10347e-05),
        (REAL_TT_NA_TSV, "NA", 7.85796e-05),
    ],
    ids=["plain", "hash", "leading_hash", "NA"],
)
def test_read_tomtom_reads_a_motif_id_as_tomtom_wrote_it(tmp_path, table, qid, q_value):
    """`M#1` read as "M" with every later column NaN, its q-value included; "NA"
    read as NaN. Either way the row stopped being a match of that motif."""
    p = tmp_path / "tomtom.tsv"
    p.write_text(table)
    df = read_tomtom(p)
    assert df["Query_ID"].tolist() == [qid]
    assert df["Target_ID"].tolist() == [qid]
    assert df["q-value"].tolist() == [q_value]
    assert df["Orientation"].tolist() == ["+"]


def test_read_tomtom_reads_numeric_ids_as_the_text_tomtom_wrote(tmp_path):
    """Inferred as numbers, distinct IDs "1.1" and "1.10" were one float.
    They are text (main's memewrap._table); the numeric columns still read as
    numbers."""
    p = tmp_path / "tomtom.tsv"
    p.write_text(REAL_TT_NUMERIC_TSV)
    df = read_tomtom(p)
    assert df["Query_ID"].tolist() == ["1.1", "1.1", "1.10", "1.10"]
    assert df["Target_ID"].tolist() == ["1.1", "1.10", "1.10", "1.1"]
    assert df["q-value"].tolist() == [0.000122069, 1.0, 0.000122069, 0.71368]
    assert df["Overlap"].dtype == "int64"


@pytest.mark.parametrize(
    ("table", "expected"),
    [
        (REAL_TT_SELF_TSV, 1),  # positive control
        (REAL_TT_HASH_TSV, 1),
        (REAL_TT_LEADING_HASH_TSV, 1),
        (REAL_TT_NA_TSV, 1),
        (REAL_TT_NUMERIC_TSV, 2),
    ],
    ids=["plain", "hash", "leading_hash", "NA", "numeric"],
)
def test_match_count_counts_each_motif_tomtom_matched(
    tmp_path, fake_tomtom, table, expected
):
    """Each motif matches itself at q < 1e-3. Unfixed, the count was 0 for
    `M#1` (its q-value read as NaN), 0 for "#1" (its row read as a comment), 0
    for "NA" (nunique drops NaN) and 1 for "1.1" and "1.10" (both read as the
    float 1.1)."""
    q, t = _motif_files(tmp_path, "query.meme", "target.meme")
    fake_tomtom.table = table
    n = match_count(q, t, outdir=tmp_path / "out", meme_bin=fake_tomtom.exe.parent)
    assert n == expected


@pytest.mark.parametrize(
    ("kw", "name"),
    [
        ({"q_thresh": float("nan")}, "q_thresh"),
        ({"tomtom_thresh": float("nan")}, "tomtom_thresh"),
        ({"q_thresh": float("nan"), "tomtom_thresh": float("nan")}, "q_thresh"),
    ],
    ids=["q_thresh", "tomtom_thresh", "both"],
)
def test_a_nan_threshold_is_refused_before_tomtom_runs(tmp_path, fake_tomtom, kw, name):
    """NaN compares False with everything, so it passed the tomtom_thresh >=
    q_thresh guard: a NaN q_thresh counted 0 whatever TOMTOM found, and a NaN
    tomtom_thresh reached TOMTOM as `-thresh nan`."""
    q, t = _motif_files(tmp_path, "query.meme", "target.meme")
    bindir, out = fake_tomtom.exe.parent, tmp_path / "out"
    with pytest.raises(ValueError) as e:
        match_count(q, t, outdir=out, meme_bin=bindir, **kw)
    assert str(e.value) == f"{name} is NaN; a threshold must be a number"
    assert fake_tomtom.argvs == []
    assert not out.exists()

    assert match_count(q, t, outdir=out, meme_bin=bindir) == 1


# --------------------------------------------------------------------------
# Invariants, table-driven (hypothesis is not a dev dependency)
# --------------------------------------------------------------------------
#
# Tables in TOMTOM 5.5.9's shape -- its header, tab-separated rows, its blank
# line and trailer -- generated from seeded draws over motif IDs pandas would
# misread, checked against an oracle computed from the table's own text.

ID_POOLS = {
    "mixed": [
        *("PLANTED1", "MA0001.1", "M#1", "#1", "#", "NA", "null", "None"),
        *("nan", "N/A", "NULL", "-nan", "<NA>", "1.1", "1.10", "Mötif_é"),
        "x" * 300,
    ],
    "numeric": ["1", "01", "1.1", "1.10", "1e3", "1000", "-1", "+1"],
    "na_strings": ["NA", "N/A", "null", "NULL", "None", "nan", "NaN", "-NaN"],
}
# TOMTOM prints q-values with %g. Thresholds below sit on, between and around them.
Q_TEXTS = ["0", "1e-06", "6.10347e-05", "0.05", "0.0999999", "0.1", "0.5", "1"]
Q_THRESHES = [0.0, 1e-06, 6.2e-05, 0.05, 0.1, 0.5, 1.0]
CASES = [(pool, seed) for pool in ID_POOLS for seed in range(3)]


def _draw_rows(pool, seed):
    """(query, target, q-value text) rows, query IDs grouped as TOMTOM sorts them."""
    rng = random.Random(seed)
    ids = ID_POOLS[pool]
    rows = []
    for qid in rng.sample(ids, k=rng.randint(2, min(len(ids), 8))):
        for _ in range(rng.randint(1, 4)):
            rows.append((qid, rng.choice(ids), rng.choice(Q_TEXTS)))
    return rows


def _table(rows):
    body = "".join(
        f"{q}\t{t}\t0\t1e-06\t1e-04\t{qv}\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
        for q, t, qv in rows
    )
    return TT_HEADER + body + _tt_trailer("-oc out -no-ssc -thresh 1.0 q.meme t.meme")


def _oracle(rows, q_thresh):
    return len({q for q, _, qv in rows if float(qv) < q_thresh})


@pytest.mark.parametrize(("pool", "seed"), CASES, ids=[f"{p}-{s}" for p, s in CASES])
def test_match_count_is_distinct_query_ids_below_q_thresh(
    tmp_path, fake_tomtom, pool, seed
):
    """The count is the number of distinct query ID STRINGS with a row at
    q < q_thresh; it never falls as q_thresh rises, never exceeds the distinct
    query IDs, and ignores row order and repeated rows."""
    q, t = _motif_files(tmp_path, "query.meme", "target.meme")
    bindir, out = fake_tomtom.exe.parent, tmp_path / "out"
    rows = _draw_rows(pool, seed)
    fake_tomtom.table = _table(rows)

    counts = [
        match_count(q, t, q_thresh=x, outdir=out, meme_bin=bindir) for x in Q_THRESHES
    ]
    assert counts == [_oracle(rows, x) for x in Q_THRESHES]
    assert counts == sorted(counts)
    assert counts[-1] <= len({r[0] for r in rows})

    shuffled = rows * 2
    random.Random(seed).shuffle(shuffled)
    fake_tomtom.table = _table(shuffled)
    assert match_count(q, t, q_thresh=0.1, outdir=out, meme_bin=bindir) == counts[4]


@pytest.mark.parametrize(("pool", "seed"), CASES, ids=[f"{p}-{s}" for p, s in CASES])
def test_read_tomtom_returns_every_row_as_written(tmp_path, pool, seed):
    """Every row comes back, in order, its IDs as the text TOMTOM printed and
    its q-value as the number."""
    rows = _draw_rows(pool, seed)
    p = tmp_path / "tomtom.tsv"
    p.write_text(_table(rows), encoding="utf-8")
    df = read_tomtom(p)
    assert list(df.columns) == TT_HEADER.rstrip("\n").split("\t")
    assert df["Query_ID"].tolist() == [r[0] for r in rows]
    assert df["Target_ID"].tolist() == [r[1] for r in rows]
    assert df["q-value"].tolist() == [float(r[2]) for r in rows]
    assert df["q-value"].dtype == "float64"
    assert df["Overlap"].dtype == "int64"


@pytest.mark.parametrize(
    "trailer",
    ["", _tt_trailer("-oc x q t"), _tt_trailer("-oc x q t")[1:]],
    ids=["no_trailer", "real_trailer", "trailer_without_blank_line"],
)
def test_the_table_reads_the_same_whatever_follows_it(tmp_path, trailer):
    """The table is the lines that hold a tab, so the rows read alike with
    TOMTOM's trailer, without it, and with it unseparated."""
    rows = _draw_rows("mixed", 0)
    p = tmp_path / "tomtom.tsv"
    body = _table(rows).split("\n\n# Tomtom", 1)[0] + "\n"
    p.write_text(body + trailer, encoding="utf-8")
    df = read_tomtom(p)
    assert df["Query_ID"].tolist() == [r[0] for r in rows]
    assert len(df) == len(rows)


@pytest.mark.parametrize(
    ("kw", "flags"),
    [
        ({}, ["-thresh", "0.5", "-dist", "ed", "-min-overlap", "4"]),
        (
            {"no_ssc": True},
            ["-no-ssc", "-thresh", "0.5", "-dist", "ed", "-min-overlap", "4"],
        ),
        ({"thresh": 1e-05}, ["-thresh", "1e-05", "-dist", "ed", "-min-overlap", "4"]),
        ({"thresh": 1}, ["-thresh", "1", "-dist", "ed", "-min-overlap", "4"]),
        (
            {"dist": "sandelin", "min_overlap": 1},
            ["-thresh", "0.5", "-dist", "sandelin", "-min-overlap", "1"],
        ),
    ],
    ids=["defaults", "no_ssc", "small_thresh", "int_thresh", "dist_overlap"],
)
@pytest.mark.parametrize(
    "target_names",
    [["t1.meme"], ["t1.meme", "t2.meme"], ["t1.meme", "t1.meme"], ["ü n i.meme"]],
    ids=["one", "two", "duplicate", "unicode_space"],
)
def test_run_tomtom_argv_is_exe_outdir_flags_query_then_targets_in_order(
    tmp_path, fake_tomtom, kw, flags, target_names
):
    """Each option lands as one argv element after its flag; the query and then
    every target, repeats included, follow in the order given, each one element
    however it is spelled."""
    (q,) = _motif_files(tmp_path, "query.meme")
    targets = [tmp_path / n for n in target_names]
    _motif_files(tmp_path, *dict.fromkeys(target_names))
    out = tmp_path / "out"
    assert run_tomtom(q, targets, out, meme_bin=fake_tomtom.exe.parent, **kw) == (
        out / "tomtom.tsv"
    )
    assert fake_tomtom.argvs == [
        [str(fake_tomtom.exe), "-oc", str(out), *flags, str(q), *map(str, targets)]
    ]


@pytest.mark.parametrize(
    ("target", "dirname"),
    [
        ("run_1/streme.txt", "tomtom_query_vs_run_1_bebe0286e6e1"),
        ("perm/0007/streme.txt", "tomtom_query_vs_0007_1580db5fd0ae"),
        ("null_7.meme", "tomtom_query_vs_null_7_d9dfb6cb5391"),
        ("db.v2.meme", "tomtom_query_vs_db.v2_2e0a844b7d9d"),
        ("Mötif dir/streme.txt", "tomtom_query_vs_Mötif dir_5077ab4ac0de"),
    ],
)
def test_the_default_outdir_is_the_query_dir_and_the_targets_dir_or_stem(
    tmp_path, fake_tomtom, monkeypatch, target, dirname
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "q").mkdir()
    (q,) = _motif_files(tmp_path / "q", "query.meme")
    t = Path(target)
    t.parent.mkdir(parents=True, exist_ok=True)
    _motif_files(tmp_path, target)
    assert match_count(q, target, meme_bin=fake_tomtom.exe.parent) == 1
    expected = tmp_path / "q" / dirname
    assert fake_tomtom.argvs == [_count_argv(fake_tomtom.exe, expected, q, t)]
    assert (expected / "tomtom.tsv").is_file()


def test_the_default_outdir_survives_moving_the_project(tmp_path, monkeypatch):
    """The code comes from the target's path FROM the query, however each is
    spelled, so a rerun after a move reuses its directory."""
    monkeypatch.chdir(tmp_path)
    here = _default_outdir(Path("a/q/s.meme"), Path("a/db/t.meme"))
    assert (
        _default_outdir(tmp_path / "a/q/s.meme", Path("a/db/t.meme")).name == here.name
    )
    assert _default_outdir(Path("b/q/s.meme"), Path("b/db/t.meme")).name == here.name
    # Positive control: another target, and another query, each change it.
    assert (
        _default_outdir(Path("a/q/s.meme"), Path("a/db2/db/t.meme")).name != here.name
    )
    assert _default_outdir(Path("a/q/s.txt"), Path("a/db/t.meme")).name != here.name


@pytest.mark.parametrize("char", ["x", "é", "\udcff"])
def test_long_names_still_make_a_directory_the_filesystem_takes(tmp_path, char):
    size = len(os.fsencode(char))
    query = tmp_path / (char * (240 // size) + ".meme")
    outs = [
        _default_outdir(query, tmp_path / (char * (240 // size) + f"{i}.meme"))
        for i in range(2)
    ]
    for out in outs:
        out.mkdir()  # OSError: File name too long, if the name is not cut
    assert outs[0] != outs[1]
    # Cut, not dropped: 100 bytes of each name are still there to read.
    kept = char * (100 // size)
    assert outs[0].name.startswith(f"tomtom_{kept}_vs_")
