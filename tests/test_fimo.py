"""Guards for the FIMO wrapper, chiefly the header bug the source shipped.

`test_the_SOURCE_merge_loses_the_header_when_chunk_zero_is_empty` reproduces the
original algorithm verbatim and asserts it FAILS. That is the "seen it fail"
control made permanent: without it, the fixed merge would pass its own test on
day one and nobody could tell whether the fixture could ever have caught the
bug. With it, a regression to the old loop turns two tests red -- one for the
wrong output, one because the deliberately-broken control started passing.
"""

from __future__ import annotations

import errno
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import DECOY_MOTIF, PLANTED_MOTIF, requires_meme
from memewrap.fimo import (
    NO_QVALUES_IN_TEXT_MODE,
    FimoError,
    build_feature_matrix,
    merge_fimo_tsvs,
    run_fimo,
    run_fimo_parallel,
    split_fasta,
)
from memewrap import fimo as fimo_module
from memewrap.tools import MemeToolNotFound

HEADER = "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\tp-value\tmatched_sequence\n"


def _row(motif, seq, score):
    return f"{motif}\tplanted\t{seq}\t1\t8\t+\t{score}\t1e-05\tTGTCTCTC\n"


# --------------------------------------------------------------------------
# The merge -- pure logic, no binary
# --------------------------------------------------------------------------


def _source_merge(parts, merged):
    """The ORIGINAL algorithm, reproduced exactly for use as a failing control.

    for i, o in enumerate(outs):
        for j, line in enumerate(fh):
            if j == 0 and i > 0:   # keep only the first chunk's header
                continue
            out.write(line)
    """
    with open(merged, "w") as out:
        for i, o in enumerate(parts):
            with open(o) as fh:
                for j, line in enumerate(fh):
                    if j == 0 and i > 0:
                        continue
                    out.write(line)
    return merged


def test_a_normal_merge_keeps_exactly_one_header(tmp_path):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text(HEADER + _row("M1", "seq0", 10.0))
    b.write_text(HEADER + _row("M1", "seq1", 11.0))
    out = merge_fimo_tsvs([a, b], tmp_path / "m.tsv")
    lines = out.read_text().splitlines()
    assert lines[0].startswith("motif_id")
    assert sum(ln.startswith("motif_id") for ln in lines) == 1
    assert len(lines) == 3


def test_an_EMPTY_first_chunk_does_not_cost_the_header(tmp_path):
    """THE bug. FIMO writes no header when a chunk yields no hits, and chunks are
    dealt round-robin, so an empty chunk 0 is routine rather than exotic."""
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("")  # scanned, found nothing, wrote nothing
    b.write_text(HEADER + _row("M1", "seq1", 11.0))
    out = merge_fimo_tsvs([a, b], tmp_path / "m.tsv")
    lines = out.read_text().splitlines()
    assert lines[0].startswith("motif_id"), (
        f"merged file starts with {lines[0]!r} -- the header was dropped"
    )
    assert len(lines) == 2, "the data row was lost along with the header"


def test_the_SOURCE_merge_loses_the_header_when_chunk_zero_is_empty(tmp_path):
    """The broken-state control: proof this fixture can detect the bug.

    The consequence is asserted the way a caller meets it -- pandas silently
    promotes the first DATA row to column names, so the scan appears to have
    found one hit fewer and every column is mislabelled. No exception is raised.
    """
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("")
    b.write_text(HEADER + _row("M1", "seq1", 11.0) + _row("M1", "seq2", 12.0))
    broken = _source_merge([a, b], tmp_path / "broken.tsv")

    first = broken.read_text().splitlines()[0]
    assert not first.startswith("motif_id"), (
        "the source algorithm kept the header -- this control no longer "
        "reproduces the bug, so the fixture proves nothing"
    )

    df = pd.read_csv(broken, sep="\t")
    assert "motif_id" not in df.columns, "expected the mislabelled-columns failure"
    assert len(df) == 1, (
        "the promoted data row is consumed as the header: 2 hits read back as 1"
    )


def test_a_chunk_without_a_header_is_still_included(tmp_path):
    """Not every part is guaranteed to carry a header line; body-only parts must
    contribute their rows rather than lose their first one."""
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text(HEADER + _row("M1", "seq0", 10.0))
    b.write_text(_row("M1", "seq1", 11.0))
    out = merge_fimo_tsvs([a, b], tmp_path / "m.tsv")
    assert len(out.read_text().splitlines()) == 3


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_a_merge_onto_a_full_disk_leaves_no_merged_table(tmp_path):
    """The kernel's own ENOSPC, which a table smaller than the write buffer
    meets only when the file is closed: cleanup must cover the close too."""
    part = tmp_path / "a.txt"
    part.write_text(HEADER + _row("M1", "seq0", 10.0))
    merged = tmp_path / "m.tsv"
    # Positive control: the same merge onto a disk with room.
    assert merge_fimo_tsvs([part], merged).read_text() == part.read_text()

    merged.unlink()
    merged.symlink_to("/dev/full")
    with pytest.raises(OSError) as e:
        merge_fimo_tsvs([part], merged)
    assert e.value.errno == errno.ENOSPC
    assert not os.path.lexists(merged)


def test_a_merge_that_cannot_open_its_output_keeps_the_table_there(
    tmp_path, monkeypatch
):
    """A refused open has written nothing, so the table at `merged` is still the
    earlier merge's, whole: cleaning up after it would delete a good file."""
    part = tmp_path / "a.txt"
    part.write_text(HEADER + _row("M1", "seq0", 10.0))
    # Positive control: the earlier merge.
    merged = merge_fimo_tsvs([part], tmp_path / "m.tsv")
    assert merged.read_text() == part.read_text()

    def refuse_merged(path, mode="r", *args, **kwargs):
        if Path(path) == merged:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return open(path, mode, *args, **kwargs)

    monkeypatch.setattr(fimo_module, "open", refuse_merged, raising=False)
    with pytest.raises(PermissionError) as e:
        merge_fimo_tsvs([part], merged)
    assert e.value.filename == str(merged)
    assert merged.read_text() == part.read_text()


def test_a_MEME_4_header_starting_with_hash_is_kept_once(tmp_path):
    """FIMO 4.x's --text header began `#pattern name`, not `motif_id`. It is a
    header all the same: kept from the first part, stripped from the rest."""
    old = "#pattern name\tsequence name\tstart\tstop\tstrand\tscore\tp-value\tq-value\tmatched sequence\n"
    row0 = "M1\tseq0\t1\t8\t+\t10\t1e-05\t\tTGTCTCTC\n"
    row1 = "M1\tseq1\t1\t8\t+\t11\t1e-05\t\tTGTCTCTC\n"
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text(old + row0)
    b.write_text(old + row1)
    out = merge_fimo_tsvs([a, b], tmp_path / "m.tsv")
    assert out.read_text() == old + row0 + row1


def test_merging_nothing_yields_an_empty_file(tmp_path):
    out = merge_fimo_tsvs([], tmp_path / "m.tsv")
    assert out.read_text() == ""


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------


def test_splitting_preserves_every_record(tmp_path, small_fasta):
    parts = split_fasta(small_fasta, tmp_path / "chunks", 4)
    total = sum(p.read_text().count(">") for p in parts)
    assert total == small_fasta.read_text().count(">") == 12


def test_more_chunks_than_sequences_yields_no_EMPTY_chunks(tmp_path):
    """`recs[i::n]` produces empty lists once n exceeds the record count, and
    launching FIMO on an empty FASTA is a subprocess started to do nothing."""
    from conftest import make_corpus, write_fasta

    fa = write_fasta(tmp_path / "three.fa", make_corpus(3, 60, seed=7))
    parts = split_fasta(fa, tmp_path / "chunks", 10)
    assert len(parts) == 3
    assert all(p.read_text().count(">") > 0 for p in parts)


def test_a_split_writes_every_record_back_byte_for_byte(tmp_path):
    """The reader is checked by what the chunk files hold, character for
    character: the header after `>` exactly as written (a trailing tab
    included), a multi-line sequence joined with nothing between its lines, a
    sequence ending in `X` (a masked base) kept, and the blank line dropped.
    Counting `>` -- all the tests above do -- passes on a reader that mangles
    every one of these."""
    fa = tmp_path / "in.fa"
    fa.write_text(">s1 first record\t\nACGT\nTTGX\n\n>s2\nGGGG\nCCCC\n")
    (one,) = split_fasta(fa, tmp_path / "one", 1)
    assert one.read_text() == ">s1 first record\t\nACGTTTGX\n>s2\nGGGGCCCC\n"

    # Round-robin: each record lands whole in its own chunk.
    a, b = split_fasta(fa, tmp_path / "two", 2)
    assert a.read_text() == ">s1 first record\t\nACGTTTGX\n"
    assert b.read_text() == ">s2\nGGGGCCCC\n"


def test_text_before_the_first_header_is_dropped_as_fimo_drops_it(tmp_path):
    """FIMO 5.5.9 skips anything before the first `>` (seen in
    test_fimo_ignores_text_before_the_first_header_as_split_fasta_does), so a
    split must too: the records that follow are written whole, and the orphan
    line is in no chunk."""
    fa = tmp_path / "in.fa"
    fa.write_text("ORPHAN\nACGT\n>s1\nTTTT\n")
    (one,) = split_fasta(fa, tmp_path / "one", 1)
    assert one.read_text() == ">s1\nTTTT\n"


def test_an_empty_fasta_is_refused(tmp_path):
    fa = tmp_path / "empty.fa"
    fa.write_text("")
    with pytest.raises(ValueError) as e:
        split_fasta(fa, tmp_path / "chunks", 2)
    assert str(e.value) == f"no FASTA records in {fa}"
    assert not (tmp_path / "chunks").exists(), "refused, but wrote a chunk dir"

    # Positive control: one record is enough.
    fa.write_text(">s1\nACGT\n")
    assert split_fasta(fa, tmp_path / "chunks", 2) == [tmp_path / "chunks/chunk_0.fa"]


def test_n_chunks_below_one_is_refused_and_one_is_a_single_chunk(tmp_path):
    """1 is the boundary: it must be accepted (one chunk holding every record),
    and 0 refused with a message naming the value, before anything is read or
    written."""
    fa = tmp_path / "in.fa"
    fa.write_text(">s1\nAAAA\n>s2\nCCCC\n")
    for bad in (0, -3):
        with pytest.raises(ValueError) as e:
            split_fasta(fa, tmp_path / "chunks", bad)
        assert str(e.value) == f"n_chunks must be >= 1, got {bad}"
    assert not (tmp_path / "chunks").exists()

    assert split_fasta(fa, tmp_path / "chunks", 1) == [tmp_path / "chunks/chunk_0.fa"]
    assert (tmp_path / "chunks/chunk_0.fa").read_text() == ">s1\nAAAA\n>s2\nCCCC\n"


def test_chunks_go_into_a_new_nested_dir_and_a_rerun_overwrites_them(tmp_path):
    """`outdir` need not exist, nor its parents; and a second split into the same
    outdir -- a rerun, or run_fimo_parallel, which creates outdir before it
    splits -- replaces the chunks rather than failing on the existing dir."""
    fa = tmp_path / "in.fa"
    fa.write_text(">s1\nAAAA\n>s2\nCCCC\n")
    out = tmp_path / "not" / "yet" / "there"
    assert split_fasta(fa, out, 2) == [out / "chunk_0.fa", out / "chunk_1.fa"]

    fa.write_text(">t1\nGGGG\n>t2\nTTTT\n")
    assert split_fasta(fa, out, 2) == [out / "chunk_0.fa", out / "chunk_1.fa"]
    assert (out / "chunk_0.fa").read_text() == ">t1\nGGGG\n"
    assert (out / "chunk_1.fa").read_text() == ">t2\nTTTT\n"


# --------------------------------------------------------------------------
# build_feature_matrix
# --------------------------------------------------------------------------


def test_the_matrix_takes_the_MAX_score_per_pair(tmp_path):
    """A motif hitting one gene several times contributes its best hit, not its
    last. A fixture with one hit per pair could not tell the two apart."""
    tsv = tmp_path / "f.tsv"
    tsv.write_text(
        HEADER
        + _row("M1", "g1", 3.0)
        + _row("M1", "g1", 9.0)
        + _row("M1", "g1", 5.0)
        + _row("M2", "g2", 2.0)
    )
    X = build_feature_matrix(tsv, ["g1", "g2"], ["M1", "M2"])
    assert X[0, 0] == 9.0
    assert X[1, 1] == 2.0


def test_rows_and_columns_follow_the_CALLERS_order(tmp_path):
    """Reordering to whatever pandas grouped by would silently misalign the
    caller's label vector against the matrix."""
    tsv = tmp_path / "f.tsv"
    tsv.write_text(HEADER + _row("M2", "g2", 7.0) + _row("M1", "g1", 4.0))
    X = build_feature_matrix(tsv, ["g1", "g2"], ["M1", "M2"])
    assert X[0, 0] == 4.0 and X[1, 1] == 7.0
    assert X[0, 1] == 0.0 and X[1, 0] == 0.0


def test_genes_and_motifs_with_no_hits_become_zero_rows_not_missing_ones(tmp_path):
    tsv = tmp_path / "f.tsv"
    tsv.write_text(HEADER + _row("M1", "g1", 4.0))
    X = build_feature_matrix(tsv, ["g1", "ghost"], ["M1", "unseen"])
    assert X.shape == (2, 2)
    assert np.array_equal(X, np.array([[4.0, 0.0], [0.0, 0.0]]))


def test_ids_absent_from_the_caller_lists_are_ignored(tmp_path):
    """A scan covers the whole FASTA; the caller may model a subset."""
    tsv = tmp_path / "f.tsv"
    tsv.write_text(HEADER + _row("M1", "g1", 4.0) + _row("M1", "not_modelled", 99.0))
    X = build_feature_matrix(tsv, ["g1"], ["M1"])
    assert X.shape == (1, 1) and X[0, 0] == 4.0


def test_a_table_without_fimos_columns_is_refused_not_read_as_no_hits(tmp_path):
    """Handed some other MEME table (here SEA's), the matrix must fail loudly:
    its ids would match none of the caller's, and an all-zero matrix is exactly
    what "no hits" looks like. The positive control is a FIMO table."""
    sea = tmp_path / "sea.tsv"
    sea.write_text(
        "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
        "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
        "1\tdb\tPLANTED1\tplanted\tTGTCTCTC\t9\t90\t0\t0\t9\t8\t1e-5\t-11\t1e-4\t-9\t1e-4\t-9\n"
    )
    with pytest.raises(ValueError, match="columns expected but not found") as e:
        build_feature_matrix(sea, ["g1"], ["PLANTED1"])
    for col in ("motif_id", "sequence_name", "score"):
        assert repr(col) in str(e.value)

    fimo = tmp_path / "f.tsv"
    fimo.write_text(HEADER + _row("PLANTED1", "g1", 4.0))
    assert build_feature_matrix(fimo, ["g1"], ["PLANTED1"]).tolist() == [[4.0]]


def test_fimos_EMPTY_no_hit_output_gives_a_zero_matrix(tmp_path):
    """FIMO 5.5.9 writes NOTHING for a scan with no hits -- no header either --
    in --text mode and, once run_fimo strips the comments, in --oc mode; a
    merge of such chunks is empty too. That is the no-hit table, and it must
    read as one: a zero matrix of the caller's shape, not pandas'
    EmptyDataError. The positive control is the same call on a table with a
    hit; the negative, a table that is not FIMO's (refused above)."""
    tsv = tmp_path / "f.tsv"
    tsv.write_text("")
    X = build_feature_matrix(tsv, ["g1", "g2"], ["M1"])
    assert X.tolist() == [[0.0], [0.0]]

    tsv.write_text(HEADER + _row("M1", "g2", 4.0))
    assert build_feature_matrix(tsv, ["g1", "g2"], ["M1"]).tolist() == [[0.0], [4.0]]


def test_a_scan_with_no_hits_gives_a_zero_matrix_of_the_right_shape(tmp_path):
    tsv = tmp_path / "f.tsv"
    tsv.write_text(HEADER)
    X = build_feature_matrix(tsv, ["g1", "g2"], ["M1"])
    assert X.shape == (2, 1) and not X.any()


# Printed by `fimo --oc` 5.5.9 (comments stripped by run_fimo) for three
# sequences named 007, 1.10 and NA, each carrying PLANTED_MOTIF once, scanned
# with a motif whose ID is 1. Every ID in it reads as a number or a missing value
# to pandas' type inference: 007 -> 7, 1.10 -> 1.1, NA -> NaN, 1 -> 1.
NUMERIC_ID_TABLE = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\tp-value\t"
    "q-value\tmatched_sequence\n"
    "1\tplanted\t1.10\t21\t28\t+\t16\t1.47e-05\t0.00148\tTGTCTCTC\n"
    "1\tplanted\tNA\t21\t28\t+\t16\t1.47e-05\t0.00148\tTGTCTCTC\n"
    "1\tplanted\t007\t21\t28\t+\t16\t1.47e-05\t0.00148\tTGTCTCTC\n"
)


def test_ids_that_look_like_numbers_are_matched_as_fimo_printed_them(tmp_path):
    """FIMO's IDs are labels. Read with type inference, 007 became 7, 1.10 became
    1.1, NA became NaN and the motif 1 became 1, so none matched the caller's
    strings and three real hits came back as the all-zero matrix of a scan that
    found nothing. The positive control is the same table with IDs inference
    leaves alone."""
    tsv = tmp_path / "f.tsv"
    tsv.write_text(NUMERIC_ID_TABLE)
    X = build_feature_matrix(tsv, ["007", "1.10", "NA", "7"], ["1"])
    assert X.tolist() == [[16.0], [16.0], [16.0], [0.0]]

    plain = tmp_path / "plain.tsv"
    plain.write_text(
        NUMERIC_ID_TABLE.replace("\t1.10\t", "\tg1\t")
        .replace("\tNA\t", "\tg2\t")
        .replace("\t007\t", "\tg3\t")
        .replace("\n1\t", "\nM1\t")
    )
    X = build_feature_matrix(plain, ["g3", "g1", "g2", "g4"], ["M1"])
    assert X.tolist() == [[16.0], [16.0], [16.0], [0.0]]

    # Without the NA row every sequence name is numeric, and inference takes
    # the whole column (with it, NA kept the column text).
    numeric = tmp_path / "numeric.tsv"
    numeric.write_text(
        "".join(
            line
            for line in NUMERIC_ID_TABLE.splitlines(keepends=True)
            if "\tNA\t" not in line
        )
    )
    X = build_feature_matrix(numeric, ["007", "1.10", "NA"], ["1"])
    assert X.tolist() == [[16.0], [16.0], [0.0]]


# --------------------------------------------------------------------------
# run_fimo -- FIMO mocked at subprocess.run
# --------------------------------------------------------------------------
#
# The real-execution tests below are the ones that say the wrapper works, and
# they skip where MEME is absent -- the nightly mutation job included, where no
# test reached past find_tool and all 118 mutants of run_fimo and
# _raise_if_failed went unchecked (issue #15). These pin what the WRAPPER
# decides: the exact argv, what lands in out_tsv, and each error, whole. Every
# fixture string below is what FIMO 5.5.9 printed or wrote for the command
# named beside it, and test_fimo_receives_the_command_line_the_mocked_tests_pin
# shows the real binary accepting the argv pinned here.

_REAL_RUN = subprocess.run

# The stand-in for FIMO: prints the stdout and stderr it is handed, exits with
# the status it is handed.
_STUB = (
    "import sys; sys.stdout.write(sys.argv[1]); sys.stderr.write(sys.argv[2]); "
    "sys.exit(int(sys.argv[3]))"
)

# FIMO 5.5.9's header in both modes. (HEADER above is a hand-written fixture
# without the q-value column.)
REAL_FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
# `fimo --text --thresh 1e-3 planted.meme two.fa`, stdout. --text leaves the
# q-value column empty.
REAL_FIMO_TEXT = (
    REAL_FIMO_HEADER
    + "PLANTED1\tplanted\ts1\t5\t12\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    + "PLANTED1\tplanted\ts2\t3\t10\t-\t16\t1.47e-05\t\tTGTCTCTC\n"
)
# `fimo --oc oc --thresh 1e-3 --max-stored-scores 100000 planted.meme two.fa`,
# oc/fimo.tsv: the same rows WITH q-values, then a blank line and FIMO's
# provenance comments, which run_fimo strips.
REAL_FIMO_OC_ROWS = (
    REAL_FIMO_HEADER
    + "PLANTED1\tplanted\ts1\t5\t12\t+\t16\t1.47e-05\t0.00022\tTGTCTCTC\n"
    + "PLANTED1\tplanted\ts2\t3\t10\t-\t16\t1.47e-05\t0.00022\tTGTCTCTC\n"
)
REAL_FIMO_OC_TRAILER = (
    "\n"
    "# FIMO (Find Individual Motif Occurrences): Version 5.5.9 compiled on May 27 2026 at 12:41:17\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/fimo-output-format.html#tsv_results.\n"
    "# fimo --oc oc --thresh 1e-3 --max-stored-scores 100000 planted.meme two.fa\n"
)
REAL_FIMO_OC_TSV = REAL_FIMO_OC_ROWS + REAL_FIMO_OC_TRAILER
# The same --oc run's stderr. --oc prints nothing to stdout.
REAL_FIMO_OC_STDERR = (
    "Using motif +PLANTED1 of width 8.\nUsing motif -PLANTED1 of width 8.\n"
    "Finding best site passing the output threshold in each of the 2 sequences.\n"
    "Found a best site in 2 sequences.\nComputing q-values.\n"
)
# `fimo --text --thresh 1e-3 two.fa two.fa` (a FASTA as the motif file): exit
# 1, nothing on stdout, and this on stderr.
FIMO_FATAL = "FATAL: An error occurred reading the motif file."
REAL_FIMO_FAIL_STDERR = (
    "Warning: text mode turns off computation of q-values\n"
    "There were no convincing matches to any MEME Suite motif format.\n"
    f"{FIMO_FATAL}\n\n"
)
# 2001 characters once stripped. A FimoError carries the LAST 2000 -- the end
# is where FIMO says what went wrong -- so of these only the leading "#" goes.
LONG_STDERR = "\n#" + "." * (1999 - len(FIMO_FATAL)) + "\n" + FIMO_FATAL + "\n\n"
STDERR_TAIL = LONG_STDERR.strip()[1:]
assert len(STDERR_TAIL) == 2000


@dataclass
class FakeFimo:
    """`subprocess.run` for run_fimo: records each argv and answers as FIMO would.

    The call's own keyword arguments go to the REAL subprocess.run, around a
    stub process. So stdout=, stderr=, text= and check= keep their real
    meaning: drop one and the wrapper gets None, bytes, its own stdout or a
    CalledProcessError, exactly as it would from FIMO.
    """

    exe: Path
    stdout: str = REAL_FIMO_TEXT
    # What `--oc` writes to <oc>/fimo.tsv, or None to write nothing.
    oc_table: str | None = REAL_FIMO_OC_TSV
    stderr: str = ""
    returncode: int = 0
    argvs: list[list[str]] = field(default_factory=list)

    def run(self, cmd, **kwargs):
        argv = list(cmd)
        self.argvs.append(argv)
        if self.oc_table is not None and "--oc" in argv:
            oc = Path(argv[argv.index("--oc") + 1])
            oc.mkdir(parents=True, exist_ok=True)
            (oc / "fimo.tsv").write_text(self.oc_table)
        stub = [sys.executable, "-I", "-S", "-c", _STUB]
        stub += [self.stdout, self.stderr, str(self.returncode)]
        return _REAL_RUN(stub, **kwargs)


@pytest.fixture
def fake_fimo(tmp_path, monkeypatch):
    bindir = tmp_path / "meme_bin"
    bindir.mkdir()
    exe = bindir / "fimo"
    # An executable file, so the real find_tool resolves it through meme_bin=.
    # It exits 99 if anything ever runs it: a patch that did not bind fails loud.
    exe.write_text(
        "#!/bin/sh\necho 'stub fimo ran: subprocess.run is not patched' >&2\nexit 99\n"
    )
    exe.chmod(0o755)
    # Nothing else to find: meme_bin= is the only way to this fimo.
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty_PATH"))
    fake = FakeFimo(exe)
    monkeypatch.setattr("memewrap.fimo.subprocess.run", fake.run)
    return fake


def _scan_inputs(tmp_path):
    """A FASTA and a motif file. They have to exist; nothing reads them."""
    fa = tmp_path / "two.fa"
    fa.write_text(">s1\nCCCCTGTCTCTCGGGG\n")
    db = tmp_path / "planted.meme"
    db.write_text("MEME version 4\n")
    return fa, db


def test_the_default_run_uses_oc_mode_and_keeps_only_fimos_table(
    tmp_path, fake_fimo, capfd
):
    """Every default at once: --oc (not --text), thresh 1e-4, 100000 stored
    scores, a hidden work dir beside out_tsv. out_tsv is fimo.tsv minus its
    trailing blank line and `#` provenance, and FIMO's stdout reaches neither
    out_tsv nor the caller's terminal."""
    fa, db = _scan_inputs(tmp_path)
    out = tmp_path / "hits.tsv"
    fake_fimo.stdout = "stdout noise\n"  # --oc mode must discard it
    fake_fimo.stderr = REAL_FIMO_OC_STDERR
    capfd.readouterr()

    assert run_fimo(fa, db, out, meme_bin=fake_fimo.exe.parent) == out

    workdir = tmp_path / ".hits_fimo_oc"
    assert fake_fimo.argvs == [
        [
            *(str(fake_fimo.exe), "--oc", str(workdir), "--thresh", "1e-4"),
            *("--max-stored-scores", "100000", str(db), str(fa)),
        ]
    ]
    assert out.read_text() == REAL_FIMO_OC_ROWS
    # FIMO's own file is left where FIMO wrote it.
    assert (workdir / "fimo.tsv").read_text() == REAL_FIMO_OC_TSV
    assert capfd.readouterr().out == ""


def test_oc_mode_options_reach_fimo_and_a_missing_parent_dir_is_made(
    tmp_path, fake_fimo
):
    fa, db = _scan_inputs(tmp_path)
    out = tmp_path / "not" / "yet" / "scan.tsv"
    run_fimo(
        fa, db, out, thresh=0.01, max_stored_scores=7, meme_bin=fake_fimo.exe.parent
    )
    assert fake_fimo.argvs == [
        [
            *(str(fake_fimo.exe), "--oc", str(out.parent / ".scan_fimo_oc")),
            *("--thresh", "0.01", "--max-stored-scores", "7", str(db), str(fa)),
        ]
    ]
    assert out.read_text() == REAL_FIMO_OC_ROWS


def test_a_no_hit_oc_run_gives_an_empty_table(tmp_path, fake_fimo):
    """FIMO 5.5.9's fimo.tsv for a scan with no hits has NO header: a blank line
    and the provenance comments only. Stripped, nothing is left."""
    fa, db = _scan_inputs(tmp_path)
    fake_fimo.oc_table = REAL_FIMO_OC_TRAILER
    out = run_fimo(fa, db, tmp_path / "hits.tsv", meme_bin=fake_fimo.exe.parent)
    assert out.read_text() == ""


def test_text_mode_streams_fimos_stdout_to_out_tsv(tmp_path, fake_fimo):
    fa, db = _scan_inputs(tmp_path)
    out = tmp_path / "deeper" / "t.tsv"
    fake_fimo.stderr = "Warning: text mode turns off computation of q-values\n"
    assert run_fimo(fa, db, out, text=True, meme_bin=fake_fimo.exe.parent) == out
    run_fimo(fa, db, out, text=True, thresh=0.5, meme_bin=fake_fimo.exe.parent)

    assert fake_fimo.argvs == [
        [str(fake_fimo.exe), "--text", "--thresh", "1e-4", str(db), str(fa)],
        [str(fake_fimo.exe), "--text", "--thresh", "0.5", str(db), str(fa)],
    ]
    # Overwritten by the second run, not appended to.
    assert out.read_text() == REAL_FIMO_TEXT
    assert not (out.parent / ".t_fimo_oc").exists()


@pytest.mark.parametrize("text", [False, True], ids=["oc", "text"])
def test_a_failed_run_raises_FimoError_with_the_command_and_stderr(
    tmp_path, fake_fimo, text
):
    """FIMO exits 1 on a fatal error. The message names the exit status, the
    command as run, and the end of stderr; the positive control in the same
    test is a zero exit, which raises nothing."""
    fa, db = _scan_inputs(tmp_path)
    out = tmp_path / "hits.tsv"
    run_fimo(fa, db, out, text=text, meme_bin=fake_fimo.exe.parent)

    fake_fimo.oc_table = None  # a failing FIMO writes no fimo.tsv
    fake_fimo.stdout = ""
    fake_fimo.returncode = 1
    for stderr, tail in [
        (REAL_FIMO_FAIL_STDERR, REAL_FIMO_FAIL_STDERR.strip()),
        (LONG_STDERR, STDERR_TAIL),
        ("", ""),
    ]:
        fake_fimo.stderr = stderr
        with pytest.raises(FimoError) as e:
            run_fimo(fa, db, out, text=text, meme_bin=fake_fimo.exe.parent)
        cmd = " ".join(fake_fimo.argvs[-1])
        assert str(e.value) == f"fimo exited 1\n  command: {cmd}\n  stderr: {tail}"

    fake_fimo.returncode = 2
    fake_fimo.stderr = "Segmentation fault\n"
    with pytest.raises(FimoError) as e:
        run_fimo(fa, db, out, text=text, meme_bin=fake_fimo.exe.parent)
    assert str(e.value).splitlines()[0] == "fimo exited 2"
    assert str(e.value).splitlines()[-1] == "  stderr: Segmentation fault"


@pytest.mark.parametrize("text", [False, True], ids=["oc", "text"])
def test_a_failed_run_leaves_no_table_at_out_tsv(tmp_path, fake_fimo, text):
    """out_tsv is where the caller reads hits, so a run that raises leaves
    nothing there: not the earlier run's table, and not the failing run's
    partial stdout -- an empty or truncated file reads as a scan with fewer
    hits. Between two good runs, so each side is the positive control."""
    fa, db = _scan_inputs(tmp_path)
    out = tmp_path / "hits.tsv"
    good = REAL_FIMO_TEXT if text else REAL_FIMO_OC_ROWS

    assert run_fimo(fa, db, out, text=text, meme_bin=fake_fimo.exe.parent) == out
    assert out.read_text() == good

    # FIMO streams some rows, then dies.
    fake_fimo.oc_table = None
    fake_fimo.stdout = REAL_FIMO_TEXT.splitlines(keepends=True)[0]
    fake_fimo.stderr = "Segmentation fault\n"
    fake_fimo.returncode = 139
    with pytest.raises(FimoError, match=r"^fimo exited 139\n"):
        run_fimo(fa, db, out, text=text, meme_bin=fake_fimo.exe.parent)
    assert sorted(n for n in os.listdir(tmp_path) if "hits.tsv" in n) == []

    fake_fimo.oc_table = REAL_FIMO_OC_TSV
    fake_fimo.stdout = REAL_FIMO_TEXT
    fake_fimo.returncode = 0
    assert run_fimo(fa, db, out, text=text, meme_bin=fake_fimo.exe.parent) == out
    assert out.read_text() == good
    assert sorted(n for n in os.listdir(tmp_path) if "hits.tsv" in n) == ["hits.tsv"]


def test_an_oc_run_that_exits_0_without_a_table_is_an_error(tmp_path, fake_fimo):
    fa, db = _scan_inputs(tmp_path)
    out = tmp_path / "hits.tsv"
    fake_fimo.oc_table = None
    with pytest.raises(FimoError) as e:
        run_fimo(fa, db, out, meme_bin=fake_fimo.exe.parent)
    produced = tmp_path / ".hits_fimo_oc" / "fimo.tsv"
    cmd = " ".join(fake_fimo.argvs[-1])
    assert str(e.value) == f"fimo exited 0 but wrote no {produced}\n  command: {cmd}"
    assert not out.exists()

    # Positive control: the same call, once FIMO writes its table.
    fake_fimo.oc_table = REAL_FIMO_OC_TSV
    assert run_fimo(fa, db, out, meme_bin=fake_fimo.exe.parent).read_text() == (
        REAL_FIMO_OC_ROWS
    )


def test_missing_inputs_are_refused_before_fimo_is_looked_up(tmp_path, fake_fimo):
    fa, db = _scan_inputs(tmp_path)
    absent = tmp_path / "absent"
    out = tmp_path / "o" / "hits.tsv"
    with pytest.raises(FileNotFoundError) as e:
        run_fimo(absent, db, out, meme_bin=fake_fimo.exe.parent)
    assert str(e.value) == f"FASTA does not exist: {absent}"
    with pytest.raises(FileNotFoundError) as e:
        run_fimo(fa, absent, out, meme_bin=fake_fimo.exe.parent)
    assert str(e.value) == f"motif file does not exist: {absent}"
    assert fake_fimo.argvs == []
    assert not out.parent.exists()

    # Positive control: both present, and the paths may be strings.
    assert run_fimo(str(fa), str(db), str(out), meme_bin=fake_fimo.exe.parent) == out


def test_meme_bin_decides_which_fimo_runs(tmp_path, fake_fimo):
    """The only fimo here is in meme_bin (PATH and MEME_BIN hold none): without
    the argument run_fimo must fail to find it, and with it, run exactly it."""
    fa, db = _scan_inputs(tmp_path)
    with pytest.raises(MemeToolNotFound, match="'fimo' not found"):
        run_fimo(fa, db, tmp_path / "hits.tsv")
    assert fake_fimo.argvs == []
    run_fimo(fa, db, tmp_path / "hits.tsv", meme_bin=fake_fimo.exe.parent)
    assert fake_fimo.argvs[0][0] == str(fake_fimo.exe)


# --------------------------------------------------------------------------
# run_fimo_parallel -- FIMO mocked at subprocess.Popen
# --------------------------------------------------------------------------
#
# All 87 of run_fimo_parallel's mutants read "no tests" for the same reason
# as run_fimo's (#15). FakeFimoPopen answers each chunk as `fimo --text` 5.5.9
# does: the header and one row per sequence carrying PLANTED_MOTIF, and NOTHING
# -- not even the header -- for a chunk with no hit.


def _text_hits(chunk: Path) -> str:
    rows = []
    for line in chunk.read_text().split(">")[1:]:
        name, seq = line.split("\n", 1)
        seq = seq.replace("\n", "")
        if PLANTED_MOTIF in seq:
            start = seq.index(PLANTED_MOTIF) + 1
            rows.append(
                f"PLANTED1\tplanted\t{name}\t{start}\t{start + 7}\t+\t16\t1.47e-05\t\t"
                f"{PLANTED_MOTIF}\n"
            )
    return REAL_FIMO_HEADER + "".join(rows) if rows else ""


@dataclass
class FakeFimoPopen:
    """`subprocess.Popen` for run_fimo_parallel. Like FakeFimo, the wrapper's
    own keyword arguments go to the REAL Popen around a stub, so stdout=fh,
    stderr=PIPE and text=True keep their meaning."""

    exe: Path
    # chunk file name -> (stderr, returncode) for a chunk that fails.
    fail: dict[str, tuple[str, int]] = field(default_factory=dict)
    argvs: list[list[str]] = field(default_factory=list)

    def popen(self, cmd, **kwargs):
        argv = list(cmd)
        self.argvs.append(argv)
        chunk = Path(argv[-1])
        stderr, rc = self.fail.get(chunk.name, ("", 0))
        stdout = "" if rc else _text_hits(chunk)
        stub = [sys.executable, "-I", "-S", "-c", _STUB, stdout, stderr, str(rc)]
        return _REAL_POPEN(stub, **kwargs)


_REAL_POPEN = subprocess.Popen


@pytest.fixture
def fake_popen(fake_fimo, monkeypatch):
    fake = FakeFimoPopen(fake_fimo.exe)
    monkeypatch.setattr("memewrap.fimo.subprocess.Popen", fake.popen)
    return fake


def _corpus(tmp_path, n, carriers):
    """`n` sequences s0..s{n-1}; those in `carriers` carry PLANTED_MOTIF."""
    fa = tmp_path / "in.fa"
    fa.write_text(
        "".join(
            f">s{i}\nAAAA{PLANTED_MOTIF if i in carriers else 'CCCCCCCC'}GGGG\n"
            for i in range(n)
        )
    )
    db = tmp_path / "planted.meme"
    db.write_text("MEME version 4\n")
    return fa, db


def _hit_row(i):
    return f"PLANTED1\tplanted\ts{i}\t5\t12\t+\t16\t1.47e-05\t\t{PLANTED_MOTIF}\n"


def test_the_default_parallel_scan_is_four_text_chunks_merged_under_one_header(
    tmp_path, fake_popen
):
    """Defaults: 4 chunks, --text, thresh 1e-4. Chunk 0 holds s0, s4, s8, none
    a carrier, so FIMO writes it NOTHING -- the case the source's merge lost
    its header on. The merged table still opens with the header."""
    fa, db = _corpus(tmp_path, 10, carriers={1, 2, 5, 9})
    out = tmp_path / "scan"
    with pytest.warns(UserWarning) as warned:
        merged = run_fimo_parallel(fa, db, out, meme_bin=fake_popen.exe.parent)

    assert [str(w.message) for w in warned] == [NO_QVALUES_IN_TEXT_MODE]
    # Attributed to a caller, not to the line in memewrap that raises it. (Not
    # `== __file__`: under mutmut a trampoline frame sits between this test and
    # run_fimo_parallel, and stacklevel=2 then names the trampoline.)
    assert Path(warned[0].filename).resolve() != Path(fimo_module.__file__).resolve()
    assert fake_popen.argvs == [
        [str(fake_popen.exe), "--text", "--thresh", "1e-4", str(db), str(ch)]
        for ch in (out / f"chunk_{i}.fa" for i in range(4))
    ]
    assert merged == out / "fimo.tsv"
    # Chunks hold (s0 s4 s8) (s1 s5 s9) (s2 s6) (s3 s7); rows in input order.
    assert merged.read_text() == (
        REAL_FIMO_HEADER + _hit_row(1) + _hit_row(2) + _hit_row(5) + _hit_row(9)
    )
    assert (out / "fimo_0.txt").read_text() == ""


def test_parallel_options_reach_every_chunk_in_a_new_or_existing_outdir(
    tmp_path, fake_popen
):
    fa, db = _corpus(tmp_path, 3, carriers={0, 1, 2})
    out = tmp_path / "not" / "yet" / "scan"
    for _ in range(2):  # the second run finds outdir already there
        with pytest.warns(UserWarning, match="q-value"):
            merged = run_fimo_parallel(
                fa, db, out, n_chunks=2, thresh=0.5, meme_bin=fake_popen.exe.parent
            )
        assert merged.read_text() == (
            REAL_FIMO_HEADER + _hit_row(0) + _hit_row(1) + _hit_row(2)
        )
    one_run = [
        [str(fake_popen.exe), "--text", "--thresh", "0.5", str(db), str(ch)]
        for ch in (out / "chunk_0.fa", out / "chunk_1.fa")
    ]
    assert fake_popen.argvs == one_run + one_run


def test_every_failed_chunk_is_reported_with_the_end_of_its_stderr(
    tmp_path, fake_popen
):
    """Each failure is collected -- not only the first -- with the chunk's
    output file, exit status and the last 400 characters of its stderr. The
    positive control is the same scan with no failing chunk."""
    fa, db = _corpus(tmp_path, 4, carriers={0, 1, 2, 3})
    out = tmp_path / "scan"
    long_err = "x" * 50 + "y" * 400
    fake_popen.fail = {
        "chunk_1.fa": (REAL_FIMO_FAIL_STDERR, 1),
        "chunk_2.fa": ("\n" + long_err + "\n", 1),
        "chunk_3.fa": ("", 2),
    }
    with (
        pytest.warns(UserWarning, match="q-value"),
        pytest.raises(FimoError) as e,
    ):
        run_fimo_parallel(fa, db, out, meme_bin=fake_popen.exe.parent)
    cmd = [" ".join(a) for a in fake_popen.argvs]
    assert str(e.value) == (
        "FIMO chunk(s) failed:\n"
        f"  fimo_1.txt (rc=1): {REAL_FIMO_FAIL_STDERR.strip()}\n"
        f"    command: {cmd[1]}\n"
        f"  fimo_2.txt (rc=1): {'y' * 400}\n"
        f"    command: {cmd[2]}\n"
        f"  fimo_3.txt (rc=2): \n    command: {cmd[3]}"
    )
    assert len(fake_popen.argvs) == 4, "every chunk is launched and waited for"
    assert not (out / "fimo.tsv").exists()

    fake_popen.fail = {}
    with pytest.warns(UserWarning, match="q-value"):
        merged = run_fimo_parallel(fa, db, out, meme_bin=fake_popen.exe.parent)
    assert merged.read_text() == REAL_FIMO_HEADER + "".join(map(_hit_row, range(4)))


def test_a_failed_parallel_scan_leaves_no_merged_table(tmp_path, fake_popen):
    """A rerun into the same outdir that fails must not leave the earlier
    run's fimo.tsv where this run's would be. The first run is the positive
    control."""
    fa, db = _corpus(tmp_path, 2, carriers={0, 1})
    out = tmp_path / "scan"
    with pytest.warns(UserWarning, match="q-value"):
        merged = run_fimo_parallel(fa, db, out, meme_bin=fake_popen.exe.parent)
    assert merged.read_text() == REAL_FIMO_HEADER + _hit_row(0) + _hit_row(1)

    fake_popen.fail = {"chunk_1.fa": (REAL_FIMO_FAIL_STDERR, 1)}
    with (
        pytest.warns(UserWarning, match="q-value"),
        pytest.raises(FimoError, match=r"^FIMO chunk\(s\) failed:\n  fimo_1\.txt "),
    ):
        run_fimo_parallel(fa, db, out, meme_bin=fake_popen.exe.parent)
    assert not (out / "fimo.tsv").exists()


def test_meme_bin_decides_which_fimo_the_chunks_run(tmp_path, fake_popen):
    fa, db = _corpus(tmp_path, 2, carriers={0})
    with (
        pytest.warns(UserWarning, match="q-value"),
        pytest.raises(MemeToolNotFound, match="'fimo' not found"),
    ):
        run_fimo_parallel(fa, db, tmp_path / "a")
    assert fake_popen.argvs == []
    with pytest.warns(UserWarning, match="q-value"):
        run_fimo_parallel(fa, db, tmp_path / "b", meme_bin=fake_popen.exe.parent)
    assert {argv[0] for argv in fake_popen.argvs} == {str(fake_popen.exe)}


# --------------------------------------------------------------------------
# Real execution
# --------------------------------------------------------------------------


@requires_meme
@pytest.mark.meme
def test_fimo_finds_the_planted_motif_across_chunks(tmp_path, small_fasta, motif_db):
    """Real FIMO, really chunked, really merged.

    Every sequence carries the planted motif, so a correct run reports a hit for
    all 12 -- which also proves the merge did not drop a chunk. The unit tests
    above use hand-written TSVs; only this one proves the file FIMO actually
    emits still parses with the same header assumptions.
    """
    merged = run_fimo_parallel(
        small_fasta, motif_db, tmp_path / "fimo", n_chunks=4, thresh="1e-3"
    )
    df = pd.read_csv(merged, sep="\t")
    assert "motif_id" in df.columns, f"header missing; got {list(df.columns)[:3]}"
    assert "sequence_name" in df.columns

    found = set(df["sequence_name"].astype(str))
    expected = {f"seq{i}" for i in range(12)}
    assert found == expected, f"missing sequences: {sorted(expected - found)}"

    assert df["matched_sequence"].str.contains(PLANTED_MOTIF).any()


@requires_meme
@pytest.mark.meme
def test_real_parallel_scan_is_the_single_process_scan_for_every_n_chunks(
    tmp_path, enrichment_db
):
    """Real FIMO prints motif by motif, each over the records in input order.
    Chunks are dealt round-robin, so concatenated chunk by chunk they gave a
    different file for every n_chunks; merged, they must give exactly the bytes
    of one `fimo --text` over the whole FASTA. Two motifs, so the order across
    motifs is checked as well as across records."""
    from memewrap.tools import find_tool

    rng = np.random.default_rng(11)
    recs = []
    for i in range(11):
        seq = "".join(rng.choice(list("ACGT"), size=40))
        if i % 3 != 2:
            seq = seq[:5] + PLANTED_MOTIF + seq[13:]
        if i % 2:
            seq = seq[:25] + DECOY_MOTIF + seq[33:]
        recs.append(f">r{i} record {i}\n{seq}\n")
    fa = tmp_path / "two_motifs.fa"
    fa.write_text("".join(recs))
    serial = _REAL_RUN(
        [str(find_tool("fimo")), "--text", "--thresh", "1e-4", str(enrichment_db),
         str(fa)],
        capture_output=True,
        check=True,
    ).stdout  # fmt: skip
    rows = serial.decode().splitlines()[1:]
    # Precondition: both motifs hit, interleaved across records.
    assert [r.split("\t")[0] for r in rows].count("DECOY1") >= 2
    assert [r.split("\t")[0] for r in rows].count("PLANTED1") >= 2

    for n in (1, 2, 3, 4, 11, 16):
        with pytest.warns(UserWarning, match="q-value"):
            merged = run_fimo_parallel(
                fa, enrichment_db, tmp_path / f"n{n}", n_chunks=n, thresh="1e-4"
            )
        assert merged.read_bytes() == serial, f"n_chunks={n}"


@requires_meme
@pytest.mark.meme
def test_fimo_receives_the_command_line_the_mocked_tests_pin(
    tmp_path, monkeypatch, motif_db
):
    """The argv shapes the mocked run_fimo tests assert, each handed to the REAL
    fimo, recorded on the way through and asserted, so the pinned command is
    shown to be one FIMO 5.5.9 accepts and answers as the fixtures say."""
    from memewrap.tools import find_tool

    argvs = []

    def run_and_record(cmd, **kwargs):
        argvs.append(list(cmd))
        return _REAL_RUN(cmd, **kwargs)

    monkeypatch.setattr("memewrap.fimo.subprocess.run", run_and_record)
    fa = tmp_path / "two.fa"
    fa.write_text(">s1\nCCCCTGTCTCTCGGGG\n>s2\nAAGAGAGACAAAA\n")
    exe = str(find_tool("fimo"))

    oc = run_fimo(fa, motif_db, tmp_path / "oc.tsv", thresh="1e-3")
    text = run_fimo(fa, motif_db, tmp_path / "text.tsv", thresh="1e-3", text=True)
    assert argvs == [
        [
            *(exe, "--oc", str(tmp_path / ".oc_fimo_oc"), "--thresh", "1e-3"),
            *("--max-stored-scores", "100000", str(motif_db), str(fa)),
        ],
        [exe, "--text", "--thresh", "1e-3", str(motif_db), str(fa)],
    ]
    assert oc.read_text() == REAL_FIMO_OC_ROWS
    assert text.read_text() == REAL_FIMO_TEXT

    # The failure the mocked tests replay: a FASTA as the motif file.
    with pytest.raises(FimoError) as e:
        run_fimo(fa, fa, tmp_path / "fail.tsv", thresh="1e-3", text=True)
    cmd = " ".join(argvs[-1])
    stderr = REAL_FIMO_FAIL_STDERR.strip()
    assert str(e.value) == f"fimo exited 1\n  command: {cmd}\n  stderr: {stderr}"

    # And a real failure leaves no table, in either mode, even over a good one.
    for good in (oc, text):
        with pytest.raises(FimoError, match=r"^fimo exited 1\n"):
            run_fimo(fa, fa, good, thresh="1e-3", text=good is text)
        assert not good.exists()
    assert sorted(n for n in os.listdir(tmp_path) if n.endswith(".part")) == []


@requires_meme
@pytest.mark.meme
def test_each_real_chunk_scan_gets_the_command_line_the_mocked_tests_pin(
    tmp_path, monkeypatch, motif_db
):
    """The Popen argv FakeFimoPopen's tests assert, handed to the real fimo; and
    a chunk with no hit really is an EMPTY file, as the fake answers it."""
    from memewrap.tools import find_tool

    argvs = []

    def popen_and_record(cmd, **kwargs):
        argvs.append(list(cmd))
        return _REAL_POPEN(cmd, **kwargs)

    monkeypatch.setattr("memewrap.fimo.subprocess.Popen", popen_and_record)
    fa, _ = _corpus(tmp_path, 3, carriers={1})
    out = tmp_path / "scan"
    with pytest.warns(UserWarning, match="q-value"):
        merged = run_fimo_parallel(fa, motif_db, out, n_chunks=3, thresh="1e-3")
    exe = str(find_tool("fimo"))
    assert argvs == [
        [exe, "--text", "--thresh", "1e-3", str(motif_db), str(out / f"chunk_{i}.fa")]
        for i in range(3)
    ]
    assert (out / "fimo_0.txt").read_text() == ""
    assert (out / "fimo_2.txt").read_text() == ""
    assert merged.read_text() == REAL_FIMO_HEADER + _hit_row(1)


@requires_meme
@pytest.mark.meme
def test_fimo_ignores_text_before_the_first_header_as_split_fasta_does(
    tmp_path, motif_db
):
    """The contract test_text_before_the_first_header_is_dropped_as_fimo_drops_it
    pins, checked against FIMO itself. The orphan line carries the planted motif,
    so a FIMO that scanned it would report a hit for it; FIMO run directly on
    the unsplit file and the chunked scan must report the same single hit."""
    from memewrap.fimo import run_fimo

    fa = tmp_path / "lead.fa"
    fa.write_text(f"AAAA{PLANTED_MOTIF}AAAA\n>s1\nCCCC{PLANTED_MOTIF}GGGG\n")
    whole = run_fimo(fa, motif_db, tmp_path / "whole.tsv", thresh="1e-3", text=True)
    with pytest.warns(UserWarning, match="q-value"):
        split = run_fimo_parallel(
            fa, motif_db, tmp_path / "split", n_chunks=2, thresh="1e-3"
        )
    hits = pd.read_csv(whole, sep="\t")
    assert list(hits["sequence_name"].astype(str)) == ["s1"]
    assert list(hits["start"]) == [5]
    assert split.read_text() == whole.read_text()


@requires_meme
@pytest.mark.meme
def test_a_real_scan_with_no_hits_gives_a_zero_matrix(tmp_path, motif_db):
    """The no-hit file each real path writes -- run_fimo in both modes and the
    chunked scan -- fed to build_feature_matrix, beside a hit in the same run
    as the positive control."""
    (tmp_path / "none").mkdir()
    (tmp_path / "one").mkdir()
    fa, _ = _corpus(tmp_path / "none", 3, carriers=set())
    hit, _ = _corpus(tmp_path / "one", 3, carriers={1})
    genes = ["s0", "s1", "s2"]
    for source in (fa, hit):
        out = source.parent / "out"
        tables = [
            run_fimo(source, motif_db, out / "oc.tsv", thresh="1e-3"),
            run_fimo(source, motif_db, out / "text.tsv", thresh="1e-3", text=True),
        ]
        with pytest.warns(UserWarning, match="q-value"):
            tables.append(
                run_fimo_parallel(
                    source, motif_db, out / "par", n_chunks=2, thresh="1e-3"
                )
            )
        for t in tables:
            X = build_feature_matrix(t, genes, ["PLANTED1"])
            if source is fa:
                assert t.read_text() == "", f"{t}: FIMO wrote a no-hit table"
                assert X.tolist() == [[0.0], [0.0], [0.0]], t
            else:
                assert X.tolist() == [[0.0], [16.0], [0.0]], t


@requires_meme
@pytest.mark.meme
def test_real_ids_that_look_like_numbers_reach_the_matrix(tmp_path):
    """The real FIMO side of NUMERIC_ID_TABLE: sequences named 007, 1.10 and NA
    and a motif named 1, through run_fimo in both modes and the chunked scan,
    into the matrix. s3, the one sequence without the motif, is the zero."""
    names = ["007", "1.10", "NA", "s3"]
    fa = tmp_path / "in.fa"
    fa.write_text(
        "".join(
            f">{n}\nAAAA{'CCCCCCCC' if n == 's3' else PLANTED_MOTIF}GGGG\n"
            for n in names
        )
    )
    db = tmp_path / "one.meme"
    rows = [
        " ".join("0.997" if b == base else "0.001" for b in "ACGT")
        for base in PLANTED_MOTIF
    ]
    db.write_text(
        "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
        "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
        "MOTIF 1 planted\n"
        f"letter-probability matrix: alength= 4 w= {len(PLANTED_MOTIF)} "
        "nsites= 100 E= 1e-30\n" + "\n".join(rows) + "\n"
    )
    tables = [
        run_fimo(fa, db, tmp_path / "oc.tsv", thresh="1e-3"),
        run_fimo(fa, db, tmp_path / "text.tsv", thresh="1e-3", text=True),
    ]
    with pytest.warns(UserWarning, match="q-value"):
        tables.append(
            run_fimo_parallel(fa, db, tmp_path / "par", n_chunks=2, thresh="1e-3")
        )
    for t in tables:
        assert "\t007\t" in t.read_text(), f"{t}: FIMO did not print 007 verbatim"
        X = build_feature_matrix(t, names, ["1"])
        assert X.tolist() == [[16.0], [16.0], [16.0], [0.0]], t


@requires_meme
@pytest.mark.meme
def test_the_real_scan_feeds_build_feature_matrix(tmp_path, small_fasta, motif_db):
    """Closes the loop: the matrix is built from a real FIMO TSV, not a fixture."""
    merged = run_fimo_parallel(
        small_fasta, motif_db, tmp_path / "fimo", n_chunks=3, thresh="1e-3"
    )
    genes = [f"seq{i}" for i in range(12)]
    X = build_feature_matrix(merged, genes, ["PLANTED1"])
    assert X.shape == (12, 1)
    assert (X[:, 0] > 0).all(), (
        f"{int((X[:, 0] == 0).sum())} of 12 sequences scored 0 despite carrying "
        f"the motif"
    )


# --------------------------------------------------------------------------
# q-values: `--text` streams but never computes them (2026-09-15 panel finding)
# --------------------------------------------------------------------------


@requires_meme
@pytest.mark.meme
def test_run_fimo_default_computes_qvalues_and_text_mode_does_not(
    tmp_path, small_fasta, motif_db
):
    """Positive and negative in one test, so a broken harness cannot read as green.

    FIMO computes q-values from the whole run's test count, which `--text` mode
    skips; the column is emitted but every cell is empty. The default single
    process path must therefore NOT use `--text`, and the explicit `text=True`
    escape hatch must be visibly q-value-free rather than silently so.
    """
    from memewrap.fimo import run_fimo

    full = run_fimo(small_fasta, motif_db, tmp_path / "full.tsv", thresh="1e-3")
    df = pd.read_csv(full, sep="\t", comment="#")
    assert "q-value" in df.columns
    assert df["q-value"].notna().all(), "default run_fimo left q-values empty"
    assert (df["q-value"] <= 1).all() and (df["q-value"] >= 0).all()
    assert set(df["sequence_name"].astype(str)) == {f"seq{i}" for i in range(12)}

    text = run_fimo(
        small_fasta, motif_db, tmp_path / "text.tsv", thresh="1e-3", text=True
    )
    dft = pd.read_csv(text, sep="\t", comment="#")
    assert dft["q-value"].isna().all(), "--text mode unexpectedly produced q-values"


@requires_meme
@pytest.mark.meme
def test_parallel_scan_says_out_loud_that_qvalues_are_absent(
    tmp_path, small_fasta, motif_db
):
    with pytest.warns(UserWarning, match="q-value"):
        merged = run_fimo_parallel(
            small_fasta, motif_db, tmp_path / "fimo", n_chunks=3, thresh="1e-3"
        )
    df = pd.read_csv(merged, sep="\t", comment="#")
    assert df["q-value"].isna().all()


# --------------------------------------------------------------------------
# fimo.py correctness sweep (2026-12-15). Each test was run against the
# unfixed module and seen to fail for the reason its docstring names.
# --------------------------------------------------------------------------


def test_an_oc_rerun_that_writes_no_table_does_not_return_the_earlier_runs(
    tmp_path, fake_fimo
):
    """The "exited 0 but wrote no fimo.tsv" postcondition checked that the file
    existed, not that THIS run wrote it. The work dir is fixed by out_tsv's
    stem, so after one good run its fimo.tsv is still there, and a rerun whose
    FIMO exits 0 without writing one returned the earlier run's hits as its
    own. The first run is the positive control."""
    fa, db = _scan_inputs(tmp_path)
    out = tmp_path / "hits.tsv"
    assert run_fimo(fa, db, out, meme_bin=fake_fimo.exe.parent).read_text() == (
        REAL_FIMO_OC_ROWS
    )

    fake_fimo.oc_table = None
    with pytest.raises(FimoError) as e:
        run_fimo(fa, db, out, meme_bin=fake_fimo.exe.parent)
    produced = tmp_path / ".hits_fimo_oc" / "fimo.tsv"
    cmd = " ".join(fake_fimo.argvs[-1])
    assert str(e.value) == f"fimo exited 0 but wrote no {produced}\n  command: {cmd}"
    assert not out.exists()
    assert not produced.exists()


@pytest.mark.parametrize("text", [False, True], ids=["oc", "text"])
@pytest.mark.parametrize("victim", ["fasta", "motifs"])
def test_an_out_tsv_that_is_an_input_is_refused_before_the_input_is_deleted(
    tmp_path, fake_fimo, text, victim
):
    """run_fimo removes out_tsv before FIMO starts, and it takes three paths
    positionally. `run_fimo(fa, "hits.tsv", "jaspar.meme")` -- out_tsv and
    motifs swapped, with a hits.tsv from an earlier run -- passed both input
    checks and then deleted the motif database. A symlinked directory reaches
    the same entry by another name. The call is refused before anything on
    disk changes. Positive controls: a separate out_tsv, and a symlink TO the
    input as out_tsv -- removing the link leaves the input whole."""
    fa, db = _scan_inputs(tmp_path)
    target = {"fasta": fa, "motifs": db}[victim]
    before = target.read_bytes()
    (tmp_path / "linkdir").symlink_to(tmp_path, target_is_directory=True)
    for out in (target, tmp_path / "linkdir" / target.name):
        with pytest.raises(ValueError) as e:
            run_fimo(fa, db, out, text=text, meme_bin=fake_fimo.exe.parent)
        assert str(e.value) == (
            f"out_tsv {out} is the {victim} input; run_fimo would delete it"
        )
        assert target.read_bytes() == before
    assert fake_fimo.argvs == []

    for out in (tmp_path / "hits.tsv", tmp_path / "alias"):
        if out.name == "alias":
            out.symlink_to(target)
        assert run_fimo(fa, db, out, text=text, meme_bin=fake_fimo.exe.parent) == out
        assert target.read_bytes() == before
        assert not out.is_symlink()


def test_a_text_run_that_cannot_start_fimo_leaves_no_part_file(tmp_path):
    """`--text` streams into `.<name>.part` and removed it only on a non-zero
    exit. When FIMO never ran -- an executable `fimo` the kernel cannot load
    (ENOEXEC, a truncated or wrong-architecture download), a Ctrl-C mid-scan --
    subprocess.run raised instead of returning, and the empty .part stayed
    beside out_tsv. Real exec, no mock: the kernel refuses the file. The
    exception reaches the caller unchanged; the positive control is a fimo
    that runs."""
    fa, db = _scan_inputs(tmp_path)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "fimo"
    exe.write_bytes(b"\x7fELF not really\n")
    exe.chmod(0o755)
    out = tmp_path / "hits.tsv"
    with pytest.raises(OSError) as e:
        run_fimo(fa, db, out, text=True, meme_bin=bindir)
    assert e.value.errno == 8  # ENOEXEC
    assert sorted(os.listdir(tmp_path)) == ["bin", "planted.meme", "two.fa"]

    exe.write_text(f"#!/bin/sh\nprintf '{REAL_FIMO_HEADER}'\n")
    assert run_fimo(fa, db, out, text=True, meme_bin=bindir).read_text() == (
        REAL_FIMO_HEADER
    )
    assert sorted(os.listdir(tmp_path)) == ["bin", "hits.tsv", "planted.meme", "two.fa"]


def test_an_interrupted_text_run_leaves_no_part_file(tmp_path, fake_fimo, monkeypatch):
    """The same, for an exception raised while FIMO runs: KeyboardInterrupt,
    which subprocess.run re-raises after killing the child."""
    fa, db = _scan_inputs(tmp_path)
    out = tmp_path / "hits.tsv"

    def interrupted(cmd, **kwargs):
        fake_fimo.run(cmd, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr("memewrap.fimo.subprocess.run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_fimo(fa, db, out, text=True, meme_bin=fake_fimo.exe.parent)
    assert [n for n in os.listdir(tmp_path) if "hits" in n] == []

    monkeypatch.setattr("memewrap.fimo.subprocess.run", fake_fimo.run)
    assert run_fimo(fa, db, out, text=True, meme_bin=fake_fimo.exe.parent) == out
    assert [n for n in os.listdir(tmp_path) if "hits" in n] == ["hits.tsv"]


@dataclass
class HangingPopen:
    """`subprocess.Popen` whose chunks are real processes that would run for a
    minute: a chunk the wrapper abandons is still running when the test looks.
    `raise_at` names a chunk whose launch raises instead; `interrupt_at` one
    whose wait (communicate) raises KeyboardInterrupt once."""

    raise_at: str | None = None
    interrupt_at: str | None = None
    procs: list[subprocess.Popen] = field(default_factory=list)
    stdouts: list = field(default_factory=list)

    def popen(self, cmd, **kwargs):
        chunk = Path(cmd[-1]).name
        if chunk == self.raise_at:
            raise OSError(24, "Too many open files")
        stub = [sys.executable, "-I", "-S", "-c", "import time; time.sleep(60)"]
        p = _REAL_POPEN(stub, **kwargs)
        if chunk == self.interrupt_at:
            real_communicate = p.communicate

            def interrupted_once(*a, **k):
                p.communicate = real_communicate
                raise KeyboardInterrupt

            p.communicate = interrupted_once
        self.procs.append(p)
        self.stdouts.append(kwargs["stdout"])
        return p


# kwargs, not instances: an instance built at import keeps its `procs` across
# runs of the same test in one process (mutmut calls pytest.main repeatedly).
@pytest.mark.parametrize(
    "where",
    [{"raise_at": "chunk_2.fa"}, {"interrupt_at": "chunk_0.fa"}],
    ids=["launch-raises", "wait-interrupted"],
)
def test_a_parallel_scan_that_raises_leaves_no_fimo_running(
    tmp_path, fake_popen, monkeypatch, where
):
    """Chunks are launched one by one and then waited for. An exception in
    either loop -- Popen raising EMFILE on chunk 2 (a large n_chunks against
    the open-file limit; seen for real, see the test below), or Ctrl-C while
    waiting on chunk 0 -- propagated with every chunk already launched still
    running, unwaited, its output file open. Each is now killed, reaped and
    closed, and the exception reaches the caller unchanged. The positive
    control is the same scan with FIMO answering."""
    hang = HangingPopen(**where)
    fa, db = _corpus(tmp_path, 4, carriers={0, 1, 2, 3})
    out = tmp_path / "scan"
    monkeypatch.setattr("memewrap.fimo.subprocess.Popen", hang.popen)
    expected = OSError if hang.raise_at else KeyboardInterrupt
    with pytest.warns(UserWarning, match="q-value"), pytest.raises(expected):
        run_fimo_parallel(fa, db, out, meme_bin=fake_popen.exe.parent)
    try:
        assert len(hang.procs) == (2 if hang.raise_at else 4)
        # returncode is set only by a wait; this test never waits on them.
        assert [p.returncode for p in hang.procs] == [-9] * len(hang.procs)
        assert all(fh.closed for fh in hang.stdouts)
        assert all(p.stderr.closed for p in hang.procs)
        assert not (out / "fimo.tsv").exists()
    finally:
        for p in hang.procs:
            p.kill()
            p.wait()

    monkeypatch.setattr("memewrap.fimo.subprocess.Popen", fake_popen.popen)
    with pytest.warns(UserWarning, match="q-value"):
        merged = run_fimo_parallel(fa, db, out, meme_bin=fake_popen.exe.parent)
    assert merged.read_text() == REAL_FIMO_HEADER + "".join(
        _hit_row(i) for i in range(4)
    )


_EMFILE_PROBE = """
import os, resource, sys, warnings
from pathlib import Path
from memewrap.fimo import run_fimo_parallel
d = Path(sys.argv[1])
resource.setrlimit(resource.RLIMIT_NOFILE, (48, 48))
warnings.simplefilter("ignore")
try:
    run_fimo_parallel(d / "in.fa", d / "db.meme", d / "out", n_chunks=100,
                      meme_bin=d / "bin")
except OSError as e:
    print(e.errno)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="RLIMIT_NOFILE is POSIX")
def test_a_real_fd_limit_mid_launch_leaves_no_fimo_running(tmp_path):
    """No mock: a real Popen runs out of file descriptors part-way through 100
    chunks, in a child Python whose limit is 48. Each `fimo` launched before
    that records its PID and sleeps. Before the fix the child printed 24
    (EMFILE) with every one of those still running."""
    import signal

    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "fimo"
    exe.write_text(f"#!/bin/sh\necho $$ >> {tmp_path / 'pids'}\nexec sleep 60\n")
    exe.chmod(0o755)
    (tmp_path / "in.fa").write_text("".join(f">s{i}\nACGT\n" for i in range(100)))
    (tmp_path / "db.meme").write_text("MEME version 4\n")
    env = {**os.environ, "PYTHONPATH": str(Path(fimo_module.__file__).parents[1])}
    # mutmut's stats pass sets MUTANT_UNDER_TEST=stats; inherited, it makes
    # every trampoline in this child look up a mutmut config the child cannot
    # find, so the scan raised FileNotFoundError (errno None) before any launch.
    # Hits recorded in a child never reach mutmut anyway: run the original code.
    if env.get("MUTANT_UNDER_TEST") == "stats":
        env["MUTANT_UNDER_TEST"] = ""
    proc = _REAL_RUN(
        [sys.executable, "-c", _EMFILE_PROBE, str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    # A chunk killed before its shell ran `echo` records nothing.
    pid_file = tmp_path / "pids"
    pids = [int(p) for p in pid_file.read_text().split()] if pid_file.exists() else []
    alive = []
    for pid in pids:
        try:
            os.kill(pid, 0)
            alive.append(pid)
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    assert proc.stdout == "24\n", proc.stderr
    assert len(pids) < 100, "the limit was never reached"
    assert alive == []


# chunk_1 writes FIMO's stderr volume for a ~4,000-motif database (70 bytes a
# motif, measured on 5.5.9), then says it finished. chunk_0 exits 0 once it
# sees that, or 3 after LIVENESS_S -- a bound on a hang, not a speed budget:
# unblocked, chunk_1 needs milliseconds.
LIVENESS_S = 60
_LOUD = (
    "import sys; sys.stderr.write('Using motif +MA0001.1 of width 10.\\n' * 7500); "
    "open(sys.argv[1], 'w').close()"
)
_WAITS = (
    "import os, sys, time\n"
    "t = time.monotonic() + float(sys.argv[2])\n"
    "while not os.path.exists(sys.argv[1]):\n"
    "    if time.monotonic() > t: sys.stderr.write('chunk_1 never finished'); sys.exit(3)\n"
    "    time.sleep(0.01)\n"
)


def test_a_chunk_with_a_lot_to_say_on_stderr_does_not_wait_for_the_chunks_before_it(
    tmp_path, fake_popen, monkeypatch
):
    """Each chunk's stderr was a pipe, drained only when the collection loop
    reached that chunk. FIMO writes ~70 bytes of stderr per motif AS IT SCANS,
    so past ~900 motifs a chunk fills the 64 KiB pipe and blocks mid-scan
    until every chunk before it has finished: with 3,000 motifs, chunks 1-3
    sat in pipe_write and 4 "parallel" processes took 73 s against 91 s for
    one (real FIMO 5.5.9). Here chunk_0 can only finish after chunk_1 has;
    the positive control is the stderr of a failed chunk, still reported."""
    fa, db = _corpus(tmp_path, 2, carriers={0, 1})
    out = tmp_path / "scan"
    done = tmp_path / "chunk_1.done"

    def popen(cmd, **kwargs):
        chunk = Path(cmd[-1]).name
        script, args = {
            "chunk_0.fa": (_WAITS, [str(done), str(LIVENESS_S)]),
            "chunk_1.fa": (_LOUD, [str(done)]),
        }[chunk]
        return _REAL_POPEN([sys.executable, "-I", "-S", "-c", script, *args], **kwargs)

    monkeypatch.setattr("memewrap.fimo.subprocess.Popen", popen)
    with pytest.warns(UserWarning, match="q-value"):
        merged = run_fimo_parallel(
            fa, db, out, n_chunks=2, meme_bin=fake_popen.exe.parent
        )
    assert merged.read_text() == ""

    # The stderr of a chunk that fails still reaches the message, its end kept.
    monkeypatch.setattr("memewrap.fimo.subprocess.Popen", fake_popen.popen)
    fake_popen.fail = {"chunk_1.fa": ("x" * 100_000 + "FATAL: tail", 1)}
    with pytest.warns(UserWarning, match="q-value"), pytest.raises(FimoError) as e:
        run_fimo_parallel(fa, db, out, n_chunks=2, meme_bin=fake_popen.exe.parent)
    tail = ("x" * 400 + "FATAL: tail")[-400:]
    assert str(e.value) == (
        f"FIMO chunk(s) failed:\n  fimo_1.txt (rc=1): {tail}\n"
        f"    command: {' '.join(fake_popen.argvs[-1])}"
    )


def test_a_gene_or_motif_listed_twice_gets_its_scores_in_every_position(tmp_path):
    """Rows and columns follow gene_ids / motif_ids exactly, so a label vector
    built alongside them lines up. A repeated ID kept only its LAST position
    (a dict of id -> index), so every earlier copy read as "no hit" beside a
    copy that had one. Unrepeated IDs are the positive control."""
    tsv = tmp_path / "hits.tsv"
    tsv.write_text(HEADER + _row("M1", "g1", 5) + _row("M2", "g2", 7))
    X = build_feature_matrix(tsv, ["g1", "g2", "g1"], ["M1", "M2", "M1"])
    assert X.tolist() == [[5.0, 0.0, 5.0], [0.0, 7.0, 0.0], [5.0, 0.0, 5.0]]
    assert build_feature_matrix(tsv, ["g1", "g2"], ["M1", "M2"]).tolist() == [
        [5.0, 0.0],
        [0.0, 7.0],
    ]


# The strings pandas.read_csv turns into NaN by default (pandas 2.x), every
# one a legal FASTA name and MEME motif id that FIMO prints back as written.
PANDAS_NA_STRINGS = [
    "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND",
    "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
]  # fmt: skip


def test_ids_that_pandas_reads_as_missing_keep_their_hits(tmp_path):
    """read_csv's default na_values turned a sequence or motif named NA, None,
    null, ... into NaN, which matches no id, so every hit on it was dropped and
    its row or column read as "no hit". Ordinary names in the same table are
    the positive control; the integer/zero-padded id question is separate and
    untouched (an owner decision)."""
    tsv = tmp_path / "hits.tsv"
    rows = [_row("M1", name, 3) for name in PANDAS_NA_STRINGS]
    rows += [_row(name, "g1", 4) for name in PANDAS_NA_STRINGS]
    tsv.write_text(HEADER + _row("M1", "g1", 9) + "".join(rows))
    X = build_feature_matrix(
        tsv, ["g1", *PANDAS_NA_STRINGS], ["M1", *PANDAS_NA_STRINGS]
    )
    n = len(PANDAS_NA_STRINGS)
    assert X[0].tolist() == [9.0] + [4.0] * n
    assert X[1:, 0].tolist() == [3.0] * n
    assert not X[1:, 1:].any()


def test_a_raw_oc_fimo_tsv_with_its_comment_trailer_still_reads(tmp_path):
    """The NaN fix must not change how a table is read otherwise: FIMO's own
    fimo.tsv, trailer comments and all, gives the same matrix as run_fimo's
    stripped copy."""
    raw, stripped = tmp_path / "raw.tsv", tmp_path / "stripped.tsv"
    raw.write_text(REAL_FIMO_OC_TSV)
    stripped.write_text(REAL_FIMO_OC_ROWS)
    for t in (raw, stripped):
        X = build_feature_matrix(t, ["s1", "s2", "s3"], ["PLANTED1"])
        assert X.tolist() == [[16.0], [16.0], [0.0]]


@requires_meme
@pytest.mark.meme
def test_real_fimo_prints_na_like_names_and_the_matrix_keeps_them(tmp_path):
    """FIMO 5.5.9 writes a sequence named NA and a motif named null back
    verbatim; the matrix built from its real output has their hits."""
    from conftest import _motif_block

    db = tmp_path / "na.meme"
    db.write_text(
        "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
        "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
        + _motif_block("PLANTED1", "planted", PLANTED_MOTIF)
        + _motif_block("null", "nullalt", PLANTED_MOTIF)
    )
    fa = tmp_path / "na.fa"
    fa.write_text("".join(f">{n}\nAAAA{PLANTED_MOTIF}GGGG\n" for n in ("s1", "NA")))
    for t in (
        run_fimo(fa, db, tmp_path / "oc.tsv", thresh="1e-3"),
        run_fimo(fa, db, tmp_path / "text.tsv", thresh="1e-3", text=True),
    ):
        assert "\tNA\t" in t.read_text() and t.read_text().count("null\t") == 2
        X = build_feature_matrix(t, ["s1", "NA"], ["PLANTED1", "null"])
        assert X.tolist() == [[16.0, 16.0], [16.0, 16.0]], t


def test_na_like_names_and_integer_looking_ids_both_match_as_text(tmp_path):
    """Main's 098aff8 settled the integer-id question: ids are compared as
    text, `str(id)` against the name FIMO printed. With "NA" sharing a column
    with "007" and "1", "NA" matches "NA", "007" only "007" (not 7), and "1"
    both 1 and "1" -- and the repeated-id fix fills each copy."""
    tsv = tmp_path / "hits.tsv"
    tsv.write_text(
        HEADER + _row("M1", "007", 2) + _row("M1", "1", 3) + _row("M1", "NA", 4)
    )
    X = build_feature_matrix(tsv, [7, 1, "007", "1", "NA"], ["M1"])
    assert X[:, 0].tolist() == [0.0, 3.0, 2.0, 3.0, 4.0]
