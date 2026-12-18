"""MEME's identifier columns are read back as the text MEME printed.

FIMO, TOMTOM, SEA and AME copy motif IDs, sequence names and (SEA's `DB`,
AME's `motif_DB`) the motif file's path into unquoted tab-separated tables.
pandas' CSV defaults read some of those names as syntax: a `#` anywhere ended
the row, a leading `"` opened a quoted field across tabs and lines, `NA` was a
missing value, and `4609` was a number. See `memewrap._table`.

The tables below are verbatim MEME 5.5.9 output for a database whose planted
motif is `"MA#1` and whose decoy is `NA`, scanned over sequences named `4609`
and `0012`. The last test drives the real binaries through the same names.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from conftest import (
    DECOY_MOTIF,
    PLANTED_MOTIF,
    _motif_block,
    make_corpus,
    requires_enrichment,
    requires_meme,
    write_fasta,
)
from memewrap import (
    build_feature_matrix,
    match_count,
    read_ame,
    read_sea,
    read_tomtom,
    run_ame,
    run_fimo,
    run_sea,
)

# Opens a pandas quote AND holds pandas' comment character.
QUOTED = '"MA#1'

# `fimo --text --thresh 1e-4 db.meme s.fa`
REAL_FIMO = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\tp-value\t"
    "q-value\tmatched_sequence\n"
    '"MA#1\tplanted\t4609\t25\t32\t+\t16\t1.47e-05\t\tTGTCTCTC\n'
    '"MA#1\tplanted\t0012\t17\t24\t+\t16\t1.47e-05\t\tTGTCTCTC\n'
)

# `tomtom -no-ssc -oc tt -thresh 1.0 -dist ed -min-overlap 4 db.meme db.meme`
REAL_TOMTOM = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\tOverlap\t"
    "Query_consensus\tTarget_consensus\tOrientation\n"
    '"MA#1\t"MA#1\t0\t2.86543e-05\t5.73085e-05\t0.000114617\t8\tTGTCTCTC\tTGTCTCTC\t+\n'
    '"MA#1\tNA\t1\t0.964283\t1.92857\t0.999992\t7\tTGTCTCTC\tCTGTAATC\t-\n'
    "NA\tNA\t0\t3.68411e-05\t7.36822e-05\t0.000147364\t8\tGATTACAG\tGATTACAG\t+\n"
    'NA\t"MA#1\t1\t0.975457\t1.95091\t0.999997\t7\tGATTACAG\tGAGAGACA\t-\n'
    "\n"
    "# Tomtom (Motif Comparison Tool): Version 5.5.9 compiled on May 27 2026 at 12:41:21\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/tomtom-output-format.html.\n"
    "# tomtom -no-ssc -oc tt -thresh 1.0 -dist ed -min-overlap 4 db.meme db.meme\n"
)

# `sea --text --p p.fa --n c.fa --m db.meme`
REAL_SEA = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
    '1\tdb.meme\t"MA#1\tplanted\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16\t'
    "1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23\n"
    "2\tdb.meme\tNA\tdecoy\tGATTACAG\t12\t6.67\t24\t13.33\t0.52\t-1e-06\t"
    "9.89e-1\t-0.01\t1.98e0\t0.68\t9.89e-1\t-0.01\n"
    "\n"
    "# SEA (Simple Enrichment Analysis): Version 5.5.9 compiled on May 27 2026 at 12:41:20\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/sea-output-format.html.\n"
    "# sea --text --p p.fa --n c.fa --m db.meme\n"
)

# `ame --text --control c.fa p.fa db.meme`
REAL_AME = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
    '1\tdb.meme\t"MA#1\tplanted\tTGTCTCTC\t4.37e-97\t8.08e-95\t1.62e-94\t185\t'
    "200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
    "2\tdb.meme\tNA\tdecoy\tGATTACAG\t1.00e0\t1.00e0\t2.00e0\t1\t200\t200\t200\t"
    "224\t0\t0.00\t1\t0.50\n"
    "\n"
    "# AME (Analysis of Motif Enrichment): Version 5.5.9 compiled on May 27 2026 at 12:40:54\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/ame-output-format.html.\n"
    "# ame --text --control c.fa p.fa db.meme\n"
)


def test_feature_matrix_finds_numeric_sequence_names_and_quoted_motif_ids(tmp_path):
    tsv = tmp_path / "fimo.tsv"
    tsv.write_text(REAL_FIMO)
    X = build_feature_matrix(tsv, ["4609", "0012", "absent"], [QUOTED, "NA"])
    np.testing.assert_array_equal(X, [[16.0, 0.0], [16.0, 0.0], [0.0, 0.0]])

    # IDs given as numbers are matched by their text: 4609 is "4609", and 12
    # is not "0012".
    X = build_feature_matrix(tsv, [4609, 12], [QUOTED])
    np.testing.assert_array_equal(X, [[16.0], [0.0]])


def test_read_tomtom_keeps_quoted_hashed_and_NA_motif_ids(tmp_path):
    tsv = tmp_path / "tomtom.tsv"
    tsv.write_text(REAL_TOMTOM)
    df = read_tomtom(tsv)
    assert list(df["Query_ID"]) == [QUOTED, QUOTED, "NA", "NA"]
    assert list(df["Target_ID"]) == [QUOTED, "NA", "NA", QUOTED]
    assert list(df["q-value"]) == [0.000114617, 0.999992, 0.000147364, 0.999997]
    assert list(df["Overlap"]) == [8, 7, 8, 7]
    assert str(df["Overlap"].dtype) == "int64"


def test_match_count_counts_quoted_and_NA_query_motifs(tmp_path, monkeypatch):
    """Both query motifs match themselves at q ~ 1e-4. Read with pandas'
    defaults, the quoted ID swallowed its rows and NA was not a motif."""
    q, bindir = tmp_path / "q.meme", tmp_path / "bin"
    q.write_text("MEME version 4\n")
    bindir.mkdir()
    (bindir / "tomtom").write_text("#!/bin/sh\nexit 99\n")
    (bindir / "tomtom").chmod(0o755)

    def tomtom(cmd, **kwargs):
        oc = cmd[cmd.index("-oc") + 1]
        Path(oc, "tomtom.tsv").write_text(REAL_TOMTOM)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("memewrap.tomtom.subprocess.run", tomtom)
    assert match_count(q, q, outdir=tmp_path / "tt", meme_bin=bindir) == 2
    # The threshold still decides: no self-match is below 1e-4.
    assert (
        match_count(q, q, q_thresh=1e-4, outdir=tmp_path / "tt", meme_bin=bindir) == 0
    )


@pytest.mark.parametrize(
    "reader, table, id_col, db_col",
    [(read_sea, REAL_SEA, "ID", "DB"), (read_ame, REAL_AME, "motif_ID", "motif_DB")],
    ids=["sea", "ame"],
)
def test_enrichment_tables_keep_quoted_hashed_and_NA_motif_ids(
    tmp_path, reader, table, id_col, db_col
):
    tsv = tmp_path / "t.tsv"
    tsv.write_text(table)
    df = reader(tsv)
    assert list(df[id_col]) == [QUOTED, "NA"]
    assert list(df[db_col]) == ["db.meme", "db.meme"]
    assert str(df[id_col].dtype) == "string"
    # The rows were read whole: the planted motif's p-value is its own.
    p = "PVALUE" if reader is read_sea else "p-value"
    assert df[p].iloc[0] == pytest.approx(
        1.08e-76 if reader is read_sea else 4.37e-97, rel=1e-9, abs=0
    )


def _awkward_db(d):
    db = d / "db.meme"
    db.write_text(
        "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
        "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
        + _motif_block(QUOTED, "planted", PLANTED_MOTIF)
        + _motif_block("NA", "decoy", DECOY_MOTIF)
    )
    return db


@requires_meme
@requires_enrichment
@pytest.mark.meme
def test_each_reader_returns_the_names_real_meme_printed(
    tmp_path, primary_fasta, control_fasta
):
    """The motif file sits under `run#2/`, so SEA's DB and AME's motif_DB
    columns carry a `#` as well."""
    d = tmp_path / "run#2"
    d.mkdir()
    db = _awkward_db(d)
    seqs = [s for _, s in make_corpus(2, 40, seed=3, motif=PLANTED_MOTIF)]
    fasta = write_fasta(d / "s.fa", [("4609", seqs[0]), ("0012", seqs[1])])

    X = build_feature_matrix(
        run_fimo(fasta, db, d / "fimo.tsv"), ["4609", "0012"], [QUOTED, "NA"]
    )
    assert (X[:, 0] > 0).all() and (X[:, 1] == 0).all()

    assert match_count(db, db, outdir=d / "tt") == 2
    tt = read_tomtom(d / "tt" / "tomtom.tsv")
    assert sorted(tt["Query_ID"]) == sorted([QUOTED, QUOTED, "NA", "NA"])

    sea = read_sea(run_sea(primary_fasta, db, d / "sea", control=control_fasta))
    assert list(sea["ID"]) == [QUOTED, "NA"]
    assert list(sea["DB"]) == [str(db), str(db)]

    ame = read_ame(run_ame(primary_fasta, db, d / "ame", control=control_fasta))
    assert list(ame["motif_ID"]) == [QUOTED, "NA"]
    assert list(ame["motif_DB"]) == [str(db), str(db)]
