"""Table-driven properties of memewrap.fimo's pure logic.

hypothesis is not a dev dependency, so each invariant is checked over an
explicit table: exhaustive where the input space is small (every arrangement of
merge parts), and a fixed-seed random table where it is not. A failing case
prints the seed or the arrangement, so it reruns as a one-liner.

Each invariant is stated against an independent reference (a brute-force
matrix, the records as written) rather than against the module itself.
"""

from __future__ import annotations

import itertools
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from memewrap.fimo import (
    _read_fasta_records,
    build_feature_matrix,
    merge_fimo_tsvs,
    run_fimo_parallel,
    split_fasta,
)
from test_fimo import (  # noqa: F401 -- fake_fimo/fake_popen are fixtures
    PLANTED_MOTIF,
    REAL_FIMO_HEADER,
    _corpus,
    _hit_row,
    fake_fimo,
    fake_popen,
)

# --------------------------------------------------------------------------
# split_fasta: every record, whole, in round-robin order, no empty chunk
# --------------------------------------------------------------------------

# Names and sequences a FASTA can carry: unicode, spaces and tabs, a `>` after
# the first character, duplicates, an empty sequence, a long one.
_NAMES = [
    "s1",
    "s1",
    "g\u00e8ne \u03b1",
    "id with spaces\tand tab",
    "a>b",
    "007",
    "NA",
    "x" * 300,
]
_SEQS = ["ACGT", "", "N" * 5000, "acgtn", "ACGT" * 3]


def _records(n: int, seed: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    return [(f"{rng.choice(_NAMES)}", rng.choice(_SEQS)) for _ in range(n)]


def _write(path: Path, records, width: int, newline: str) -> None:
    """Records as a FASTA with sequences wrapped at `width` (0 = one line)."""
    out = []
    for h, s in records:
        out.append(f">{h}")
        step = width or max(len(s), 1)
        out.extend(s[i : i + step] for i in range(0, len(s), step))
    path.write_bytes((newline.join(out) + newline).encode())


@pytest.mark.parametrize(
    ("n_records", "n_chunks"),
    [(n, k) for n in (1, 2, 3, 7, 12) for k in (1, 2, n - 1, n, n + 1, 50) if k >= 1],
)
@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_split_deals_every_record_whole_round_robin_with_no_empty_chunk(
    tmp_path, n_records, n_chunks, newline
):
    records = _records(n_records, seed=n_records * 100 + n_chunks)
    fa = tmp_path / "in.fa"
    _write(fa, records, width=60, newline=newline)

    paths = split_fasta(fa, tmp_path / "chunks", n_chunks)

    assert len(paths) == min(n_chunks, n_records)
    chunks = [_read_fasta_records(p) for p in paths]
    assert all(chunks), "an empty chunk"
    for i, chunk in enumerate(chunks):
        assert chunk == records[i::n_chunks]
    # Re-reading a chunk is a fixed point: what split writes reads back as is.
    for p, chunk in zip(paths, chunks, strict=True):
        again = tmp_path / "again"
        split_fasta(p, again, 1)
        assert _read_fasta_records(again / "chunk_0.fa") == chunk


@pytest.mark.parametrize("width", [0, 1, 7, 60])
def test_line_wrapping_does_not_change_the_records_read(tmp_path, width):
    records = _records(9, seed=width)
    fa = tmp_path / "in.fa"
    _write(fa, records, width=width, newline="\n")
    assert _read_fasta_records(fa) == records


# --------------------------------------------------------------------------
# merge_fimo_tsvs: one header, first-found; every data row, in part order
# --------------------------------------------------------------------------

_HASH_HEADER = "#pattern name\tsequence name\tstart\n"  # MEME 4's --text header


def _part(kind: str, k: int) -> tuple[str, list[str]]:
    """(file text, its data rows) for one chunk of a given shape."""
    rows = [f"M{k}\tx\ts{k}_{j}\t1\t8\t+\t{k}.{j}\t1e-5\t\tACGT\n" for j in range(2)]
    return {
        "empty": ("", []),
        "header+rows": (REAL_FIMO_HEADER + "".join(rows), rows),
        "header-only": (REAL_FIMO_HEADER, []),
        "rows-only": ("".join(rows), rows),
        "hash+rows": (_HASH_HEADER + "".join(rows), rows),
    }[kind]


_KINDS = ["empty", "header+rows", "header-only", "rows-only", "hash+rows"]


@pytest.mark.parametrize(
    "kinds",
    [ks for n in range(4) for ks in itertools.product(_KINDS, repeat=n)],
    ids=lambda ks: ",".join(ks) or "none",
)
def test_merge_keeps_the_first_header_and_every_row_in_order(tmp_path, kinds):
    """Exhaustive over every arrangement of up to 3 parts of 5 shapes."""
    parts, rows, headers = [], [], []
    for k, kind in enumerate(kinds):
        text, part_rows = _part(kind, k)
        p = tmp_path / f"fimo_{k}.txt"
        p.write_text(text)
        parts.append(p)
        rows += part_rows
        if text and not kind.startswith(("empty", "rows")):
            headers.append(text.splitlines(keepends=True)[0])

    merged = merge_fimo_tsvs(parts, tmp_path / "fimo.tsv")

    assert merged.read_text() == "".join(headers[:1] + rows)


# --------------------------------------------------------------------------
# build_feature_matrix: the brute-force max, shaped and ordered as asked
# --------------------------------------------------------------------------

_HEADER9 = "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\tp-value\tq-value\tmatched_sequence\n"
_GENES = ["g1", "g2", "AT1G01010", "NA", "null", "None", "nan", "gène"]
_MOTIFS = ["MA0001.1", "MA0002.2", "NA", "None", "M-1"]


def _hits(rng: random.Random, n: int) -> list[tuple[str, str, float]]:
    pool_g = [*_GENES, "absent_gene"]
    pool_m = [*_MOTIFS, "absent_motif"]
    # Scores from FIMO's range, negatives included, with repeats per pair.
    return [
        (rng.choice(pool_m), rng.choice(pool_g), round(rng.uniform(-10, 30), 3))
        for _ in range(n)
    ]


def _brute_force(hits, genes, motifs) -> np.ndarray:
    X = np.zeros((len(genes), len(motifs)))
    for i, g in enumerate(genes):
        for j, m in enumerate(motifs):
            scores = [s for (hm, hg, s) in hits if hg == g and hm == m]
            if scores:
                X[i, j] = max(scores)
    return X


@pytest.mark.parametrize("seed", range(60))
def test_the_matrix_is_the_brute_force_max_per_pair(tmp_path, seed):
    rng = random.Random(seed)
    hits = _hits(rng, rng.randint(0, 40))
    genes = rng.sample(_GENES, rng.randint(0, len(_GENES)))
    genes += rng.sample(genes, min(len(genes), rng.randint(0, 2)))  # repeats
    rng.shuffle(genes)
    motifs = rng.sample(_MOTIFS, rng.randint(0, len(_MOTIFS)))
    motifs += rng.sample(motifs, min(len(motifs), rng.randint(0, 2)))
    tsv = tmp_path / "hits.tsv"
    # FIMO writes NOTHING for no hits -- not a header-only table.
    tsv.write_text(
        _HEADER9
        + "".join(f"{m}\tx\t{g}\t1\t8\t+\t{s}\t1e-5\t\tACGT\n" for m, g, s in hits)
        if hits
        else ""
    )

    X = build_feature_matrix(tsv, genes, motifs)

    assert X.shape == (len(genes), len(motifs))
    np.testing.assert_array_equal(X, _brute_force(hits, genes, motifs))

    # Equivariance: permuting the caller's ids permutes the matrix the same way.
    perm_g = rng.sample(range(len(genes)), len(genes))
    perm_m = rng.sample(range(len(motifs)), len(motifs))
    Y = build_feature_matrix(
        tsv, [genes[i] for i in perm_g], [motifs[j] for j in perm_m]
    )
    np.testing.assert_array_equal(Y, X[np.ix_(perm_g, perm_m)])


def _matrix_before_this_sweep(fimo_tsv, gene_ids, motif_ids) -> np.ndarray:
    """build_feature_matrix as of 4e1815f, verbatim, as the reference for what
    this sweep must NOT change: unique ids whose names pandas does not read as
    missing, integer-looking ones included."""
    gene_ids, motif_ids = list(gene_ids), list(motif_ids)
    idx = {g: i for i, g in enumerate(gene_ids)}
    mdx = {m: j for j, m in enumerate(motif_ids)}
    X = np.zeros((len(gene_ids), len(motif_ids)))
    try:
        df = pd.read_csv(
            fimo_tsv, sep="\t", usecols=["motif_id", "sequence_name", "score"]
        )
    except pd.errors.EmptyDataError:
        return X
    df = df[df["sequence_name"].isin(idx) & df["motif_id"].isin(mdx)]
    if df.empty:
        return X
    grp = df.groupby(["sequence_name", "motif_id"], sort=False)["score"].max()
    for (g, m), s in grp.items():
        X[idx[g], mdx[m]] = s
    return X


# Integer-looking names are the open owner decision: whatever they did before
# this sweep, they must still do.
_INTEGERISH = ["007", "7", "1", "01", "1e3", "-2", "3.0"]


@pytest.mark.parametrize("seed", range(40))
def test_unique_ordinary_ids_match_exactly_as_before_this_sweep(tmp_path, seed):
    rng = random.Random(seed)
    names = rng.sample(_INTEGERISH, rng.randint(1, len(_INTEGERISH)))
    if rng.random() < 0.5:
        names.append("g1")  # a string among them changes read_csv's dtype
    motifs = ["M1", "M2"]
    rows = [
        f"{rng.choice(motifs)}\tx\t{rng.choice(names)}\t1\t8\t+\t{rng.randint(-5, 20)}"
        "\t1e-5\t\tACGT\n"
        for _ in range(rng.randint(1, 15))
    ]
    tsv = tmp_path / "hits.tsv"
    tsv.write_text(_HEADER9 + "".join(rows))
    # Asked for as ints, as strings, and as floats, each without repeats.
    for genes in (
        list(dict.fromkeys(int(float(n)) for n in names if n != "g1")),
        list(names),
        list(dict.fromkeys(float(n) for n in names if n != "g1")),
    ):
        np.testing.assert_array_equal(
            build_feature_matrix(tsv, genes, motifs),
            _matrix_before_this_sweep(tsv, genes, motifs),
        )


# --------------------------------------------------------------------------
# run_fimo_parallel: the chunked scan equals one scan, for any n_chunks
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n_chunks", [1, 2, 3, 5, 9, 10, 11, 40])
@pytest.mark.parametrize("carriers", [set(), {0}, {9}, {0, 3, 4, 8}, set(range(10))])
def test_a_chunked_scan_reports_each_carrier_once_under_one_header(
    tmp_path, request, n_chunks, carriers
):
    """FIMO mocked at Popen, answering each chunk as 5.5.9 does (nothing at
    all for a chunk with no hit). Whatever the chunking, the merged table is
    one header and one row per carrier, or empty when nothing was found."""
    fake = request.getfixturevalue("fake_popen")
    fa, db = _corpus(tmp_path, 10, carriers)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        merged = run_fimo_parallel(
            fa, db, tmp_path / "scan", n_chunks=n_chunks, meme_bin=fake.exe.parent
        )
    text = merged.read_text()
    if not carriers:
        assert text == ""
        return
    lines = text.splitlines(keepends=True)
    assert lines[0] == REAL_FIMO_HEADER
    assert sorted(lines[1:]) == sorted(_hit_row(i) for i in carriers)
    assert text.count("motif_id") == 1
    assert all(PLANTED_MOTIF in line for line in lines[1:])
