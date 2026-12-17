"""Seeded fuzz tests for every parser and decoder of external input.

What counts as external input here: FASTA files (`split_fasta`), FIMO / TOMTOM /
SEA / AME result tables (`merge_fimo_tsvs`, `build_feature_matrix`,
`read_tomtom`, `read_sea`, `read_ame`), what those binaries print or write
(`run_fimo`, `run_sea`, `run_ame`, `match_count`), and motif databases
(`verify_meme_db`).

Why seeded `random` and not hypothesis: CI installs the project plus pytest
only, and runs the suite a second time with no network, so a hypothesis
import would either fail or be skipped there. Every loop below draws from
`random.Random(<fixed seed>)` and names the case index in its assertion
message, so a failure reproduces exactly.

Every MEME binary is replaced at `subprocess.run`. As in test_ame/test_fimo,
the fake hands the wrapper's own keyword arguments to the REAL subprocess.run
around a tiny Python stub, so `capture_output` / `text` keep their real
meaning; the executable it resolves exits 99 if anything ever runs it, so a
patch that did not bind fails loudly. No test here touches the network.

Tests headed "Regression test" reproduced a defect when this file was
written, as strict xfails; main has since fixed each one, and the comment
names the fixing commit. The one remaining `xfail(strict=True)` reproduces a
defect still in the code. In every one of these the positive control runs
first, so only the assertion that names the bug can decide the outcome.
"""

from __future__ import annotations

import random
import string
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from memewrap import (
    AmeError,
    SeaError,
    build_feature_matrix,
    match_count,
    read_ame,
    read_sea,
    read_tomtom,
    run_ame,
    run_fimo,
    run_sea,
    verify_meme_db,
)
from memewrap.ame import AME_DTYPES
from memewrap.fimo import merge_fimo_tsvs, split_fasta
from memewrap.sea import SEA_DTYPES

N_CASES = 40

# --------------------------------------------------------------------------
# Generators
# --------------------------------------------------------------------------

_ID_TAIL = string.ascii_letters + string.digits + "._-:+"


def _safe_id(rng: random.Random) -> str:
    """An ID pandas cannot mistake for a number or a missing value.

    "M" + a letter can never be numeric, and none of pandas' NA sentinels
    ("NA", "None", "nan", "null", "N/A", ...) starts with "M". The regression
    tests below cover the IDs this deliberately avoids.
    """
    return (
        "M"
        + rng.choice(string.ascii_letters)
        + "".join(rng.choice(_ID_TAIL) for _ in range(rng.randint(0, 10)))
    )


def _sci(rng: random.Random) -> str:
    """A positive number as MEME prints them: 3 significant digits, e-notation."""
    return f"{rng.uniform(1, 9.99):.2f}e{rng.randint(-300, 2)}"


def _parsed(x: str) -> pytest.approx:
    """What a decimal MEME prints should parse to.

    pandas' default C float parser before 3.1 is not correctly rounded: under
    3.0.5 "7.35e-136" comes back one ulp from float("7.35e-136"); 3.1.2 parses
    it exactly. pyproject allows pandas>=2.0, so the test allows both. Two ulps of relative slack
    absorbs that and nothing else; a wrong column or a lost exponent is still
    off by orders of magnitude. (Thresholds such as 0.05 parse exactly, so
    this slack does not hide a q < q_thresh boundary flip.)
    """
    return pytest.approx(float(x), rel=5e-16, abs=0)


def _dna(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("ACGTN") for _ in range(n))


# --------------------------------------------------------------------------
# Fake MEME binaries
# --------------------------------------------------------------------------

_REAL_RUN = subprocess.run
_STUB = (
    "import sys; sys.stdout.write(sys.argv[1]); sys.stderr.write(sys.argv[2]); "
    "sys.exit(int(sys.argv[3]))"
)


@dataclass
class FakeMeme:
    """`subprocess.run` for every wrapper: records argv, answers as told.

    `oc_files(argv)` returns {filename: text} written into the `-oc`/`--oc`
    directory before the stub process runs, as TOMTOM/FIMO/SEA/AME do.
    """

    bindir: Path
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    oc_files: Callable[[list[str]], dict[str, str]] = lambda argv: {}
    argvs: list[list[str]] = field(default_factory=list)

    def run(self, cmd, **kwargs):
        argv = [str(a) for a in cmd]
        self.argvs.append(argv)
        for flag in ("-oc", "--oc"):
            if flag in argv:
                oc = Path(argv[argv.index(flag) + 1])
                oc.mkdir(parents=True, exist_ok=True)
                for name, text in self.oc_files(argv).items():
                    (oc / name).write_text(text)
        stub = [sys.executable, "-I", "-S", "-c", _STUB]
        stub += [self.stdout, self.stderr, str(self.returncode)]
        return _REAL_RUN(stub, **kwargs)


@pytest.fixture
def fake_meme(tmp_path, monkeypatch):
    bindir = tmp_path / "meme_bin"
    bindir.mkdir()
    for tool in ("streme", "tomtom", "fimo", "sea", "ame"):
        exe = bindir / tool
        exe.write_text(f"#!/bin/sh\necho 'stub {tool} ran: unpatched' >&2\nexit 99\n")
        exe.chmod(0o755)
    fake = FakeMeme(bindir)
    monkeypatch.setattr(subprocess, "run", fake.run)
    return fake


def _touch(path: Path, text: str = "x\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


# --------------------------------------------------------------------------
# FASTA: split_fasta / _read_fasta_records
# --------------------------------------------------------------------------


def _read_back(path: Path) -> list[tuple[str, str]]:
    lines = path.read_text().split("\n")
    assert lines[-1] == "", f"{path} does not end in a newline"
    lines = lines[:-1]
    assert len(lines) % 2 == 0, f"{path} is not header/sequence pairs"
    return [(lines[i][1:], lines[i + 1]) for i in range(0, len(lines), 2)]


def test_split_fasta_deals_every_record_round_robin_whatever_the_line_layout(
    tmp_path,
):
    """Wrapped sequence lines, blank lines, CRLF endings and odd headers must
    not change which records come out, or where they land."""
    rng = random.Random(1001)
    header_chars = string.ascii_letters + string.digits + " \t|>=;:/._-"
    for case in range(N_CASES):
        n = rng.randint(1, 12)
        records = []
        for _ in range(n):
            header = rng.choice(string.ascii_letters) + "".join(
                rng.choice(header_chars) for _ in range(rng.randint(0, 20))
            )
            records.append((header, _dna(rng, rng.randint(0, 90))))
        eol = rng.choice(["\n", "\r\n"])
        text = ""
        for h, s in records:
            text += f">{h}{eol}"
            width = rng.randint(1, 30)
            for i in range(0, len(s), width):
                text += s[i : i + width] + eol
                if rng.random() < 0.2:
                    text += eol  # stray blank line inside a record
        if rng.random() < 0.5:
            text = text.rstrip("\r\n")  # no newline at end of file
        src = tmp_path / f"in_{case}.fa"
        src.write_bytes(text.encode())

        n_chunks = rng.randint(1, 15)
        outdir = tmp_path / f"chunks_{case}"
        paths = split_fasta(src, outdir, n_chunks)

        k = min(n_chunks, n)
        assert paths == [outdir / f"chunk_{i}.fa" for i in range(k)], case
        for i, p in enumerate(paths):
            assert _read_back(p) == records[i::n_chunks], (case, i, text)

    # Negative controls, same function: nothing to split, and a nonsense count.
    empty = _touch(tmp_path / "empty.fa", "\n\n")
    with pytest.raises(ValueError) as e:
        split_fasta(empty, tmp_path / "x", 2)
    assert str(e.value) == f"no FASTA records in {empty}"
    with pytest.raises(ValueError) as e:
        split_fasta(src, tmp_path / "x", 0)
    assert str(e.value) == "n_chunks must be >= 1, got 0"


# --------------------------------------------------------------------------
# FIMO tables: merge_fimo_tsvs / build_feature_matrix / run_fimo
# --------------------------------------------------------------------------

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)


def _fimo_rows(rng, n, genes, motifs, qvalue=False) -> list[str]:
    rows = []
    for _ in range(n):
        start = rng.randint(1, 500)
        rows.append(
            f"{rng.choice(motifs)}\talt\t{rng.choice(genes)}\t{start}\t{start + 7}\t"
            f"{rng.choice('+-')}\t{rng.randint(-400, 400) / 10}\t{_sci(rng)}\t"
            f"{_sci(rng) if qvalue else ''}\t{_dna(rng, 8)}\n"
        )
    return rows


def _reference_matrix(rows: list[str], genes: list[str], motifs: list[str]):
    best: dict[tuple[str, str], float] = {}
    for r in rows:
        f = r.rstrip("\n").split("\t")
        key = (f[2], f[0])
        best[key] = max(best.get(key, -np.inf), float(f[6]))
    X = np.zeros((len(genes), len(motifs)))
    for i, g in enumerate(genes):
        for j, m in enumerate(motifs):
            if (g, m) in best:
                X[i, j] = best[(g, m)]
    return X


def test_merged_chunks_equal_the_unsplit_scan_and_give_the_same_matrix(tmp_path):
    """Any split of one scan's rows into chunks -- empty chunks anywhere,
    including first -- merges back to that scan, header once, rows in order."""
    rng = random.Random(2002)
    for case in range(N_CASES):
        genes = [_safe_id(rng) for _ in range(rng.randint(1, 6))]
        motifs = [_safe_id(rng) for _ in range(rng.randint(1, 4))]
        rows = _fimo_rows(rng, rng.randint(0, 25), genes, motifs)
        cuts = sorted(rng.randint(0, len(rows)) for _ in range(rng.randint(0, 5)))
        bounds = [0, *cuts, len(rows)]
        parts = []
        for i in range(len(bounds) - 1):
            chunk = rows[bounds[i] : bounds[i + 1]]
            p = tmp_path / f"c{case}_{i}.txt"
            # fimo --text writes its header only when it writes a hit.
            p.write_text(FIMO_HEADER + "".join(chunk) if chunk else "")
            parts.append(p)

        merged = merge_fimo_tsvs(parts, tmp_path / f"merged_{case}.tsv")
        expect = FIMO_HEADER + "".join(rows) if rows else ""
        assert merged.read_text() == expect, case

        # Ask for genes/motifs the scan never saw, too: they must be zero rows.
        g_ask = [*rng.sample(genes, len(genes)), "Mabsent_gene"]
        m_ask = [*rng.sample(motifs, len(motifs)), "Mabsent_motif"]
        X = build_feature_matrix(merged, g_ask, m_ask)
        assert X.shape == (len(g_ask), len(m_ask)), case
        np.testing.assert_array_equal(
            X, _reference_matrix(rows, g_ask, m_ask), err_msg=str(case)
        )


def test_build_feature_matrix_is_stable_under_row_order_and_header_only_input(
    tmp_path,
):
    rng = random.Random(2003)
    genes = ["MgA", "MgB", "MgC"]
    motifs = ["MmX", "MmY"]
    for case in range(N_CASES):
        rows = _fimo_rows(rng, rng.randint(1, 30), genes, motifs)
        a = _touch(tmp_path / f"a{case}.tsv", FIMO_HEADER + "".join(rows))
        shuffled = rows[:]
        rng.shuffle(shuffled)
        b = _touch(tmp_path / f"b{case}.tsv", FIMO_HEADER + "".join(shuffled))
        Xa = build_feature_matrix(a, genes, motifs)
        np.testing.assert_array_equal(Xa, build_feature_matrix(b, genes, motifs))
        np.testing.assert_array_equal(Xa, _reference_matrix(rows, genes, motifs))
    # A scan with no hits, either as FIMO writes it (empty) or header-only.
    for text in ("", FIMO_HEADER):
        p = _touch(tmp_path / "nohits.tsv", text)
        np.testing.assert_array_equal(
            build_feature_matrix(p, genes, motifs), np.zeros((3, 2))
        )


# Regression test. Found by this audit as a strict xfail: build_feature_matrix lets
# pandas infer ID dtypes: numeric-looking or NA-like sequence/motif IDs never match
# and their hits silently become 0. Fixed on main by c158c5d / 098aff8 (identifier
# columns read as text).
def test_build_feature_matrix_keeps_hits_for_numeric_looking_ids(tmp_path):
    def scan(gene: str, motif: str) -> Path:
        return _touch(
            tmp_path / "scan.tsv",
            FIMO_HEADER
            + f"{motif}\talt\t{gene}\t1\t8\t+\t16.5\t1.47e-05\t\tTGTCTCTC\n",
        )

    # Positive control: the same hit under letter-prefixed IDs is found.
    X = build_feature_matrix(scan("AT1G01010", "MA0001.1"), ["AT1G01010"], ["MA0001.1"])
    assert X.tolist() == [[16.5]]

    # FIMO's sequence_name is the FASTA header's first word, so Entrez-style
    # gene IDs are all digits; motif IDs from a custom database can be too.
    for gene, motif in [
        ("007", "MA0001.1"),
        ("12345", "MA0001.1"),
        ("AT1G01010", "1"),
        ("NA", "MA0001.1"),
    ]:
        X = build_feature_matrix(scan(gene, motif), [gene], [motif])
        assert X.tolist() == [[16.5]], f"hit for ({gene!r}, {motif!r}) lost"


def test_run_fimo_oc_mode_strips_exactly_the_comment_and_blank_lines(
    tmp_path, fake_meme
):
    rng = random.Random(2004)
    fasta = _touch(tmp_path / "in.fa", ">s\nACGT\n")
    motifs = _touch(tmp_path / "db.meme")
    for case in range(N_CASES):
        genes = [_safe_id(rng) for _ in range(3)]
        rows = _fimo_rows(rng, rng.randint(0, 12), genes, ["MPLANTED1"], qvalue=True)
        table = (FIMO_HEADER + "".join(rows)) if rows else ""
        trailer = "\n# FIMO (Find Individual Motif Occurrences): Version 5.5.9\n"
        trailer += "".join(
            rng.choice(["# provenance line\n", "\n", "   \n"])
            for _ in range(rng.randint(0, 4))
        )
        fake_meme.oc_files = lambda argv, t=table + trailer: {"fimo.tsv": t}
        out = run_fimo(
            fasta, motifs, tmp_path / f"o{case}" / "hits.tsv", meme_bin=fake_meme.bindir
        )
        assert out.read_text() == table, case


# --------------------------------------------------------------------------
# TOMTOM: read_tomtom / match_count
# --------------------------------------------------------------------------

TOMTOM_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\tOverlap\t"
    "Query_consensus\tTarget_consensus\tOrientation\n"
)
TOMTOM_TRAILER = (
    "\n# Tomtom (Motif Comparison Tool): Version 5.5.9\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/tomtom-output-format.html.\n"
    "# tomtom -oc oc -no-ssc -thresh 1.0 -dist ed -min-overlap 4 q.meme t.meme\n"
)


def _tomtom_row(q: str, t: str, qval: str) -> str:
    return f"{q}\t{t}\t0\t1.00e-05\t1.00e-04\t{qval}\t8\tTGTCTCTC\tTGTCTCTC\t+\n"


def test_match_count_counts_distinct_queries_below_q_on_any_table(tmp_path, fake_meme):
    """Random TOMTOM tables through the real argv/outdir/read path: the count
    is the number of distinct Query_IDs with q < q_thresh, the parsed table is
    every data row, and tomtom.tsv on disk is what TOMTOM wrote."""
    rng = random.Random(3001)
    query = _touch(tmp_path / "q.meme")
    target = _touch(tmp_path / "t" / "streme.txt")
    for case in range(N_CASES):
        queries = [_safe_id(rng) for _ in range(rng.randint(1, 6))]
        rows, parsed = [], []
        for _ in range(rng.randint(0, 20)):
            q, t, qv = rng.choice(queries), _safe_id(rng), _sci(rng)
            rows.append(_tomtom_row(q, t, qv))
            parsed.append((q, t, float(qv)))
        q_thresh = rng.choice([1e-10, 1e-3, 0.05, 0.5, 1.0])
        if rng.random() < 0.5:
            # A match AT the threshold, from a query with no other row: q <
            # q_thresh is strict, so it must not count. These values parse
            # exactly, so the boundary is the code's, not the float parser's.
            q, t, qv = f"MAT_{case}", _safe_id(rng), f"{q_thresh:.2e}"
            rows.insert(rng.randint(0, len(rows)), _tomtom_row(q, t, qv))
            parsed.insert(rows.index(_tomtom_row(q, t, qv)), (q, t, float(qv)))
        table = TOMTOM_HEADER + "".join(rows) + rng.choice(["", TOMTOM_TRAILER])
        fake_meme.oc_files = lambda argv, t=table: {"tomtom.tsv": t}
        outdir = tmp_path / f"oc{case}"

        n = match_count(
            query, target, q_thresh=q_thresh, outdir=outdir, meme_bin=fake_meme.bindir
        )
        assert n == len({q for q, _, qv in parsed if qv < q_thresh}), case
        assert (outdir / "tomtom.tsv").read_text() == table, case
        df = read_tomtom(outdir / "tomtom.tsv")
        got = list(zip(df["Query_ID"], df["Target_ID"], df["q-value"], strict=True))
        assert [(q, t) for q, t, _ in got] == [(q, t) for q, t, _ in parsed], case
        for (_, _, g), (_, _, w) in zip(got, parsed, strict=True):
            assert g == pytest.approx(w, rel=5e-16, abs=0), case


# Regression test. Found by this audit as a strict xfail: read_tomtom's comment='#'
# truncates a row at a '#' inside a motif ID, so that row's q-value is NaN and
# match_count silently undercounts. Fixed on main by 098aff8 (no comment='#' on MEME
# tables).
def test_match_count_counts_a_match_whose_target_id_contains_a_hash(
    tmp_path, fake_meme
):
    query = _touch(tmp_path / "q.meme")
    target = _touch(tmp_path / "t" / "db.meme")

    def count(target_id: str) -> int:
        table = (
            TOMTOM_HEADER + _tomtom_row("MQ1", target_id, "1.00e-03") + TOMTOM_TRAILER
        )
        fake_meme.oc_files = lambda argv: {"tomtom.tsv": table}
        return match_count(
            query,
            target,
            q_thresh=0.05,
            outdir=tmp_path / "oc",
            meme_bin=fake_meme.bindir,
        )

    assert count("ZNF_3") == 1  # positive control
    # A MEME motif identifier is any run of non-whitespace characters.
    assert count("ZNF#3") == 1


# Regression test. Found by this audit as a strict xfail: read_tomtom lets pandas
# infer Query_ID: a query motif named 'NA' becomes NaN and match_count's nunique()
# drops it. Fixed on main by 098aff8 (identifier columns read as text, no NA
# sentinels).
def test_match_count_counts_a_query_motif_named_like_a_missing_value(
    tmp_path, fake_meme
):
    query = _touch(tmp_path / "q.meme")
    target = _touch(tmp_path / "t" / "db.meme")

    def count(*query_ids: str) -> int:
        rows = "".join(_tomtom_row(q, "MT1", "1.00e-03") for q in query_ids)
        fake_meme.oc_files = lambda argv: {"tomtom.tsv": TOMTOM_HEADER + rows}
        return match_count(
            query,
            target,
            q_thresh=0.05,
            outdir=tmp_path / "oc",
            meme_bin=fake_meme.bindir,
        )

    assert count("MQ1", "MQ2") == 2  # positive control
    assert count("MQ1", "NA") == 2


@pytest.mark.xfail(
    strict=True,
    reason="match_count's default outdir is keyed on the target's parent dir, so "
    "two databases in one directory share it and the second run overwrites the first",
)
def test_default_outdirs_differ_for_targets_in_the_same_directory(tmp_path, fake_meme):
    """One query against several databases that sit side by side, e.g.
    db/jaspar.meme and db/hocomoco.meme. Each comparison's tomtom.tsv must
    survive the next one, as the module docstring promises."""

    def table_naming_target(argv):
        # The Target_ID records which target file this comparison was against.
        t = Path(argv[-1])
        return {
            "tomtom.tsv": TOMTOM_HEADER
            + _tomtom_row("MQ1", f"{t.parent.name}/{t.name}", "1e-3")
        }

    fake_meme.oc_files = table_naming_target
    query = _touch(tmp_path / "work" / "q.meme")

    def detail_on_disk_after(*targets: Path) -> list[str]:
        """Run every comparison, then read each one's tomtom.tsv back."""
        dirs = []
        for t in targets:
            match_count(query, t, meme_bin=fake_meme.bindir)
            argv = fake_meme.argvs[-1]
            dirs.append(Path(argv[argv.index("-oc") + 1]))
        return [read_tomtom(d / "tomtom.tsv")["Target_ID"].iloc[0] for d in dirs]

    # Positive control: STREME outputs in separate run directories (the case
    # the module was written for) keep both comparisons.
    a = _touch(tmp_path / "null_0" / "streme.txt")
    b = _touch(tmp_path / "null_1" / "streme.txt")
    assert detail_on_disk_after(a, b) == ["null_0/streme.txt", "null_1/streme.txt"]

    jaspar = _touch(tmp_path / "db" / "jaspar.meme")
    hocomoco = _touch(tmp_path / "db" / "hocomoco.meme")
    assert detail_on_disk_after(jaspar, hocomoco) == [
        "db/jaspar.meme",
        "db/hocomoco.meme",
    ]


# --------------------------------------------------------------------------
# SEA / AME tables: read_sea / read_ame
# --------------------------------------------------------------------------

# IDs that dtype inference would mangle and that the declared string dtype
# must keep exactly as written (sea.py's read_enrichment_tsv comment).
_TRICKY_IDS = ["007", "1e5", "0x1F", "True", "inf", "1.10", "-0", "MA0001.1"]


def _sea_row(rng, rank, motif_id) -> tuple[str, dict]:
    vals = {
        "RANK": rank,
        "DB": "db.meme",
        "ID": motif_id,
        "ALT_ID": _safe_id(rng),
        "CONSENSUS": _dna(rng, 8),
        "TP": rng.randint(0, 500),
        "TP%": round(rng.uniform(0, 100), 2),
        "FP": rng.randint(0, 500),
        "FP%": round(rng.uniform(0, 100), 2),
        "ENR_RATIO": round(rng.uniform(0, 200), 2),
        "SCORE_THR": round(rng.uniform(-5, 20), 1),
    }
    for col in ("PVALUE", "EVALUE", "QVALUE"):
        vals[col] = _sci(rng)
        vals[f"LOG_{col}"] = round(rng.uniform(-700, 0), 2)
    line = "\t".join(str(vals[c]) for c in SEA_DTYPES) + "\n"
    return line, vals


def test_read_sea_returns_every_row_with_exact_typed_values(tmp_path):
    rng = random.Random(4001)
    header = "\t".join(SEA_DTYPES) + "\n"
    for case in range(N_CASES):
        n = rng.randint(0, 12)
        ids = [rng.choice([*_TRICKY_IDS, _safe_id(rng)]) for _ in range(n)]
        lines, expect = (
            zip(*[_sea_row(rng, i + 1, m) for i, m in enumerate(ids)], strict=True)
            if n
            else ((), ())
        )
        trailer = rng.choice(
            ["", "\n# SEA (Simple Enrichment Analysis): Version 5.5.9\n"]
        )
        p = _touch(tmp_path / f"sea{case}.tsv", header + "".join(lines) + trailer)

        df = read_sea(p)
        assert {c: str(t) for c, t in df.dtypes.items()} == SEA_DTYPES, case
        assert len(df) == n, case
        for i, row in enumerate(expect):
            for col, dtype in SEA_DTYPES.items():
                want = _parsed(str(row[col])) if dtype == "float64" else row[col]
                assert df[col].iloc[i] == want, (case, i, col)

    # Negative control: a table that is not SEA's is refused by name.
    tomtom = _touch(tmp_path / "tomtom.tsv", TOMTOM_HEADER)
    with pytest.raises(ValueError, match=r"is not a SEA results table: missing column"):
        read_sea(tomtom)


AME_HEADER = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
)


def _ame_row(rng, rank, motif_id) -> tuple[str, list]:
    vals = [
        rank,
        "db.meme",
        motif_id,
        _safe_id(rng),
        _dna(rng, 8),
        _sci(rng),
        _sci(rng),
        _sci(rng),
        rng.randint(1, 300),
        rng.randint(0, 300),
        200,
        200,
        rng.randint(0, 300),
        rng.randint(0, 200),
        round(rng.uniform(0, 100), 2),
        rng.randint(0, 200),
        round(rng.uniform(0, 100), 2),
    ]
    return "\t".join(map(str, vals)) + "\n", vals


def test_read_ame_returns_every_row_with_exact_typed_values(tmp_path):
    rng = random.Random(4002)
    cols = AME_HEADER.rstrip("\n").split("\t")
    for case in range(N_CASES):
        n = rng.randint(0, 12)
        ids = [rng.choice([*_TRICKY_IDS, _safe_id(rng)]) for _ in range(n)]
        rows = [_ame_row(rng, i + 1, m) for i, m in enumerate(ids)]
        trailer = rng.choice(
            ["", "\n# AME (Analysis of Motif Enrichment): Version 5.5.9\n"]
        )
        p = _touch(
            tmp_path / f"ame{case}.tsv",
            AME_HEADER + "".join(r[0] for r in rows) + trailer,
        )

        df = read_ame(p)
        assert list(df.columns) == cols, case
        assert {c: str(df[c].dtype) for c in AME_DTYPES} == AME_DTYPES, case
        assert len(df) == n, case
        for i, (_, vals) in enumerate(rows):
            for col, v in zip(cols, vals, strict=True):
                want = _parsed(str(v)) if str(df[col].dtype) == "float64" else v
                assert df[col].iloc[i] == want, (case, i, col)

    sea_like = _touch(tmp_path / "sea.tsv", "\t".join(SEA_DTYPES) + "\n")
    with pytest.raises(ValueError, match=r"is not a AME results table: missing column"):
        read_ame(sea_like)


@pytest.mark.parametrize("reader", ["sea", "ame"])
# Regression test. Found by this audit as a strict xfail: read_enrichment_tsv's
# comment='#' truncates a row at a '#' inside a motif ID, so a valid SEA/AME table
# raises 'Integer column has NA values'. Fixed on main by 098aff8 (no comment='#' on
# MEME tables).
def test_enrichment_tables_keep_a_motif_id_containing_a_hash(tmp_path, reader):
    rng = random.Random(4003)
    if reader == "sea":
        header, make, read, id_col = (
            "\t".join(SEA_DTYPES) + "\n",
            _sea_row,
            read_sea,
            "ID",
        )
    else:
        header, make, read, id_col = AME_HEADER, _ame_row, read_ame, "motif_ID"

    p = _touch(tmp_path / "t.tsv", header + make(rng, 1, "ZNF_3")[0])
    assert list(read(p)[id_col]) == ["ZNF_3"]  # positive control

    p = _touch(tmp_path / "t.tsv", header + make(rng, 1, "ZNF#3")[0])
    assert list(read(p)[id_col]) == ["ZNF#3"]


def _ids(col) -> list[str]:
    """IDs as plain strings; a value pandas read as missing shows as '<missing>'
    instead of raising on comparison (pd.NA == "NA" is NA, not False)."""
    return [x if isinstance(x, str) else "<missing>" for x in col]


@pytest.mark.parametrize("reader", ["sea", "ame"])
# Regression test. Found by this audit as a strict xfail: read_enrichment_tsv applies
# pandas' default na_values to declared string columns: a motif ID
# 'NA'/'None'/'null'/'nan' is read as <NA>. Fixed on main by 098aff8 (identifier
# columns read as text, no NA sentinels).
def test_enrichment_tables_keep_a_motif_id_spelled_like_a_missing_value(
    tmp_path, reader
):
    rng = random.Random(4004)
    if reader == "sea":
        header, make, read, id_col = (
            "\t".join(SEA_DTYPES) + "\n",
            _sea_row,
            read_sea,
            "ID",
        )
    else:
        header, make, read, id_col = AME_HEADER, _ame_row, read_ame, "motif_ID"

    ids = ["007", "MA0001.1"]  # positive control: preserved by the declared dtype
    p = _touch(
        tmp_path / "t.tsv",
        header + "".join(make(rng, i + 1, m)[0] for i, m in enumerate(ids)),
    )
    assert _ids(read(p)[id_col]) == ids

    ids = ["NA", "None", "null", "nan"]
    p = _touch(
        tmp_path / "t.tsv",
        header + "".join(make(rng, i + 1, m)[0] for i, m in enumerate(ids)),
    )
    assert _ids(read(p)[id_col]) == ids


# --------------------------------------------------------------------------
# What SEA / AME print: run_sea / run_ame stdout decoding
# --------------------------------------------------------------------------

_JUNK_STARTS = ["", "\n", " ", "FATAL: ", "Warning: ", "rank\t", "RANK ", "#", "\t"]


def _junk_stdout(rng: random.Random, table: str) -> str:
    """Exit-0 stdout that is NOT a table at its first byte, though it may hold
    one later (a header behind a blank line still parses)."""
    head = rng.choice(_JUNK_STARTS)
    tail = rng.choice(
        [
            "",
            table,
            "".join(
                rng.choice(string.printable[:-2]) for _ in range(rng.randint(0, 80))
            ),
        ]
    )
    return head + tail


def test_run_sea_writes_stdout_only_when_it_is_a_table(tmp_path, fake_meme):
    rng = random.Random(5001)
    fasta = _touch(tmp_path / "p.fa", ">s\nACGT\n")
    db = _touch(tmp_path / "db.meme")
    header = "\t".join(SEA_DTYPES) + "\n"
    out = tmp_path / "sea"
    for case in range(N_CASES):
        table = header + "".join(
            _sea_row(rng, i + 1, _safe_id(rng))[0] for i in range(rng.randint(0, 5))
        )
        fake_meme.stdout = table
        tsv = run_sea(fasta, db, out, meme_bin=fake_meme.bindir)
        assert tsv.read_text() == table, case  # positive control

        junk = _junk_stdout(rng, table)
        if junk.startswith("RANK\t"):
            continue
        fake_meme.stdout = junk
        with pytest.raises(
            SeaError, match=r"^sea exited 0 but produced no results table"
        ):
            run_sea(fasta, db, out, meme_bin=fake_meme.bindir)
        assert not tsv.exists(), (case, junk)


# Regression test. Found by this audit as a strict xfail: run_ame writes stdout to
# ame.tsv before checking it is a table, so a run that raises AmeError leaves a file
# read_ame parses as a result. Fixed on main by 2950673 (a zero exit without a table
# leaves no ame.tsv).
def test_run_ame_leaves_no_ame_tsv_when_stdout_is_not_a_table(tmp_path, fake_meme):
    fasta = _touch(tmp_path / "p.fa", ">s\nACGT\n")
    ctrl = _touch(tmp_path / "c.fa", ">s\nACGT\n")
    db = _touch(tmp_path / "db.meme")
    out = tmp_path / "ame"
    rng = random.Random(5002)
    table = AME_HEADER + _ame_row(rng, 1, "MPLANTED1")[0]

    fake_meme.stdout = table
    tsv = run_ame(fasta, db, out, control=ctrl, meme_bin=fake_meme.bindir)
    assert tsv.read_text() == table  # positive control

    # The case sea.py's comment names: a header behind a blank line.
    fake_meme.stdout = "\n" + table
    with pytest.raises(AmeError, match=r"^ame exited 0 but produced no results table"):
        run_ame(fasta, db, out, control=ctrl, meme_bin=fake_meme.bindir)
    leftover = list(read_ame(tsv)["motif_ID"]) if tsv.exists() else None
    assert leftover is None, f"failed run left a parseable ame.tsv: {leftover}"


# --------------------------------------------------------------------------
# Motif databases: verify_meme_db
# --------------------------------------------------------------------------


def _meme_db_text(rng: random.Random, n_motifs: int, version: str, eol: str) -> str:
    lines = [
        f"MEME version {version}",
        "",
        "ALPHABET= ACGT",
        "",
        "strands: + -",
        "",
        "Background letter frequencies",
        "A 0.25 C 0.25 G 0.25 T 0.25",
        "",
    ]
    for _ in range(n_motifs):
        sep = rng.choice([" ", "  ", "\t", " \t "])
        alt = rng.choice(["", f" {_safe_id(rng)}"])
        lines.append(f"MOTIF{sep}{_safe_id(rng)}{alt}")
        lines.append("letter-probability matrix: alength= 4 w= 2 nsites= 20 E= 0")
        lines += ["0.25 0.25 0.25 0.25"] * 2
        # Junk that mentions MOTIF without being a motif line.
        lines.append(
            rng.choice(
                [
                    "",
                    "URL http://jaspar.genereg.net/MOTIF/x",
                    "  MOTIF indented",
                    "MOTIFS:",
                    "motif lower",
                ]
            )
        )
    return eol.join(lines) + eol


def test_verify_meme_db_counts_exactly_the_motif_lines(tmp_path):
    rng = random.Random(6001)
    for case in range(N_CASES):
        n = rng.randint(0, 15)
        version = rng.choice(["4", "5.5.9", "4.12.0"])
        p = tmp_path / f"db{case}.meme"
        p.write_bytes(
            _meme_db_text(rng, n, version, rng.choice(["\n", "\r\n"])).encode()
        )
        db = verify_meme_db(p)
        assert (db.n_motifs, db.meme_version, db.exists) == (n, version, True), case
        assert db.ok is (n >= 1), case
        if n:
            assert db.require(expect_min=n) is db
        with pytest.raises(
            ValueError, match=rf"has {n} motifs, expected at least {n + 1}"
        ):
            db.require(expect_min=n + 1)


def test_verify_meme_db_never_raises_on_arbitrary_bytes(tmp_path):
    """The case it guards: a download that landed as junk. Inspecting must not
    raise, whatever the bytes; `require` then says why it is not a database."""
    rng = random.Random(6002)
    for case in range(N_CASES):
        blob = bytes(rng.randrange(256) for _ in range(rng.randint(0, 400)))
        p = tmp_path / f"junk{case}.bin"
        p.write_bytes(blob)
        db = verify_meme_db(p)
        assert db.exists, case
        assert db.meme_version is None, case  # no "MEME version" in random bytes
        assert db.ok is False, case
        with pytest.raises(ValueError, match="has no 'MEME version' header"):
            db.require()

    html = _touch(
        tmp_path / "404.meme", "<html><body><pre>\nMOTIF x\n</pre></body></html>\n"
    )
    assert (verify_meme_db(html).n_motifs, verify_meme_db(html).ok) == (1, False)
    missing = verify_meme_db(tmp_path / "nope.meme")
    assert (missing.exists, missing.ok) == (False, False)
    with pytest.raises(FileNotFoundError):
        missing.require()
    # Positive control: a real-shaped file in the same test passes `require`.
    good = _touch(tmp_path / "good.meme", _meme_db_text(rng, 2, "4", "\n"))
    assert verify_meme_db(good).require(expect_min=2).n_motifs == 2
