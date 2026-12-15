"""Property audit: invariants that hold ACROSS memewrap's modules.

Each test states one property -- conservation, round-trip, idempotence,
ordering, independence from history or from naming -- and checks it over a
hand-written table of cases. `hypothesis` is not a dev dependency
(pyproject.toml's `dev` extra is pytest and ruff), so the tables are the
generators: each row is an input chosen to sit on an edge the code branches on.

Every MEME binary is replaced at the subprocess boundary by `FakeMeme` below,
which answers in the formats MEME 5.5.9 writes (the formats the per-module
tests replay byte for byte). The wrapper's own keyword arguments still go to
the REAL subprocess.run / Popen around a stub process, so capturing, decoding
and `check=` keep their real meaning. Nothing here touches the network.

A case marked `xfail(strict=True)` is a property that does NOT hold today; its
reason names the defect. `raises=AssertionError` on each makes it fail for the
stated reason only: a crash elsewhere would turn it red.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import write_fasta
from memewrap import (
    AmeError,
    FimoError,
    MemeToolNotFound,
    MotifDb,
    SeaError,
    StremeError,
    TomtomError,
    build_feature_matrix,
    find_tool,
    match_count,
    read_ame,
    read_sea,
    read_tomtom,
    require_tools,
    run_ame,
    run_fimo,
    run_fimo_parallel,
    run_sea,
    run_streme,
    run_tomtom,
    verify_meme_db,
    verify_tools,
)
from memewrap.fimo import _read_fasta_records, merge_fimo_tsvs, split_fasta

TOOLS = ("streme", "tomtom", "fimo", "sea", "ame")
KMER = "TGTCTCTC"

# ---------------------------------------------------------------------------
# MEME 5.5.9 output formats
# ---------------------------------------------------------------------------

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
FIMO_OC_TRAILER = (
    "\n"
    "# FIMO (Find Individual Motif Occurrences): Version 5.5.9\n"
    "# The format of this file is described at "
    "https://meme-suite.org/meme/doc/fimo-output-format.html#tsv_results.\n"
)
TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)
TT_TRAILER = "\n# Tomtom (Motif Comparison Tool): Version 5.5.9\n"
SEA_HEADER = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
)
SEA_TRAILER = "\n# SEA (Simple Enrichment Analysis): Version 5.5.9\n"
AME_HEADER = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
)
AME_TRAILER = "\n# AME (Analysis of Motif Enrichment): Version 5.5.9\n"


def sea_row(rank: int, motif_id: str) -> str:
    return (
        f"{rank}\tdb.meme\t{motif_id}\talt_{motif_id}\tTGTCTCTC\t156\t86.67\t0\t"
        f"0.00\t157\t16\t1e-{10 + rank}\t-174.92\t2e-{10 + rank}\t-174.23\t"
        f"3e-{10 + rank}\t-174.23\n"
    )


def ame_row(rank: int, motif_id: str) -> str:
    return (
        f"{rank}\tdb.meme\t{motif_id}\talt_{motif_id}\tTGTCTCTC\t1e-{10 + rank}\t"
        f"2e-{10 + rank}\t3e-{10 + rank}\t185\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
    )


def meme_db(*motifs: tuple[str, str]) -> str:
    """A MEME-format database: one `(id, consensus)` block per motif."""
    blocks = []
    for motif_id, consensus in motifs:
        rows = "\n".join(
            " ".join("0.997" if b == base else "0.001" for b in "ACGT")
            for base in consensus
        )
        blocks.append(
            f"MOTIF {motif_id} alt_{motif_id}\n"
            f"letter-probability matrix: alength= 4 w= {len(consensus)} "
            f"nsites= 100 E= 1e-30\n{rows}\n\n"
        )
    return (
        "MEME version 5.5.9 (Release date: Fri Nov 21 15:33:51 2025 -0800)\n\n"
        "ALPHABET= ACGT\n\nstrands: + -\n\n"
        "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
        + "".join(blocks)
    )


def motif_ids_in(path: Path) -> list[str]:
    """What a MEME program loads from a motif file: the name after each MOTIF."""
    return [
        line.split()[1]
        for line in path.read_text().splitlines()
        if line.startswith("MOTIF ") and len(line.split()) > 1
    ]


def motif_files_in(argv: list[str]) -> list[Path]:
    """The argv entries that are MEME motif files, in argv order."""
    out = []
    for a in argv:
        p = Path(a)
        if p.is_file() and p.read_text(errors="replace").startswith("MEME version"):
            out.append(p)
    return out


def fasta_records(path: Path) -> list[tuple[str, str]]:
    """(name, sequence) as FIMO sees them: the name is the header's first word,
    text before the first header is ignored. Independent of memewrap's reader."""
    recs: list[tuple[str, list[str]]] = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            words = line[1:].split()
            recs.append((words[0] if words else "", []))
        elif recs:
            recs[-1][1].append(line.strip())
    return [(n, "".join(s)) for n, s in recs]


def fimo_score(start: int) -> float:
    """The fake FIMO's score for a hit at 1-based `start`. Not monotone in the
    position, so on PLANTS the per-pair MAX is g1's FIRST hit and g5's LAST:
    a first-hit or a last-hit pick each gets one of them wrong."""
    return 10 + 0.25 * (start * 7 % 11)


def fimo_rows(fasta: Path, motifs: dict[str, str], qvalue: str) -> str:
    rows = []
    for name, seq in fasta_records(fasta):
        for motif_id, kmer in motifs.items():
            pos = seq.find(kmer)
            while pos != -1:
                start = pos + 1
                rows.append(
                    f"{motif_id}\talt\t{name}\t{start}\t{start + len(kmer) - 1}\t+\t"
                    f"{fimo_score(start)}\t1.47e-05\t{qvalue}\t{kmer}\n"
                )
                pos = seq.find(kmer, pos + 1)
    return "".join(rows)


# ---------------------------------------------------------------------------
# The fake MEME suite
# ---------------------------------------------------------------------------

_REAL_RUN = subprocess.run
_REAL_POPEN = subprocess.Popen
_STUB = (
    "import sys; sys.stdout.write(sys.argv[1]); sys.stderr.write(sys.argv[2]); "
    "sys.exit(int(sys.argv[3]))"
)


@dataclass
class Reply:
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    # Files the binary writes into its -oc/--oc directory.
    oc_files: dict[str, str] = field(default_factory=dict)


def _oc_dir(argv: list[str]) -> Path | None:
    for flag in ("--oc", "-oc"):
        if flag in argv:
            return Path(argv[argv.index(flag) + 1])
    return None


@dataclass
class FakeMeme:
    """Every MEME binary, answered at the subprocess boundary.

    `override[tool]`, when set, answers instead of the default model; returning
    None from it falls through to the model.
    """

    bindir: Path
    argvs: list[list[str]] = field(default_factory=list)
    # The model's state, which tests change between runs.
    streme_motifs: list[str] = field(default_factory=lambda: [KMER])
    fimo_motifs: dict[str, str] = field(default_factory=lambda: {"M1": KMER})
    tomtom_rows: list[tuple[str, str, float]] | None = None
    sea_rows: list[str] | None = None
    ame_rows: list[str] | None = None
    override: dict[str, Callable[[list[str]], Reply | None]] = field(
        default_factory=dict
    )

    def launched(self, tool: str) -> list[list[str]]:
        return [a for a in self.argvs if Path(a[0]).name == tool]

    # -- the model ---------------------------------------------------------

    def _streme(self, argv: list[str]) -> Reply:
        motifs = [(f"{i}-{c}", c) for i, c in enumerate(self.streme_motifs, 1)]
        return Reply(oc_files={"streme.txt": meme_db(*motifs)})

    def _fimo(self, argv: list[str]) -> Reply:
        fasta = Path(argv[-1])
        if "--text" in argv:
            rows = fimo_rows(fasta, self.fimo_motifs, "")
            # FIMO --text prints NOTHING, not even its header, for no hits.
            return Reply(stdout=FIMO_HEADER + rows if rows else "")
        rows = fimo_rows(fasta, self.fimo_motifs, "0.00022")
        table = (FIMO_HEADER + rows if rows else "") + FIMO_OC_TRAILER
        return Reply(oc_files={"fimo.tsv": table})

    def _tomtom(self, argv: list[str]) -> Reply:
        thresh = float(argv[argv.index("-thresh") + 1])
        if self.tomtom_rows is not None:
            rows = self.tomtom_rows
        else:  # each motif matches itself and nothing else
            query, *targets = motif_files_in(argv)
            rows = [
                (q, t, 1e-05 if q == t else 0.9)
                for q in motif_ids_in(query)
                for tf in targets
                for t in motif_ids_in(tf)
            ]
        body = "".join(
            f"{q}\t{t}\t0\t1e-06\t1e-04\t{v}\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
            for q, t, v in rows
            if v <= thresh
        )
        return Reply(oc_files={"tomtom.tsv": TT_HEADER + body + TT_TRAILER})

    def _enrichment(self, argv, header, trailer, row, rows, name) -> Reply:
        if rows is None:  # one row per motif loaded, in load order
            ids = [i for f in motif_files_in(argv) for i in motif_ids_in(f)]
            rows = [row(r, i) for r, i in enumerate(ids, 1)]
        table = header + "".join(rows) + trailer
        if "--text" in argv:
            return Reply(stdout=table)
        return Reply(oc_files={name: table})

    def _answer(self, argv: list[str]) -> list[str]:
        exe = Path(argv[0])
        assert exe.parent == self.bindir, f"launched something not in meme_bin: {argv}"
        self.argvs.append(argv)
        tool = exe.name
        reply = self.override[tool](argv) if tool in self.override else None
        if reply is None:
            reply = {
                "streme": self._streme,
                "fimo": self._fimo,
                "tomtom": self._tomtom,
                "sea": lambda a: self._enrichment(
                    a, SEA_HEADER, SEA_TRAILER, sea_row, self.sea_rows, "sea.tsv"
                ),
                "ame": lambda a: self._enrichment(
                    a, AME_HEADER, AME_TRAILER, ame_row, self.ame_rows, "ame.tsv"
                ),
            }[tool](argv)
        oc = _oc_dir(argv)
        if reply.oc_files:
            assert oc is not None, f"{tool} wrote -oc files without -oc: {argv}"
            oc.mkdir(exist_ok=True)  # MEME makes -oc, not its parents
            for name, text in reply.oc_files.items():
                (oc / name).write_text(text)
        return [
            sys.executable,
            "-I",
            "-S",
            "-c",
            _STUB,
            reply.stdout,
            reply.stderr,
            str(reply.returncode),
        ]

    # -- the patched entry points --------------------------------------------

    def run(self, cmd, *args, **kwargs):
        return _REAL_RUN(self._answer([str(c) for c in cmd]), *args, **kwargs)

    def popen(self, cmd, *args, **kwargs):
        argv = [str(c) for c in cmd]
        if argv and argv[0] == sys.executable:  # subprocess.run's own Popen
            return _REAL_POPEN(cmd, *args, **kwargs)
        return _REAL_POPEN(self._answer(argv), *args, **kwargs)


@pytest.fixture
def meme(tmp_path, monkeypatch) -> FakeMeme:
    bindir = tmp_path / "meme_bin"
    bindir.mkdir()
    for tool in TOOLS:
        exe = bindir / tool
        # Executable, so the real find_tool resolves it; exits 99 if anything
        # ever runs it, so a patch that did not bind fails loud.
        exe.write_text(f"#!/bin/sh\necho 'stub {tool} ran unpatched' >&2\nexit 99\n")
        exe.chmod(0o755)
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty_PATH"))
    fake = FakeMeme(bindir)
    monkeypatch.setattr(subprocess, "run", fake.run)
    monkeypatch.setattr(subprocess, "Popen", fake.popen)
    return fake


def corpus(path: Path, plants: dict[str, list[int]], length: int = 40) -> Path:
    """One record per name; KMER planted at each 0-based offset given. The
    background is all A, and KMER holds no A, so it occurs only where planted."""
    records = []
    for name, offsets in plants.items():
        seq = ["A"] * length
        for o in offsets:
            seq[o : o + len(KMER)] = KMER
        records.append((name, "".join(seq)))
    return write_fasta(path, records)


def expected_matrix(plants: dict[str, list[int]], genes, n_motifs: int) -> np.ndarray:
    """Column 0 is the planted motif, any further columns are motifs never hit."""
    x = np.zeros((len(genes), n_motifs))
    for i, g in enumerate(genes):
        if plants.get(g):
            x[i, 0] = max(fimo_score(o + 1) for o in plants[g])
    return x


def db_file(path: Path, *motifs: tuple[str, str]) -> Path:
    path.write_text(meme_db(*motifs))
    return path


# ===========================================================================
# 1. FIMO: chunking conserves hits, and the matrix does not depend on how the
#    scan was run (fimo + tools + subprocess)
# ===========================================================================

# name -> offsets of KMER. g0 carries nothing, so chunk 0 is empty whenever g0
# is alone in it -- the case the source's merge lost the header on.
PLANTS = {
    "g0": [],
    "g1": [2, 20],  # two hits: the matrix must take the max (start 21)
    "g2": [],
    "g3": [5],
    "g4": [],
    "g5": [30, 0, 15],
}


@pytest.mark.parametrize(
    ("plants", "n_chunks"),
    [
        (PLANTS, 1),
        (PLANTS, 2),
        (PLANTS, 4),  # chunk 0 = g0, g4: no hits, writes nothing
        (PLANTS, 6),  # one record per chunk
        (PLANTS, 50),  # more chunks than records
        ({"g0": [], "g2": []}, 3),  # no hit anywhere
        ({"g1": [2]}, 4),  # a single record
    ],
)
def test_a_chunked_scan_conserves_every_hit_under_one_header(
    tmp_path, meme, plants, n_chunks
):
    fa = corpus(tmp_path / "in.fa", plants)
    db = db_file(tmp_path / "db.meme", ("M1", KMER))
    n_hits = sum(len(v) for v in plants.values())

    single = run_fimo(fa, db, tmp_path / "single.tsv", text=True, meme_bin=meme.bindir)
    with pytest.warns(UserWarning, match="q-value"):
        merged = run_fimo_parallel(
            fa, db, tmp_path / "par", n_chunks=n_chunks, meme_bin=meme.bindir
        )

    one, many = single.read_text(), merged.read_text()
    # Positive control: the unchunked scan saw exactly the planted hits.
    assert one.count("\n") == (n_hits + 1 if n_hits else 0)
    # Conservation: the same header once, and the same rows, as a multiset.
    assert many.splitlines()[:1] == one.splitlines()[:1]
    assert sorted(many.splitlines()) == sorted(one.splitlines())
    assert many.count("motif_id\t") == (1 if n_hits else 0)
    # One process per non-empty chunk, never one for an empty chunk.
    assert len(meme.launched("fimo")) == 1 + min(n_chunks, len(plants))


@pytest.mark.parametrize("n_chunks", [1, 3, 4, 7])
def test_the_feature_matrix_is_the_same_however_the_scan_was_run(
    tmp_path, meme, n_chunks
):
    """text, --oc and chunked scans of one corpus give one matrix, and it is the
    per-pair MAX score, with zero rows/columns for what the scan never hit."""
    fa = corpus(tmp_path / "in.fa", PLANTS)
    db = db_file(tmp_path / "db.meme", ("M1", KMER))
    # The caller's order, not the FASTA's, plus a gene the scan never saw.
    genes = ["g5", "absent", "g0", "g1", "g2", "g3", "g4"]
    motifs = ["M1", "M_never"]
    want = expected_matrix(PLANTS, genes, 2)
    # Exact values, computed from the plants rather than from any scan. g5's
    # hits score 11.75, 10.5, 12.0 (max last); g1's 12.5, 11.0 (max first).
    assert want[0, 0] == 12.0 and want[genes.index("g1"), 0] == 12.5
    assert want[genes.index("g3"), 0] == 12.25

    text = run_fimo(fa, db, tmp_path / "t.tsv", text=True, meme_bin=meme.bindir)
    oc = run_fimo(fa, db, tmp_path / "o.tsv", meme_bin=meme.bindir)
    # Round trip between modes: the --oc table is the --text table with the
    # q-value column filled, and nothing else (no trailer, no blank line).
    q_col = FIMO_HEADER.split("\t").index("q-value")
    blanked = [
        "\t".join("" if i == q_col and n else c for i, c in enumerate(line.split("\t")))
        for n, line in enumerate(oc.read_text().splitlines())
    ]
    assert blanked == text.read_text().splitlines()
    assert len(blanked) == 1 + sum(len(v) for v in PLANTS.values())
    with pytest.warns(UserWarning):
        par = run_fimo_parallel(
            fa, db, tmp_path / "p", n_chunks=n_chunks, meme_bin=meme.bindir
        )

    for tsv in (text, oc, par):
        np.testing.assert_array_equal(build_feature_matrix(tsv, genes, motifs), want)


@dataclass(frozen=True)
class Relabel:
    """The PLANTS corpus with its sequence names and motif id replaced."""

    genes: dict[str, str]
    motif: str
    mode: str  # "text", "oc" or "parallel"


BASE_GENES = {g: g for g in PLANTS}


def _scan(tmp_path, meme, plants, motif, mode) -> Path:
    tmp_path.mkdir()
    fa = corpus(tmp_path / "in.fa", plants)
    db = db_file(tmp_path / "db.meme", (motif, KMER))
    meme.fimo_motifs = {motif: KMER}
    if mode == "parallel":
        with pytest.warns(UserWarning):
            return run_fimo_parallel(
                fa, db, tmp_path / "par", n_chunks=3, meme_bin=meme.bindir
            )
    return run_fimo(
        fa, db, tmp_path / "out.tsv", text=(mode == "text"), meme_bin=meme.bindir
    )


@pytest.mark.parametrize(
    "case",
    [
        Relabel(BASE_GENES, "M1", "parallel"),
        Relabel({g: f"AT1G0{i}010" for i, g in enumerate(PLANTS)}, "MA0001.1", "oc"),
        Relabel(BASE_GENES, "#1", "text"),
        pytest.param(
            Relabel({g: f"10{i:02d}" for i, g in enumerate(PLANTS)}, "M1", "parallel"),
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="build_feature_matrix (fimo.py:339) lets pandas read numeric "
                "sequence names as int64, so no string gene id matches: all-zero matrix",
            ),
            id="numeric-sequence-names",
        ),
        pytest.param(
            Relabel({**BASE_GENES, "g1": "NA"}, "M1", "text"),
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="build_feature_matrix (fimo.py:339) reads a sequence named "
                "'NA' as NaN, so its hits score 0",
            ),
            id="sequence-named-NA",
        ),
        pytest.param(
            Relabel(BASE_GENES, "#1", "oc"),
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="run_fimo --oc (fimo.py:209) strips every line starting with "
                "'#', so a motif named '#1' loses all its hit rows",
            ),
            id="hash-motif-oc-mode",
        ),
    ],
    ids=lambda c: f"{c.mode}-{c.motif}" if isinstance(c, Relabel) else None,
)
def test_the_feature_matrix_does_not_depend_on_what_things_are_called(
    tmp_path, meme, case
):
    """Renaming sequences and motifs renames the matrix's labels and nothing else."""
    genes = [*BASE_GENES, "absent"]
    want = expected_matrix(PLANTS, genes, 2)

    # Positive control: the baseline names, scanned the same way.
    base = _scan(tmp_path / "base", meme, PLANTS, "M1", case.mode)
    np.testing.assert_array_equal(
        build_feature_matrix(base, genes, ["M1", "M_never"]), want
    )

    renamed = {case.genes[g]: v for g, v in PLANTS.items()}
    tsv = _scan(tmp_path / "renamed", meme, renamed, case.motif, case.mode)
    got = build_feature_matrix(
        tsv, [*(case.genes[g] for g in BASE_GENES), "absent"], [case.motif, "M_never"]
    )
    np.testing.assert_array_equal(got, want)


# ===========================================================================
# 2. FIMO's split and merge: round-trip, idempotence, associativity
# ===========================================================================

RECORDS = [
    ("s1 first record, with a description", "ACGT" * 5),
    ("s2", ""),  # a header with no sequence
    ("s3", "A" * 70),
    ("s4", "C"),
    ("s5\tTabbed", "GGGG"),
]


@pytest.mark.parametrize("n_chunks", [1, 2, 3, 5, 9])
def test_split_fasta_is_a_round_robin_partition_that_round_trips(tmp_path, n_chunks):
    fa = write_fasta(tmp_path / "in.fa", RECORDS)
    assert _read_fasta_records(fa) == RECORDS  # positive control: the reader

    chunks = split_fasta(fa, tmp_path / "chunks", n_chunks)
    parts = [_read_fasta_records(c) for c in chunks]

    assert len(chunks) == min(n_chunks, len(RECORDS))
    assert all(parts), "an empty chunk was written"
    # Partition, in round-robin order: chunk i holds records i, i+n, i+2n...
    assert parts == [RECORDS[i::n_chunks] for i in range(len(chunks))]
    # Idempotence: splitting a chunk into one chunk gives that chunk back.
    again = split_fasta(chunks[0], tmp_path / "again", 1)
    assert again[0].read_bytes() == chunks[0].read_bytes()


def _fimo_part(tmp_path: Path, name: str, rows: list[str]) -> Path:
    p = tmp_path / name
    p.write_text(FIMO_HEADER + "".join(rows) if rows else "")
    return p


ROW = "M1\talt\t{}\t1\t8\t+\t10.25\t1.47e-05\t\tTGTCTCTC\n"


@pytest.mark.parametrize(
    "contents",
    [
        [["a"], ["b"], ["c"]],
        [[], ["b"], ["c", "d"]],  # empty first part
        [["a"], [], []],
        [[], [], []],  # nothing anywhere
        [["a", "b"], ["c"], [], ["d"]],
    ],
)
def test_merging_is_idempotent_associative_and_ignores_empty_parts(tmp_path, contents):
    parts = [
        _fimo_part(tmp_path, f"p{i}.txt", [ROW.format(s) for s in names])
        for i, names in enumerate(contents)
    ]
    flat = [ROW.format(s) for names in contents for s in names]
    expected = FIMO_HEADER + "".join(flat) if flat else ""

    whole = merge_fimo_tsvs(parts, tmp_path / "whole.tsv")
    assert whole.read_text() == expected  # exact: one header, rows in order

    # Idempotence: a merged file merged alone is itself.
    assert merge_fimo_tsvs([whole], tmp_path / "w2.tsv").read_text() == expected
    # Associativity: merge(merge(p0, p1), rest) == merge(all).
    left = merge_fimo_tsvs(parts[:2], tmp_path / "left.tsv")
    assert (
        merge_fimo_tsvs([left, *parts[2:]], tmp_path / "assoc.tsv").read_text()
        == expected
    )
    # Empty parts are the identity, wherever they sit.
    empty = _fimo_part(tmp_path, "empty.txt", [])
    padded = [empty, *parts[:1], empty, *parts[1:], empty]
    assert merge_fimo_tsvs(padded, tmp_path / "padded.tsv").read_text() == expected


# ===========================================================================
# 3. STREME -> motif DB -> SEA / AME / TOMTOM: what discovery wrote is what
#    every consumer loads (streme + motifdb + sea + ame + tomtom + tools)
# ===========================================================================


@pytest.mark.parametrize("k", [1, 2, 5])
def test_streme_motifs_are_conserved_through_every_consumer(tmp_path, meme, k):
    consensuses = ["TGTCTCTC", "GATTACAG", "CCCAAAGG", "ACGTACGT", "TTTTGGGG"][:k]
    meme.streme_motifs = consensuses
    ids = [f"{i}-{c}" for i, c in enumerate(consensuses, 1)]
    p = write_fasta(tmp_path / "p.fa", [("a", "ACGT" * 20)])
    c = write_fasta(tmp_path / "c.fa", [("b", "TGCA" * 20)])

    found = run_streme(p, c, tmp_path / "streme", meme_bin=meme.bindir)
    db = verify_meme_db(found)
    assert db == MotifDb(path=found, n_motifs=k, meme_version="5.5.9", exists=True)
    assert db.require(k) is db
    with pytest.raises(ValueError) as e:
        db.require(k + 1)
    assert str(e.value) == (
        f"{found} has {k} motifs, expected at least {k + 1}. A truncated download "
        f"parses cleanly and simply finds fewer hits, which reads as a biological "
        f"result."
    )

    sea = read_sea(run_sea(p, found, tmp_path / "sea", control=c, meme_bin=meme.bindir))
    ame = read_ame(run_ame(p, found, tmp_path / "ame", control=c, meme_bin=meme.bindir))
    assert list(sea["ID"]) == ids and list(sea["RANK"]) == list(range(1, k + 1))
    assert list(ame["motif_ID"]) == ids and list(ame["rank"]) == list(range(1, k + 1))
    # Each motif matches itself and nothing else: k distinct query motifs.
    assert match_count(found, found, outdir=tmp_path / "tt", meme_bin=meme.bindir) == k
    assert sorted(read_tomtom(tmp_path / "tt" / "tomtom.tsv")["Query_ID"]) == sorted(
        ids * k
    )


@pytest.mark.parametrize("as_type", [list, tuple])
def test_motif_files_reach_every_consumer_in_the_callers_order(tmp_path, meme, as_type):
    """Order and multiplicity are the caller's: nothing sorts or de-duplicates."""
    a = db_file(tmp_path / "a.meme", ("A1", KMER), ("A2", "GATTACAG"))
    b = db_file(tmp_path / "b.meme", ("B1", KMER))
    files = as_type([b, a, b])
    want = [str(b), str(a), str(b)]
    p = write_fasta(tmp_path / "p.fa", [("a", "ACGT" * 20)])

    run_sea(p, files, tmp_path / "sea", meme_bin=meme.bindir)
    run_ame(p, files, tmp_path / "ame", control=None, meme_bin=meme.bindir)
    run_tomtom(a, files, tmp_path / "tt", meme_bin=meme.bindir)

    (sea_argv,) = meme.launched("sea")
    assert [sea_argv[i + 1] for i, x in enumerate(sea_argv) if x == "--m"] == want
    (ame_argv,) = meme.launched("ame")
    assert ame_argv[-4:] == [str(p), *want]
    (tt_argv,) = meme.launched("tomtom")
    assert tt_argv[-4:] == [str(a), *want]
    # Positive control: the fake loaded every file, so the SEA rows follow suit.
    assert list(read_sea(tmp_path / "sea" / "sea.tsv")["ID"]) == [
        "B1",
        "A1",
        "A2",
        "B1",
    ]


# ===========================================================================
# 4. match_count: an exact, monotone count that TOMTOM's own threshold does
#    not change (tomtom + tools)
# ===========================================================================

TT_ROWS = [
    ("A", "T1", 1e-4),
    ("A", "T2", 0.2),
    ("B", "T1", 0.05),
    ("C", "T3", 0.5),
    ("D", "T1", 0.0499),
    ("D", "T2", 0.0499),  # D twice: counted once
]
# q_thresh -> distinct query motifs with q STRICTLY below it.
EXPECTED_COUNTS = {
    1e-5: 0,
    1e-4: 0,
    1.01e-4: 1,
    0.0499: 1,
    0.05: 2,
    0.0501: 3,
    0.5: 3,
    0.51: 4,
    1.0: 4,
}


def test_match_count_is_exact_monotone_and_independent_of_tomtoms_threshold(
    tmp_path, meme
):
    meme.tomtom_rows = TT_ROWS
    q = db_file(tmp_path / "q.meme", ("A", KMER))
    t = db_file(tmp_path / "t.meme", ("T1", KMER))
    out = tmp_path / "tt"

    counts = []
    for q_thresh, want in EXPECTED_COUNTS.items():
        for tt in sorted({q_thresh, 0.5, 1.0}):
            if tt < q_thresh:
                continue
            n = match_count(
                q,
                t,
                q_thresh=q_thresh,
                tomtom_thresh=tt,
                outdir=out,
                meme_bin=meme.bindir,
            )
            assert n == want, (q_thresh, tt)
            argv = meme.launched("tomtom")[-1]
            assert argv[argv.index("-thresh") + 1] == str(tt)
        counts.append(want)
    assert counts == sorted(counts)  # monotone in q_thresh
    assert max(counts) == len({r[0] for r in TT_ROWS})  # bounded by distinct queries

    # Negative control: a TOMTOM threshold below the count's is refused, unrun.
    launched = len(meme.argvs)
    with pytest.raises(ValueError) as e:
        match_count(q, t, q_thresh=0.1, tomtom_thresh=0.05, outdir=out)
    assert str(e.value) == (
        "tomtom_thresh (0.05) is below q_thresh (0.1): TOMTOM would discard matches "
        "this function is meant to count, and the count would silently be a floor "
        "rather than the answer"
    )
    assert len(meme.argvs) == launched


@pytest.mark.parametrize(
    "names",
    [
        {"M1": "M1", "M2": "M2", "M3": "M3"},
        {"M1": "1", "M2": "2", "M3": "3"},  # numeric-looking ids still count apart
        {"M1": "1-TGTCTCTC", "M2": "MA0001.1", "M3": "M3"},
        pytest.param(
            {"M1": "NA", "M2": "M2", "M3": "M3"},
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="read_tomtom (tomtom.py:135) reads a motif named 'NA' as NaN, "
                "and match_count's nunique() drops it",
            ),
            id="query-named-NA",
        ),
        pytest.param(
            {"M1": "M#1", "M2": "M2", "M3": "M3"},
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="read_tomtom (tomtom.py:135) passes comment='#', which cuts "
                "the row of a motif named 'M#1' and leaves its q-value NaN",
            ),
            id="query-with-hash",
        ),
    ],
)
def test_match_count_does_not_depend_on_what_the_motifs_are_called(
    tmp_path, meme, names
):
    rows = [
        ("M1", "T1", 1e-4),
        ("M2", "T1", 1e-3),
        ("M2", "T2", 1e-3),
        ("M3", "T1", 0.9),
    ]
    q = db_file(tmp_path / "q.meme", ("Q", KMER))
    t = db_file(tmp_path / "t.meme", ("T1", KMER))

    meme.tomtom_rows = rows  # positive control: the baseline names
    assert match_count(q, t, outdir=tmp_path / "base", meme_bin=meme.bindir) == 2

    meme.tomtom_rows = [(names[a], b, v) for a, b, v in rows]
    assert match_count(q, t, outdir=tmp_path / "renamed", meme_bin=meme.bindir) == 2


@pytest.mark.parametrize(
    "layout",
    [
        ("obs/streme.txt", ["null_1/streme.txt", "null_2/streme.txt"]),
        pytest.param(
            ("q.meme", ["dbs/jaspar.meme", "dbs/hocomoco.meme"]),
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="match_count's default outdir (tomtom.py:185-186) is named for "
                "the target's directory only, so two targets in one directory share "
                "it and the second comparison deletes the first's tomtom.tsv",
            ),
            id="two-targets-in-one-directory",
        ),
        pytest.param(
            ("q.meme", ["shuffle_1/out/streme.txt", "shuffle_2/out/streme.txt"]),
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="match_count's default outdir (tomtom.py:185-186) is named for "
                "the target's parent name only, so same-named parents collide",
            ),
            id="same-named-parent-directories",
        ),
    ],
)
def test_every_default_comparison_keeps_its_own_detail_on_disk(tmp_path, meme, layout):
    """Conservation on disk: N calls with one query and N distinct targets leave
    N comparisons' tomtom.tsv, each naming its own target -- the module
    docstring's promise that calls 'do not overwrite each other'."""
    query_rel, target_rels = layout
    q = tmp_path / query_rel
    q.parent.mkdir(parents=True, exist_ok=True)
    db_file(q, ("Q1", KMER))
    targets = []
    for i, rel in enumerate(target_rels):
        t = tmp_path / rel
        t.parent.mkdir(parents=True, exist_ok=True)
        targets.append(db_file(t, (f"T{i}", KMER)))

    for t in targets:
        assert match_count(q, t, meme_bin=meme.bindir) == 0  # Q1 is no T*

    # Positive control: each call ran TOMTOM against its own target.
    assert [a[-1] for a in meme.launched("tomtom")] == [str(t) for t in targets]
    seen = {
        tid
        for tsv in q.parent.glob("tomtom_vs_*/tomtom.tsv")
        for tid in read_tomtom(tsv)["Target_ID"]
    }
    assert seen == {f"T{i}" for i in range(len(targets))}


# ===========================================================================
# 5. Every wrapper: a rerun into a used directory returns what a fresh run
#    returns, and a run that raises leaves no table behind
# ===========================================================================


@dataclass(frozen=True)
class Wrapper:
    name: str
    tool: str
    error: type[Exception]
    table: str  # file name of the result table inside `out`
    call: Callable[..., Path]


def _inputs(tmp_path: Path):
    p = tmp_path / "in" / "p.fa"
    p.parent.mkdir(exist_ok=True)
    corpus(p, {"g1": [3], "g2": [], "g3": [10, 25]})
    c = write_fasta(tmp_path / "in" / "c.fa", [("b", "TGCA" * 20)])
    db = db_file(tmp_path / "in" / "db.meme", ("M1", KMER), ("M2", "GATTACAG"))
    return p, c, db


def _parallel(p, c, db, out, **kw):
    with pytest.warns(UserWarning):
        return run_fimo_parallel(p, db, out, n_chunks=2, **kw)


WRAPPERS = {
    w.name: w
    for w in [
        Wrapper(
            "streme", "streme", StremeError, "streme.txt",
            lambda p, c, db, out, **kw: run_streme(p, c, out, **kw),
        ),
        Wrapper(
            "tomtom", "tomtom", TomtomError, "tomtom.tsv",
            lambda p, c, db, out, **kw: run_tomtom(db, db, out, **kw),
        ),
        Wrapper(
            "match_count", "tomtom", TomtomError, "tomtom.tsv",
            lambda p, c, db, out, **kw: match_count(db, db, outdir=out, **kw),
        ),
        Wrapper(
            "fimo-text", "fimo", FimoError, "fimo.tsv",
            lambda p, c, db, out, **kw: run_fimo(p, db, out / "fimo.tsv", text=True, **kw),
        ),
        Wrapper(
            "fimo-oc", "fimo", FimoError, "fimo.tsv",
            lambda p, c, db, out, **kw: run_fimo(p, db, out / "fimo.tsv", **kw),
        ),
        Wrapper("fimo-parallel", "fimo", FimoError, "fimo.tsv", _parallel),
        Wrapper(
            "sea-text", "sea", SeaError, "sea.tsv",
            lambda p, c, db, out, **kw: run_sea(p, db, out, control=c, **kw),
        ),
        Wrapper(
            "sea-oc", "sea", SeaError, "sea.tsv",
            lambda p, c, db, out, **kw: run_sea(p, db, out, control=c, text=False, **kw),
        ),
        Wrapper(
            "ame-text", "ame", AmeError, "ame.tsv",
            lambda p, c, db, out, **kw: run_ame(p, db, out, control=c, **kw),
        ),
        Wrapper(
            "ame-oc", "ame", AmeError, "ame.tsv",
            lambda p, c, db, out, **kw: run_ame(p, db, out, control=c, text=False, **kw),
        ),
    ]
}  # fmt: skip


def _set_version(meme: FakeMeme, v: int) -> None:
    """Make every binary's answer depend on `v`, so two runs are told apart."""
    meme.streme_motifs = [KMER] * v
    meme.fimo_motifs = {f"V{v}": KMER}
    meme.tomtom_rows = [(f"V{v}", "T", 1e-5)]
    meme.sea_rows = [sea_row(1, f"V{v}")]
    meme.ame_rows = [ame_row(1, f"V{v}")]


def _result_text(w: Wrapper, out: Path) -> str:
    return (out / w.table).read_text()


@pytest.mark.parametrize("name", list(WRAPPERS))
def test_a_rerun_into_a_used_directory_returns_what_a_fresh_run_returns(
    tmp_path, meme, name
):
    w = WRAPPERS[name]
    p, c, db = _inputs(tmp_path)

    _set_version(meme, 2)
    w.call(p, c, db, tmp_path / "fresh", meme_bin=meme.bindir)
    fresh = _result_text(w, tmp_path / "fresh")

    _set_version(meme, 1)
    w.call(p, c, db, tmp_path / "used", meme_bin=meme.bindir)
    first = _result_text(w, tmp_path / "used")
    assert first != fresh  # positive control: the two runs are distinguishable

    _set_version(meme, 2)
    w.call(p, c, db, tmp_path / "used", meme_bin=meme.bindir)
    assert _result_text(w, tmp_path / "used") == fresh
    # The run after a rerun is the same again: idempotent.
    w.call(p, c, db, tmp_path / "used", meme_bin=meme.bindir)
    assert _result_text(w, tmp_path / "used") == fresh


FAIL_STDERR = "FATAL: something MEME says went wrong."


def _fail_chunk_1(argv):
    if Path(argv[-1]).name == "chunk_1.fa":
        return Reply(stderr=FAIL_STDERR, returncode=1)
    return None


FAILURES = [
    # (wrapper, how the binary ends, expected message start)
    ("streme", Reply(stderr=FAIL_STDERR, returncode=1, oc_files={"streme.txt": ""}),
     "streme exited 1"),
    # STREME 5.5.9 leaves --oc untouched when it rejects an option, and when it
    # exits 0 under `--text` or `--o` (streme.py's comment).
    ("streme", Reply(stderr=FAIL_STDERR, returncode=1), "streme exited 1"),
    ("streme", Reply(), "streme exited 0 but wrote no streme.txt"),
    ("tomtom", Reply(stderr=FAIL_STDERR, returncode=1), "tomtom exited 1"),
    ("tomtom", Reply(), "tomtom exited 0 but wrote no tomtom.tsv"),
    ("match_count", Reply(stderr=FAIL_STDERR, returncode=1), "tomtom exited 1"),
    ("fimo-text", Reply(stderr=FAIL_STDERR, returncode=1), "fimo exited 1"),
    ("fimo-oc", Reply(stderr=FAIL_STDERR, returncode=1,
                      oc_files={"fimo.tsv": FIMO_HEADER}), "fimo exited 1"),
    ("fimo-parallel", _fail_chunk_1, "FIMO chunk(s) failed:"),
    ("sea-text", Reply(stdout=SEA_HEADER, stderr=FAIL_STDERR, returncode=1),
     "sea exited 1"),
    ("sea-text", Reply(stdout="5.5.9\n"), "sea exited 0 but produced no results table"),
    ("ame-text", Reply(stdout=AME_HEADER, stderr=FAIL_STDERR, returncode=1),
     "ame exited 1"),
    pytest.param(
        "sea-oc",
        # What the bioconda 5.5.9 build does under --oc (sea.py's docstring):
        # a header-only sea.tsv, the template error, exit 1.
        Reply(stderr="FATAL: Template does not contain data section.\n",
              returncode=1, oc_files={"sea.tsv": SEA_HEADER + SEA_TRAILER}),
        "sea exited 1",
        marks=pytest.mark.xfail(
            strict=True, raises=AssertionError,
            reason="run_sea(text=False) (sea.py:193-199) raises on a failed SEA "
            "but leaves the header-only sea.tsv it wrote, which read_sea reads "
            "as 'nothing enriched'",
        ),
        id="sea-oc-header-only-then-exit-1",
    ),
    pytest.param(
        "ame-oc",
        # What the same build's ame does under --oc (test_ame.py): 0-byte ame.tsv.
        Reply(stderr="FATAL: Template does not contain data section.\n",
              returncode=1, oc_files={"ame.tsv": ""}),
        "ame exited 1",
        marks=pytest.mark.xfail(
            strict=True, raises=AssertionError,
            reason="run_ame(text=False) (ame.py:148-154) raises on a failed AME "
            "but leaves the ame.tsv it wrote",
        ),
        id="ame-oc-empty-then-exit-1",
    ),
    pytest.param(
        "ame-text",
        Reply(stdout="5.5.9\n"),
        "ame exited 0 but produced no results table",
        marks=pytest.mark.xfail(
            strict=True, raises=AssertionError,
            reason="run_ame(text=True) (ame.py:155-156) writes stdout to ame.tsv "
            "before checking it is a table, so a zero exit without one raises "
            "AND leaves that stdout as ame.tsv (run_sea checks first)",
        ),
        id="ame-text-exit-0-no-table",
    ),
]  # fmt: skip


@pytest.mark.parametrize(("name", "failure", "message"), FAILURES)
def test_a_run_that_raises_leaves_no_table_not_even_an_earlier_ones(
    tmp_path, meme, name, failure, message
):
    w = WRAPPERS[name]
    p, c, db = _inputs(tmp_path)
    out = tmp_path / "out"

    w.call(p, c, db, out, meme_bin=meme.bindir)
    assert (out / w.table).is_file()  # positive control: a good run's table

    meme.override[w.tool] = failure if callable(failure) else (lambda argv: failure)
    with pytest.raises(w.error) as e:
        w.call(p, c, db, out, meme_bin=meme.bindir)
    assert str(e.value).startswith(message)
    assert not (out / w.table).exists(), sorted(x.name for x in out.iterdir())


# ===========================================================================
# 6. find_tool decides what runs, in every wrapper (tools + all wrappers)
# ===========================================================================


@pytest.mark.parametrize("name", list(WRAPPERS))
def test_every_process_a_wrapper_launches_is_the_one_find_tool_resolves(
    tmp_path, meme, monkeypatch, name
):
    w = WRAPPERS[name]
    p, c, db = _inputs(tmp_path)
    want = str(find_tool(w.tool, meme.bindir))
    assert want == str(meme.bindir / w.tool)

    w.call(p, c, db, tmp_path / "arg", meme_bin=meme.bindir)
    by_arg = [a[0] for a in meme.argvs]

    monkeypatch.setenv("MEME_BIN", str(meme.bindir))
    w.call(p, c, db, tmp_path / "env")
    by_env = [a[0] for a in meme.argvs[len(by_arg) :]]
    assert by_arg and by_arg == by_env and set(by_arg) == {want}

    # Negative control: an empty meme_bin and an empty PATH launch nothing.
    monkeypatch.delenv("MEME_BIN")
    nowhere = tmp_path / "nowhere"
    nowhere.mkdir()
    launched = len(meme.argvs)
    with pytest.raises(MemeToolNotFound) as e:
        w.call(p, c, db, tmp_path / "none", meme_bin=nowhere)
    assert str(e.value) == (
        f"MEME-suite tool {w.tool!r} not found (searched: {nowhere}, PATH). Point at "
        f"the install with the MEME_BIN environment variable or the meme_bin= "
        f"argument, e.g. MEME_BIN=~/miniconda3/envs/meme-suite/bin"
    )
    assert len(meme.argvs) == launched


@pytest.mark.parametrize(
    "names",
    [("streme", "fimo", "tomtom"), ("ame", "sea"), ("tomtom",), TOOLS[::-1]],
)
def test_require_tools_is_verify_tools_in_the_callers_order_or_names_every_gap(
    tmp_path, meme, names
):
    found = verify_tools(names, meme.bindir)
    assert list(found) == list(names)
    assert found == {n: meme.bindir / n for n in names}
    assert require_tools(names, meme.bindir) == found

    for n in names[::2]:  # remove every other tool
        (meme.bindir / n).unlink()
    gone = list(names[::2])
    assert verify_tools(names, meme.bindir) == {
        n: None if n in gone else meme.bindir / n for n in names
    }
    with pytest.raises(MemeToolNotFound) as e:
        require_tools(names, meme.bindir)
    assert str(e.value) == (
        f"missing MEME-suite tools: {gone} (searched {meme.bindir} then PATH)"
    )


# ===========================================================================
# 7. SEA and AME: the table round-trips through either mode, names included
# ===========================================================================

REAL_SEA_ROWS = [
    "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16\t"
    "1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23\n",
    "2\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t12\t6.67\t24\t13.33\t0.52\t-1e-06\t"
    "9.89e-1\t-0.01\t1.98e0\t0.68\t9.89e-1\t-0.01\n",
]
REAL_AME_ROWS = [
    "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t4.37e-97\t8.08e-95\t1.62e-94\t"
    "185\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n",
    "2\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t1.00e0\t1.00e0\t2.00e0\t"
    "1\t200\t200\t200\t224\t0\t0.00\t1\t0.50\n",
]
ENRICHMENT = {
    "sea": (run_sea, read_sea, "ID", SEA_HEADER, SEA_TRAILER, "sea_rows"),
    "ame": (run_ame, read_ame, "motif_ID", AME_HEADER, AME_TRAILER, "ame_rows"),
}


@pytest.mark.parametrize("tool", ["sea", "ame"])
@pytest.mark.parametrize("rows", ["real", "header-only"])
def test_the_enrichment_table_reads_the_same_from_either_mode(
    tmp_path, meme, tool, rows
):
    runner, reader, id_col, header, trailer, attr = ENRICHMENT[tool]
    body = {"sea": REAL_SEA_ROWS, "ame": REAL_AME_ROWS}[tool] if rows == "real" else []
    setattr(meme, attr, body)
    p, c, db = _inputs(tmp_path)

    direct = tmp_path / "direct.tsv"
    direct.write_text(header + "".join(body) + trailer)
    want = reader(direct)
    assert list(want[id_col]) == (["PLANTED1", "DECOY1"] if body else [])

    for text in (True, False):
        got = reader(
            runner(
                p, db, tmp_path / f"o{text}", control=c, text=text, meme_bin=meme.bindir
            )
        )
        pd.testing.assert_frame_equal(got, want)


def _ids(series: pd.Series) -> list[str]:
    # pd.NA cannot be compared in a list; spell it out.
    return ["<missing>" if pd.isna(x) else x for x in series]


@pytest.mark.parametrize(
    ("tool", "motif_id"),
    [
        ("sea", "007"),
        ("ame", "007"),
        ("sea", "1e5"),
        ("ame", "MA0001.1"),
        pytest.param(
            "sea", "NA",
            marks=pytest.mark.xfail(
                strict=True, raises=AssertionError,
                reason="read_enrichment_tsv (sea.py:232) keeps pandas' default NA "
                "strings, so read_sea turns a motif named 'NA' into <NA>",
            ),
            id="sea-NA",
        ),
        pytest.param(
            "ame", "NA",
            marks=pytest.mark.xfail(
                strict=True, raises=AssertionError,
                reason="read_enrichment_tsv (sea.py:232) keeps pandas' default NA "
                "strings, so read_ame turns a motif named 'NA' into <NA>",
            ),
            id="ame-NA",
        ),
    ],
)  # fmt: skip
def test_a_motif_id_round_trips_from_the_database_to_the_frame(
    tmp_path, meme, tool, motif_id
):
    runner, reader, id_col, *_ = ENRICHMENT[tool]
    p, c, _ = _inputs(tmp_path)

    base = db_file(tmp_path / "base.meme", ("M1", KMER))
    got = reader(runner(p, base, tmp_path / "base", control=c, meme_bin=meme.bindir))
    assert _ids(got[id_col]) == ["M1"]  # positive control

    db = db_file(tmp_path / "db.meme", (motif_id, KMER))
    assert motif_ids_in(db) == [motif_id]
    got = reader(runner(p, db, tmp_path / "out", control=c, meme_bin=meme.bindir))
    assert _ids(got[id_col]) == [motif_id]
