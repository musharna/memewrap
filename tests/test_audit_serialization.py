"""Serialization audit: every table and FASTA memewrap writes or reads, round-tripped.

What is round-tripped here, and the reader on the far end of each:

- FASTA: `split_fasta` writes chunks that `_read_fasta_records` (and FIMO) read.
- FIMO TSV: `run_fimo` copies FIMO's table to `out_tsv`, `merge_fimo_tsvs`
  concatenates chunk tables, `build_feature_matrix` reads either.
- TOMTOM TSV: `run_tomtom` leaves it, `read_tomtom` / `match_count` read it.
- SEA / AME TSV: `run_sea` / `run_ame` write the binary's stdout, `read_sea` /
  `read_ame` read it; the typed frames then go through `to_csv` and `pickle`.
- `streme.txt` -> `verify_meme_db`; `MotifDb` and every error class -> `pickle`.

Every MEME binary is replaced at `subprocess.run`; nothing here needs MEME. The
bytes each fake replays were captured from bioconda MEME 5.5.9 (`meme=5.5.9`,
the build the rest of this suite records against) on the conftest corpus
(`make_corpus(200, 150, seed=1, motif=PLANTED_MOTIF, frac=0.9)` as primary,
seed=2 as control) with the sequence names, motif IDs and database paths each
constant's comment gives. Each `#`-free or letter-named "control" capture was
checked to be byte-identical to the real run on the renamed input, so the
positive control in each regression test is MEME's output too, not an edit.

Eight tests are regressions for defects this audit reproduced and main has
since fixed (098aff8, c158c5d): '#' inside a field cut the row, and
inferred dtypes turned all-digit IDs into numbers. Each names its commit.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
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
    match_count,
    read_ame,
    read_sea,
    read_tomtom,
    run_ame,
    run_fimo,
    run_sea,
    run_streme,
    verify_meme_db,
)
from memewrap.ame import AME_DTYPES
from memewrap.fimo import _read_fasta_records, merge_fimo_tsvs, split_fasta
from memewrap.sea import SEA_DTYPES

# --------------------------------------------------------------------------
# Captured MEME 5.5.9 output
# --------------------------------------------------------------------------

# A sequence name with a Latin-1 letter (e-grave) and a Greek one (alpha),
# escaped because ruff's RUF001 reads a literal alpha as a lookalike of `a`.
# The FIMO captures below hold its UTF-8 bytes, b"g\xc3\xa8ne_\xce\xb1".
GENE_NAME = "g\u00e8ne_\u03b1"

FIMO_HEADER = (
    b"motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    b"p-value\tq-value\tmatched_sequence\n"
)

# `fimo --text --thresh 1e-4 hash.meme u2.fa`: hash.meme holds PLANTED#1 and
# DECOY1; u2.fa holds two corpus sequences renamed `GENE_NAME desc` and `s#2`.
# FIMO writes the name's first word, UTF-8 bytes as given.
FIMO_TEXT_UNICODE_HASH = (
    FIMO_HEADER
    + b"PLANTED#1\tplanted\tg\xc3\xa8ne_\xce\xb1\t83\t90\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    + b"PLANTED#1\tplanted\ts#2\t17\t24\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
)

# The same scan at `--thresh 1e-3`: three hits on GENE_NAME, the best (16) in
# the middle, so a max, a min, a first and a last each give a different answer.
FIMO_TEXT_MULTI_HIT = (
    FIMO_HEADER
    + b"PLANTED#1\tplanted\tg\xc3\xa8ne_\xce\xb1\t81\t88\t+\t6.33673\t0.000229\t\tTGTGTCTC\n"
    + b"PLANTED#1\tplanted\tg\xc3\xa8ne_\xce\xb1\t83\t90\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    + b"PLANTED#1\tplanted\tg\xc3\xa8ne_\xce\xb1\t126\t133\t+\t-2.9898\t0.000898\t\tTGTCGCAC\n"
    + b"PLANTED#1\tplanted\ts#2\t17\t24\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
)

# `fimo --text --thresh 1e-4 plain.meme two.fa`: two corpus sequences under
# their numeric names (839583, 839584) -- the shape of an Entrez gene ID.
FIMO_TEXT_NUMERIC_NAMES = (
    FIMO_HEADER
    + b"PLANTED1\tplanted\t839583\t83\t90\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    + b"PLANTED1\tplanted\t839584\t17\t24\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
)

# `fimo --text --thresh 1e-4 num.meme u2.fa`: num.meme names its motif `1`,
# as MEME < 5 output and many hand-built databases do.
FIMO_TEXT_NUMERIC_MOTIF = (
    FIMO_HEADER
    + b"1\tplanted\tg\xc3\xa8ne_\xce\xb1\t83\t90\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    + b"1\tplanted\ts#2\t17\t24\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
)

# `fimo --oc fo2 --thresh 1e-3 --max-stored-scores 100000 hash.meme u2.fa`,
# fo2/fimo.tsv: the MULTI_HIT scan with q-values populated, rows in FIMO's
# p-value order, then a blank line and the provenance comments.
FIMO_OC_ROWS = (
    FIMO_HEADER
    + b"PLANTED#1\tplanted\ts#2\t17\t24\t+\t16\t1.47e-05\t0.00409\tTGTCTCTC\n"
    + b"PLANTED#1\tplanted\tg\xc3\xa8ne_\xce\xb1\t83\t90\t+\t16\t1.47e-05\t0.00409\tTGTCTCTC\n"
    + b"PLANTED#1\tplanted\tg\xc3\xa8ne_\xce\xb1\t81\t88\t+\t6.33673\t0.000229\t0.0425\tTGTGTCTC\n"
    + b"PLANTED#1\tplanted\tg\xc3\xa8ne_\xce\xb1\t126\t133\t+\t-2.9898\t0.000898\t0.125\tTGTCGCAC\n"
)
FIMO_OC_TSV = FIMO_OC_ROWS + (
    b"\n"
    b"# FIMO (Find Individual Motif Occurrences): Version 5.5.9 compiled on May 27 2026 at 12:41:17\n"
    b"# The format of this file is described at https://meme-suite.org/meme/doc/fimo-output-format.html#tsv_results.\n"
    b"# fimo --oc fo2 --thresh 1e-3 --max-stored-scores 100000 hash.meme u2.fa\n"
)

TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)


def _tt(a: str, b: str, oc: str, files: str) -> str:
    """`tomtom -oc OC -no-ssc -thresh 1.0 -dist ed -min-overlap 4 F F` on a
    two-motif database whose motifs are `a` (TGTCTCTC) and `b` (GATTACAG)."""
    return (
        TT_HEADER
        + f"{a}\t{a}\t0\t2.86543e-05\t5.73085e-05\t0.000114617\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
        + f"{a}\t{b}\t1\t0.964283\t1.92857\t0.999992\t7\tTGTCTCTC\tCTGTAATC\t-\n"
        + f"{b}\t{b}\t0\t3.68411e-05\t7.36822e-05\t0.000147364\t8\tGATTACAG\tGATTACAG\t+\n"
        + f"{b}\t{a}\t1\t0.975457\t1.95091\t0.999997\t7\tGATTACAG\tGAGAGACA\t-\n"
        + "\n"
        + "# Tomtom (Motif Comparison Tool): Version 5.5.9 compiled on May 27 2026 at 12:41:21\n"
        + "# The format of this file is described at https://meme-suite.org/meme/doc/tomtom-output-format.html.\n"
        + f"# tomtom -oc {oc} -no-ssc -thresh 1.0 -dist ed -min-overlap 4 {files} {files}\n"
    )


TOMTOM_PLAIN = _tt("PLANTED1", "DECOY1", "tt3", "plain.meme")
TOMTOM_HASH_ID = _tt("PLANTED#1", "DECOY1", "tt1", "hash.meme")
TOMTOM_LEADING_ZERO = _tt("007", "7", "tt2", "zero.meme")

SEA_HEADER = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
)


def _sea(db: str, planted: str, planted_alt: str, decoy: str) -> str:
    """`sea --text --p p.fa --n c.fa --m DB` on the conftest corpus."""
    return (
        SEA_HEADER
        + f"1\t{db}\t{planted}\t{planted_alt}\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16\t"
        "1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23\n"
        + f"2\t{db}\t{decoy}\tdecoy\tGATTACAG\t12\t6.67\t24\t13.33\t0.52\t-1e-06\t"
        "9.89e-1\t-0.01\t1.98e0\t0.68\t9.89e-1\t-0.01\n"
        "\n"
        "# SEA (Simple Enrichment Analysis): Version 5.5.9 compiled on May 27 2026 at 12:41:20\n"
        "# The format of this file is described at https://meme-suite.org/meme/doc/sea-output-format.html.\n"
        f"# sea --text --p p.fa --n c.fa --m {db}\n"
    )


SEA_PLAIN = _sea("plain.meme", "PLANTED1", "planted", "DECOY1")
SEA_HASH_ID = _sea("hash.meme", "PLANTED#1", "planted", "DECOY1")
SEA_HASH_PATH = _sea("run#3/db.meme", "PLANTED1", "planted", "DECOY1")
# uni.meme: PLANTED1 with alt ID `plantée`, and a decoy whose ID is `007`.
SEA_UNICODE = _sea("uni.meme", "PLANTED1", "plantée", "007")

AME_HEADER = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
)


def _ame(db: str, planted_alt: str, decoy: str) -> str:
    """`ame --text --control c.fa p.fa DB` on the conftest corpus."""
    return (
        AME_HEADER
        + f"1\t{db}\tPLANTED1\t{planted_alt}\tTGTCTCTC\t4.37e-97\t8.08e-95\t1.62e-94\t"
        "185\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
        + f"2\t{db}\t{decoy}\tdecoy\tGATTACAG\t1.00e0\t1.00e0\t2.00e0\t"
        "1\t200\t200\t200\t224\t0\t0.00\t1\t0.50\n"
        "\n"
        "# AME (Analysis of Motif Enrichment): Version 5.5.9 compiled on May 27 2026 at 12:40:54\n"
        "# The format of this file is described at https://meme-suite.org/meme/doc/ame-output-format.html.\n"
        f"# ame --text --control c.fa p.fa {db}\n"
    )


AME_PLAIN = _ame("plain.meme", "planted", "DECOY1")
AME_HASH_PATH = _ame("run#3/db.meme", "planted", "DECOY1")
AME_UNICODE = _ame("uni.meme", "plantée", "007")

# `streme --p p.fa --n c.fa --oc so --dna --nmotifs 2 --minw 8 --maxw 8
# --seed 0`, so/streme.txt, verbatim (the background line's trailing space too).
_STAR = "*" * 80 + "\n"
STREME_TXT = (
    _STAR
    + "STREME - Sensitive, Thorough, Rapid, Enriched Motif Elicitation\n"
    + _STAR
    + "MEME version 5.5.9 (Release date: Fri Nov 21 15:33:51 2025 -0800)\n\n"
    "For further information on how to interpret these results please access https://meme-suite.org/meme.\n"
    "To get a copy of the MEME Suite software please access https://meme-suite.org.\n\n"
    + _STAR
    + "\n\n"
    + _STAR
    + "REFERENCE\n"
    + _STAR
    + "If you use this program in your research, please cite:\n\n"
    "Timothy L. Bailey,\n"
    '"STREME: accurate and versatile sequence motif discovery",\n'
    "Bioinformatics, Mar. 24, 2021.\n" + _STAR + "\n\n"
    "ALPHABET= ACGT\n\n"
    "strands: + -\n\n"
    "Background letter frequencies\n"
    "A 0.251 C 0.249 G 0.249 T 0.251 \n\n"
    "MOTIF 1-GAGAGACA STREME-1\n"
    "letter-probability matrix: alength= 4 w= 8 nsites= 185 E= 3.0e-010\n"
    # G A G A G A, then C A.
    + (" 0.022809 0.022645 0.931736 0.022809\n 0.931900 0.022645 0.022645 0.022809\n")
    * 3
    + " 0.022809 0.931736 0.022645 0.022809\n"
    " 0.931900 0.022645 0.022645 0.022809\n\n"
    "MOTIF 2-GCGTTGCC STREME-2\n"
    "letter-probability matrix: alength= 4 w= 8 nsites= 17 E= 1.5e+000\n"
    " 0.002316 0.259823 0.735544 0.002316\n"
    " 0.002316 0.993068 0.002300 0.002316\n"
    " 0.066309 0.002300 0.929075 0.002316\n"
    " 0.028790 0.002300 0.066292 0.902618\n"
    " 0.002316 0.002300 0.066292 0.929092\n"
    " 0.130559 0.002300 0.864825 0.002316\n"
    " 0.002316 0.929075 0.066292 0.002316\n"
    " 0.002316 0.993068 0.002300 0.002316\n\n"
    + _STAR
    + "Stopped because maximum number of motifs (2) reached.\n"
    + _STAR
    + "COMMAND:\tstreme --p p.fa --n c.fa --oc so --dna --nmotifs 2 --minw 8 --maxw 8 --seed 0\n"
    + _STAR
    + "CPU:\t\tvm\n"
    + _STAR
    + "FINALTIME:\t0.63 seconds\n"
    + _STAR
).encode()


# --------------------------------------------------------------------------
# The binary boundary: subprocess.run replays captured bytes
# --------------------------------------------------------------------------

_REAL_RUN = subprocess.run

# A child that writes the captured bytes to its real stdout/stderr and exits
# with the captured status, so the wrapper's own run() keywords (stdout=fh,
# capture_output, text=True) keep their real meaning.
_STUB = (
    "import sys; from pathlib import Path; "
    "sys.stdout.buffer.write(Path(sys.argv[1]).read_bytes()); "
    "sys.stderr.buffer.write(Path(sys.argv[2]).read_bytes()); "
    "sys.exit(int(sys.argv[3]))"
)


@dataclass
class Replay:
    scratch: Path
    stdout: bytes = b""
    stderr: bytes = b""
    returncode: int = 0
    # A file the binary writes into its -oc/--oc directory, as (name, bytes).
    oc_file: tuple[str, bytes] | None = None
    argvs: list[list[str]] = field(default_factory=list)

    def __call__(self, cmd, **kwargs):
        argv = list(cmd)
        self.argvs.append(argv)
        if self.oc_file is not None:
            flag = "--oc" if "--oc" in argv else "-oc"
            oc = Path(argv[argv.index(flag) + 1])
            oc.mkdir(parents=True, exist_ok=True)
            (oc / self.oc_file[0]).write_bytes(self.oc_file[1])
        self.scratch.mkdir(parents=True, exist_ok=True)
        n = len(self.argvs)
        out, err = self.scratch / f"{n}.out", self.scratch / f"{n}.err"
        out.write_bytes(self.stdout)
        err.write_bytes(self.stderr)
        stub = [sys.executable, "-I", "-S", "-c", _STUB, str(out), str(err)]
        return _REAL_RUN([*stub, str(self.returncode)], **kwargs)


@pytest.fixture
def meme_bin(tmp_path, monkeypatch) -> Path:
    """A bin dir find_tool resolves for real. Each stub exits 97 if run, so a
    patch that stopped binding fails loudly instead of reaching a real MEME."""
    d = tmp_path / "meme_bin"
    d.mkdir()
    for tool in ("streme", "tomtom", "fimo", "sea", "ame"):
        exe = d / tool
        exe.write_text(
            f"#!/bin/sh\necho '{tool}: subprocess.run not patched' >&2\nexit 97\n"
        )
        exe.chmod(0o755)
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty_PATH"))
    return d


@pytest.fixture
def replay(tmp_path, monkeypatch):
    """`replay(module, **Replay fields)` patches `memewrap.<module>`'s run."""

    def install(module: str, **kw) -> Replay:
        fake = Replay(tmp_path / "replay_io", **kw)
        monkeypatch.setattr(f"memewrap.{module}.subprocess.run", fake)
        return fake

    return install


def _inputs(tmp_path) -> tuple[Path, Path, Path]:
    """A primary FASTA, a control FASTA and a motif file. They must exist;
    nothing reads them, since the binary is replayed."""
    d = tmp_path / "in"
    d.mkdir(exist_ok=True)
    p = write_fasta(d / "p.fa", [("a", "ACGT" * 20)])
    c = write_fasta(d / "c.fa", [("b", "TGCA" * 20)])
    m = d / "db.meme"
    m.write_text("MEME version 4\n")
    return p, c, m


# --------------------------------------------------------------------------
# FASTA: split_fasta writes what _read_fasta_records (and FIMO) read back
# --------------------------------------------------------------------------


def test_split_fasta_chunks_read_back_as_the_records_they_were_dealt(tmp_path):
    src = tmp_path / "in.fa"
    # CRLF lines, a wrapped sequence, a UTF-8 header with an inner double
    # space, an empty record, a '#' in a name, no newline at end of file.
    src.write_bytes(
        b">g\xc3\xa8ne_\xce\xb1 desc  two\r\nACGT\r\nTTGG\r\n"
        b">empty\n\n"
        b">s#2\nCCCC\n"
        b">last\nGG"
    )
    records = [
        (f"{GENE_NAME} desc  two", "ACGTTTGG"),
        ("empty", ""),
        ("s#2", "CCCC"),
        ("last", "GG"),
    ]
    assert _read_fasta_records(src) == records

    chunks = split_fasta(src, tmp_path / "chunks", 3)

    assert [c.name for c in chunks] == ["chunk_0.fa", "chunk_1.fa", "chunk_2.fa"]
    assert [c.read_bytes() for c in chunks] == [
        f">{GENE_NAME} desc  two\nACGTTTGG\n>last\nGG\n".encode(),
        b">empty\n\n",
        b">s#2\nCCCC\n",
    ]
    # Read back, every chunk gives exactly its share: nothing lost, merged
    # into a neighbour, or renamed.
    assert [_read_fasta_records(c) for c in chunks] == [
        [records[0], records[3]],
        [records[1]],
        [records[2]],
    ]


# --------------------------------------------------------------------------
# FIMO tables
# --------------------------------------------------------------------------


def test_run_fimo_text_mode_stores_fimo_stdout_byte_for_byte(
    tmp_path, meme_bin, replay
):
    fake = replay("fimo", stdout=FIMO_TEXT_UNICODE_HASH)
    fa, _, db = _inputs(tmp_path)
    out = tmp_path / "res" / "hits.tsv"

    assert run_fimo(fa, db, out, text=True, meme_bin=meme_bin) == out

    assert out.read_bytes() == FIMO_TEXT_UNICODE_HASH
    assert fake.argvs == [
        [str(meme_bin / "fimo"), "--text", "--thresh", "1e-4", str(db), str(fa)]
    ]
    # The .part file it streamed into was renamed, not left beside the table.
    assert sorted(p.name for p in out.parent.iterdir()) == ["hits.tsv"]


def test_run_fimo_oc_mode_keeps_every_row_and_drops_only_the_trailer(
    tmp_path, meme_bin, replay
):
    replay("fimo", oc_file=("fimo.tsv", FIMO_OC_TSV))
    fa, _, db = _inputs(tmp_path)
    out = tmp_path / "res" / "hits.tsv"

    run_fimo(fa, db, out, thresh=1e-3, meme_bin=meme_bin)

    # UTF-8 names and '#' IDs byte for byte; only the trailer is gone.
    assert out.read_bytes() == FIMO_OC_ROWS
    # The q-values the --oc mode exists for come back as written.
    df = pd.read_csv(out, sep="\t", dtype=str, keep_default_na=False)
    assert df["q-value"].tolist() == ["0.00409", "0.00409", "0.0425", "0.125"]
    assert df["score"].tolist() == ["16", "16", "6.33673", "-2.9898"]
    assert df["sequence_name"].tolist() == ["s#2", GENE_NAME, GENE_NAME, GENE_NAME]
    assert set(df["motif_id"]) == {"PLANTED#1"}


def test_merge_fimo_tsvs_keeps_unicode_and_hash_names_and_one_header(tmp_path):
    header, row_unicode, row_hash = FIMO_TEXT_UNICODE_HASH.splitlines(keepends=True)
    empty = tmp_path / "fimo_0.txt"
    empty.write_bytes(b"")  # a chunk with no hits: FIMO --text writes nothing
    a = tmp_path / "fimo_1.txt"
    a.write_bytes(header + row_unicode)
    b = tmp_path / "fimo_2.txt"
    b.write_bytes(header + row_hash)

    merged = merge_fimo_tsvs([empty, a, b], tmp_path / "fimo.tsv")

    assert merged.read_bytes() == FIMO_TEXT_UNICODE_HASH


def test_build_feature_matrix_reads_unicode_and_hash_names_and_ignores_nan_qvalues(
    tmp_path,
):
    tsv = tmp_path / "fimo.tsv"
    # --text leaves q-value empty: NaN in every row. It must not leak in.
    tsv.write_bytes(FIMO_TEXT_MULTI_HIT)

    X = build_feature_matrix(tsv, [GENE_NAME, "s#2", "absent"], ["PLANTED#1", "DECOY1"])

    assert X.dtype == np.float64
    # GENE_NAME's three hits score 6.33673, 16, -2.9898: the cell is their max.
    assert X.tolist() == [[16.0, 0.0], [16.0, 0.0], [0.0, 0.0]]


# Regression for c158c5d: pandas inferred sequence_name, so all-digit FASTA
# names (839583) read as int64 and matched none of the caller's string
# gene_ids -- an all-zero matrix for a scan with hits.
def test_build_feature_matrix_matches_all_digit_sequence_names(tmp_path):
    # Positive control: the same hits under names that are not all digits.
    ctrl = tmp_path / "ctrl.tsv"
    ctrl.write_bytes(FIMO_TEXT_UNICODE_HASH)
    assert build_feature_matrix(ctrl, [GENE_NAME, "s#2"], ["PLANTED#1"]).tolist() == [
        [16.0],
        [16.0],
    ]

    tsv = tmp_path / "fimo.tsv"
    tsv.write_bytes(FIMO_TEXT_NUMERIC_NAMES)
    # The gene IDs as the caller holds them: the FASTA headers, i.e. strings.
    X = build_feature_matrix(tsv, ["839583", "839584"], ["PLANTED1"])
    assert X.tolist() == [[16.0], [16.0]]


# Regression for c158c5d: the same for motif_id, from a database whose
# motifs are named `1`, `2`, ... (MEME < 5 output, many hand-built files).
def test_build_feature_matrix_matches_all_digit_motif_ids(tmp_path):
    ctrl = tmp_path / "ctrl.tsv"
    ctrl.write_bytes(FIMO_TEXT_UNICODE_HASH)
    assert build_feature_matrix(ctrl, [GENE_NAME, "s#2"], ["PLANTED#1"]).tolist() == [
        [16.0],
        [16.0],
    ]

    tsv = tmp_path / "fimo.tsv"
    tsv.write_bytes(FIMO_TEXT_NUMERIC_MOTIF)
    X = build_feature_matrix(tsv, [GENE_NAME, "s#2"], ["1"])
    assert X.tolist() == [[16.0], [16.0]]


# --------------------------------------------------------------------------
# TOMTOM tables
# --------------------------------------------------------------------------


def test_read_tomtom_returns_every_field_of_a_real_table(tmp_path):
    tsv = tmp_path / "tomtom.tsv"
    tsv.write_text(TOMTOM_PLAIN)

    df = read_tomtom(tsv)

    assert df.to_dict("records") == [
        {
            "Query_ID": "PLANTED1",
            "Target_ID": "PLANTED1",
            "Optimal_offset": 0,
            "p-value": 2.86543e-05,
            "E-value": 5.73085e-05,
            "q-value": 0.000114617,
            "Overlap": 8,
            "Query_consensus": "TGTCTCTC",
            "Target_consensus": "TGTCTCTC",
            "Orientation": "+",
        },
        {
            "Query_ID": "PLANTED1",
            "Target_ID": "DECOY1",
            "Optimal_offset": 1,
            "p-value": 0.964283,
            "E-value": 1.92857,
            "q-value": 0.999992,
            "Overlap": 7,
            "Query_consensus": "TGTCTCTC",
            "Target_consensus": "CTGTAATC",
            "Orientation": "-",
        },
        {
            "Query_ID": "DECOY1",
            "Target_ID": "DECOY1",
            "Optimal_offset": 0,
            "p-value": 3.68411e-05,
            "E-value": 7.36822e-05,
            "q-value": 0.000147364,
            "Overlap": 8,
            "Query_consensus": "GATTACAG",
            "Target_consensus": "GATTACAG",
            "Orientation": "+",
        },
        {
            "Query_ID": "DECOY1",
            "Target_ID": "PLANTED1",
            "Optimal_offset": 1,
            "p-value": 0.975457,
            "E-value": 1.95091,
            "q-value": 0.999997,
            "Overlap": 7,
            "Query_consensus": "GATTACAG",
            "Target_consensus": "GAGAGACA",
            "Orientation": "-",
        },
    ]


# Regression for 098aff8: comment='#' cut a row at any '#', so PLANTED#1
# came back as 'PLANTED' with every later column NaN.
def test_read_tomtom_keeps_a_motif_id_containing_hash(tmp_path):
    ctrl = tmp_path / "ctrl.tsv"
    ctrl.write_text(TOMTOM_PLAIN)
    assert read_tomtom(ctrl)["Query_ID"].tolist() == [
        "PLANTED1",
        "PLANTED1",
        "DECOY1",
        "DECOY1",
    ]

    tsv = tmp_path / "tomtom.tsv"
    tsv.write_text(TOMTOM_HASH_ID)
    df = read_tomtom(tsv)
    assert df["Query_ID"].tolist() == ["PLANTED#1", "PLANTED#1", "DECOY1", "DECOY1"]
    assert df["Target_ID"].tolist() == ["PLANTED#1", "DECOY1", "DECOY1", "PLANTED#1"]
    assert df["q-value"].tolist() == [0.000114617, 0.999992, 0.000147364, 0.999997]


# Regression for 098aff8: through that cut row the motif lost its q-value,
# and match_count counted 2 self-matching motifs as 1.
def test_match_count_counts_a_query_motif_whose_id_contains_hash(
    tmp_path, meme_bin, replay
):
    _, _, db = _inputs(tmp_path)

    replay("tomtom", oc_file=("tomtom.tsv", TOMTOM_PLAIN.encode()))
    assert match_count(db, db, outdir=tmp_path / "plain", meme_bin=meme_bin) == 2

    replay("tomtom", oc_file=("tomtom.tsv", TOMTOM_HASH_ID.encode()))
    assert match_count(db, db, outdir=tmp_path / "hash", meme_bin=meme_bin) == 2


# Regression for 098aff8: inferred ID dtypes read 007 and 7 both as int 7,
# and match_count counted the 2 distinct query motifs as 1.
def test_tomtom_motif_ids_are_read_as_written(tmp_path, meme_bin, replay):
    _, _, db = _inputs(tmp_path)
    replay("tomtom", oc_file=("tomtom.tsv", TOMTOM_PLAIN.encode()))
    assert match_count(db, db, outdir=tmp_path / "plain", meme_bin=meme_bin) == 2

    tsv = tmp_path / "zero.tsv"
    tsv.write_text(TOMTOM_LEADING_ZERO)
    assert read_tomtom(tsv)["Query_ID"].tolist() == ["007", "007", "7", "7"]

    replay("tomtom", oc_file=("tomtom.tsv", TOMTOM_LEADING_ZERO.encode()))
    assert match_count(db, db, outdir=tmp_path / "zero", meme_bin=meme_bin) == 2


# --------------------------------------------------------------------------
# SEA tables
# --------------------------------------------------------------------------


def test_run_sea_stores_sea_stdout_and_read_sea_types_it(tmp_path, meme_bin, replay):
    fake = replay("sea", stdout=SEA_UNICODE.encode())
    p, c, db = _inputs(tmp_path)
    out = tmp_path / "out"

    tsv = run_sea(p, db, out, control=c, meme_bin=meme_bin)

    assert tsv == out / "sea.tsv"
    assert tsv.read_bytes() == SEA_UNICODE.encode()
    assert fake.argvs == [
        [str(meme_bin / "sea"), "--text", "--p", str(p), "--n", str(c), "--m", str(db)]
    ]
    df = read_sea(tsv)
    assert {k: str(v) for k, v in df.dtypes.items()} == SEA_DTYPES
    # "007" stays a string: read_enrichment_tsv types IDs before inference.
    assert df["ID"].tolist() == ["PLANTED1", "007"]
    assert df["ALT_ID"].tolist() == ["plantée", "decoy"]
    assert df.iloc[0][["RANK", "TP", "FP"]].tolist() == [1, 156, 0]
    assert df["PVALUE"].tolist() == [1.08e-76, 0.989]
    assert df["LOG_PVALUE"].tolist() == [-174.92, -0.01]
    assert df["SCORE_THR"].tolist() == [16.0, -1e-06]


def test_read_sea_frame_survives_to_csv_and_pickle(tmp_path):
    src = tmp_path / "sea.tsv"
    src.write_text(SEA_UNICODE)
    df = read_sea(src)

    again = tmp_path / "again.tsv"
    df.to_csv(again, sep="\t", index=False)
    back = read_sea(again)
    pd.testing.assert_frame_equal(back, df, check_exact=True)
    assert back["ID"].tolist() == ["PLANTED1", "007"]

    pickled = pickle.loads(pickle.dumps(df))
    pd.testing.assert_frame_equal(pickled, df, check_exact=True)
    assert {k: str(v) for k, v in pickled.dtypes.items()} == SEA_DTYPES


# Regression for 098aff8: comment='#' cut the row, and read_sea raised
# 'ValueError: Integer column has NA values' on SEA's own successful output.
def test_read_sea_reads_a_motif_id_containing_hash(tmp_path, meme_bin, replay):
    p, c, db = _inputs(tmp_path)
    replay("sea", stdout=SEA_PLAIN.encode())
    plain = read_sea(run_sea(p, db, tmp_path / "plain", control=c, meme_bin=meme_bin))
    assert plain["ID"].tolist() == ["PLANTED1", "DECOY1"]

    replay("sea", stdout=SEA_HASH_ID.encode())
    tsv = run_sea(p, db, tmp_path / "hash", control=c, meme_bin=meme_bin)
    df = read_sea(tsv)
    assert df["ID"].tolist() == ["PLANTED#1", "DECOY1"]
    assert df["TP"].tolist() == [156, 12]


# Regression for 098aff8: SEA echoes the --m path into DB, so a motif file
# under run#3/ cut every row and read_sea raised the same ValueError.
def test_read_sea_reads_a_database_path_containing_hash(tmp_path):
    ctrl = tmp_path / "ctrl.tsv"
    ctrl.write_text(SEA_PLAIN)
    assert read_sea(ctrl)["DB"].tolist() == ["plain.meme", "plain.meme"]

    tsv = tmp_path / "sea.tsv"
    tsv.write_text(SEA_HASH_PATH)
    df = read_sea(tsv)
    assert df["DB"].tolist() == ["run#3/db.meme", "run#3/db.meme"]
    assert df["ID"].tolist() == ["PLANTED1", "DECOY1"]
    assert df["EVALUE"].tolist() == [2.16e-76, 1.98]


# --------------------------------------------------------------------------
# AME tables
# --------------------------------------------------------------------------


def test_run_ame_stores_ame_stdout_and_read_ame_types_it(tmp_path, meme_bin, replay):
    fake = replay("ame", stdout=AME_UNICODE.encode())
    p, c, db = _inputs(tmp_path)
    out = tmp_path / "out"

    tsv = run_ame(p, db, out, control=c, meme_bin=meme_bin)

    assert tsv.read_bytes() == AME_UNICODE.encode()
    assert fake.argvs == [
        [str(meme_bin / "ame"), "--text", "--control", str(c), str(p), str(db)]
    ]
    df = read_ame(tsv)
    assert {c: str(df[c].dtype) for c in AME_DTYPES} == AME_DTYPES
    assert df["motif_ID"].tolist() == ["PLANTED1", "007"]
    assert df["motif_alt_ID"].tolist() == ["plantée", "decoy"]
    assert df["p-value"].tolist() == [4.37e-97, 1.0]
    assert df["adj_p-value"].tolist() == [8.08e-95, 1.0]
    # Before pandas 3.1, "1.62e-94" reads one ULP low (see
    # test_read_ame_returns_the_double_nearest_each_printed_value); this
    # round-trip test holds on every pandas memewrap accepts, hence rel=1e-15.
    assert df["E-value"].tolist() == pytest.approx([1.62e-94, 2.0], rel=1e-15, abs=0)
    assert df["%TP"].tolist() == [92.5, 0.0]
    assert str(df["TP"].dtype) == "int64"

    again = tmp_path / "again.tsv"
    df.to_csv(again, sep="\t", index=False)
    pd.testing.assert_frame_equal(read_ame(again), df, check_exact=True)
    pd.testing.assert_frame_equal(pickle.loads(pickle.dumps(df)), df, check_exact=True)


# pandas >= 3.1 parses floats correctly rounded; 2.x and 3.0, which
# `pandas>=2.0` admits and which are all Python 3.10 can install, do not.
_PANDAS_ROUNDS_FLOATS_CORRECTLY = tuple(
    int(part) for part in pd.__version__.split(".")[:2]
) >= (3, 1)


@pytest.mark.xfail(
    not _PANDAS_ROUNDS_FLOATS_CORRECTLY,
    strict=True,
    reason=(
        "memewrap._table.csv_options (and build_feature_matrix's read_csv) "
        "leave float parsing to pandas' default, which before pandas 3.1 is not "
        "correctly rounded: read_ame returns AME's printed E-value 1.62e-94 as "
        "1.6199999999999998e-94"
    ),
)
def test_read_ame_returns_the_double_nearest_each_printed_value(tmp_path):
    tsv = tmp_path / "ame.tsv"
    tsv.write_text(AME_UNICODE)
    df = read_ame(tsv)

    # Positive control: values every pandas version parses to the nearest
    # double, in the same file, through the same reader.
    assert df["p-value"].tolist() == [4.37e-97, 1.0]
    assert df["adj_p-value"].tolist() == [8.08e-95, 1.0]
    # What AME printed, as Python reads it: float("1.62e-94").
    assert df["E-value"].tolist() == [1.62e-94, 2.0]


# Regression for 098aff8: AME echoes the path into motif_DB; same cut, same
# ValueError from read_ame.
def test_read_ame_reads_a_database_path_containing_hash(tmp_path, meme_bin, replay):
    p, c, db = _inputs(tmp_path)
    replay("ame", stdout=AME_PLAIN.encode())
    plain = read_ame(run_ame(p, db, tmp_path / "plain", control=c, meme_bin=meme_bin))
    assert plain["motif_DB"].tolist() == ["plain.meme", "plain.meme"]

    replay("ame", stdout=AME_HASH_PATH.encode())
    tsv = run_ame(p, db, tmp_path / "hash", control=c, meme_bin=meme_bin)
    df = read_ame(tsv)
    assert df["motif_DB"].tolist() == ["run#3/db.meme", "run#3/db.meme"]
    assert df["motif_ID"].tolist() == ["PLANTED1", "DECOY1"]
    assert df["tests"].tolist() == [185, 1]


# --------------------------------------------------------------------------
# streme.txt -> verify_meme_db; records and errors through pickle
# --------------------------------------------------------------------------


def test_streme_txt_reads_back_as_the_database_streme_wrote(tmp_path, meme_bin, replay):
    fake = replay("streme", oc_file=("streme.txt", STREME_TXT))
    p, c, _ = _inputs(tmp_path)
    outdir = tmp_path / "données#1"

    out = run_streme(p, c, outdir, minw=8, maxw=8, nmotifs=2, meme_bin=meme_bin)

    assert out == outdir / "streme.txt"
    assert out.read_bytes() == STREME_TXT
    assert fake.argvs == [
        [
            str(meme_bin / "streme"),
            "--p",
            str(p),
            "--n",
            str(c),
            "--oc",
            str(outdir),
            "--minw",
            "8",
            "--maxw",
            "8",
            "--dna",
            "--nmotifs",
            "2",
        ]
    ]
    assert verify_meme_db(out) == MotifDb(
        path=out, n_motifs=2, meme_version="5.5.9", exists=True
    )


def test_motifdb_records_and_every_error_survive_pickle(tmp_path):
    db_path = tmp_path / "données#1" / "streme.txt"
    db_path.parent.mkdir()
    db_path.write_bytes(STREME_TXT)
    found = verify_meme_db(db_path)
    missing = verify_meme_db(tmp_path / "absent.meme")

    assert found == MotifDb(db_path, 2, "5.5.9", True)
    assert missing == MotifDb(tmp_path / "absent.meme", 0, None, False)
    for record in (found, missing):
        back = pickle.loads(pickle.dumps(record))
        assert back == record
        assert back.ok is record.ok
    assert found.ok is True and missing.ok is False

    # Errors cross process boundaries (multiprocessing, concurrent.futures),
    # which pickle them. Each must come back as its own type, message intact.
    msg = "tool exited 1\n  stderr: séquence trop courte #2"
    for cls in (
        StremeError,
        TomtomError,
        FimoError,
        SeaError,
        AmeError,
        MemeToolNotFound,
    ):
        back = pickle.loads(pickle.dumps(cls(msg)))
        assert type(back) is cls
        assert str(back) == msg
