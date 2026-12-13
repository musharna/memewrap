"""The shared task inputs: the repo's own planted-motif fixtures plus public data.

Planted inputs come from `tests/conftest.py` -- the same generator, seeds and
motifs the test suite uses -- so the known answer is the one the repo already
relies on: PLANTED1 (TGTCTCTC) is in 90% of `primary.fa` and in no control,
DECOY1 (GATTACAG) is planted nowhere.

Public inputs are the example datasets the MEME Suite itself ships in
`share/meme-<version>/doc/examples/example-datasets` (bioconda `meme`
package): JASPAR 2018 CORE non-redundant (1,404 motifs), 904 Klf1 ChIP-seq
peaks (500 bp), and 1,000 sampled mm9 promoters (500 bp). They are read from
the installed MEME, not downloaded, so the run needs no network.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests"))

from conftest import (  # noqa: E402  (tests/ is put on sys.path just above)
    DECOY_MOTIF,
    PLANTED_MOTIF,
    _motif_block,
    make_corpus,
    write_fasta,
)

MEME_HEADER = (
    "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
    "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
)

COMPLEMENT = str.maketrans("ACGT", "TGCA")


def revcomp(s: str) -> str:
    return s.translate(COMPLEMENT)[::-1]


@dataclass
class Inputs:
    work: Path
    bin_dir: Path
    examples: Path | None
    # planted (repo fixtures)
    primary: Path
    control: Path
    control_planted: Path
    small: Path
    nohit: Path
    planted_db: Path
    planted_only_db: Path
    # public (MEME example datasets); None when the install has no examples
    jaspar: Path | None = None
    jaspar_sub: Path | None = None
    mm9: Path | None = None
    klf1: Path | None = None
    klf1_shuffled: Path | None = None
    tomtom_queries: Path | None = None
    tomtom_truth: dict[str, str] | None = None


def read_fasta(path: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    name, seq = None, []
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                out.append((name, "".join(seq)))
            name, seq = line[1:].split()[0], []
        elif line.strip():
            seq.append(line.strip().upper())
    if name is not None:
        out.append((name, "".join(seq)))
    return out


def meme_blocks(path: Path) -> tuple[str, list[tuple[str, str]]]:
    """(header, [(motif_id, block_text)]) of a MEME-format file."""
    header, blocks, cur_id, cur = [], [], None, []
    for line in Path(path).read_text().splitlines(keepends=True):
        if line.startswith("MOTIF"):
            if cur_id is not None:
                blocks.append((cur_id, "".join(cur)))
            cur_id, cur = line.split()[1], [line]
        elif cur_id is None:
            header.append(line)
        else:
            cur.append(line)
    if cur_id is not None:
        blocks.append((cur_id, "".join(cur)))
    return "".join(header), blocks


def meme_matrices(path: Path) -> dict[str, list[list[float]]]:
    """motif_id -> rows of ACGT probabilities, in file order."""
    out: dict[str, list[list[float]]] = {}
    _, blocks = meme_blocks(path)
    for mid, text in blocks:
        rows, in_matrix = [], False
        for line in text.splitlines():
            if line.startswith("letter-probability matrix"):
                in_matrix = True
                continue
            if in_matrix:
                parts = line.split()
                if len(parts) == 4:
                    try:
                        rows.append([float(x) for x in parts])
                        continue
                    except ValueError:
                        pass
                if rows:
                    break
        out[mid] = rows
    return out


def _trimmed_block(mid: str, rows: list[list[float]], new_id: str) -> str:
    body = rows[1:-1]
    return (
        f"MOTIF {new_id} trimmed_from_{mid}\n"
        f"letter-probability matrix: alength= 4 w= {len(body)} nsites= 20 E= 0\n"
        + "".join(" ".join(f"{x:.6f}" for x in r) + "\n" for r in body)
        + "\n"
    )


def planted_sites(
    fasta: Path, motifs: dict[str, str]
) -> set[tuple[str, str, int, str]]:
    """Every exact occurrence of each consensus on either strand, as FIMO keys.

    (motif_id, sequence, 1-based start, strand). For these near-deterministic
    PWMs (0.997 at the consensus base), FIMO 5.5.9 scores an exact match at
    p = 1.47e-5 and every single-mismatch window at p >= 1.1e-4, so at
    p < 1e-4 the exact occurrences are the complete answer -- the planted
    sites plus any that arose by chance -- and a hit anywhere else is a
    mismatched window passing a cut it should not.
    """
    truth = set()
    for name, seq in read_fasta(fasta):
        for mid, cons in motifs.items():
            for strand, word in (("+", cons), ("-", revcomp(cons))):
                i = seq.find(word)
                while i != -1:
                    truth.add((mid, name, i + 1, strand))
                    i = seq.find(word, i + 1)
    return truth


def build(
    work: Path, bin_dir: Path, *, jaspar_every: int = 14, query_every: int = 35
) -> Inputs:
    work.mkdir(parents=True, exist_ok=True)
    primary = write_fasta(
        work / "primary.fa",
        make_corpus(200, 150, seed=1, motif=PLANTED_MOTIF, frac=0.9),
    )
    control = write_fasta(work / "control.fa", make_corpus(200, 150, seed=2))
    control_planted = write_fasta(
        work / "control_planted.fa",
        make_corpus(200, 150, seed=5, motif=PLANTED_MOTIF, frac=0.9),
    )
    small = write_fasta(
        work / "small.fa", make_corpus(12, 120, seed=3, motif=PLANTED_MOTIF, frac=1.0)
    )
    # Neither consensus nor its reverse complement can occur in (ACGT)^n.
    nohit = write_fasta(
        work / "nohit.fa", [(f"nohit{i}", "ACGT" * 25) for i in range(5)]
    )
    planted_db = work / "planted_and_decoy.meme"
    planted_db.write_text(
        MEME_HEADER
        + _motif_block("PLANTED1", "planted", PLANTED_MOTIF)
        + _motif_block("DECOY1", "decoy", DECOY_MOTIF)
    )
    planted_only_db = work / "planted.meme"
    planted_only_db.write_text(
        MEME_HEADER + _motif_block("PLANTED1", "planted", PLANTED_MOTIF)
    )

    examples = _find_examples(bin_dir)
    inp = Inputs(
        work=work,
        bin_dir=bin_dir,
        examples=examples,
        primary=primary,
        control=control,
        control_planted=control_planted,
        small=small,
        nohit=nohit,
        planted_db=planted_db,
        planted_only_db=planted_only_db,
    )
    if examples is None:
        return inp

    inp.jaspar = examples / "JASPAR2018_CORE_non-redundant.meme"
    # Renamed copies, sequences byte-identical. The originals' headers look
    # like `chr1:164816396-164816896(-)_Fmo2`, which FIMO (and so memewrap)
    # converts to genome coordinates (sequence `chr1`, start 164816xxx) while
    # every other scanner reports the header and an offset into the sequence.
    # Plain names put all tools in one coordinate system.
    inp.mm9 = _renamed(
        examples / "mm9_tss_500bp_sampled_1000.fna", work / "mm9.fa", "mm9_"
    )
    inp.klf1 = _renamed(examples / "Klf1.fna", work / "klf1.fa", "klf1_")

    # Deterministic JASPAR subset for the scan: every Nth motif, plus Klf1.
    header, blocks = meme_blocks(inp.jaspar)
    keep = [
        b for i, b in enumerate(blocks) if i % jaspar_every == 0 or b[0] == "MA0493.1"
    ]
    inp.jaspar_sub = work / "jaspar_subset.meme"
    inp.jaspar_sub.write_text(header + "".join(t for _, t in keep))

    # TOMTOM queries with a known answer: JASPAR motifs with one column
    # trimmed from each flank. The right match is the motif they came from.
    mats = meme_matrices(inp.jaspar)
    queries, truth = [], {}
    for i, (mid, _) in enumerate(blocks):
        if i % query_every == 0 and len(mats[mid]) >= 8:
            qid = f"Q{i:04d}"
            queries.append(_trimmed_block(mid, mats[mid], qid))
            truth[qid] = mid
    inp.tomtom_queries = work / "tomtom_queries.meme"
    inp.tomtom_queries.write_text(MEME_HEADER + "".join(queries))
    inp.tomtom_truth = truth

    # One shuffled control for Klf1, shared by every tool that takes a control.
    inp.klf1_shuffled = work / "klf1_shuffled.fa"
    with open(inp.klf1_shuffled, "w") as fh:
        subprocess.run(
            [
                str(bin_dir / "fasta-shuffle-letters"),
                "-kmer",
                "2",
                "-seed",
                "1",
                "-tag",
                "",
                str(inp.klf1),
            ],
            stdout=fh,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    return inp


def _renamed(src: Path, dst: Path, prefix: str) -> Path:
    recs = read_fasta(src)
    return write_fasta(dst, [(f"{prefix}{i:04d}", s) for i, (_, s) in enumerate(recs)])


def _find_examples(bin_dir: Path) -> Path | None:
    hits = sorted(
        (bin_dir.parent / "share").glob("meme-*/doc/examples/example-datasets")
    )
    for h in hits:
        if (h / "JASPAR2018_CORE_non-redundant.meme").is_file() and (
            h / "Klf1.fna"
        ).is_file():
            return h
    return None
