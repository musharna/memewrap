"""One adapter per tool and task, each returning a tool-neutral result.

Each adapter drives the tool through its documented public entry point, the
way its README shows, and converts the output to a common shape:

- FIMO-like scans -> list of `Hit` (motif id, sequence, 1-based start, strand,
  p-value, q-value or None). Coordinate conventions are converted here and
  checked against the planted sites, which every tool must place exactly.
- TOMTOM-like comparisons -> {query_id: [(target_id, p-value), ...]}.
- Discovery -> a MEME-format file of the discovered motifs, in the tool's
  reported order, for the shared judge.
- Enrichment -> {motif_id: p-value} for motifs the tool reported.

"Reference" means the MEME 5.5.9 binary called directly with subprocess: the
answer every MEME-reimplementation is trying to reproduce.
"""

from __future__ import annotations

import io
import json
import math
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from _fake_meme_web import FakeMemeWeb, FakeSession
from _inputs import meme_blocks, meme_matrices, read_fasta


@dataclass(frozen=True)
class Hit:
    motif: str
    seq: str
    start: int
    strand: str
    p: float
    q: float | None

    @property
    def key(self) -> tuple[str, str, int, str]:
        return (self.motif, self.seq, self.start, self.strand)


def _q(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _hits_from_fimo_tsv(text: str) -> list[Hit]:
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if not lines:
        return []
    df = pd.read_csv(
        io.StringIO("\n".join(lines)), sep="\t", dtype={"sequence_name": str}
    )
    cols = zip(
        df["motif_id"],
        df["sequence_name"],
        df["start"],
        df["strand"],
        df["p-value"],
        df["q-value"],
        strict=True,
    )
    return [
        Hit(str(m), str(s), int(b), str(st), float(p), _q(q))
        for m, s, b, st, p, q in cols
    ]


# --------------------------------------------------------------------- FIMO
def fimo_reference(
    bin_dir: Path, fasta: Path, db: Path, thresh: float, uniform: bool = False
) -> list[Hit]:
    """`fimo --text` with its default background, or with `--bfile --uniform--`
    (the background pymemesuite, lightmotif and ToolUniverse end up using)."""
    cmd = [str(bin_dir / "fimo"), "--text", "--thresh", str(thresh)]
    if uniform:
        cmd += ["--bfile", "--uniform--"]
    cmd += [str(db), str(fasta)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return _hits_from_fimo_tsv(out)


def fimo_memewrap(
    fasta: Path, db: Path, thresh: float, out: Path, mode: str
) -> list[Hit]:
    from memewrap import run_fimo, run_fimo_parallel

    out.mkdir(parents=True, exist_ok=True)
    if mode == "oc":
        tsv = run_fimo(fasta, db, out / "fimo.tsv", thresh=thresh)
    elif mode == "text":
        tsv = run_fimo(fasta, db, out / "fimo_text.tsv", thresh=thresh, text=True)
    elif mode == "parallel":
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore", UserWarning
            )  # the documented no-q-value warning
            tsv = run_fimo_parallel(fasta, db, out / "par", n_chunks=4, thresh=thresh)
    else:
        raise ValueError(mode)
    return _hits_from_fimo_tsv(Path(tsv).read_text())


def fimo_pymemesuite(fasta: Path, db: Path, thresh: float) -> list[Hit]:
    # README usage: MotifFile -> FIMO().score_motif(motif, sequences, background)
    from pymemesuite.common import MotifFile, Sequence
    from pymemesuite.fimo import FIMO

    with MotifFile(str(db)) as mf:
        motifs = list(mf)
        bg = mf.background
    seqs = [Sequence(s, name=n.encode()) for n, s in read_fasta(fasta)]
    fimo = FIMO(both_strands=True, threshold=thresh)
    hits = []
    for motif in motifs:
        pattern = fimo.score_motif(motif, seqs, bg)
        mid = motif.accession.decode()  # pymemesuite maps MEME's motif id to .accession
        for m in pattern.matched_elements:
            hits.append(
                Hit(
                    mid,
                    m.source.accession.decode(),
                    min(m.start, m.stop),
                    m.strand,
                    m.pvalue,
                    m.qvalue,
                )
            )
    return hits


def fimo_memelite(fasta: Path, db: Path, thresh: float) -> list[Hit]:
    from memelite import fimo

    hits = []
    for df in fimo(str(db), str(fasta), threshold=thresh):
        cols = zip(
            df["motif_name"],
            df["sequence_name"],
            df["start"],
            df["strand"],
            df["p-value"],
            strict=True,
        )
        for m, s, b, st, p in cols:
            # 0-based half-open [start, end) -> FIMO's 1-based start
            hits.append(
                Hit(str(m).split()[0], str(s), int(b) + 1, str(st), float(p), None)
            )
    return hits


def fimo_lightmotif(fasta: Path, db: Path, thresh: float) -> list[Hit]:
    """lightmotif reads JASPAR/TRANSFAC/UniPROBE, not MEME: counts are rebuilt
    as round(p * nsites) and given MEME's default motif pseudocount (0.1,
    spread over four letters). Scores are thresholded at `pssm.score(thresh)`
    and p-values read back with `pssm.pvalue`, per its docs."""
    import lightmotif as lm

    _, blocks = meme_blocks(db)
    nsites = {}
    for mid, text in blocks:
        tok = text.split("nsites=")
        nsites[mid] = float(tok[1].split()[0]) if len(tok) > 1 else 20.0
    pssms = []
    for mid, rows in meme_matrices(db).items():
        counts = {
            b: [round(r[i] * nsites[mid]) for r in rows] for i, b in enumerate("ACGT")
        }
        fwd = lm.CountMatrix(counts).normalize(0.025).log_odds()
        pssms.append((mid, len(rows), fwd, fwd.reverse_complement(), fwd.score(thresh)))
    hits = []
    for name, seq in read_fasta(fasta):
        striped = lm.stripe(seq)
        for mid, w, fwd, rc, thr in pssms:
            for strand, pssm in (("+", fwd), ("-", rc)):
                for h in lm.scan(pssm, striped, threshold=thr):
                    if h.position + w > len(seq):
                        continue  # stripe padding past the sequence end
                    p = pssm.pvalue(h.score)
                    if p <= thresh:
                        hits.append(Hit(mid, name, h.position + 1, strand, p, None))
    return hits


def _tooluniverse_tool(name: str, server: FakeMemeWeb):
    from importlib.resources import files

    from tooluniverse.meme_tool import MEMETool

    cfgs = json.loads(
        files("tooluniverse").joinpath("data/meme_tools.json").read_text()
    )
    tool = MEMETool(next(c for c in cfgs if c["name"] == name))
    tool.session = FakeSession(server)  # the only network path MEMETool has
    return tool


def fimo_tooluniverse(
    fasta: Path, db: Path, thresh: float, server: FakeMemeWeb
) -> list[Hit]:
    tool = _tooluniverse_tool("MEME_fimo_scan", server)
    res = tool.run(
        {
            "operation": "fimo_scan",
            "sequences": Path(fasta).read_text(),
            "motif_text": Path(db).read_text(),
            "pvalue_threshold": thresh,
        }
    )
    if res["status"] != "success":
        raise RuntimeError(res["error"])
    return [
        Hit(
            h["motif_id"],
            h["sequence_name"],
            h["start"],
            h["strand"],
            h["pvalue"],
            h["qvalue"],
        )
        for h in res["data"]["hits"]
    ]


# ------------------------------------------------------------------- TOMTOM
def _tomtom_rows(df: pd.DataFrame) -> dict[str, list[tuple[str, float]]]:
    out: dict[str, list[tuple[str, float]]] = {}
    for q, t, p in zip(df["Query_ID"], df["Target_ID"], df["p-value"], strict=True):
        out.setdefault(str(q), []).append((str(t), float(p)))
    return out


def tomtom_reference(
    bin_dir: Path, query: Path, db: Path
) -> dict[str, list[tuple[str, float]]]:
    cmd = [str(bin_dir / "tomtom"), "-text", "-no-ssc", "-dist", "ed", "-min-overlap", "1",
           "-thresh", "1", str(query), str(db)]  # fmt: skip
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return _tomtom_rows(pd.read_csv(io.StringIO(out), sep="\t", comment="#"))


def tomtom_memewrap(
    query: Path, db: Path, out: Path
) -> dict[str, list[tuple[str, float]]]:
    from memewrap import read_tomtom, run_tomtom

    tsv = run_tomtom(query, db, out, thresh=1.0, dist="ed", min_overlap=1, no_ssc=True)
    return _tomtom_rows(read_tomtom(tsv))


def tomtom_memelite(query: Path, db: Path) -> dict[str, list[tuple[str, float]]]:
    from memelite import tomtom
    from memelite.io import read_meme

    qs, ts = read_meme(str(query)), read_meme(str(db))
    qn, tn = [k.split()[0] for k in qs], [k.split()[0] for k in ts]
    p = tomtom(list(qs.values()), list(ts.values()))[0]
    return {
        q: [(tn[j], float(p[i, j])) for j in range(len(tn))] for i, q in enumerate(qn)
    }


def tomtom_tooluniverse(
    query: Path, server: FakeMemeWeb
) -> dict[str, list[tuple[str, float]]]:
    tool = _tooluniverse_tool("MEME_tomtom_compare", server)
    res = tool.run(
        {"operation": "tomtom_compare", "query_motif": Path(query).read_text()}
    )
    if res["status"] != "success":
        raise RuntimeError(res["error"])
    out: dict[str, list[tuple[str, float]]] = {}
    for m in res["data"]["matches"]:
        out.setdefault(m["query_id"], []).append((m["target_id"], m["pvalue"]))
    return out


# ---------------------------------------------------------------- discovery
def streme_memewrap(primary: Path, control: Path, out: Path) -> Path:
    """Significance mode (thresh), not nmotifs: STREME's --nmotifs makes it
    emit that many motifs significant or not (see memewrap.streme)."""
    from memewrap import run_streme

    return run_streme(primary, control, out, minw=6, maxw=15, thresh=0.05)


def streme_pystreme(
    primary: Path, control: Path | None, out: Path, nmotifs: int
) -> Path:
    """`n_motifs` is a cap: pystreme also stops at the first insignificant
    motif (hold-out p > 0.05), as STREME does in --thresh mode."""
    from pystreme import MotifDiscovery

    out.mkdir(parents=True, exist_ok=True)
    disc = MotifDiscovery.from_fasta(str(primary), device="cpu", seed=0)
    # control=None -> pystreme's own default (a dinucleotide shuffle of the
    # sequences it kept); a path -> that FASTA, the control every tool shares.
    ctrl = None if control is None else [s for _, s in read_fasta(control)]
    motifs = disc.fit(n_motifs=nmotifs, widths=range(6, 16), control=ctrl)
    path = out / "pystreme.meme"
    if motifs:
        disc.to_meme(motifs, str(path))
    else:
        path.write_text("MEME version 4\n\nALPHABET= ACGT\n\n")
    return path


def meme_tooluniverse(
    primary: Path, out: Path, nmotifs: int, server: FakeMemeWeb
) -> tuple[Path, list[str]]:
    """ToolUniverse offers classic MEME (no control set), not STREME."""
    tool = _tooluniverse_tool("MEME_discover_motifs", server)
    res = tool.run(
        {
            "operation": "discover_motifs",
            "sequences": Path(primary).read_text(),
            "nmotifs": nmotifs,
            "minw": 6,
            "maxw": 15,
        }
    )
    if res["status"] != "success":
        raise RuntimeError(res["error"])
    out.mkdir(parents=True, exist_ok=True)
    path = out / "tooluniverse_meme.meme"
    text = "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
    text += "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
    consensi = []
    for i, m in enumerate(res["data"]["motifs"], 1):
        consensi.append(m["consensus"])
        rows = m.get("probability_matrix") or []
        if not rows:
            continue
        e = m.get("evalue")
        text += f"MOTIF TU{i} {m['consensus']}\nletter-probability matrix: alength= 4 w= {len(rows)}"
        text += f" E= {e:.2e}\n" if e is not None else "\n"
        text += "".join(" ".join(f"{x:.6f}" for x in r) + "\n" for r in rows) + "\n"
    path.write_text(text)
    return path, consensi


# --------------------------------------------------------------- enrichment
# Each returns {motif_id: (raw p-value, headline statistic, rank)}: the
# headline is what the tool's docs say to filter on (SEA's QVALUE, AME's
# adj_p-value, pystreme's only statistic, its raw p-value) and the rank is the
# tool's own ordering (SEA's RANK, AME's rank, pystreme's log p-value, which
# does not underflow). A motif missing from the dict was not reported
# (SEA/AME list only E <= 10).
def sea_memewrap(
    primary: Path, db: Path, control: Path, out: Path
) -> dict[str, tuple[float, float, int]]:
    from memewrap import read_sea, run_sea

    df = read_sea(run_sea(primary, db, out, control=control))
    cols = zip(df["ID"], df["PVALUE"], df["QVALUE"], df["RANK"], strict=True)
    return {str(m): (float(p), float(q), int(r)) for m, p, q, r in cols}


def ame_memewrap(
    primary: Path, db: Path, control: Path, out: Path
) -> dict[str, tuple[float, float, int]]:
    from memewrap import read_ame, run_ame

    df = read_ame(run_ame(primary, db, out, control=control))
    cols = zip(
        df["motif_ID"], df["p-value"], df["adj_p-value"], df["rank"], strict=True
    )
    return {str(m): (float(p), float(a), int(r)) for m, p, a, r in cols}


def enrichment_pystreme(
    primary: Path, db: Path, control: Path | None
) -> dict[str, tuple[float, float, int]]:
    from pystreme import MotifDiscovery
    from pystreme.meme_io import read_meme

    disc = MotifDiscovery.from_fasta(str(primary), device="cpu", seed=0)
    ctrl = None if control is None else [s for _, s in read_fasta(control)]
    logp = {}
    for m in read_meme(str(db)).values():
        logp[m.name.split()[0]] = disc.enrichment(m.pwm, control=ctrl).log_pvalue
    order = sorted(logp, key=logp.__getitem__)
    return {
        k: (math.exp(logp[k]), math.exp(logp[k]), order.index(k) + 1) for k in order
    }
