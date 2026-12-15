"""FIMO: scan sequences for occurrences of known motifs.

## Prior art, stated honestly

Unlike STREME and TOMTOM, FIMO *is* already available to Python:
`pymemesuite` (0.1.0a4) provides real Cython bindings, no subprocess and no
temporary files. If you can install it, prefer it.

This module exists for the case that package does not cover: driving the
installed `fimo` CLI, which is what a conda/bioconda MEME environment gives you
without a compiler, and doing it across processes because `fimo --text` on a
whole plant promoter set against a full JASPAR database is minutes of CPU that
parallelises perfectly over sequence chunks.

## The header bug in the source, fixed here

The source merged chunk outputs with

    for i, o in enumerate(outs):
        for j, line in enumerate(fh):
            if j == 0 and i > 0:   # keep only the first chunk's header
                continue
            out.write(line)

which assumes chunk 0 produced a header. `fimo --text` writes a header only
when it writes output at all, so an EMPTY chunk 0 -- routine, since chunks are
dealt round-robin and a scan can legitimately find nothing in one -- writes zero
lines. The merge then reaches chunk 1, strips its line 0 as a "duplicate
header", and the merged TSV begins with a data row.

Downstream that file is read with `usecols=["motif_id", "sequence_name",
"score"]`, so pandas takes the first DATA row as the column names and either
raises a confusing KeyError or, worse, silently loses one hit and mislabels
every column. Nothing in the pipeline says "the header was dropped".

The fix is to keep the header from the first chunk that HAS one, and to skip a
leading header line in every chunk regardless of index.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

from .tools import find_tool

__all__ = [
    "FimoError",
    "NO_QVALUES_IN_TEXT_MODE",
    "run_fimo",
    "run_fimo_parallel",
    "build_feature_matrix",
]


class FimoError(RuntimeError):
    """FIMO exited non-zero."""


def _read_fasta_records(path: Path) -> list[tuple[str, str]]:
    """(header, sequence) pairs. Deliberately dependency-free.

    Biopython is a heavy dependency to add for splitting a FASTA, and the source
    only used SeqIO.parse/write to round-trip the records unchanged.
    """
    records: list[tuple[str, str]] = []
    header: str | None = None
    seq: list[str] = []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(seq)))
                header, seq = line[1:], []
            elif line:
                seq.append(line)
    if header is not None:
        records.append((header, "".join(seq)))
    return records


def split_fasta(
    fasta: str | os.PathLike, outdir: str | os.PathLike, n_chunks: int
) -> list[Path]:
    """Deal records round-robin into at most `n_chunks` files.

    Never returns an empty chunk. The source computed `recs[i::n_chunks]` for
    every i in `range(n_chunks)`, so asking for more chunks than there are
    sequences produced empty FASTAs, and `fimo` on an empty input is a
    subprocess launched to do nothing -- or, depending on version, an error that
    reads as a real scan failure.

    The `min(n_chunks, len(records))` bound is what prevents that, and it is
    sufficient on its own: for every i below it, `records[i::n_chunks]` contains
    at least `records[i]`. An additional `if not part: continue` guard was here
    and is gone -- mutation testing showed it unreachable, and an unreachable
    guard reads as protection that is actually being provided by something else.
    """
    if n_chunks < 1:
        raise ValueError(f"n_chunks must be >= 1, got {n_chunks}")
    records = _read_fasta_records(Path(fasta))
    if not records:
        raise ValueError(f"no FASTA records in {fasta}")

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i in range(min(n_chunks, len(records))):
        part = records[i::n_chunks]
        p = outdir / f"chunk_{i}.fa"
        with open(p, "w") as fh:
            for h, s in part:
                fh.write(f">{h}\n{s}\n")
        paths.append(p)
    return paths


NO_QVALUES_IN_TEXT_MODE = (
    "fimo --text streams hits without computing q-values: the q-value column is "
    "present but EMPTY on every row. FIMO derives q-values from the whole run's "
    "test count, so no per-chunk scan can supply them. Use run_fimo() (single "
    "process, default text=False) when you need q-values; filter on p-value or "
    "score here."
)


def run_fimo(
    fasta: str | os.PathLike,
    motifs: str | os.PathLike,
    out_tsv: str | os.PathLike,
    *,
    thresh: str | float = "1e-4",
    meme_bin: str | os.PathLike | None = None,
    text: bool = False,
    max_stored_scores: int = 100_000,
) -> Path:
    """Scan one FASTA with FIMO, writing the TSV to `out_tsv`.

    By default FIMO runs in its normal (`--oc`) mode, which computes q-values
    over the whole run; `fimo.tsv` from that run is copied to `out_tsv` with
    FIMO's trailing `#` comment lines stripped. FIMO keeps at most
    `max_stored_scores` hits in this mode and drops the weakest beyond it --
    raise the number, or tighten `thresh`, for very large scans.

    `text=True` uses `fimo --text`: streaming, no cap, no HTML/XML/GFF side
    outputs -- and NO q-values (see `NO_QVALUES_IN_TEXT_MODE`). Until 0.2.0 this
    was the only mode, and its empty q-value column was indistinguishable from
    data.

    A run that raises leaves nothing at `out_tsv`: a table from an earlier run
    there is removed before FIMO starts, and the new one is written only after
    FIMO exits 0. So an `out_tsv` that names `fasta` or `motifs` is refused with
    ValueError before anything is removed.
    """
    fasta, motifs, out_tsv = Path(fasta), Path(motifs), Path(out_tsv)
    if not fasta.is_file():
        raise FileNotFoundError(f"FASTA does not exist: {fasta}")
    if not motifs.is_file():
        raise FileNotFoundError(f"motif file does not exist: {motifs}")
    # out_tsv is unlinked below, so an out_tsv naming an input's directory entry
    # -- arguments swapped, or the same entry through a symlinked directory --
    # would delete that input. (A symlink TO an input is a different entry:
    # unlinking it leaves the input whole.)
    for role, src in (("fasta", fasta), ("motifs", motifs)):
        if _dir_entry(out_tsv) == _dir_entry(src):
            raise ValueError(
                f"out_tsv {out_tsv} is the {role} input; run_fimo would delete it"
            )
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    fimo_exe = str(find_tool("fimo", meme_bin))
    # out_tsv is where the caller reads hits. An earlier run's table left there,
    # or a failed run's partial stdout, reads as this run's result -- an empty
    # file as "no hits" (FIMO's real no-hit table is empty too).
    out_tsv.unlink(missing_ok=True)

    if text:
        cmd = [fimo_exe, "--text", "--thresh", str(thresh), str(motifs), str(fasta)]
        # Streamed beside out_tsv and renamed into place only after a zero exit.
        part = out_tsv.with_name(f".{out_tsv.name}.part")
        try:
            with open(part, "w") as fh:
                proc = subprocess.run(
                    cmd, stdout=fh, stderr=subprocess.PIPE, text=True, check=False
                )
            _raise_if_failed(proc, cmd)
            part.replace(out_tsv)
        finally:
            # Gone after the rename; otherwise this run's partial stdout -- a
            # non-zero exit, or FIMO never started (ENOEXEC) or interrupted.
            part.unlink(missing_ok=True)
        return out_tsv

    workdir = out_tsv.parent / f".{out_tsv.stem}_fimo_oc"
    produced = workdir / "fimo.tsv"
    # The work dir outlives the run, so an earlier run's fimo.tsv is still in
    # it. Removed first, the postcondition below can only pass on a table THIS
    # run wrote.
    produced.unlink(missing_ok=True)
    cmd = [
        fimo_exe,
        "--oc",
        str(workdir),
        "--thresh",
        str(thresh),
        "--max-stored-scores",
        str(max_stored_scores),
        str(motifs),
        str(fasta),
    ]
    proc = subprocess.run(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=False
    )
    _raise_if_failed(proc, cmd)
    if not produced.is_file():
        raise FimoError(
            f"fimo exited 0 but wrote no {produced}\n  command: {' '.join(cmd)}"
        )
    with open(produced) as src, open(out_tsv, "w") as dst:
        for line in src:
            if line.startswith("#") or not line.strip():
                continue  # FIMO's trailing provenance comments and blank line
            dst.write(line)
    return out_tsv


def _stop(procs: list[tuple[subprocess.Popen, IO[str], IO[str], Path]]) -> None:
    """Kill, reap and close every chunk launched so far."""
    for p, fh, err, _ in procs:
        p.kill()  # a no-op for a child already reaped
        p.wait()
        fh.close()
        err.close()


def _dir_entry(p: Path) -> Path:
    """The directory entry `p` names: its parent resolved, its own name kept.

    Two paths with the same entry are one file to `unlink`; a symlink and its
    target are two entries.
    """
    return Path(os.path.realpath(p.parent)) / p.name


def _raise_if_failed(proc: subprocess.CompletedProcess, cmd: list[str]) -> None:
    if proc.returncode != 0:
        raise FimoError(
            f"fimo exited {proc.returncode}\n"
            f"  command: {' '.join(cmd)}\n"
            f"  stderr: {(proc.stderr or '').strip()[-2000:]}"
        )


def merge_fimo_tsvs(parts: list[Path], merged: str | os.PathLike) -> Path:
    """Concatenate FIMO TSVs, keeping exactly one header.

    See the module docstring: the header is taken from the first part that HAS
    one, and a leading header line is stripped from every part -- not from
    "every part except the first", which is what breaks when part 0 is empty.
    """
    merged = Path(merged)
    header: str | None = None
    body: list[str] = []
    for p in parts:
        with open(p) as fh:
            lines = fh.readlines()
        if not lines:
            continue  # an empty chunk contributes nothing, INCLUDING no header
        first = lines[0]
        # FIMO's --text header begins with the motif_id column name.
        if first.startswith("motif_id") or first.startswith("#"):
            if header is None:
                header = first
            body.extend(lines[1:])
        else:
            body.extend(lines)
    with open(merged, "w") as out:
        if header is not None:
            out.write(header)
        out.writelines(body)
    return merged


def run_fimo_parallel(
    fasta: str | os.PathLike,
    motifs: str | os.PathLike,
    outdir: str | os.PathLike,
    *,
    n_chunks: int = 4,
    thresh: str | float = "1e-4",
    meme_bin: str | os.PathLike | None = None,
) -> Path:
    """Scan `fasta` with `fimo --text` over `n_chunks` processes; return the merged TSV.

    The merged file carries FIMO's `q-value` column with every cell empty -- see
    `NO_QVALUES_IN_TEXT_MODE`. A warning is raised on every call, not only noted
    here, because an empty column parses as NaN and looks like data.

    A scan that raises leaves no `fimo.tsv` in `outdir`, not even an earlier
    run's.
    """
    warnings.warn(NO_QVALUES_IN_TEXT_MODE, UserWarning, stacklevel=2)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    merged = outdir / "fimo.tsv"
    merged.unlink(missing_ok=True)  # an earlier run's table is not this run's
    chunks = split_fasta(fasta, outdir, n_chunks)

    fimo_exe = str(find_tool("fimo", meme_bin))
    procs: list[tuple[subprocess.Popen, IO[str], IO[str], Path]] = []
    try:
        for i, ch in enumerate(chunks):
            o = outdir / f"fimo_{i}.txt"

            # launched concurrently and each child writes to its own stdout for
            # as long as it runs, so the file must stay open past the end of
            # this iteration. It is closed in the collection loop below, after
            # wait() -- or in the handler, if anything raises first.
            fh = open(o, "w")  # noqa: SIM115
            # Not a pipe: FIMO writes ~70 bytes of stderr per motif as it scans,
            # and a pipe is drained only when the loop below reaches its chunk,
            # so past ~900 motifs a chunk blocks mid-scan until every chunk
            # before it has finished. An unnamed file never fills.
            err = tempfile.TemporaryFile("w+")  # noqa: SIM115
            try:
                p = subprocess.Popen(
                    [fimo_exe, "--text", "--thresh", str(thresh), str(motifs), str(ch)],
                    stdout=fh,
                    stderr=err,
                )
            except BaseException:
                fh.close()
                err.close()
                raise
            procs.append((p, fh, err, o))

        failures = []
        outs: list[Path] = []
        for p, fh, err, o in procs:
            p.wait()
            fh.close()
            if p.returncode != 0:
                # Collect every failure before raising. The source raised on the
                # first, leaving the remaining children running and unwaited.
                err.seek(0)
                failures.append(
                    f"{o.name} (rc={p.returncode}): {err.read().strip()[-400:]}"
                )
            else:
                outs.append(o)
            err.close()
    except BaseException:
        # A launch that raised (EMFILE once n_chunks meets the open-file limit)
        # or an interrupted wait: every chunk already started would otherwise
        # keep scanning, unwaited, into a file nothing reads.
        _stop(procs)
        raise
    if failures:
        raise FimoError("FIMO chunk(s) failed:\n  " + "\n  ".join(failures))

    return merge_fimo_tsvs(outs, merged)


def build_feature_matrix(
    fimo_tsv: str | os.PathLike, gene_ids: list, motif_ids: list
) -> np.ndarray:
    """(n_genes, n_motifs) matrix of the MAX FIMO score per pair; 0 where no hit.

    Rows and columns follow `gene_ids` / `motif_ids` exactly, so the caller's
    label vectors stay aligned; an id listed twice has its scores in both
    places. A gene or motif absent from the scan is an all-zero row/column
    rather than a missing one -- dropping it would silently shift every
    downstream index. A scan with no hits at all is an empty file
    (FIMO writes no header then) and gives the all-zero matrix.

    Note that 0 means "no hit at the scan threshold", not "score zero". FIMO
    scores can legitimately be negative, so a real weak hit is DISTINGUISHABLE
    from an absent one only if you scanned at a permissive threshold. This is
    the source's convention and it is fine for the sparse-regression use it was
    written for; it is worth knowing before feeding the matrix to something that
    treats 0 as a magnitude.
    """
    gene_ids, motif_ids = list(gene_ids), list(motif_ids)
    # id -> EVERY position it holds: a repeated id is the same gene or motif in
    # each row/column it labels, so each copy carries its scores.
    idx = _positions(gene_ids)
    mdx = _positions(motif_ids)
    X = np.zeros((len(gene_ids), len(motif_ids)))

    try:
        df = pd.read_csv(fimo_tsv, sep="\t", usecols=_MATRIX_COLUMNS)
    except pd.errors.EmptyDataError:
        # FIMO writes NOTHING, not even its header, for a scan with no hits:
        # `--text` prints no line, and `--oc` writes a fimo.tsv of comments
        # only, which run_fimo strips (5.5.9). An empty file IS the no-hit table.
        return X
    _restore_na_like_ids(df, fimo_tsv)
    df = df[df["sequence_name"].isin(idx) & df["motif_id"].isin(mdx)]
    if df.empty:
        return X
    grp = df.groupby(["sequence_name", "motif_id"], sort=False)["score"].max()
    for (g, m), s in grp.items():
        X[np.ix_(idx[g], mdx[m])] = s
    return X


_MATRIX_COLUMNS = ["motif_id", "sequence_name", "score"]


def _restore_na_like_ids(df: pd.DataFrame, fimo_tsv: str | os.PathLike) -> None:
    """Put back the id cells read_csv turned into NaN, as the text FIMO wrote.

    By default read_csv reads the NAMES "NA", "None", "null", "nan", ... as
    missing, which matches no id and drops every hit on that sequence or motif.
    FIMO never leaves these columns empty, so a NaN there was a name. Only those
    cells are replaced: every other cell keeps the type read_csv inferred, so how
    integer-looking ids match is unchanged (an open owner decision).
    """
    raw = None
    for col in ("motif_id", "sequence_name"):
        lost = df[col].isna()
        if not lost.any():
            continue
        if raw is None:
            raw = pd.read_csv(
                fimo_tsv,
                sep="\t",
                usecols=_MATRIX_COLUMNS,
                dtype=str,
                keep_default_na=False,
            )
        df[col] = df[col].astype(object).where(~lost, raw[col])


def _positions(ids: list) -> dict:
    out: dict = {}
    for i, k in enumerate(ids):
        out.setdefault(k, []).append(i)
    return out
