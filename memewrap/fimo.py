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

import contextlib
import heapq
import math
import os
import queue
import re
import shlex
import subprocess
import threading
import warnings
from bisect import bisect_left
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack
from itertools import chain
from operator import itemgetter
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

from ._table import csv_options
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

    The bytes are FIMO's to judge, not this reader's: a name in Latin-1 is a
    FASTA FIMO scans, so a byte that is not UTF-8 is carried through
    (surrogateescape) and written back unchanged by `split_fasta`. A leading
    UTF-8 byte-order mark (a Windows "UTF-8 with BOM" file) is dropped, or the
    first line reads as `\ufeff>s1`, not a header, and that record is lost.
    """
    records: list[tuple[str, str]] = []
    header: str | None = None
    seq: list[str] = []
    with open(path, encoding="utf-8-sig", errors="surrogateescape") as fh:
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
    return _write_chunks(_records_to_split(fasta, n_chunks), outdir, n_chunks)


def _records_to_split(fasta: str | os.PathLike, n_chunks: int) -> list[tuple[str, str]]:
    if n_chunks < 1:
        raise ValueError(f"n_chunks must be >= 1, got {n_chunks}")
    records = _read_fasta_records(Path(fasta))
    if not records:
        raise ValueError(f"no FASTA records in {fasta}")
    return records


def _write_chunks(
    records: list[tuple[str, str]], outdir: str | os.PathLike, n_chunks: int
) -> list[Path]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i in range(min(n_chunks, len(records))):
        part = records[i::n_chunks]
        p = outdir / f"chunk_{i}.fa"
        with open(p, "w", encoding="utf-8", errors="surrogateescape") as fh:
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
    over the whole run, in a work directory beside `out_tsv` (`.<stem>_fimo_oc`
    for a `.tsv`, `.<name>.fimo_oc` otherwise); `fimo.tsv` from that run is
    copied to `out_tsv` byte for byte, less FIMO's provenance trailer (the
    blank line and `#` comment lines that end the file). FIMO keeps at most
    `max_stored_scores` hits in this mode and drops the weakest beyond it --
    raise the number, or tighten `thresh`, for very large scans.

    `text=True` uses `fimo --text`: streaming, no cap, no HTML/XML/GFF side
    outputs -- and NO q-values (see `NO_QVALUES_IN_TEXT_MODE`). Until 0.2.0 this
    was the only mode, and its empty q-value column was indistinguishable from
    data.

    A run that raises leaves nothing at `out_tsv`: a table from an earlier run
    there is removed before anything else is checked, and the new one is
    written only after FIMO exits 0. So an `out_tsv` that names `fasta` or
    `motifs` is refused with ValueError before anything is removed.

    A `thresh` FIMO would read as 0 (not a positive number) and a
    `max_stored_scores` below 1 (which FIMO ignores) are refused with
    ValueError before FIMO starts.
    """
    fasta, motifs, out_tsv = Path(fasta), Path(motifs), Path(out_tsv)
    # out_tsv is unlinked below, so an out_tsv naming an input's directory entry
    # -- arguments swapped, or the same entry through a symlinked directory --
    # would delete that input. (A symlink TO an input is a different entry:
    # unlinking it leaves the input whole.)
    for role, src in (("fasta", fasta), ("motifs", motifs)):
        if _dir_entry(out_tsv) == _dir_entry(src):
            raise ValueError(
                f"out_tsv {out_tsv} is the {role} input; run_fimo would delete it"
            )
    # out_tsv is where the caller reads hits. An earlier run's table left there,
    # or a failed run's partial stdout, reads as this run's result -- an empty
    # file as "no hits" (FIMO's real no-hit table is empty too). Removed before
    # any check below can raise, so no raise leaves the earlier table there.
    # (A parent that is missing, or not a directory, holds no table: the mkdir
    # below creates the one, and refuses the other naming it.)
    with contextlib.suppress(FileNotFoundError, NotADirectoryError):
        out_tsv.unlink()
    thresh = _thresh_arg(thresh)
    if max_stored_scores < 1:
        # FIMO 5.5.9 ignores 0 or a negative ("the maximum size of the heap
        # cannot be decreased") and keeps its default heap: no cap at all.
        raise ValueError(f"max_stored_scores must be >= 1, got {max_stored_scores}")
    if not fasta.is_file():
        raise FileNotFoundError(f"FASTA does not exist: {fasta}")
    if not motifs.is_file():
        raise FileNotFoundError(f"motif file does not exist: {motifs}")
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    fimo_exe = str(find_tool("fimo", meme_bin))
    inputs = [_positional(motifs), _positional(fasta)]

    if text:
        cmd = [fimo_exe, "--text", "--thresh", thresh, *inputs]
        # Streamed beside out_tsv and renamed into place only after a zero exit.
        part = out_tsv.with_name(f".{out_tsv.name}.part")
        try:
            # A fixed name in a directory others may write to: whatever is at
            # it -- a killed run's partial file, or a symlink planted to have
            # FIMO's output overwrite its target -- is removed, and the file
            # created anew ("x" is O_EXCL, which does not follow a symlink).
            part.unlink(missing_ok=True)
            with open(part, "x") as fh:
                proc = subprocess.run(
                    cmd, stdout=fh, stderr=subprocess.PIPE, check=False, **_STDERR
                )
            _raise_if_failed(proc, cmd)
            part.replace(out_tsv)
        finally:
            # Gone after the rename; otherwise this run's partial stdout -- a
            # non-zero exit, or FIMO never started (ENOEXEC) or interrupted.
            part.unlink(missing_ok=True)
        return out_tsv

    workdir = _oc_workdir(out_tsv)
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
        thresh,
        "--max-stored-scores",
        str(max_stored_scores),
        *inputs,
    ]
    proc = subprocess.run(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False, **_STDERR
    )
    _raise_if_failed(proc, cmd)
    if not produced.is_file():
        msg = f"fimo exited 0 but wrote no {produced}\n  command: {shlex.join(cmd)}"
        if stderr := _stderr_tail(proc):
            # The only account of why FIMO wrote nothing, if it gave one.
            msg += f"\n  stderr: {stderr}"
        raise FimoError(msg)
    # FIMO copies sequence and motif names, and the paths in its trailer, byte
    # for byte, so fimo.tsv need not be UTF-8: surrogateescape carries every
    # byte through unchanged, and newline="" every line ending.
    try:
        with (
            open(produced, **_RAW_TEXT) as src,
            open(out_tsv, "w", **_RAW_TEXT) as dst,
        ):
            _copy_without_trailer(src, dst)
    except BaseException:
        # A copy that stopped part-way (a full disk, Ctrl-C) left a well-formed
        # table with hits missing, which reads as this scan's result.
        out_tsv.unlink(missing_ok=True)
        raise
    return out_tsv


# subprocess.run's stderr as text that cannot fail to decode. FIMO quotes an
# offending input byte (a Latin-1 FASTA) verbatim; a strict decode raised
# UnicodeDecodeError in place of the scan's result or FIMO's own complaint.
_STDERR = {"encoding": "utf-8", "errors": "backslashreplace"}
_RAW_TEXT = {"encoding": "utf-8", "errors": "surrogateescape", "newline": ""}


def _thresh_arg(thresh: str | float) -> str:
    """`thresh` as FIMO's `--thresh` argument; ValueError if FIMO would read 0.

    FIMO parses it with C's atof, which reads a typo ("le-4" for 1e-4), any
    other non-number, 0, a negative or NaN as 0, then exits 0 having reported
    nothing -- the "no motif occurs anywhere" answer from a configuration slip.
    Python's float() also accepts "_" and non-ASCII digits, where atof stops.
    """
    s = str(thresh)
    try:
        value = float(s) if s.isascii() and "_" not in s else math.nan
    except ValueError:
        value = math.nan
    if not value > 0:  # not `value <= 0`: NaN fails both
        raise ValueError(f"thresh must be a positive number, got {thresh!r}")
    return s


def _positional(path: Path) -> str:
    """`path` as FIMO's positional argument. FIMO has no `--`, so a relative path
    starting with "-" would be parsed as options; `./` makes it a file name."""
    s = str(path)
    return f"./{s}" if s.startswith("-") else s


def _oc_workdir(out_tsv: Path) -> Path:
    """FIMO's `--oc` directory for `out_tsv`, kept beside it between runs.

    One per out_tsv NAME: two scans into one directory that shared it would
    each copy out whichever fimo.tsv FIMO wrote last. A `.tsv` keeps the
    `.<stem>_fimo_oc` it has always had; any other name gets
    `.<name>.fimo_oc`, which cannot equal one of those (they end `_fimo_oc`).
    """
    if out_tsv.suffix == ".tsv":
        return out_tsv.with_name(f".{out_tsv.stem}_fimo_oc")
    return out_tsv.with_name(f".{out_tsv.name}.fimo_oc")


def _copy_without_trailer(src: IO[str], dst: IO[str]) -> None:
    """Copy fimo.tsv's table -- its header and hit rows -- to `dst`.

    The comments around the table go: FIMO's provenance trailer after it (a
    blank line, then `#` lines, to the end of the file), and any `#` or blank
    line before it (FIMO 5.5.9 writes only the trailer when nothing passes).
    A `#` line inside the table is a hit row: a motif named `#1` starts its
    rows with `#`. So lines from a blank line on are held back, and written
    only if a line that is neither blank nor `#` follows them.
    """
    held: list[str] = []
    started = False  # a line of the table has been written
    for line in src:
        if not line.strip() or (line.startswith("#") and (held or not started)):
            if started:
                held.append(line)
            continue
        for kept in held:
            dst.write(kept)
        held.clear()
        started = True
        dst.write(line)


def _stop(
    procs: list[tuple[subprocess.Popen, IO[str], Path]],
    drains: list[threading.Thread],
) -> None:
    """Kill, reap and close every chunk launched so far."""
    for p, _, _ in procs:
        p.kill()  # a no-op for a child already reaped
    for t in drains:
        t.join()  # its communicate() returns once the killed child's pipe closes
    for p, fh, _ in procs:
        p.wait()
        err = getattr(p, "stderr", None)
        if err is not None:
            err.close()  # left open when no drain ran (a launch raised)
        fh.close()


def _dir_entry(p: Path) -> Path:
    """The directory entry `p` names: its parent resolved, its own name kept.

    Two paths with the same entry are one file to `unlink`; a symlink and its
    target are two entries.
    """
    return Path(os.path.realpath(p.parent)) / p.name


def _stderr_tail(proc: subprocess.CompletedProcess) -> str:
    return (proc.stderr or "").strip()[-2000:]


def _raise_if_failed(proc: subprocess.CompletedProcess, cmd: list[str]) -> None:
    if proc.returncode != 0:
        raise FimoError(
            f"fimo exited {proc.returncode}\n"
            f"  command: {shlex.join(cmd)}\n"
            f"  stderr: {_stderr_tail(proc)}"
        )


def merge_fimo_tsvs(parts: list[Path], merged: str | os.PathLike) -> Path:
    """Concatenate FIMO TSVs, keeping exactly one header.

    See the module docstring: the header is taken from the first part that HAS
    one, and a leading header line is stripped from every part -- not from
    "every part except the first", which is what breaks when part 0 is empty.

    Rows are streamed, one line at a time: `fimo --text` has no hit cap, so the
    merged table is unbounded. Every part is held open until the merge ends.
    Bytes that are not UTF-8 (a Latin-1 sequence name) are copied unchanged.

    A merge that raises once it has started writing leaves nothing at `merged`.
    """
    return _merge(parts, merged, None)


def _merge(
    parts: list[Path],
    merged: str | os.PathLike,
    keys: list[Callable[[str], tuple[int, int]]] | None,
) -> Path:
    """`merge_fimo_tsvs`; with `keys` (one per part), rows are merged in key
    order instead of part order -- each part's rows already being in it."""
    merged = Path(merged)
    header: str | None = None
    bodies: list[tuple[int, Iterable[str]]] = []
    with ExitStack() as stack:
        for k, p in enumerate(parts):
            fh = stack.enter_context(
                open(p, encoding="utf-8", errors="surrogateescape")
            )
            lines = iter(fh)
            first = next(lines, None)
            if first is None:
                continue  # an empty chunk contributes nothing, INCLUDING no header
            # FIMO's --text header begins with the motif_id column name.
            if first.startswith("motif_id") or first.startswith("#"):
                if header is None:
                    header = first
                body: Iterable[str] = lines
            else:
                body = chain([first], lines)
            bodies.append((k, body))
        if keys is None:
            rows: Iterator[str] = chain.from_iterable(b for _, b in bodies)
        else:
            keyed = (_keyed(keys[k], b) for k, b in bodies)
            rows = (line for _, line in heapq.merge(*keyed, key=itemgetter(0)))
        # Opened outside the `try`: an open that fails has not touched a table
        # already at `merged`, so there is nothing of this merge's to remove.
        out = open(merged, "w", encoding="utf-8", errors="surrogateescape")  # noqa: SIM115
        try:
            with out:  # closed inside the `try`: the last rows are flushed here
                if header is not None:
                    out.write(header)
                out.writelines(rows)
        except BaseException:
            # A merge that stopped part-way (a full disk, Ctrl-C) left a
            # well-formed table with hits missing, or only the header, which
            # reads as "no hits".
            merged.unlink(missing_ok=True)
            raise
    return merged


def _keyed(
    key: Callable[[str], tuple[int, int]], lines: Iterable[str]
) -> Iterator[tuple[tuple[int, int], str]]:
    for line in lines:
        yield key(line), line


# FIMO names a motif by the first word of its `MOTIF` line and a sequence by
# the first word of its FASTA header; both split on ASCII whitespace.
_MOTIF_LINE = re.compile(r"MOTIF[ \t]+([^ \t\r\n\v\f]+)")


def _first_word(header: str) -> str:
    words = header.encode("utf-8", "surrogateescape").split(None, 1)
    return words[0].decode("utf-8", "surrogateescape") if words else ""


def _motif_order(motifs: Path) -> dict[str, int]:
    """Each motif ID's position in the motif file: the order FIMO scans them."""
    order: dict[str, int] = {}
    with open(motifs, encoding="utf-8", errors="surrogateescape") as fh:
        for line in fh:
            m = _MOTIF_LINE.match(line)
            if m:
                order.setdefault(m.group(1), len(order))
    return order


def _scan_order(
    motif_order: dict[str, int], names: list[str], chunk: int, n_chunks: int
) -> Callable[[str], tuple[int, int]]:
    """Sort key placing a row of chunk `chunk` where one `fimo --text` over the
    whole FASTA would print it: by motif (motif-file order), then by record.

    FIMO prints motif by motif, each over the records in input order, so a
    chunk's rows are already in this order; the key only has to recover the
    record's input index. The chunk's j-th record is input record
    `chunk + j * n_chunks` (round-robin), and j is found from the row's
    sequence name, searched forward from the previous row's record within one
    motif. A motif the file does not name (not MEME text format) sorts after
    every named one; nothing is dropped, only the order is then by record.
    """
    where: dict[str, list[int]] = {}
    for j, name in enumerate(names):
        where.setdefault(name, []).append(j)
    unknown = len(motif_order)
    state: list = [None, 0]  # the motif being read, the record reached in it

    def key(line: str) -> tuple[int, int]:
        cols = line.split("\t", 3)
        motif, name = cols[0], cols[2] if len(cols) > 2 else ""
        if motif != state[0]:
            state[0], state[1] = motif, 0
        js = where.get(name, ())
        at = bisect_left(js, state[1])
        if at < len(js):
            state[1] = js[at]
        return motif_order.get(motif, unknown), chunk + state[1] * n_chunks

    return key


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

    The merged rows are in the order one `fimo --text` over the whole FASTA
    prints them (motif by motif, records in input order), whatever `n_chunks`
    is: it is a speed knob, not part of the result.

    A `thresh` FIMO would read as 0, a missing motif file and a missing `fimo`
    are refused before the FASTA is split or any FIMO is launched.
    """
    warnings.warn(NO_QVALUES_IN_TEXT_MODE, UserWarning, stacklevel=2)
    outdir, motifs = Path(outdir), Path(motifs)
    outdir.mkdir(parents=True, exist_ok=True)
    merged = outdir / "fimo.tsv"
    merged.unlink(missing_ok=True)  # an earlier run's table is not this run's
    thresh = _thresh_arg(thresh)
    if not motifs.is_file():
        raise FileNotFoundError(f"motif file does not exist: {motifs}")
    records = _records_to_split(fasta, n_chunks)
    # Looked up before the chunks are written: a missing fimo costs no copy of
    # the FASTA on disk.
    fimo_exe = str(find_tool("fimo", meme_bin))
    chunks = _write_chunks(records, outdir, n_chunks)
    order = _motif_order(motifs)
    keys = []
    for i in range(len(chunks)):
        names = [_first_word(h) for h, _ in records[i::n_chunks]]
        keys.append(_scan_order(order, names, i, n_chunks))

    procs: list[tuple[subprocess.Popen, IO[str], Path]] = []
    cmds: list[list[str]] = []
    drains: list[threading.Thread] = []
    try:
        for i, ch in enumerate(chunks):
            o = outdir / f"fimo_{i}.txt"

            # launched concurrently and each child writes to its own stdout for
            # as long as it runs, so the file must stay open past the end of
            # this iteration. It is closed in the collection loop below, after
            # the child is reaped -- or in the handler, if anything raises first.
            fh = open(o, "w")  # noqa: SIM115
            cmd = [fimo_exe, "--text", "--thresh", thresh, str(motifs), str(ch)]
            try:
                # Bytes, decoded below: FIMO's stderr echoes input bytes, which
                # need not be UTF-8 ("Warning: \xe9 is not a valid character"),
                # and a strict decode raised from inside communicate() for a
                # scan FIMO accepted.
                p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.PIPE, text=False)
            except BaseException:
                fh.close()
                raise
            procs.append((p, fh, o))
            cmds.append(cmd)

        # Every chunk's stderr pipe is drained at once, one thread per chunk.
        # FIMO writes ~70 bytes of stderr per motif AS IT SCANS, so drained one
        # chunk at a time, a pipe fills past ~900 motifs and its chunk blocks
        # mid-scan until every chunk before it has finished. An exception a
        # drain caught (Ctrl-C included) is re-raised here, in the caller.
        errs: list[bytes | None] = [None] * len(procs)
        done: queue.SimpleQueue = queue.SimpleQueue()

        def drain(k: int, p: subprocess.Popen) -> None:
            try:
                done.put((k, p.communicate()[1]))
            except BaseException as e:  # handed to the caller below
                done.put((k, e))

        drains = [
            threading.Thread(target=drain, args=(k, p), daemon=True)
            for k, (p, _, _) in enumerate(procs)
        ]
        for t in drains:
            t.start()
        for _ in drains:
            # As they finish, so the first exception is raised at once rather
            # than after every other chunk has run to the end.
            k, got = done.get()
            if isinstance(got, BaseException):
                raise got
            errs[k] = got

        failures = []
        outs: list[Path] = []
        for (p, fh, o), err, cmd in zip(procs, errs, cmds, strict=True):
            fh.close()
            if p.returncode != 0:
                # Collect every failure before raising. The source raised on the
                # first, leaving the remaining children running and unwaited.
                # The command names the chunk's input, so it can be re-run.
                stderr = (err or b"").decode("utf-8", "backslashreplace")
                failures.append(
                    f"{o.name} (rc={p.returncode}): {stderr.strip()[-400:]}\n"
                    f"    command: {shlex.join(cmd)}"
                )
            else:
                outs.append(o)
    except BaseException:
        # A launch that raised (EMFILE once n_chunks meets the open-file limit)
        # or an interrupted wait: every chunk already started would otherwise
        # keep scanning, unwaited, into a file nothing reads.
        _stop(procs, drains)
        raise
    if failures:
        raise FimoError("FIMO chunk(s) failed:\n  " + "\n  ".join(failures))

    return _merge(outs, merged, keys)


def build_feature_matrix(
    fimo_tsv: str | os.PathLike, gene_ids: list, motif_ids: list
) -> np.ndarray:
    """(n_genes, n_motifs) matrix of the MAX FIMO score per pair; 0 where no hit.

    Rows and columns follow `gene_ids` / `motif_ids` exactly, so the caller's
    label vectors stay aligned; an id listed twice has its scores in both
    places. A gene or motif absent from the scan is an all-zero row/column
    rather than a missing one -- dropping it would silently shift every
    downstream index. IDs are compared as text, `str(id)` against the name FIMO
    printed, so `4609` and `"4609"` both find a sequence named `4609`, and
    `"0012"` is not `12`. A scan with no hits at all is an empty file
    (FIMO writes no header then) and gives the all-zero matrix.

    Note that 0 means "no hit at the scan threshold", not "score zero". FIMO
    scores can legitimately be negative, so a real weak hit is DISTINGUISHABLE
    from an absent one only if you scanned at a permissive threshold. This is
    the source's convention and it is fine for the sparse-regression use it was
    written for; it is worth knowing before feeding the matrix to something that
    treats 0 as a magnitude.
    """
    # A bare string is one ID, not one per character (as `verify_tools` reads
    # a bare tool name): list("g1") is the genes "g" and "1".
    gene_ids, motif_ids = (
        [ids] if isinstance(ids, str) else list(ids) for ids in (gene_ids, motif_ids)
    )
    # IDs are matched as text: FIMO's columns are the FASTA and MOTIF names as
    # written, and a caller's IDs may be numbers read from a label file. Each id
    # maps to EVERY position it holds: a repeated id is the same gene or motif
    # in each row/column it labels, so each copy carries its scores.
    idx = _positions([str(g) for g in gene_ids])
    mdx = _positions([str(m) for m in motif_ids])
    X = np.zeros((len(gene_ids), len(motif_ids)))

    cols = ["motif_id", "sequence_name", "score"]
    try:
        # Read directly, not through read_meme_table: a scan's table can be
        # millions of rows, and its `#` provenance lines (if the caller passes
        # FIMO's own fimo.tsv) match no gene and are filtered out below.
        df = pd.read_csv(
            fimo_tsv,
            usecols=cols,
            **csv_options(cols, frozenset({"motif_id", "sequence_name"})),
        )
    except pd.errors.EmptyDataError:
        # FIMO writes NOTHING, not even its header, for a scan with no hits:
        # `--text` prints no line, and `--oc` writes a fimo.tsv of comments
        # only, which run_fimo strips (5.5.9). An empty file IS the no-hit table.
        return X
    df = df[df["sequence_name"].isin(idx) & df["motif_id"].isin(mdx)]
    if df.empty:
        return X
    grp = df.groupby(["sequence_name", "motif_id"], sort=False)["score"].max()
    for (g, m), s in grp.items():
        X[np.ix_(idx[g], mdx[m])] = s
    return X


def _positions(ids: list) -> dict:
    out: dict = {}
    for i, k in enumerate(ids):
        out.setdefault(k, []).append(i)
    return out
