"""TOMTOM: compare discovered motifs against a reference set.

Not wrapped by `gimmemotifs` (which ships its own motif-similarity code) nor by
`pymemesuite`. The count form below -- "how many of my query motifs match
anything in this target set" -- is the shape a permutation test needs, because
it collapses a whole comparison to one integer that can be recomputed against
each null set.

## The output directory collision

The source's comment records a bug already fixed once:

    # unique out dir per (query, target) so the observed comparison's match
    # detail is not overwritten by subsequent null comparisons

TOMTOM writes to a directory, not a file. A permutation test runs one observed
comparison and then N null comparisons with the SAME query, so a naming scheme
keyed on the query alone has every null overwrite the observed run's detail.
The count returned is still correct -- it is read before the next call -- so
nothing fails; you simply find the wrong `tomtom.tsv` on disk afterwards when
you go to inspect which motifs matched. The default here derives the directory
from both query and target.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import shlex
import subprocess
from pathlib import Path

import pandas as pd

from ._table import csv_options
from .tools import find_tool

__all__ = ["TomtomError", "run_tomtom", "read_tomtom", "match_count"]

# Motif IDs, copied from the MOTIF lines of the query and target files.
_TOMTOM_TEXT_COLUMNS = frozenset({"Query_ID", "Target_ID"})

# The file name STREME gives every run's motifs; it says nothing about which
# run, so match_count's default outdir names such a target by its directory.
_GENERIC_TARGET_NAME = "streme.txt"


class TomtomError(RuntimeError):
    """TOMTOM exited non-zero. Carries its stderr."""


def run_tomtom(
    query: str | os.PathLike,
    targets: str | os.PathLike | list,
    outdir: str | os.PathLike,
    *,
    thresh: float = 0.5,
    dist: str = "ed",
    min_overlap: int = 4,
    no_ssc: bool = False,
    meme_bin: str | os.PathLike | None = None,
) -> Path:
    """Run TOMTOM; return the path to tomtom.tsv.

    Args:
        query: MEME-format motif file to search WITH.
        targets: one path or a list of paths to search AGAINST.
        outdir: output directory (`-oc`).
        thresh: TOMTOM's own reporting threshold (q-value unless `-evalue`).
        dist: column comparison function (`ed`, `pearson`, `sandelin`, ...).
        min_overlap: minimum overlapping columns for a comparison.
        no_ssc: pass `-no-ssc` (disable small-sample correction).

    A run that raises leaves no tomtom.tsv in `outdir`: one from an earlier run
    there is removed before anything else is checked, and one this run's TOMTOM
    wrote is removed if it then fails. TOMTOM's other outputs (tomtom.html,
    tomtom.xml) are left as they are.
    """
    outdir = Path(outdir)
    tsv = outdir / "tomtom.tsv"
    # First, before any check can raise: a failed run leaves -oc as it found
    # it, so an earlier run's table would outlive this run -- read as this
    # run's matches, and answering the wrote-no-table check below for a run
    # that wrote none. An `outdir` that is not a directory holds no table; the
    # mkdir below reports it, after the input checks, as before.
    with contextlib.suppress(FileNotFoundError, NotADirectoryError):
        tsv.unlink()

    query = Path(query)
    if not query.is_file():
        raise FileNotFoundError(f"query motif file does not exist: {query}")
    target_list = [
        Path(t)
        for t in ([targets] if isinstance(targets, (str, os.PathLike)) else targets)
    ]
    if not target_list:
        raise ValueError("no target motif files given")
    for t in target_list:
        if not t.is_file():
            raise FileNotFoundError(f"target motif file does not exist: {t}")

    outdir.mkdir(parents=True, exist_ok=True)

    cmd = [str(find_tool("tomtom", meme_bin)), "-oc", str(outdir)]
    if no_ssc:
        cmd.append("-no-ssc")
    cmd += [
        "-thresh",
        str(thresh),
        "-dist",
        dist,
        "-min-overlap",
        str(min_overlap),
        _positional(query),
        *[_positional(t) for t in target_list],
    ]

    try:
        # TOMTOM quotes the motif file paths in its diagnostics byte for byte,
        # and they need not be UTF-8. A strict decode raised UnicodeDecodeError
        # from inside subprocess.run, losing TOMTOM's complaint;
        # backslashreplace spells such a byte out (`\xe9`), as in run_streme.
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="backslashreplace",
            check=False,
        )
        stderr = proc.stderr.strip()[-2000:]
        if proc.returncode != 0:
            raise TomtomError(
                f"tomtom exited {proc.returncode}\n"
                f"  command: {shlex.join(cmd)}\n"
                f"  stderr: {stderr}"
            )
    except BaseException:
        # TOMTOM writes tomtom.tsv before its HTML; a run that fails (or is
        # interrupted) after the table must not leave it to be read as a result.
        tsv.unlink(missing_ok=True)
        raise

    if not tsv.is_file():
        # Exit 0 and no table: stderr is the only account of why.
        raise TomtomError(
            f"tomtom exited 0 but wrote no tomtom.tsv in {outdir}\n"
            f"  command: {shlex.join(cmd)}\n"
            f"  stderr: {stderr}"
        )
    return tsv


def _positional(path: Path) -> str:
    """`path` as a TOMTOM positional argument. TOMTOM has no `--`, so a relative
    path starting with "-" would be parsed as an option (a target named
    `-evalue` turns -thresh into an E-value threshold); `./` makes it a file."""
    s = str(path)
    return f"./{s}" if s.startswith("-") else s


def read_tomtom(tsv: str | os.PathLike) -> pd.DataFrame:
    """Read a tomtom.tsv into a DataFrame, without its trailing comment block.

    TOMTOM appends free-text provenance after the data, separated by a blank
    line -- verified against real 5.5.9 output, which ends:

        PLANTED1\\tPLANTED1\\t0\\t3.05e-05\\t...\\t+\\n
        \\n
        # Tomtom (Motif Comparison Tool): Version 5.5.9 ...
        # The format of this file is described at ...

    The hash lines are dropped by line and the blank separator with them: the
    table is the lines that hold a tab (the header and every row hold nine, the
    separator and trailer none). Selecting by tab rather than by a leading `#`
    keeps a row whose motif ID starts with `#` -- TOMTOM accepts `MOTIF #1` and
    writes "#1" -- which `memewrap._table.read_meme_table` drops. `Query_ID` and
    `Target_ID` are read as the text TOMTOM printed: a motif named `1`, `NA`,
    `MA#1` or `#1` keeps that name (see `memewrap._table` for what pandas'
    defaults made of each). The source additionally called
    `dropna(subset=["Query_ID"])` to clear a phantom NaN row; mutation testing
    showed that removing it changes nothing on real output, so it is not carried
    over. `test_the_trailing_comment_block_is_dropped` still asserts the
    phantom row is absent -- the behaviour is what matters, and pandas' handling
    of it is a dependency detail that could change.
    """
    # UTF-8 with surrogateescape, not the locale codec: TOMTOM copies motif IDs
    # and, in the trailer, the -oc directory and motif file paths byte for
    # byte, and they need not be UTF-8. A byte that does not decode survives as
    # a stand-in character instead of raising UnicodeDecodeError.
    with open(tsv, encoding="utf-8", errors="surrogateescape") as fh:
        rows = [line for line in fh if "\t" in line]
    columns = rows[0].rstrip("\r\n").split("\t") if rows else []
    return pd.read_csv(
        io.StringIO("".join(rows)), **csv_options(columns, _TOMTOM_TEXT_COLUMNS)
    )


def _default_outdir(query: Path, target: Path) -> Path:
    """The directory match_count runs one comparison in when given none.

    The names are for the reader; the code keeps comparisons apart. Names alone
    did not: shuffle_1/out/streme.txt and shuffle_2/out/streme.txt are both
    "out". It is taken over the target's path FROM the query's directory, so
    the name survives moving the two together.
    """
    # STREME always writes the generic `streme.txt`, so for that file the
    # directory alone names the run.
    parts = [target.parent.name]
    if target.name != _GENERIC_TARGET_NAME:
        parts.append(target.stem)
    tag = "_".join(p for p in parts if p) or target.stem
    path = os.path.relpath(target, query.parent)
    key = os.fsencode(query.name) + b"\0" + os.fsencode(path)
    code = hashlib.sha256(key).hexdigest()[:12]
    return query.parent / f"tomtom_{_clip(query.stem)}_vs_{_clip(tag)}_{code}"


def _clip(name: str) -> str:
    """`name` cut to 100 bytes, so two of them stay under the 255-byte limit
    filesystems put on a directory name."""
    # By character, not by byte: a cut inside one would leave a broken name, and
    # a name that is not UTF-8 is still a name.
    while len(os.fsencode(name)) > 100:
        name = name[:-1]
    return name


def match_count(
    query: str | os.PathLike,
    target: str | os.PathLike,
    *,
    q_thresh: float = 0.1,
    tomtom_thresh: float = 1.0,
    outdir: str | os.PathLike | None = None,
    meme_bin: str | os.PathLike | None = None,
) -> int:
    """Number of DISTINCT query motifs with a match at q < `q_thresh`.

    Counts query motifs, not matches: a motif matching six targets contributes
    one. That is the quantity a permutation test over target sets compares,
    since the alternative (raw match rows) scales with how large the target set
    happens to be rather than with how much of the query is explained.

    ## Why TOMTOM is run permissively and the filtering happens here

    The source passed `q_thresh` as TOMTOM's own `-thresh` AND re-filtered the
    resulting q-values in pandas at the same value. The second filter could
    therefore never remove a row -- mutation testing confirmed it: deleting it
    changed no result. Two filters at one threshold are one filter and one piece
    of code that looks like it is doing something.

    Worse, it makes `q_thresh` decide what lands on disk. A permutation test
    that later wants a stricter threshold has to re-run every comparison,
    because the detail file only ever held what the first threshold admitted.

    So TOMTOM runs at `tomtom_thresh` (permissive by default) and this function
    applies `q_thresh`. The written `tomtom.tsv` is then the complete
    comparison, re-filterable without re-running, and the pandas filter is the
    one that decides the count.

    `outdir` defaults to a directory beside the query, one per comparison, so
    no two of them overwrite each other: `tomtom_<query>_vs_<dir>_<stem>_<code>`
    for a target `<dir>/<stem>.meme`, and `tomtom_<query>_vs_<dir>_<code>` for a
    STREME `<dir>/streme.txt`. `<code>` is 12 hex digits of a hash of the
    query's file name and the target's path; repeating a comparison reuses
    its directory.
    """
    for name, value in (("q_thresh", q_thresh), ("tomtom_thresh", tomtom_thresh)):
        # NaN is the one number unequal to itself. Every comparison with it is
        # False, so it would pass the guard below and count nothing.
        if value != value:
            raise ValueError(f"{name} is NaN; a threshold must be a number")
    if tomtom_thresh < q_thresh:
        raise ValueError(
            f"tomtom_thresh ({tomtom_thresh}) is below q_thresh ({q_thresh}): "
            f"TOMTOM would discard matches this function is meant to count, and "
            f"the count would silently be a floor rather than the answer"
        )
    query, target = Path(query), Path(target)
    if outdir is None:
        outdir = _default_outdir(query, target)

    tsv = run_tomtom(
        query, target, outdir, thresh=tomtom_thresh, no_ssc=True, meme_bin=meme_bin
    )
    df = read_tomtom(tsv)
    if df.empty:
        return 0
    return int(df.loc[df["q-value"] < q_thresh, "Query_ID"].nunique())
