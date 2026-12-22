"""STREME: discriminative motif discovery, primary vs control.

## Why this wrapper exists

STREME replaced DREME as the MEME suite's discriminative discovery tool. The
Python ecosystem has not followed: `gimmemotifs` 0.18.4 ships wrappers for 22
discovery tools including `meme.py`, `memew.py` and `dreme.py` -- but no
`streme.py`. `pymemesuite` 0.1.0a4 binds FIMO and the MEME motif parsers and
does not mention STREME at all. So the deprecated predecessor is wrapped
everywhere and its successor is wrapped nowhere.

## The inert-parameter trap this refuses

Two call sites in the source repo differed, and one looked much more careful:

    # scripts/denovo_motif_discovery.py
    --order 2 --thresh 0.05 --nmotifs N --minw .. --maxw ..
    # scripts/cg_grammar_sharing.py
    --nmotifs 15

Measured against the installed STREME 5.5.9 help text, the "careful" one is
passing two flags that are already the defaults (`--order` defaults to 2 for
DNA; `--thresh` defaults to 0.05) -- so the two are behaviourally identical
apart from the width bounds. The apparent divergence was cosmetic.

The real problem is in that same help text:

    --nmotifs <nmotifs>  stop if <nmotifs> motifs have been output;
                         OVERRIDES --thresh if > 0

Passing both, as the source does, makes `--thresh` INERT. The command reads as
"significant motifs, up to N of them" and actually means "exactly N motifs,
significant or not" -- STREME will happily emit its Nth motif at p=0.9. Nothing
in the output announces which rule applied.

So `run_streme` takes them as mutually exclusive and raises. You choose a
count-based run or a significance-based run, and the flag you passed is the one
that acts.
"""

from __future__ import annotations

import math
import numbers
import os
import shlex
import subprocess
from pathlib import Path

from .tools import find_tool

__all__ = ["StremeError", "run_streme"]


class StremeError(RuntimeError):
    """STREME exited non-zero. Carries its stderr, which is where it says why."""


def _is_whole(n: object) -> bool:
    """A finite real number with no fractional part, and not a bool."""
    return (
        isinstance(n, numbers.Real)
        and not isinstance(n, bool)
        and math.isfinite(n)
        and n == int(n)
    )


def run_streme(
    primary: str | os.PathLike,
    control: str | os.PathLike,
    outdir: str | os.PathLike,
    *,
    minw: int = 8,
    maxw: int = 15,
    nmotifs: int | None = None,
    thresh: float | None = None,
    order: int | None = None,
    dna: bool = True,
    extra: list[str] | None = None,
    meme_bin: str | os.PathLike | None = None,
) -> Path:
    """Run STREME on `primary` against `control`; return the streme.txt path.

    Exactly one of `nmotifs` / `thresh` may be set -- see the module docstring;
    STREME silently ignores `thresh` when `nmotifs > 0`. Passing neither uses
    STREME's own default stopping rule (significance at 0.05).

    Args:
        primary: FASTA of sequences to find enriched motifs IN.
        control: FASTA of background sequences to discriminate AGAINST.
        outdir: output directory (`--oc`, created if absent).
        minw/maxw: motif width bounds.
        nmotifs: stop after this many motifs. Mutually exclusive with `thresh`.
        thresh: p-value significance threshold. Mutually exclusive with `nmotifs`.
        order: background Markov order. STREME's default is 2 for DNA.
        extra: additional raw flags appended verbatim, as a list of separate
            arguments.

    Raises:
        ValueError: both `nmotifs` and `thresh` given, `nmotifs` is not a
            positive whole number, or a width bound is invalid.
        TypeError: `extra` is a single string rather than a list of them.
        StremeError: STREME exited non-zero, or exited 0 without writing
            `<outdir>/streme.txt`. Either message carries the command and
            STREME's stderr.

    Once STREME is launched, a run that raises leaves no `streme.txt` in
    `outdir`, not even an earlier run's: it is removed before STREME starts.
    STREME's other outputs there (HTML, XML, TSV) are its own and are not
    touched. Arguments refused before launch, and a STREME that cannot be
    found, leave `outdir` as it was.
    """
    if nmotifs is not None and thresh is not None:
        raise ValueError(
            "nmotifs and thresh are mutually exclusive: STREME's --nmotifs "
            "overrides --thresh when > 0, so passing both makes thresh inert "
            "and the run stops at a fixed count regardless of significance. "
            "Pass one."
        )
    if nmotifs is not None:
        # STREME reads --nmotifs as a C integer prefix: "True", "0.5", "nan" and
        # "inf" all read as 0, which means "no count, stop on --thresh", so a
        # count-based run silently became a significance-based one. Send only
        # the decimal integer the caller meant.
        if not _is_whole(nmotifs):
            raise ValueError(f"nmotifs must be a whole number, got {nmotifs!r}")
        if nmotifs <= 0:
            raise ValueError(f"nmotifs must be positive, got {nmotifs}")
        nmotifs = int(nmotifs)
    # STREME's documented floor. Catching it here turns a subprocess failure
    # several seconds in into an immediate, readable error.
    if minw < 3:
        raise ValueError(f"minw must be >= 3 (STREME's floor), got {minw}")
    if maxw < minw:
        raise ValueError(f"maxw ({maxw}) is below minw ({minw})")
    if isinstance(extra, (str, bytes)) and extra:
        # list() of one string is its characters, each sent as its own argv
        # entry. An empty one adds nothing, as it always has.
        raise TypeError(
            f"extra must be a list of arguments, got a {type(extra).__name__}: "
            f"{extra!r}; pass [{extra!r}], or split it into separate items"
        )

    primary, control = Path(primary), Path(control)
    for label, p in (("primary", primary), ("control", control)):
        if not p.is_file():
            raise FileNotFoundError(f"{label} FASTA does not exist: {p}")

    # Resolved before outdir is created: a missing binary is refused before
    # launch, and such a refusal leaves outdir as it was.
    streme = find_tool("streme", meme_bin)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(streme),
        "--p",
        _arg(primary),
        "--n",
        _arg(control),
        "--oc",
        _arg(outdir),
        "--minw",
        str(minw),
        "--maxw",
        str(maxw),
    ]
    if dna:
        cmd.append("--dna")
    if order is not None:
        cmd += ["--order", str(order)]
    if nmotifs is not None:
        cmd += ["--nmotifs", str(nmotifs)]
    if thresh is not None:
        cmd += ["--thresh", str(thresh)]
    if extra:
        cmd += list(extra)

    # The postcondition below can only tell "STREME wrote streme.txt" from "a
    # streme.txt is there" if none is there to begin with. STREME 5.5.9 leaves
    # --oc untouched when it exits 0 with `--text` or `--o` in `extra`, and when
    # it rejects an option, so an earlier run's file would come back as this
    # run's result, or sit at the output path after a failure.
    out = outdir / "streme.txt"
    out.unlink(missing_ok=True)

    try:
        # STREME copies an offending input byte into its message verbatim
        # ("unknown letter '\xc2'" for a "µ" in a sequence), so its output need
        # not be UTF-8. A strict decode raised UnicodeDecodeError from inside
        # subprocess.run: the complaint was lost and the cleanup never ran.
        # backslashreplace keeps the byte visible as itself.
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="backslashreplace",
            check=False,
        )
        # The source used check=True. CalledProcessError's message is just the
        # command and the exit code -- STREME's actual complaint ("sequences too
        # short", "alphabet mismatch") sits in .stderr and never gets printed,
        # so the failure reads as unexplained. Both failure reports carry it.
        report = (
            f"  command: {shlex.join(cmd)}\n  stderr: {proc.stderr.strip()[-2000:]}"
        )
        if proc.returncode != 0:
            raise StremeError(f"streme exited {proc.returncode}\n{report}")
        if not out.is_file():
            # Exit 0 with no output file. Postcondition, not paranoia: the
            # caller's next step parses this path, and a missing file there
            # surfaces as a confusing parse error rather than "STREME produced
            # nothing". STREME's stderr is the only account of why.
            raise StremeError(
                f"streme exited 0 but wrote no {out.name} in {outdir} "
                f"(contents: {sorted(p.name for p in outdir.iterdir())})\n{report}"
            )
    except BaseException:
        # STREME opens and truncates streme.txt before it reads a sequence, so a
        # run that ends any way but success -- a non-zero exit, or Ctrl-C and
        # any other exception out of subprocess.run -- can leave a 0-byte
        # streme.txt, which reads as "no motifs found".
        out.unlink(missing_ok=True)
        raise
    return out


def _arg(path: Path) -> str:
    """`path` as one argv entry STREME reads as a file name. STREME hands its
    inputs on to `fasta-get-markov`, which parses a relative path starting with
    "-" as an option; `./` keeps it a file name."""
    s = str(path)
    return f"./{s}" if s.startswith("-") else s
