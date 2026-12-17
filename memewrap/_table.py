"""Reading the MEME suite's tab-separated tables.

MEME writes its `.tsv` tables unquoted, one row per line, and copies its
identifier columns verbatim: motif IDs from the `MOTIF` lines, sequence names
from the FASTA headers, and, in SEA's `DB` and AME's `motif_DB`, the motif
file's path as given on the command line. Any non-whitespace character is legal
in each. pandas' CSV defaults read three kinds of them as syntax, measured
against MEME 5.5.9 output:

- `comment="#"` ends a row at a `#` ANYWHERE in it, so a motif `MA#1` (or a
  motif file under `run#2/`) cut the row short: `read_sea` and `read_ame` raised
  "Integer column has NA values", and `read_tomtom` returned the row with NaN
  q-values, which `match_count` then did not count;
- a field that starts with `"` opens a quoted field running across tabs and
  newlines, merging rows;
- `NA`, `null`, `None`, `nan` and the like become missing values, and a column
  of numbers becomes a number column (`0012` -> 12), so a gene named `4609`
  no longer matched the caller's `"4609"`.

So provenance is dropped by LINE (MEME's trailer lines each start with `#`),
quoting is off, and identifier columns are text in which only an empty cell is
missing. Numeric columns treat an empty cell and C printf's spellings of NaN as
missing, which is all MEME writes there.

A row whose FIRST field begins with `#` is still indistinguishable from MEME's
provenance and is dropped, as it was before.
"""

from __future__ import annotations

import csv
import io
import os

import pandas as pd

# An empty cell, and what C's printf writes for a NaN.
_NUMERIC_NA = ["", "nan", "-nan", "NaN", "-NaN"]


def csv_options(
    columns: list[str],
    text_columns: set[str] | frozenset[str],
    dtype: dict[str, str] | None = None,
) -> dict:
    """`pd.read_csv` keywords for a MEME table with these columns.

    `text_columns` are read verbatim as `str` (unless `dtype` types them, e.g.
    as pandas "string"); an empty cell in them is still missing.
    """
    return {
        "sep": "\t",
        "quoting": csv.QUOTE_NONE,
        "keep_default_na": False,
        "na_values": {c: [""] if c in text_columns else _NUMERIC_NA for c in columns},
        "dtype": {**{c: str for c in text_columns}, **(dtype or {})},
    }


def read_meme_table(
    path: str | os.PathLike,
    text_columns: set[str] | frozenset[str],
    dtype: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Read a MEME `.tsv` table, without its `#` provenance lines.

    For the small per-motif tables (TOMTOM, SEA, AME): the file is read whole
    to drop those lines, which pandas' `comment=` cannot do without also
    cutting rows at a `#` inside a field.
    """
    with open(path) as fh:
        lines = [line for line in fh if not line.startswith("#")]
    header = next((line for line in lines if line.strip()), "")
    columns = header.rstrip("\r\n").split("\t") if header else []
    return pd.read_csv(
        io.StringIO("".join(lines)), **csv_options(columns, text_columns, dtype)
    )
