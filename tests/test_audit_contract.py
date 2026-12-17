"""Contract audit: each public entry point's documented signature, argv, return
shape and validation, against what it actually accepts and returns.

Every MEME binary is replaced at the subprocess boundary (`subprocess.run`, or
`subprocess.Popen` for `run_fimo_parallel`); the stubs that `find_tool`
resolves exit 97 if anything ever runs them for real. The replies replay MEME
5.5.9 output captured in the sibling test modules. Nothing here touches the
network.

Tests marked `xfail(strict=True)` reproduce a defect in the current code. Each
one holds a positive control that passes today, then the assertion the
documented contract calls for; strict means fixing the defect turns the test
red until the marker is removed, at which point it is the regression test.
"""

from __future__ import annotations

import inspect
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import completed

import memewrap
from memewrap import (
    AME_SHUFFLE,
    AmeError,
    FimoError,
    MemeToolNotFound,
    SeaError,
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
    verify_tools,
)
from memewrap import ame as ame_mod
from memewrap import fimo as fimo_mod
from memewrap import motifdb as motifdb_mod
from memewrap import sea as sea_mod
from memewrap import streme as streme_mod
from memewrap import tomtom as tomtom_mod
from memewrap import tools as tools_mod
from memewrap.ame import AME_DTYPES
from memewrap.fimo import NO_QVALUES_IN_TEXT_MODE
from memewrap.sea import SEA_DTYPES

TOOLS = ("streme", "tomtom", "fimo", "sea", "ame")

# --- MEME 5.5.9 output, as captured in test_sea / test_ame / test_tomtom /
# test_fimo --------------------------------------------------------------------

SEA_TSV = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
    "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16\t"
    "1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23\n"
    "2\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t12\t6.67\t24\t13.33\t0.52\t-1e-06\t"
    "9.89e-1\t-0.01\t1.98e0\t0.68\t9.89e-1\t-0.01\n"
    "\n"
    "# SEA (Simple Enrichment Analysis): Version 5.5.9 compiled on May 27 2026 at 12:41:20\n"
    "# sea --text --p p.fa --n c.fa --m db.meme\n"
)
AME_TSV = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
    "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t4.37e-97\t8.08e-95\t1.62e-94\t"
    "185\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
    "2\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t1.00e0\t1.00e0\t2.00e0\t"
    "1\t200\t200\t200\t224\t0\t0.00\t1\t0.50\n"
    "\n"
    "# AME (Analysis of Motif Enrichment): Version 5.5.9 compiled on May 27 2026 at 12:40:54\n"
    "# ame --text --control c.fa p.fa db.meme\n"
)
TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)
TT_TRAILER = (
    "\n# Tomtom (Motif Comparison Tool): Version 5.5.9 compiled on May 27 2026\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/tomtom-output-format.html.\n"
)
FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
FIMO_TRAILER = (
    "\n# FIMO (Find Individual Motif Occurrences): Version 5.5.9\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/fimo-output-format.html.\n"
)


def _tt_row(q: str, t: str, q_value: float) -> str:
    return f"{q}\t{t}\t0\t1e-06\t1e-04\t{q_value}\t8\tTGTCTCTC\tTGTCTCTC\t+\n"


def _fimo_row(motif: str, seq: str, score: float) -> str:
    return f"{motif}\talt\t{seq}\t1\t8\t+\t{score}\t1e-05\t0.01\tTGTCTCTC\n"


# --- the subprocess boundary --------------------------------------------------


class FakeRun:
    """`subprocess.run` replacement: records argv, replays `reply(cmd)`.

    `reply` returns (stdout, stderr, returncode) and may write files the way
    the binary would. When the wrapper hands `stdout=` an open file (run_fimo
    --text), the reply's stdout is written into it, as the child would.
    """

    def __init__(self) -> None:
        self.argvs: list[list[str]] = []
        self.reply = lambda cmd: ("", "", 0)

    def __call__(self, cmd, **kwargs):
        self.argvs.append(list(cmd))
        out, err, rc = self.reply(cmd)
        sink = kwargs.get("stdout")
        if hasattr(sink, "write"):
            sink.write(out)
            out = None
        return completed(cmd, rc, out, err, kwargs)


@pytest.fixture
def meme_bin(tmp_path, monkeypatch) -> Path:
    """A MEME_BIN holding an executable stub per tool; PATH holds nothing."""
    d = tmp_path / "meme_bin"
    d.mkdir()
    for t in TOOLS:
        exe = d / t
        exe.write_text(f"#!/bin/sh\necho 'audit stub {t}: not patched' >&2\nexit 97\n")
        exe.chmod(0o755)
    empty = tmp_path / "empty_path"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.delenv("MEME_BIN", raising=False)
    return d


@pytest.fixture
def fake_run(monkeypatch) -> FakeRun:
    fake = FakeRun()
    monkeypatch.setattr(subprocess, "run", fake)
    return fake


def _file(path: Path, text: str = ">s1\nACGTACGTACGT\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _oc_dir(cmd: list[str], flag: str) -> Path:
    return Path(cmd[cmd.index(flag) + 1])


# ==============================================================================
# Package surface
# ==============================================================================

# Which module defines each name the package exports.
OWNERS = {
    tools_mod: [
        "MemeToolNotFound",
        "DEFAULT_TOOLS",
        "ENRICHMENT_TOOLS",
        "find_tool",
        "verify_tools",
        "require_tools",
    ],
    streme_mod: ["StremeError", "run_streme"],
    fimo_mod: ["FimoError", "run_fimo", "run_fimo_parallel", "build_feature_matrix"],
    sea_mod: ["SeaError", "run_sea", "read_sea"],
    ame_mod: ["AmeError", "AME_SHUFFLE", "run_ame", "read_ame"],
    motifdb_mod: ["MotifDb", "verify_meme_db"],
    tomtom_mod: ["TomtomError", "run_tomtom", "read_tomtom", "match_count"],
}


def test_every_exported_name_resolves_to_its_defining_modules_object():
    exported = [n for n in memewrap.__all__ if n != "__version__"]
    owned = [n for names in OWNERS.values() for n in names]
    assert sorted(exported) == sorted(owned)
    assert len(exported) == len(set(exported)) == 25
    for mod, names in OWNERS.items():
        for n in names:
            assert getattr(memewrap, n) is getattr(mod, n), (mod.__name__, n)
    assert memewrap.__version__ == "0.3.0"
    # Negative: a name that is not exported is not reachable from the package.
    assert not hasattr(memewrap, "merge_fimo_tsvs")


@pytest.mark.xfail(
    strict=True,
    reason="memewrap.tomtom.__all__ omits read_tomtom, which the package exports "
    "from that module, so `from memewrap.tomtom import *` does not provide it",
)
def test_each_modules_all_lists_every_name_the_package_exports_from_it():
    # Positive control: every other module's __all__ covers what the package
    # re-exports from it. tomtom is last in OWNERS, so these all run first.
    for mod, names in OWNERS.items():
        if mod is tomtom_mod:
            continue
        assert set(names) <= set(mod.__all__), mod.__name__
    star: dict = {}
    exec("from memewrap.tomtom import *", star)
    assert "run_tomtom" in star and "match_count" in star
    assert "read_tomtom" in star


def test_the_READMEs_documented_calls_bind_to_the_public_signatures():
    sig = inspect.signature
    sig(run_streme).bind(
        "primary.fa", "control.fa", "out/streme", nmotifs=5, minw=6, maxw=12
    )
    sig(match_count).bind("streme.txt", "jaspar_plants.meme", q_thresh=0.05)
    sig(run_fimo_parallel).bind(
        "promoters.fa", "jaspar_plants.meme", "out/fimo", n_chunks=8
    )
    sig(build_feature_matrix).bind("fimo.tsv", ["g1"], ["m1"])
    sig(run_fimo).bind(
        "promoters.fa", "jaspar_plants.meme", "out/fimo.tsv", thresh="1e-4"
    )
    sig(run_sea).bind("primary.fa", "jaspar_plants.meme", "out/sea", control="c.fa")
    sig(run_ame).bind("p.fa", "jaspar_plants.meme", "out/ame", control=AME_SHUFFLE)
    # Negatives: the options are keyword-only, and AME's control has no default.
    with pytest.raises(TypeError, match="too many positional arguments"):
        sig(run_streme).bind("p.fa", "c.fa", "out", 8)
    with pytest.raises(
        TypeError, match="missing a required keyword-only argument: 'control'"
    ):
        sig(run_ame).bind("p.fa", "db.meme", "out")
    control = sig(run_ame).parameters["control"]
    assert control.kind is inspect.Parameter.KEYWORD_ONLY
    assert control.default is inspect.Parameter.empty


# ==============================================================================
# tools
# ==============================================================================


def test_find_verify_require_return_the_documented_shapes(meme_bin):
    found = find_tool("streme", meme_bin)
    assert found == meme_bin / "streme" and isinstance(found, Path)
    assert verify_tools(("streme", "nope"), meme_bin) == {
        "streme": meme_bin / "streme",
        "nope": None,
    }
    assert require_tools(("fimo", "tomtom"), meme_bin) == {
        "fimo": meme_bin / "fimo",
        "tomtom": meme_bin / "tomtom",
    }
    with pytest.raises(MemeToolNotFound) as e:
        require_tools(("streme", "nope", "nada"), meme_bin)
    assert str(e.value) == (
        f"missing MEME-suite tools: ['nope', 'nada'] (searched {meme_bin} then PATH)"
    )


@pytest.mark.xfail(
    strict=True,
    reason="find_tool(meme_bin='') searches the current working directory "
    "(Path('') is '.'), while an empty MEME_BIN is treated as unset",
)
def test_an_empty_meme_bin_is_unset_like_an_empty_MEME_BIN(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    planted = cwd / "streme"
    planted.write_text("#!/bin/sh\nexit 97\n")
    planted.chmod(0o755)
    empty = tmp_path / "empty_path"
    empty.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setenv("MEME_BIN", "")
    # Positive control: an empty MEME_BIN is unset, so only PATH is searched.
    assert tools_mod.meme_bin_dir() is None
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("streme")
    assert str(e.value) == (
        "MEME-suite tool 'streme' not found (searched: PATH). Point at the "
        "install with the MEME_BIN environment variable or the meme_bin= "
        "argument, e.g. MEME_BIN=~/miniconda3/envs/meme-suite/bin"
    )
    # The same empty value passed as the argument resolves the planted ./streme.
    assert tools_mod.meme_bin_dir("") is None
    with pytest.raises(MemeToolNotFound):
        find_tool("streme", meme_bin="")


# ==============================================================================
# STREME
# ==============================================================================


def _streme_writes_txt(cmd):
    (_oc_dir(cmd, "--oc") / "streme.txt").write_text("MEME version 5.5.9\n")
    return ("", "", 0)


def test_run_streme_sends_the_documented_argv_and_returns_streme_txt(
    tmp_path, meme_bin, fake_run
):
    p, c = _file(tmp_path / "p.fa"), _file(tmp_path / "c.fa")
    out = tmp_path / "out"
    fake_run.reply = _streme_writes_txt
    exe = str(meme_bin / "streme")
    base = [exe, "--p", str(p), "--n", str(c), "--oc", str(out)]

    assert run_streme(p, c, out, meme_bin=meme_bin) == out / "streme.txt"
    assert run_streme(
        p, c, out, nmotifs=3, order=1, minw=5, maxw=9, extra=["--seed", "7"],
        meme_bin=meme_bin,
    ) == out / "streme.txt"  # fmt: skip
    assert run_streme(
        p, c, out, thresh=0.01, dna=False, meme_bin=meme_bin
    ) == out / "streme.txt"  # fmt: skip
    assert fake_run.argvs == [
        [*base, "--minw", "8", "--maxw", "15", "--dna"],
        [*base, "--minw", "5", "--maxw", "9", "--dna", "--order", "1",
         "--nmotifs", "3", "--seed", "7"],
        [*base, "--minw", "8", "--maxw", "15", "--thresh", "0.01"],
    ]  # fmt: skip

    # Negative: exit 0 with no streme.txt is an error, not a path.
    fake_run.reply = lambda cmd: ("", "", 0)
    with pytest.raises(streme_mod.StremeError, match=r"^streme exited 0 but wrote no"):
        run_streme(p, c, out, meme_bin=meme_bin)
    assert not (out / "streme.txt").exists()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (
            {"nmotifs": 3, "thresh": 0.05},
            "nmotifs and thresh are mutually exclusive: STREME's --nmotifs "
            "overrides --thresh when > 0, so passing both makes thresh inert "
            "and the run stops at a fixed count regardless of significance. "
            "Pass one.",
        ),
        ({"nmotifs": 0}, "nmotifs must be positive, got 0"),
        ({"minw": 2}, "minw must be >= 3 (STREME's floor), got 2"),
        ({"minw": 9, "maxw": 8}, "maxw (8) is below minw (9)"),
    ],
)
def test_run_streme_refuses_bad_arguments_before_touching_outdir(
    tmp_path, meme_bin, fake_run, kwargs, message
):
    p, c = _file(tmp_path / "p.fa"), _file(tmp_path / "c.fa")
    out = tmp_path / "out"
    with pytest.raises(ValueError) as e:
        run_streme(p, c, out, meme_bin=meme_bin, **kwargs)
    assert str(e.value) == message
    assert not out.exists() and fake_run.argvs == []
    # Positive control: the boundary values on the legal side launch STREME.
    fake_run.reply = _streme_writes_txt
    assert run_streme(p, c, out, nmotifs=1, minw=3, maxw=3, meme_bin=meme_bin) == (
        out / "streme.txt"
    )


# ==============================================================================
# TOMTOM
# ==============================================================================


def _tomtom_writes(table: str):
    def reply(cmd):
        (_oc_dir(cmd, "-oc") / "tomtom.tsv").write_text(table)
        return ("", "", 0)

    return reply


def test_run_tomtom_argv_for_one_target_and_for_a_list(tmp_path, meme_bin, fake_run):
    q, t1, t2 = (_file(tmp_path / n, "MEME version 4\n") for n in ("q", "t1", "t2"))
    out = tmp_path / "tt"
    fake_run.reply = _tomtom_writes(TT_HEADER)
    exe = str(meme_bin / "tomtom")

    assert run_tomtom(q, str(t1), out, meme_bin=meme_bin) == out / "tomtom.tsv"
    assert run_tomtom(
        q, [t1, t2], out, thresh=0.1, dist="pearson", min_overlap=5, no_ssc=True,
        meme_bin=meme_bin,
    ) == out / "tomtom.tsv"  # fmt: skip
    assert fake_run.argvs == [
        [exe, "-oc", str(out), "-thresh", "0.5", "-dist", "ed", "-min-overlap",
         "4", str(q), str(t1)],
        [exe, "-oc", str(out), "-no-ssc", "-thresh", "0.1", "-dist", "pearson",
         "-min-overlap", "5", str(q), str(t1), str(t2)],
    ]  # fmt: skip

    with pytest.raises(ValueError) as e:
        run_tomtom(q, [], out, meme_bin=meme_bin)
    assert str(e.value) == "no target motif files given"
    assert len(fake_run.argvs) == 2


@pytest.mark.xfail(
    strict=True,
    reason="run_tomtom raises FileNotFoundError / MemeToolNotFound before it "
    "removes <outdir>/tomtom.tsv, so the earlier run's table survives a run that "
    "raised, against its docstring",
)
@pytest.mark.parametrize("cause", ["missing target", "missing tool"])
def test_a_tomtom_run_that_raises_before_launch_leaves_no_earlier_table(
    tmp_path, meme_bin, fake_run, cause
):
    q, t = _file(tmp_path / "q", "MEME version 4\n"), _file(tmp_path / "t", "x")
    out = tmp_path / "tt"
    earlier = TT_HEADER + _tt_row("A", "T1", 0.01)
    fake_run.reply = _tomtom_writes(earlier)
    tsv = run_tomtom(q, t, out, meme_bin=meme_bin)
    assert tsv.read_text() == earlier  # positive control: the good run's table

    if cause == "missing target":
        with pytest.raises(FileNotFoundError):
            run_tomtom(q, tmp_path / "absent.meme", out, meme_bin=meme_bin)
    else:
        with pytest.raises(MemeToolNotFound):
            run_tomtom(q, t, out, meme_bin=tmp_path / "empty_path")
    assert len(fake_run.argvs) == 1
    assert not tsv.exists(), f"earlier table survived: {tsv.read_text()!r}"


def test_match_count_counts_distinct_queries_strictly_below_q_thresh(
    tmp_path, meme_bin, fake_run
):
    q = _file(tmp_path / "run" / "streme.txt", "MEME version 5\n")
    t = _file(tmp_path / "jaspar" / "streme.txt", "MEME version 5\n")
    table = (
        TT_HEADER
        + _tt_row("A", "T1", 0.01)
        + _tt_row("A", "T2", 0.02)  # same query twice: counts once
        + _tt_row("B", "T1", 0.09)
        + _tt_row("C", "T1", 0.1)  # == q_thresh: excluded (strict <)
        + _tt_row("D", "T1", 0.5)
        + TT_TRAILER
    )
    fake_run.reply = _tomtom_writes(table)
    assert match_count(q, t, q_thresh=0.1, meme_bin=meme_bin) == 2
    assert match_count(q, t, q_thresh=0.6, meme_bin=meme_bin) == 4
    expected_oc = tmp_path / "run" / "tomtom_vs_jaspar"
    assert fake_run.argvs[0] == [
        str(meme_bin / "tomtom"), "-oc", str(expected_oc), "-no-ssc", "-thresh",
        "1.0", "-dist", "ed", "-min-overlap", "4", str(q), str(t),
    ]  # fmt: skip
    # TOMTOM wrote the complete comparison, not only what q_thresh admits.
    assert len(read_tomtom(expected_oc / "tomtom.tsv")) == 5

    fake_run.reply = _tomtom_writes(TT_HEADER + TT_TRAILER)
    assert match_count(q, t, meme_bin=meme_bin) == 0

    with pytest.raises(ValueError) as e:
        match_count(q, t, q_thresh=0.1, tomtom_thresh=0.05, meme_bin=meme_bin)
    assert str(e.value) == (
        "tomtom_thresh (0.05) is below q_thresh (0.1): TOMTOM would discard "
        "matches this function is meant to count, and the count would silently "
        "be a floor rather than the answer"
    )
    assert len(fake_run.argvs) == 3


@pytest.mark.xfail(
    strict=True,
    reason="match_count's default outdir is named from the target's PARENT "
    "directory only, so targets that share a directory (db/null_1.meme, "
    "db/null_2.meme) write into one tomtom_vs_db and overwrite each other",
)
def test_match_count_default_outdirs_differ_for_targets_in_one_directory(
    tmp_path, meme_bin, fake_run
):
    q = _file(tmp_path / "run" / "streme.txt", "MEME version 5\n")
    fake_run.reply = _tomtom_writes(TT_HEADER + _tt_row("A", "T1", 0.01))

    def oc_for(target: Path) -> Path:
        match_count(q, target, meme_bin=meme_bin)
        return _oc_dir(fake_run.argvs[-1], "-oc")

    # Positive control: the documented streme.txt case, one directory per target.
    a = oc_for(_file(tmp_path / "null_a" / "streme.txt", "MEME version 5\n"))
    b = oc_for(_file(tmp_path / "null_b" / "streme.txt", "MEME version 5\n"))
    assert (a, b) == (q.parent / "tomtom_vs_null_a", q.parent / "tomtom_vs_null_b")

    # The docstring: "repeated calls with one query and many targets do not
    # overwrite each other".
    n1 = oc_for(_file(tmp_path / "db" / "null_1.meme", "MEME version 4\n"))
    n2 = oc_for(_file(tmp_path / "db" / "null_2.meme", "MEME version 4\n"))
    assert n1 != n2, f"both targets wrote into {n1}"


def test_read_tomtom_returns_the_rows_without_the_provenance_block(tmp_path):
    p = _file(
        tmp_path / "tomtom.tsv",
        TT_HEADER + _tt_row("A", "T1", 0.01) + _tt_row("B", "T2", 0.2) + TT_TRAILER,
    )
    df = read_tomtom(p)
    assert list(df.columns) == TT_HEADER.rstrip("\n").split("\t")
    assert df["Query_ID"].tolist() == ["A", "B"]
    assert df["q-value"].tolist() == [0.01, 0.2]
    assert not df.isna().any().any()


# ==============================================================================
# FIMO
# ==============================================================================


def _fimo_oc_writes(table: str | None):
    def reply(cmd):
        if table is not None:
            oc = _oc_dir(cmd, "--oc")
            oc.mkdir(parents=True, exist_ok=True)
            (oc / "fimo.tsv").write_text(table)
        return ("", "", 0)

    return reply


def test_run_fimo_oc_and_text_argv_and_table(tmp_path, meme_bin, fake_run):
    fa, db = _file(tmp_path / "in.fa"), _file(tmp_path / "db.meme", "MEME version 4\n")
    out = tmp_path / "res" / "hits.tsv"
    rows = _fimo_row("M1", "s1", 12.5) + _fimo_row("M1", "s2", 9.0)
    exe = str(meme_bin / "fimo")

    fake_run.reply = _fimo_oc_writes(FIMO_HEADER + rows + FIMO_TRAILER)
    assert run_fimo(fa, db, out, meme_bin=meme_bin) == out
    assert out.read_text() == FIMO_HEADER + rows
    assert fake_run.argvs[-1] == [
        exe, "--oc", str(out.parent / ".hits_fimo_oc"), "--thresh", "1e-4",
        "--max-stored-scores", "100000", str(db), str(fa),
    ]  # fmt: skip

    fake_run.reply = lambda cmd: (FIMO_HEADER + rows, "", 0)
    assert run_fimo(fa, db, out, thresh=1e-3, text=True, meme_bin=meme_bin) == out
    assert out.read_text() == FIMO_HEADER + rows
    assert fake_run.argvs[-1] == [exe, "--text", "--thresh", "0.001", str(db), str(fa)]
    assert sorted(p.name for p in out.parent.iterdir()) == [".hits_fimo_oc", "hits.tsv"]

    fake_run.reply = lambda cmd: ("", "FATAL: boom\n", 1)
    with pytest.raises(FimoError) as e:
        run_fimo(fa, db, out, text=True, meme_bin=meme_bin)
    assert str(e.value) == (
        f"fimo exited 1\n  command: {exe} --text --thresh 1e-4 {db} {fa}\n"
        f"  stderr: FATAL: boom"
    )
    assert not out.exists()


@pytest.mark.xfail(
    strict=True,
    reason="run_fimo (--oc mode) never clears its .<stem>_fimo_oc workdir, so a "
    "rerun that exits 0 without writing fimo.tsv returns the EARLIER run's hits "
    "instead of raising 'fimo exited 0 but wrote no ...'",
)
def test_a_fimo_rerun_that_writes_no_table_raises_instead_of_returning_the_last(
    tmp_path, meme_bin, fake_run
):
    fa, db = _file(tmp_path / "in.fa"), _file(tmp_path / "db.meme", "MEME version 4\n")
    out = tmp_path / "hits.tsv"
    fake_run.reply = _fimo_oc_writes(FIMO_HEADER + _fimo_row("M1", "s1", 12.5))
    assert run_fimo(fa, db, out, meme_bin=meme_bin).read_text() == (
        FIMO_HEADER + _fimo_row("M1", "s1", 12.5)
    )  # positive control: a good run

    other = _file(tmp_path / "other.fa", ">z9\nTTTTTTTT\n")
    fake_run.reply = _fimo_oc_writes(None)  # exit 0, no fimo.tsv
    produced = tmp_path / ".hits_fimo_oc" / "fimo.tsv"
    with pytest.raises(
        FimoError, match=re.escape(f"fimo exited 0 but wrote no {produced}")
    ):
        returned = run_fimo(other, db, out, meme_bin=meme_bin)
        pytest.fail(f"returned {returned} holding {returned.read_text()!r}")
    assert not out.exists()


@pytest.mark.xfail(
    strict=True,
    reason="run_fimo raises FileNotFoundError / MemeToolNotFound before it "
    "removes out_tsv, so the earlier run's table survives a run that raised, "
    "against 'A run that raises leaves nothing at out_tsv'",
)
@pytest.mark.parametrize("cause", ["missing FASTA", "missing tool"])
def test_a_fimo_run_that_raises_before_launch_leaves_nothing_at_out_tsv(
    tmp_path, meme_bin, fake_run, cause
):
    fa, db = _file(tmp_path / "in.fa"), _file(tmp_path / "db.meme", "MEME version 4\n")
    out = tmp_path / "hits.tsv"
    fake_run.reply = lambda cmd: (FIMO_HEADER + _fimo_row("M1", "s1", 12.5), "", 0)
    assert run_fimo(fa, db, out, text=True, meme_bin=meme_bin) == out
    assert out.read_text() == FIMO_HEADER + _fimo_row("M1", "s1", 12.5)

    if cause == "missing FASTA":
        with pytest.raises(FileNotFoundError):
            run_fimo(tmp_path / "absent.fa", db, out, text=True, meme_bin=meme_bin)
    else:
        with pytest.raises(MemeToolNotFound):
            run_fimo(fa, db, out, text=True, meme_bin=tmp_path / "empty_path")
    assert len(fake_run.argvs) == 1
    assert not out.exists(), f"earlier table survived: {out.read_text()!r}"


class FakePopen:
    """`subprocess.Popen` for run_fimo_parallel: writes each chunk's canned
    `fimo --text` stdout into the file handle the wrapper passes."""

    def __init__(self, replies: dict[str, tuple[str, str, int]]) -> None:
        self.replies = replies  # chunk file name -> (stdout, stderr, rc)
        self.argvs: list[list[str]] = []

    def __call__(self, argv, stdout, stderr, text):
        self.argvs.append(list(argv))
        out, err, rc = self.replies[Path(argv[-1]).name]
        stdout.write(out)
        stdout.flush()
        proc = type("P", (), {})()
        proc.returncode = rc
        proc.communicate = lambda: (None, err)
        return proc


def test_run_fimo_parallel_warns_merges_and_returns_fimo_tsv(
    tmp_path, meme_bin, monkeypatch
):
    fa = _file(tmp_path / "in.fa", "".join(f">s{i}\nACGTACGT\n" for i in range(3)))
    db = _file(tmp_path / "db.meme", "MEME version 4\n")
    out = tmp_path / "par"
    row1, row2 = _fimo_row("M1", "s1", 12.5), _fimo_row("M1", "s2", 3.0)
    fake = FakePopen(
        {
            "chunk_0.fa": ("", "", 0),  # empty chunk 0: no header at all
            "chunk_1.fa": (FIMO_HEADER + row1, "", 0),
            "chunk_2.fa": (FIMO_HEADER + row2, "", 0),
        }
    )
    monkeypatch.setattr(subprocess, "Popen", fake)
    with pytest.warns(UserWarning) as rec:
        merged = run_fimo_parallel(
            fa, db, out, n_chunks=3, thresh=1e-3, meme_bin=meme_bin
        )
    assert [str(w.message) for w in rec] == [NO_QVALUES_IN_TEXT_MODE]
    assert merged == out / "fimo.tsv"
    assert merged.read_text() == FIMO_HEADER + row1 + row2
    exe = str(meme_bin / "fimo")
    assert fake.argvs == [
        [exe, "--text", "--thresh", "0.001", str(db), str(out / f"chunk_{i}.fa")]
        for i in range(3)
    ]

    fake.replies["chunk_2.fa"] = ("", "FATAL: bad motif\n", 1)
    with pytest.warns(UserWarning), pytest.raises(FimoError) as e:
        run_fimo_parallel(fa, db, out, n_chunks=3, meme_bin=meme_bin)
    assert (
        str(e.value) == "FIMO chunk(s) failed:\n  fimo_2.txt (rc=1): FATAL: bad motif"
    )
    assert not merged.exists()


def test_build_feature_matrix_shape_order_and_max(tmp_path):
    tsv = _file(
        tmp_path / "f.tsv",
        FIMO_HEADER
        + _fimo_row("M1", "s1", 5.0)
        + _fimo_row("M1", "s1", 7.5)  # max wins
        + _fimo_row("M2", "s2", -1.5)  # negative scores are kept
        + _fimo_row("M9", "s1", 99.0)  # motif not asked for: ignored
        + _fimo_row("M1", "sX", 99.0),  # gene not asked for: ignored
    )
    X = build_feature_matrix(tsv, ["s1", "s2", "s3"], ["M2", "M1"])
    assert X.dtype == np.float64
    np.testing.assert_array_equal(X, [[0.0, 7.5], [-1.5, 0.0], [0.0, 0.0]])
    # FIMO's no-hit table is an empty file: the all-zero matrix, same shape.
    empty = _file(tmp_path / "none.tsv", "")
    np.testing.assert_array_equal(
        build_feature_matrix(empty, ["a", "b"], ["m", "n", "o"]), np.zeros((2, 3))
    )


# Was a strict xfail here; main's 098aff8 / c158c5d fixed it (pandas inferred
# all-numeric sequence names as int64, so string gene_ids matched none and the
# matrix was silently all-zero). Kept as a contract test: seen to fail on b9a83d8.
def test_build_feature_matrix_keeps_numeric_looking_ids_as_strings(tmp_path):
    # Positive control: the same scores under alphanumeric names land.
    named = _file(
        tmp_path / "named.tsv",
        FIMO_HEADER + _fimo_row("M1", "g814630", 12.5) + _fimo_row("M1", "g007", 9.0),
    )
    np.testing.assert_array_equal(
        build_feature_matrix(named, ["g814630", "g007"], ["M1"]), [[12.5], [9.0]]
    )
    # FASTA headers are strings; with every name numeric-looking, none matches.
    numeric = _file(
        tmp_path / "numeric.tsv",
        FIMO_HEADER + _fimo_row("M1", "814630", 12.5) + _fimo_row("M1", "007", 9.0),
    )
    np.testing.assert_array_equal(
        build_feature_matrix(numeric, ["814630", "007"], ["M1"]), [[12.5], [9.0]]
    )


# ==============================================================================
# SEA
# ==============================================================================


def test_run_sea_argv_for_every_option_and_the_table_it_returns(
    tmp_path, meme_bin, fake_run
):
    p, c = _file(tmp_path / "p.fa"), _file(tmp_path / "c.fa")
    m1 = _file(tmp_path / "a.meme", "MEME version 4\n")
    m2 = _file(tmp_path / "b.meme", "MEME version 4\n")
    out = tmp_path / "sea"
    fake_run.reply = lambda cmd: (SEA_TSV, "", 0)
    exe = str(meme_bin / "sea")

    tsv = run_sea(
        p, [m1, m2], out, control=c, thresh=0.05, threshold_on="qvalue", order=2,
        seed=3, extra=["--align", "center"], meme_bin=meme_bin,
    )  # fmt: skip
    assert tsv == out / "sea.tsv" and tsv.read_text() == SEA_TSV
    assert fake_run.argvs[-1] == [
        exe, "--text", "--p", str(p), "--n", str(c), "--m", str(m1), "--m",
        str(m2), "--thresh", "0.05", "--qvalue", "--order", "2", "--seed", "3",
        "--align", "center",
    ]  # fmt: skip

    def oc_reply(cmd):
        (_oc_dir(cmd, "--oc") / "sea.tsv").write_text(SEA_TSV)
        return ("", "", 0)

    fake_run.reply = oc_reply
    assert run_sea(p, m1, out, text=False, meme_bin=meme_bin) == out / "sea.tsv"
    assert fake_run.argvs[-1] == [exe, "--oc", str(out), "--p", str(p), "--m", str(m1)]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (
            {"threshold_on": "fdr"},
            "threshold_on must be one of ['evalue', 'pvalue', 'qvalue'], got 'fdr'",
        ),
        ({"thresh": 0}, "thresh must be positive, got 0"),
        (
            {"thresh": 2, "threshold_on": "pvalue"},
            "thresh must be in (0, 1] when threshold_on='pvalue', got 2; only an "
            "E-value threshold may exceed 1",
        ),
        ({"motifs": []}, "no motif files given"),
    ],
)
def test_run_sea_refuses_bad_arguments_without_launching(
    tmp_path, meme_bin, fake_run, kwargs, message
):
    p = _file(tmp_path / "p.fa")
    m = _file(tmp_path / "a.meme", "MEME version 4\n")
    args = {"motifs": m, **kwargs}
    motifs = args.pop("motifs")
    with pytest.raises(ValueError) as e:
        run_sea(p, motifs, tmp_path / "sea", meme_bin=meme_bin, **args)
    assert str(e.value) == message
    assert fake_run.argvs == []
    # Positive control: an E-value threshold above 1 is legal.
    fake_run.reply = lambda cmd: (SEA_TSV, "", 0)
    assert run_sea(p, m, tmp_path / "sea", thresh=2, meme_bin=meme_bin).is_file()


# The documented typing, written out rather than read from SEA_DTYPES, so a
# change to that constant is a change this test sees: counts are integers,
# identifiers strings, everything statistical float64.
SEA_EXPECTED_DTYPES = {
    **dict.fromkeys(("RANK", "TP", "FP"), "int64"),
    **dict.fromkeys(("DB", "ID", "ALT_ID", "CONSENSUS"), "string"),
    **dict.fromkeys(
        ("TP%", "FP%", "ENR_RATIO", "SCORE_THR", "PVALUE", "LOG_PVALUE", "EVALUE",
         "LOG_EVALUE", "QVALUE", "LOG_QVALUE"),
        "float64",
    ),
}  # fmt: skip


def test_read_sea_types_every_declared_column_even_when_empty(tmp_path):
    assert SEA_DTYPES == SEA_EXPECTED_DTYPES
    full = read_sea(_file(tmp_path / "sea.tsv", SEA_TSV))
    assert {c: str(t) for c, t in full.dtypes.items()} == SEA_EXPECTED_DTYPES
    assert list(full.columns) == SEA_TSV.split("\n")[0].split("\t")
    assert full["ID"].tolist() == ["PLANTED1", "DECOY1"]
    assert full["QVALUE"].tolist() == [2.16e-76, 0.989]
    header_only = read_sea(_file(tmp_path / "h.tsv", SEA_TSV.split("\n")[0] + "\n"))
    assert len(header_only) == 0
    assert {c: str(t) for c, t in header_only.dtypes.items()} == SEA_EXPECTED_DTYPES
    with pytest.raises(ValueError, match=r"is not a SEA results table: missing"):
        read_sea(_file(tmp_path / "ame.tsv", AME_TSV))


# ==============================================================================
# AME
# ==============================================================================


def test_run_ame_argv_for_each_kind_of_control(tmp_path, meme_bin, fake_run):
    s, c = _file(tmp_path / "s.fa"), _file(tmp_path / "c.fa")
    m = _file(tmp_path / "a.meme", "MEME version 4\n")
    out = tmp_path / "ame"
    fake_run.reply = lambda cmd: (AME_TSV, "", 0)
    exe = str(meme_bin / "ame")

    for control in (c, AME_SHUFFLE, None):
        tsv = run_ame(s, m, out, control=control, meme_bin=meme_bin)
        assert tsv == out / "ame.tsv" and tsv.read_text() == AME_TSV
    run_ame(
        s, [m], out, control=c, method="fisher", scoring="max",
        evalue_report_threshold=5.0, seed=1, extra=["--verbose", "1"],
        meme_bin=meme_bin,
    )  # fmt: skip
    assert fake_run.argvs == [
        [exe, "--text", "--control", str(c), str(s), str(m)],
        [exe, "--text", "--control", "--shuffle--", str(s), str(m)],
        [exe, "--text", str(s), str(m)],
        [exe, "--text", "--control", str(c), "--method", "fisher", "--scoring",
         "max", "--evalue-report-threshold", "5.0", "--seed", "1", "--verbose",
         "1", str(s), str(m)],
    ]  # fmt: skip

    with pytest.raises(
        TypeError, match=r"missing 1 required keyword-only argument: 'control'"
    ):
        run_ame(s, m, out, meme_bin=meme_bin)  # type: ignore[call-arg]
    with pytest.raises(FileNotFoundError) as e:
        run_ame(s, m, out, control=tmp_path / "absent.fa", meme_bin=meme_bin)
    assert str(e.value) == f"control FASTA does not exist: {tmp_path / 'absent.fa'}"
    assert len(fake_run.argvs) == 4


def test_read_ame_types_the_shared_and_the_method_columns(tmp_path):
    df = read_ame(_file(tmp_path / "ame.tsv", AME_TSV))
    assert {c: str(t) for c, t in df.dtypes.items()} == {
        **dict.fromkeys(("rank", "tests", "pos", "neg", "TP", "FP"), "int64"),
        **dict.fromkeys(
            ("motif_DB", "motif_ID", "motif_alt_ID", "consensus"), "string"
        ),
        **dict.fromkeys(("p-value", "adj_p-value", "E-value", "%TP", "%FP"), "float64"),
        # Not declared anywhere: kept as pandas infers it.
        **dict.fromkeys(("FASTA_max", "PWM_min"), "int64"),
    }
    assert {
        **dict.fromkeys(("rank", "tests"), "int64"),
        **dict.fromkeys(
            ("motif_DB", "motif_ID", "motif_alt_ID", "consensus"), "string"
        ),
        **dict.fromkeys(("p-value", "adj_p-value", "E-value"), "float64"),
    } == AME_DTYPES
    assert df["motif_ID"].tolist() == ["PLANTED1", "DECOY1"]
    assert df["p-value"].tolist() == [4.37e-97, 1.0]
    with pytest.raises(ValueError, match=r"is not a AME results table: missing"):
        read_ame(_file(tmp_path / "sea.tsv", SEA_TSV))


# Was a strict xfail here; main's 2950673 fixed it (run_ame wrote AME's stdout
# to ame.tsv before checking it was a table, so an exit-0 run that raised
# AmeError left that stdout behind). Kept as a contract test: seen to fail on
# b9a83d8.
def test_an_ame_run_that_raises_on_its_stdout_leaves_no_ame_tsv(
    tmp_path, meme_bin, fake_run
):
    s = _file(tmp_path / "s.fa")
    m = _file(tmp_path / "a.meme", "MEME version 4\n")
    # A header behind a blank line: not a table to the wrapper's check, but
    # still one to pandas.
    not_a_table = "\n" + AME_TSV

    # Positive control: SEA, given the same kind of stdout, raises and leaves
    # no sea.tsv.
    fake_run.reply = lambda cmd: ("\n" + SEA_TSV, "", 0)
    with pytest.raises(SeaError, match=r"^sea exited 0 but produced no results table"):
        run_sea(s, m, tmp_path / "sea", meme_bin=meme_bin)
    assert not (tmp_path / "sea" / "sea.tsv").exists()
    # ...and a good AME run returns its table.
    out = tmp_path / "ame"
    fake_run.reply = lambda cmd: (AME_TSV, "", 0)
    assert run_ame(s, m, out, control=None, meme_bin=meme_bin).read_text() == AME_TSV

    fake_run.reply = lambda cmd: (not_a_table, "", 0)
    with pytest.raises(AmeError, match=r"^ame exited 0 but produced no results table"):
        run_ame(s, m, out, control=None, meme_bin=meme_bin)
    left = out / "ame.tsv"
    assert not left.exists(), (
        f"ame.tsv left behind; read_ame reads {len(read_ame(left))} rows from it"
    )
