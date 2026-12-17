"""Documentation drift: what README.md, the CHANGELOG, packaging and the
docstrings SHOW, run against the code.

Every MEME binary is replaced in-process: `subprocess.run` and
`subprocess.Popen` are patched for the duration of each test that needs them,
so nothing here launches a process or touches the network. The fake binaries
on disk exit 97 if anything ever runs them, so a patch that stops binding fails
loud instead of reaching a host's real MEME install. The replies are the
output formats MEME 5.5.9 writes (header, rows, blank line, `#` provenance),
as captured in the per-module test files.

The README's two ```python blocks are not paraphrased here: they are extracted
from README.md and exec'd as written, in a directory holding the files they
name, so an edit to the README that breaks its own example fails this suite.

Tests marked `xfail(strict=True)` reproduce a defect: a documented claim the
code does not keep. Each carries `raises=` so it only counts as the expected
failure when it fails for the stated reason, and strict=True turns a fix into
a failing XPASS, so the marker is removed with the fix.
"""

from __future__ import annotations

import ast
import re
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import completed

import memewrap
from memewrap import (
    AME_SHUFFLE,
    DEFAULT_TOOLS,
    ENRICHMENT_TOOLS,
    AmeError,
    MemeToolNotFound,
    MotifDb,
    SeaError,
    build_feature_matrix,
    find_tool,
    match_count,
    read_sea,
    require_tools,
    run_ame,
    run_fimo,
    run_fimo_parallel,
    run_sea,
    run_streme,
    run_tomtom,
    verify_meme_db,
)
from memewrap.fimo import NO_QVALUES_IN_TEXT_MODE
from memewrap.sea import SEA_DTYPES

THIS_FILE = Path(__file__).resolve()
TESTS = THIS_FILE.parent
REPO = TESTS.parent


def _doc(rel: str) -> Path:
    """`rel` (a file beside the package, not in it) from the repository root.

    mutmut runs this suite from a `mutants/` copy holding only the package and
    `tests/`, so there the checkout it was copied from, one level up, is the
    root. Resolved per test, never at import: a read that raised at collection
    would abort the whole mutation run (LESSONS.md, 2026-09-24).
    """
    for root in (REPO, REPO.parent) if REPO.name == "mutants" else (REPO,):
        if (root / rel).is_file():
            return root / rel
    pytest.fail(f"{rel} not found under {REPO}")


def _readme() -> str:
    return _doc("README.md").read_text(encoding="utf-8")


# --------------------------------------------------------------------------
# MEME 5.5.9 output formats (byte layout as captured in test_tomtom/test_fimo/
# test_sea/test_ame; rows chosen per test)
# --------------------------------------------------------------------------

TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\tOverlap\t"
    "Query_consensus\tTarget_consensus\tOrientation\n"
)


def _tt_trailer(command: str) -> str:
    return (
        "\n"
        "# Tomtom (Motif Comparison Tool): Version 5.5.9 compiled on May 27 2026 at 12:41:21\n"
        "# The format of this file is described at https://meme-suite.org/meme/doc/tomtom-output-format.html.\n"
        f"# tomtom {command}\n"
    )


FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
FIMO_OC_TRAILER = (
    "\n"
    "# FIMO (Find Individual Motif Occurrences): Version 5.5.9 compiled on May 27 2026 at 12:41:17\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/fimo-output-format.html#tsv_results.\n"
    "# fimo --oc oc --thresh 1e-4 --max-stored-scores 100000 jaspar_plants.meme promoters.fa\n"
)

SEA_TSV = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
    "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16\t"
    "1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23\n"
    "2\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t12\t6.67\t24\t13.33\t0.52\t-1e-06\t"
    "9.89e-1\t-0.01\t1.98e0\t0.68\t9.89e-1\t-0.01\n"
    "\n"
    "# SEA (Simple Enrichment Analysis): Version 5.5.9 compiled on May 27 2026 at 12:41:20\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/sea-output-format.html.\n"
    "# sea --text --p p.fa --n c.fa --m db.meme\n"
)
SEA_HEADER = SEA_TSV.splitlines(keepends=True)[0]

AME_TSV = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
    "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t1.98e-208\t3.66e-206\t7.32e-206\t"
    "185\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
    "2\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t1.00e0\t1.00e0\t2.00e0\t"
    "1\t200\t200\t200\t224\t0\t0.00\t1\t0.50\n"
    "\n"
    "# AME (Analysis of Motif Enrichment): Version 5.5.9 compiled on May 27 2026 at 12:40:54\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/ame-output-format.html.\n"
    "# ame --text --control --shuffle-- p.fa db.meme\n"
)

MEME_DB = (
    "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
    "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
)


def _motif(name: str, consensus: str = "TGTCTCTC") -> str:
    rows = [
        " ".join("0.997" if b == base else "0.001" for b in "ACGT")
        for base in consensus
    ]
    return (
        f"MOTIF {name} alt_{name}\n"
        f"letter-probability matrix: alength= 4 w= {len(consensus)} "
        "nsites= 100 E= 1e-30\n" + "\n".join(rows) + "\n\n"
    )


TOOL_HINT = (
    "Point at the install with the MEME_BIN environment variable or the "
    "meme_bin= argument, e.g. MEME_BIN=~/miniconda3/envs/meme-suite/bin"
)


def _not_found(name: str, *searched: object) -> str:
    where = ", ".join(str(s) for s in searched)
    return f"MEME-suite tool {name!r} not found (searched: {where}). {TOOL_HINT}"


# --------------------------------------------------------------------------
# The fake MEME suite
# --------------------------------------------------------------------------


def _arg(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


class FakeMeme:
    """Every MEME binary, answered in-process.

    `bin_dir` holds an executable stub per tool so the REAL `find_tool`
    resolves it; the stubs exit 97 if run. `subprocess.run` / `Popen` are
    patched to `self.run` / `self.popen`, which record each argv and answer
    from `self.reply[tool](argv) -> (stdout, stderr, returncode)`. A reply may
    write files (an `--oc` directory) as its side effect, as the binary does.
    """

    def __init__(self, bin_dir: Path) -> None:
        self.bin_dir = bin_dir
        self.argvs: list[list[str]] = []
        self.reply: dict = {
            "streme": self._streme,
            "tomtom": self._tomtom,
            "fimo": self._fimo,
            "sea": lambda argv: (SEA_TSV, "", 0),
            "ame": lambda argv: (AME_TSV, "", 0),
        }
        # tomtom: target path (as passed) -> data rows it "finds"
        self.tomtom_rows: dict[str, str] = {}
        # fimo --text / --oc: sequence name -> data rows
        self.fimo_rows: dict[str, str] = {}

    def exe(self, tool: str) -> str:
        return str(self.bin_dir / tool)

    # -- replies ----------------------------------------------------------
    def _streme(self, argv):
        oc = Path(_arg(argv, "--oc"))
        (oc / "streme.txt").write_text(MEME_DB + _motif("1-TGTCTCTC"))
        return "", "", 0

    def _tomtom(self, argv):
        oc = Path(_arg(argv, "-oc"))
        oc.mkdir(parents=True, exist_ok=True)
        targets = argv[argv.index("-min-overlap") + 3 :]
        rows = "".join(self.tomtom_rows.get(t, "") for t in targets)
        (oc / "tomtom.tsv").write_text(
            TT_HEADER + rows + _tt_trailer(" ".join(argv[1:]))
        )
        return "", "", 0

    def _hits(self, fasta: str) -> str:
        names = [
            line[1:].split()[0]
            for line in Path(fasta).read_text().splitlines()
            if line.startswith(">")
        ]
        return "".join(self.fimo_rows.get(n, "") for n in names)

    def _fimo(self, argv):
        hits = self._hits(argv[-1])
        if "--text" in argv:
            # fimo --text writes NOTHING, not even its header, without a hit.
            return (FIMO_HEADER + hits if hits else ""), "", 0
        oc = Path(_arg(argv, "--oc"))
        oc.mkdir(parents=True, exist_ok=True)
        (oc / "fimo.tsv").write_text(FIMO_HEADER + hits + FIMO_OC_TRAILER)
        return "", "", 0

    # -- the patched stdlib entry points ----------------------------------
    def _answer(self, cmd):
        argv = [str(c) for c in cmd]
        self.argvs.append(argv)
        tool = Path(argv[0]).name
        assert Path(argv[0]).parent == self.bin_dir, f"not a fake binary: {argv}"
        return argv, self.reply[tool](argv)

    def run(self, cmd, **kwargs):
        argv, (out, err, rc) = self._answer(cmd)
        sink = kwargs.get("stdout")
        if kwargs.get("capture_output"):
            return completed(argv, rc, out, err, kwargs)
        if hasattr(sink, "write"):
            sink.write(out)
        err_back = err if kwargs.get("stderr") == subprocess.PIPE else None
        return completed(argv, rc, None, err_back, kwargs)

    def popen(self, cmd, **kwargs):
        _, (out, err, rc) = self._answer(cmd)
        kwargs["stdout"].write(out)
        kwargs["stdout"].flush()
        return _FakeProc(rc, err)


class _FakeProc:
    def __init__(self, returncode: int, stderr: str) -> None:
        self.returncode = returncode
        self._stderr = stderr

    def communicate(self):
        return None, self._stderr


def _make_bin(bin_dir: Path, tools) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    for t in tools:
        exe = bin_dir / t
        exe.write_text(
            f"#!/bin/sh\necho 'fake {t} ran: subprocess is not patched' >&2\nexit 97\n"
        )
        exe.chmod(0o755)
    return bin_dir


@pytest.fixture
def empty_path(tmp_path, monkeypatch) -> Path:
    """PATH and MEME_BIN as seen by find_tool: nothing from this host."""
    d = tmp_path / "empty_PATH"
    d.mkdir()
    monkeypatch.setenv("PATH", str(d))
    monkeypatch.delenv("MEME_BIN", raising=False)
    return d


@pytest.fixture
def meme(tmp_path, monkeypatch, empty_path) -> FakeMeme:
    fake = FakeMeme(_make_bin(tmp_path / "meme_bin", DEFAULT_TOOLS + ENRICHMENT_TOOLS))
    monkeypatch.setattr(subprocess, "run", fake.run)
    monkeypatch.setattr(subprocess, "Popen", fake.popen)
    return fake


def _readme_python_blocks() -> list[str]:
    return re.findall(r"^```python\n(.*?)^```$", _readme(), flags=re.M | re.S)


def _fasta(path: Path, names) -> Path:
    path.write_text("".join(f">{n}\nACGTACGTTGTCTCTCACGT\n" for n in names))
    return path


# --------------------------------------------------------------------------
# README "Use": the two code blocks, exec'd as written
# --------------------------------------------------------------------------


def test_readme_has_exactly_the_two_python_examples_this_file_runs():
    blocks = _readme_python_blocks()
    assert len(blocks) == 2, f"README python blocks changed: {len(blocks)}"
    assert blocks[0].startswith("from memewrap import run_streme, match_count,")
    assert blocks[1].startswith("from memewrap import AME_SHUFFLE, read_ame,")
    # Positive control on the extractor: every block compiles as Python.
    for b in blocks:
        compile(b, "README.md", "exec")


def _block1_inputs(tmp_path, monkeypatch, meme) -> Path:
    """The files README block 1 names, in a fresh cwd; the fake replies."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    _fasta(work / "primary.fa", ["p0", "p1"])
    _fasta(work / "control.fa", ["c0", "c1"])
    # g0 carries nothing, so chunk 0 of the parallel scan is EMPTY: the case
    # README "run_fimo_parallel no longer loses the header" calls routine.
    _fasta(work / "promoters.fa", ["g0", "g1", "g2"])
    (work / "jaspar_plants.meme").write_text(MEME_DB + _motif("MA1") + _motif("MA2"))

    # STREME's motifs vs JASPAR: 1-AAA matches two targets (counted once),
    # 2-CCC passes, 3-GGG sits AT q_thresh=0.05 and is not below it.
    meme.tomtom_rows["jaspar_plants.meme"] = (
        "1-AAA\tMA1\t0\t1e-05\t1e-04\t0.01\t8\tAAA\tAAA\t+\n"
        "1-AAA\tMA2\t0\t1e-05\t1e-04\t0.02\t8\tAAA\tAAA\t+\n"
        "2-CCC\tMA2\t0\t1e-05\t1e-04\t0.0499\t8\tCCC\tCCC\t+\n"
        "3-GGG\tMA1\t0\t1e-05\t1e-04\t0.05\t8\tGGG\tGGG\t+\n"
    )
    meme.fimo_rows = {
        "g1": "MA1\talt_MA1\tg1\t1\t8\t+\t12.5\t1e-05\t\tTGTCTCTC\n"
        "MA1\talt_MA1\tg1\t9\t16\t-\t8\t2e-05\t\tTGTCTCTC\n",
        "g2": "MA2\talt_MA2\tg2\t3\t10\t+\t-1.5\t9e-05\t\tTGTCTCTC\n",
    }
    return work


@pytest.mark.xfail(
    strict=True,
    raises=NameError,
    reason="README 'Use' block 1 calls run_fimo(...) but its import line does "
    "not import run_fimo: copied as written it raises NameError on its last line",
)
def test_readme_discovery_example_runs_as_written_without_edits(
    tmp_path, monkeypatch, meme
):
    block = _readme_python_blocks()[0]
    _block1_inputs(tmp_path, monkeypatch, meme)
    monkeypatch.setenv("MEME_BIN", str(meme.bin_dir))
    ns = {"gene_ids": ["g0", "g1", "g2"], "motif_ids": ["MA1", "MA2"]}
    # Positive control: everything up to the last statement runs (the
    # walkthrough below checks each value); the block's own import line is
    # the only thing missing.
    first_line = block.splitlines()[0]
    assert first_line == (
        "from memewrap import run_streme, match_count, run_fimo_parallel, "
        "build_feature_matrix"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        exec(compile(block, "README.md", "exec"), ns)
    assert ns["tsv"] == Path("out/fimo.tsv")


def test_readme_discovery_scan_and_qvalue_example_runs(tmp_path, monkeypatch, meme):
    """README "Use", block 1: run_streme -> match_count -> run_fimo_parallel ->
    build_feature_matrix -> run_fimo, under `export MEME_BIN=...` (README
    "Install"). Pins every argv the example sends and every value it binds.
    `run_fimo` is supplied, as the block forgets to import it (xfail above)."""
    block = _readme_python_blocks()[0]
    work = _block1_inputs(tmp_path, monkeypatch, meme)

    # Negative half, same test: before `export MEME_BIN`, the example's first
    # call fails at setup, naming where it looked (README "Install").
    with pytest.raises(MemeToolNotFound) as e:
        exec(compile(block, "README.md", "exec"), {"gene_ids": [], "motif_ids": []})
    assert str(e.value) == _not_found("streme", "PATH")

    monkeypatch.setenv("MEME_BIN", str(meme.bin_dir))
    ns = {
        "gene_ids": ["g0", "g1", "g2"],
        "motif_ids": ["MA1", "MA2"],
        "run_fimo": run_fimo,
    }
    with pytest.warns(UserWarning) as w:
        exec(compile(block, "README.md", "exec"), ns)
    # "run_fimo_parallel warns about that on every call": one call, one warning.
    assert [str(x.message) for x in w] == [NO_QVALUES_IN_TEXT_MODE]

    exe = meme.exe
    assert meme.argvs == [
        [exe("streme"), "--p", "primary.fa", "--n", "control.fa", "--oc", "out/streme",
         "--minw", "6", "--maxw", "12", "--dna", "--nmotifs", "5"],
        [exe("tomtom"), "-oc", "out/streme/tomtom_vs_jaspar_plants", "-no-ssc",
         "-thresh", "1.0", "-dist", "ed", "-min-overlap", "4",
         "out/streme/streme.txt", "jaspar_plants.meme"],
        *[[exe("fimo"), "--text", "--thresh", "1e-4", "jaspar_plants.meme",
           f"out/fimo/chunk_{i}.fa"] for i in range(3)],
        [exe("fimo"), "--oc", "out/.fimo_fimo_oc", "--thresh", "1e-4",
         "--max-stored-scores", "100000", "jaspar_plants.meme", "promoters.fa"],
    ]  # fmt: skip
    assert ns["motifs"] == Path("out/streme/streme.txt")
    assert ns["n"] == 2
    # n_chunks=8 over 3 sequences: 3 chunks, never an empty one.
    assert sorted(p.name for p in (work / "out/fimo").glob("chunk_*.fa")) == [
        "chunk_0.fa", "chunk_1.fa", "chunk_2.fa",
    ]  # fmt: skip
    np.testing.assert_array_equal(
        ns["X"], np.array([[0.0, 0.0], [12.5, 0.0], [0.0, -1.5]])
    )
    # Header taken from chunk 1 although chunk 0 wrote nothing; q-value empty.
    merged = (work / "out/fimo/fimo.tsv").read_text()
    assert merged == FIMO_HEADER + meme.fimo_rows["g1"] + meme.fimo_rows["g2"]
    assert pd.read_csv(work / "out/fimo/fimo.tsv", sep="\t")["q-value"].isna().all()
    # The last statement rebinds tsv: run_fimo's table, FIMO's comments gone.
    assert ns["tsv"] == Path("out/fimo.tsv")
    assert ns["tsv"].read_text() == (
        FIMO_HEADER + meme.fimo_rows["g1"] + meme.fimo_rows["g2"]
    )


def test_readme_enrichment_example_runs_as_written(tmp_path, monkeypatch, meme):
    """README "Use", block 2: run_sea / run_ame, read_*, and the two filters."""
    block = _readme_python_blocks()[1]
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    _fasta(work / "primary.fa", ["p0"])
    _fasta(work / "control.fa", ["c0"])
    (work / "jaspar_plants.meme").write_text(MEME_DB + _motif("PLANTED1"))

    with pytest.raises(MemeToolNotFound) as e:
        exec(compile(block, "README.md", "exec"), {})
    assert str(e.value) == _not_found("sea", "PATH")
    assert meme.argvs == []

    monkeypatch.setenv("MEME_BIN", str(meme.bin_dir))
    ns: dict = {}
    exec(compile(block, "README.md", "exec"), ns)
    assert meme.argvs == [
        [meme.exe("sea"), "--text", "--p", "primary.fa", "--n", "control.fa",
         "--m", "jaspar_plants.meme"],
        [meme.exe("ame"), "--text", "--control", "--shuffle--", "primary.fa",
         "jaspar_plants.meme"],
    ]  # fmt: skip
    assert (work / "out/sea/sea.tsv").read_text() == SEA_TSV
    assert (work / "out/ame/ame.tsv").read_text() == AME_TSV
    # Both frames hold both motifs; only the planted one passes each filter.
    assert list(ns["sea"]["ID"]) == ["PLANTED1", "DECOY1"]
    assert list(ns["ame"]["motif_ID"]) == ["PLANTED1", "DECOY1"]
    assert list(ns["hits"]["motif_ID"]) == ["PLANTED1"]  # the AME filter, last
    sea = ns["sea"]
    assert list(sea[sea["QVALUE"] < 0.05]["ID"]) == ["PLANTED1"]
    # "AME reports p-value, adj_p-value, E-value; no q-value"
    assert {"p-value", "adj_p-value", "E-value"} <= set(ns["ame"].columns)
    assert not any("q" in c.lower() for c in ns["ame"].columns)


# --------------------------------------------------------------------------
# README "Install": resolution order and the MEME_BIN example
# --------------------------------------------------------------------------


def test_the_readme_resolution_order_is_argument_then_MEME_BIN_then_PATH(
    tmp_path, monkeypatch, empty_path
):
    arg = _make_bin(tmp_path / "arg", ["streme"])
    env = _make_bin(tmp_path / "env", ["streme"])
    on_path = _make_bin(tmp_path / "path", ["streme"])
    monkeypatch.setenv("PATH", str(on_path))
    assert find_tool("streme") == on_path / "streme"
    monkeypatch.setenv("MEME_BIN", str(env))
    assert find_tool("streme") == env / "streme"
    assert find_tool("streme", meme_bin=arg) == arg / "streme"
    # Negative half: nothing anywhere -> the error names each place searched.
    monkeypatch.setenv("PATH", str(empty_path))
    empty = tmp_path / "none"
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("streme", meme_bin=empty)
    assert str(e.value) == _not_found("streme", empty, "PATH")


def test_the_readme_MEME_BIN_example_with_a_literal_tilde_resolves(
    tmp_path, monkeypatch, empty_path
):
    """README: `export MEME_BIN=~/miniconda3/envs/meme-suite/bin`. A quoted or
    .env-file value keeps the `~`; tools.py expands it itself."""
    home = tmp_path / "home"
    bin_dir = _make_bin(home / "miniconda3/envs/meme-suite/bin", ["streme"])
    monkeypatch.setenv("MEME_BIN", "~/miniconda3/envs/meme-suite/bin")
    monkeypatch.setenv("HOME", str(tmp_path / "elsewhere"))
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("streme")
    expanded = tmp_path / "elsewhere/miniconda3/envs/meme-suite/bin"
    assert str(e.value) == _not_found("streme", expanded, "PATH")
    monkeypatch.setenv("HOME", str(home))
    assert find_tool("streme") == bin_dir / "streme"


def _call_each_wrapper(tmp_path: Path, meme_bin: Path) -> dict[str, object]:
    """One call per public wrapper, all inputs present. Returns name -> result
    (the exception instance if it raised)."""
    fa = _fasta(tmp_path / "in.fa", ["s0"])
    db = tmp_path / "db.meme"
    db.write_text(MEME_DB + _motif("M1"))
    calls = {
        "streme": lambda: run_streme(fa, fa, tmp_path / "o_streme", meme_bin=meme_bin),
        "tomtom": lambda: run_tomtom(db, db, tmp_path / "o_tt", meme_bin=meme_bin),
        "tomtom (match_count)": lambda: match_count(db, db, meme_bin=meme_bin),
        "fimo": lambda: run_fimo(fa, db, tmp_path / "o_fimo.tsv", meme_bin=meme_bin),
        "fimo (parallel)": lambda: run_fimo_parallel(
            fa, db, tmp_path / "o_fimo_par", meme_bin=meme_bin
        ),
        "sea": lambda: run_sea(fa, db, tmp_path / "o_sea", meme_bin=meme_bin),
        "ame": lambda: run_ame(
            fa, db, tmp_path / "o_ame", control=fa, meme_bin=meme_bin
        ),
    }
    out: dict[str, object] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # run_fimo_parallel's
        for name, call in calls.items():
            try:
                out[name] = call()
            except MemeToolNotFound as e:
                out[name] = e
    return out


def test_every_wrapper_raises_MemeToolNotFound_naming_where_it_looked(tmp_path, meme):
    """README "Install": "Every wrapper raises MemeToolNotFound naming where it
    looked"."""
    nowhere = tmp_path / "no_meme_here"
    got = _call_each_wrapper(tmp_path, nowhere)
    assert {k: str(v) for k, v in got.items()} == {
        k: _not_found(k.split()[0], nowhere, "PATH") for k in got
    }
    assert meme.argvs == []
    # Positive control: the same calls against an install all return a path
    # (match_count, an int).
    good = _call_each_wrapper(tmp_path, meme.bin_dir)
    assert {k: type(v).__name__ for k, v in good.items()} == {
        k: ("int" if k.endswith("(match_count)") else "PosixPath") for k in good
    }


# --------------------------------------------------------------------------
# README "What each wrapper fixes"
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="README documents verify_meme_db(..., expect_min=); only "
    "MotifDb.require(expect_min=) exists, so the README call raises TypeError",
)
def test_readme_verify_meme_db_takes_expect_min(tmp_path):
    """README: "`verify_meme_db` checks the MEME version header, and takes
    `expect_min`." """
    db = tmp_path / "jaspar.meme"
    db.write_text(MEME_DB + _motif("MA1") + _motif("MA2"))
    # Positive control: the API that does exist enforces the count.
    record = MotifDb(path=db, n_motifs=2, meme_version="4", exists=True)
    assert verify_meme_db(db) == record
    assert verify_meme_db(db).require(expect_min=2) == record
    with pytest.raises(ValueError) as e:
        verify_meme_db(db).require(expect_min=3)
    assert str(e.value) == (
        f"{db} has 2 motifs, expected at least 3. A truncated download parses "
        f"cleanly and simply finds fewer hits, which reads as a biological result."
    )
    # The README's spelling.
    assert verify_meme_db(db, expect_min=2) == record


def test_verify_meme_db_refuses_an_html_error_page_that_mentions_motifs(tmp_path):
    """motifdb docstring / README: counting `^MOTIF` alone validates any file
    that mentions motifs at line start; the version header is also required."""
    page = tmp_path / "jaspar.meme"
    page.write_text("<html>\nMOTIF MA0001.1 not found\nMOTIF MA0002.1\n</html>\n")
    db = verify_meme_db(page)
    assert db == MotifDb(path=page, n_motifs=2, meme_version=None, exists=True)
    assert db.ok is False
    with pytest.raises(ValueError) as e:
        db.require()
    assert str(e.value) == (
        f"{page} has no 'MEME version' header -- it is not a MEME-format "
        f"database. A failed download often lands here as an HTML error page."
    )
    # Positive control: the same motifs under a header pass.
    page.write_text(MEME_DB + _motif("MA0001.1") + _motif("MA0002.1"))
    assert verify_meme_db(page).ok is True
    assert verify_meme_db(page).require(expect_min=2).n_motifs == 2


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="match_count's default outdir is keyed on the target's PARENT dir, "
    "so two targets in one directory share tomtom_vs_<dir> and the second run "
    "overwrites the first's tomtom.tsv",
)
def test_match_count_default_outdirs_do_not_collide_for_one_query_many_targets(
    tmp_path, meme
):
    """match_count docstring: "`outdir` defaults to a directory beside the
    query, named for the target, so repeated calls with one query and many
    targets do not overwrite each other." tomtom module docstring: "The default
    here derives the directory from both query and target." """
    query = tmp_path / "out/streme/streme.txt"
    query.parent.mkdir(parents=True)
    query.write_text(MEME_DB + _motif("1-AAA"))

    # Positive control: targets that are each a generic streme.txt in its own
    # directory (the permutation-null layout the code comment names) get
    # distinct outdirs, and the observed comparison's detail survives.
    nulls = []
    for i in range(2):
        t = tmp_path / f"null/{i}/streme.txt"
        t.parent.mkdir(parents=True)
        t.write_text(MEME_DB + _motif(f"N{i}"))
        meme.tomtom_rows[str(t)] = f"1-AAA\tN{i}\t0\t1e-05\t1e-04\t0.01\t8\tA\tA\t+\n"
        nulls.append(t)
    assert [match_count(query, t, meme_bin=meme.bin_dir) for t in nulls] == [1, 1]
    for i in range(2):
        detail = query.parent / f"tomtom_vs_{i}" / "tomtom.tsv"
        assert f"1-AAA\tN{i}\t" in detail.read_text()

    # Two reference databases side by side in one directory.
    dbs = tmp_path / "dbs"
    dbs.mkdir()
    targets = {"jaspar": dbs / "jaspar.meme", "hocomoco": dbs / "hocomoco.meme"}
    for name, t in targets.items():
        t.write_text(MEME_DB + _motif(name.upper()))
        meme.tomtom_rows[str(t)] = (
            f"1-AAA\t{name.upper()}\t0\t1e-05\t1e-04\t0.01\t8\tA\tA\t+\n"
        )
    for t in targets.values():
        assert match_count(query, t, meme_bin=meme.bin_dir) == 1
    tomtom_oc = [a[a.index("-oc") + 1] for a in meme.argvs[-2:]]
    assert tomtom_oc[0] != tomtom_oc[1], f"both runs wrote to {tomtom_oc[0]}"


def test_build_feature_matrix_rows_follow_gene_ids_whatever_they_look_like(
    tmp_path,
):
    """Docstring: "Rows and columns follow `gene_ids` / `motif_ids` exactly";
    "A gene or motif absent from the scan is an all-zero row/column". FIMO's
    sequence_name is the FASTA ID, text, which the caller passes as text.

    Found here as a strict xfail; main's c158c5d fixed it first, so it stays as
    a regression test (it fails on b9a83d8, the code before that fix)."""
    tsv = tmp_path / "fimo.tsv"
    rows = (
        "MA1\talt\t{a}\t1\t8\t+\t12.5\t1e-05\t\tTGTCTCTC\n"
        "MA1\talt\t{a}\t9\t16\t+\t3.0\t9e-05\t\tTGTCTCTC\n"
        "MA2\talt\t{b}\t1\t8\t-\t-1.5\t9e-05\t\tTGTCTCTC\n"
    )
    want = np.array([[12.5, 0.0], [0.0, -1.5], [0.0, 0.0]])
    # Positive control: alphanumeric IDs land in their rows, max per pair.
    tsv.write_text(FIMO_HEADER + rows.format(a="g007", b="g4520"))
    np.testing.assert_array_equal(
        build_feature_matrix(tsv, ["g007", "g4520", "gabsent"], ["MA1", "MA2"]), want
    )
    # Entrez-style / zero-padded IDs, exactly as FIMO writes them.
    tsv.write_text(FIMO_HEADER + rows.format(a="007", b="4520"))
    got = build_feature_matrix(tsv, ["007", "4520", "9999"], ["MA1", "MA2"])
    assert got.tolist() == want.tolist()


def test_run_fimo_parallel_warns_on_every_call_at_the_callers_line(tmp_path, meme):
    """README/docstring: run_fimo_parallel "warns about that on every call"."""
    fa = _fasta(tmp_path / "in.fa", ["s0"])
    db = tmp_path / "db.meme"
    db.write_text(MEME_DB + _motif("M1"))
    with pytest.warns(UserWarning) as w:
        out = run_fimo_parallel(fa, db, tmp_path / "a", meme_bin=meme.bin_dir)
        run_fimo_parallel(fa, db, tmp_path / "b", meme_bin=meme.bin_dir)
        with pytest.raises(ValueError, match=r"^n_chunks must be >= 1, got 0$"):
            run_fimo_parallel(fa, db, tmp_path / "c", n_chunks=0, meme_bin=meme.bin_dir)
    assert [(x.category, str(x.message)) for x in w] == [
        (UserWarning, NO_QVALUES_IN_TEXT_MODE)
    ] * 3
    # stacklevel=2: the warning points at the caller, not at fimo.py. Under a
    # wrapper (mutmut's trampoline sets __wrapped__) the caller one frame up
    # IS the wrapper, in fimo.py, so the location says nothing there.
    if not hasattr(run_fimo_parallel, "__wrapped__"):
        assert {Path(x.filename).resolve() for x in w} == {THIS_FILE}
    assert out == tmp_path / "a/fimo.tsv"  # positive control: the scan ran
    # Without hits FIMO writes nothing, so the merged table is empty.
    assert out.read_text() == ""


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_fimo raises FileNotFoundError/MemeToolNotFound before removing "
    "out_tsv, so an earlier run's table survives a run that raised",
)
def test_a_run_fimo_that_raises_leaves_nothing_at_out_tsv(tmp_path, meme):
    """run_fimo docstring: "A run that raises leaves nothing at `out_tsv`."
    run_fimo_parallel's equivalent promise holds for every raise (below)."""
    fa = _fasta(tmp_path / "in.fa", ["s0"])
    db = tmp_path / "db.meme"
    db.write_text(MEME_DB + _motif("M1"))
    meme.fimo_rows["s0"] = "M1\talt_M1\ts0\t1\t8\t+\t12\t1e-05\t0.001\tTGTCTCTC\n"
    out = tmp_path / "fimo.tsv"

    # Positive controls: the sibling keeps the promise for a pre-launch raise...
    par = tmp_path / "par"
    with pytest.warns(UserWarning):
        run_fimo_parallel(fa, db, par, meme_bin=meme.bin_dir)
        assert (par / "fimo.tsv").read_text() != ""
        with pytest.raises(FileNotFoundError):
            run_fimo_parallel(tmp_path / "gone.fa", db, par, meme_bin=meme.bin_dir)
    assert not (par / "fimo.tsv").exists()
    # ...and run_fimo writes its table on a good run.
    assert run_fimo(fa, db, out, meme_bin=meme.bin_dir).read_text() == (
        FIMO_HEADER + meme.fimo_rows["s0"]
    )

    missing = tmp_path / "gone.meme"
    with pytest.raises(FileNotFoundError) as e:
        run_fimo(fa, missing, out, meme_bin=meme.bin_dir)
    assert str(e.value) == f"motif file does not exist: {missing}"
    assert not out.exists(), "the earlier run's table survived a run that raised"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_tomtom raises FileNotFoundError/MemeToolNotFound before removing "
    "tomtom.tsv, so an earlier run's table survives a run that raised",
)
def test_a_run_tomtom_that_raises_leaves_no_tomtom_tsv(tmp_path, meme):
    """run_tomtom docstring: "A run that raises leaves no tomtom.tsv in
    `outdir`"."""
    q = tmp_path / "q.meme"
    q.write_text(MEME_DB + _motif("Q1"))
    t = tmp_path / "t.meme"
    t.write_text(MEME_DB + _motif("T1"))
    out = tmp_path / "tt"
    # Positive control: a good run writes the table.
    assert run_tomtom(q, t, out, meme_bin=meme.bin_dir) == out / "tomtom.tsv"
    assert (out / "tomtom.tsv").read_text().startswith(TT_HEADER)

    missing = tmp_path / "null_7.meme"
    with pytest.raises(FileNotFoundError) as e:
        run_tomtom(q, [t, missing], out, meme_bin=meme.bin_dir)
    assert str(e.value) == f"target motif file does not exist: {missing}"
    assert len(meme.argvs) == 1, "TOMTOM was launched for a refused run"
    assert not (out / "tomtom.tsv").exists(), "an earlier run's table survived"


def test_run_ame_leaves_no_ame_tsv_when_it_raises_as_run_sea_does(tmp_path, meme):
    """ame.py: `tsv.unlink(...)  # as in run_sea: no stale table after a
    failure`; ame docstring: "As for SEA". CHANGELOG [Unreleased] records the
    same defect fixed in run_sea (`--version` in `extra`). Found here as a
    strict xfail; main's 2950673 fixed it first, so it stays as a regression
    test (it fails on b9a83d8, the code before that fix)."""
    fa = _fasta(tmp_path / "in.fa", ["s0"])
    db = tmp_path / "db.meme"
    db.write_text(MEME_DB + _motif("PLANTED1"))
    meme.reply["sea"] = lambda a: (
        ("5.5.9\n", "", 0) if "--version" in a else (SEA_TSV, "", 0)
    )
    meme.reply["ame"] = lambda a: (
        ("5.5.9\n", "", 0) if "--version" in a else (AME_TSV, "", 0)
    )

    # Positive control: run_sea, as the CHANGELOG says.
    sea_out = tmp_path / "sea"
    assert run_sea(fa, db, sea_out, meme_bin=meme.bin_dir).read_text() == SEA_TSV
    with pytest.raises(SeaError, match="produced no results table"):
        run_sea(fa, db, sea_out, extra=["--version"], meme_bin=meme.bin_dir)
    assert not (sea_out / "sea.tsv").exists()

    ame_out = tmp_path / "ame"
    kw = {"control": fa, "meme_bin": meme.bin_dir}
    assert run_ame(fa, db, ame_out, **kw).read_text() == AME_TSV
    with pytest.raises(AmeError) as e:
        run_ame(fa, db, ame_out, extra=["--version"], **kw)
    assert str(e.value).startswith(
        f"ame exited 0 but produced no results table at {ame_out / 'ame.tsv'}\n"
    )
    assert not (ame_out / "ame.tsv").exists(), (
        f"left behind: {(ame_out / 'ame.tsv').read_text()!r}"
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_streme creates outdir before find_tool, so a run refused for a "
    "missing streme (meme_bin= argument) does not leave outdir as it was",
)
def test_run_streme_refused_before_launch_leaves_outdir_as_it_was(tmp_path, meme):
    """run_streme docstring: "Arguments refused before launch leave `outdir` as
    it was." README: a missing suite "fails at setup"."""
    fa = _fasta(tmp_path / "in.fa", ["s0"])
    out = tmp_path / "streme_out"
    # Positive controls: refused arguments that ARE caught before mkdir...
    with pytest.raises(ValueError, match="mutually exclusive"):
        run_streme(fa, fa, out, nmotifs=5, thresh=0.05, meme_bin=meme.bin_dir)
    with pytest.raises(FileNotFoundError):
        run_streme(tmp_path / "gone.fa", fa, out, meme_bin=meme.bin_dir)
    assert not out.exists()
    # ...and a good run creates it.
    ok = run_streme(fa, fa, tmp_path / "good", meme_bin=meme.bin_dir)
    assert ok == tmp_path / "good/streme.txt"

    nowhere = tmp_path / "no_meme"
    with pytest.raises(MemeToolNotFound) as e:
        run_streme(fa, fa, out, meme_bin=nowhere)
    assert str(e.value) == _not_found("streme", nowhere, "PATH")
    assert not out.exists(), "outdir was created by a run refused before launch"


def test_run_streme_docstring_stopping_rules_reach_the_command_line(tmp_path, meme):
    """Module + run_streme docstrings: nmotifs and thresh are exclusive;
    passing neither leaves STREME's own default stopping rule (no flag); the
    one passed is the one that reaches STREME."""
    fa = _fasta(tmp_path / "in.fa", ["s0"])
    out = tmp_path / "o"
    with pytest.raises(ValueError) as e:
        run_streme(fa, fa, out, nmotifs=15, thresh=0.05, meme_bin=meme.bin_dir)
    assert str(e.value) == (
        "nmotifs and thresh are mutually exclusive: STREME's --nmotifs "
        "overrides --thresh when > 0, so passing both makes thresh inert "
        "and the run stops at a fixed count regardless of significance. "
        "Pass one."
    )
    with pytest.raises(ValueError) as e:
        run_streme(fa, fa, out, minw=2, meme_bin=meme.bin_dir)
    assert str(e.value) == "minw must be >= 3 (STREME's floor), got 2"
    assert meme.argvs == []

    base = [meme.exe("streme"), "--p", str(fa), "--n", str(fa), "--oc", str(out),
            "--minw", "8", "--maxw", "15", "--dna"]  # fmt: skip
    for kw, tail in (
        ({}, []),
        ({"nmotifs": 15}, ["--nmotifs", "15"]),
        ({"thresh": 0.05}, ["--thresh", "0.05"]),
        ({"order": 2}, ["--order", "2"]),
    ):
        run_streme(fa, fa, out, meme_bin=meme.bin_dir, **kw)
        assert meme.argvs[-1] == base + tail, kw


def test_match_count_counts_distinct_query_motifs_strictly_below_q_thresh(
    tmp_path, meme
):
    """match_count docstring: "Number of DISTINCT query motifs with a match at
    q < `q_thresh`"; TOMTOM runs at `tomtom_thresh`; tomtom_thresh < q_thresh
    is refused."""
    q = tmp_path / "q.meme"
    q.write_text(MEME_DB + _motif("A"))
    t = tmp_path / "t.meme"
    t.write_text(MEME_DB + _motif("B"))
    meme.tomtom_rows[str(t)] = (
        "A\tB1\t0\t1e-5\t1e-4\t0.001\t8\tA\tB\t+\n"
        "A\tB2\t0\t1e-5\t1e-4\t0.002\t8\tA\tB\t+\n"
        "C\tB1\t0\t1e-5\t1e-4\t0.1\t8\tC\tB\t+\n"
        "D\tB1\t0\t1e-5\t1e-4\t0.0999\t8\tD\tB\t+\n"
    )
    assert match_count(q, t, meme_bin=meme.bin_dir) == 2  # A, D (C is AT 0.1)
    assert match_count(q, t, q_thresh=0.01, meme_bin=meme.bin_dir) == 1
    assert [a[a.index("-thresh") + 1] for a in meme.argvs] == ["1.0", "1.0"]
    # The detail file is the complete comparison, re-filterable on disk.
    # Named for the target's directory (both files sit in tmp_path).
    detail = tmp_path / f"tomtom_vs_{tmp_path.name}" / "tomtom.tsv"
    assert len(pd.read_csv(detail, sep="\t", comment="#")) == 4
    with pytest.raises(ValueError) as e:
        match_count(q, t, q_thresh=0.2, tomtom_thresh=0.1, meme_bin=meme.bin_dir)
    assert str(e.value) == (
        "tomtom_thresh (0.1) is below q_thresh (0.2): TOMTOM would discard "
        "matches this function is meant to count, and the count would silently "
        "be a floor rather than the answer"
    )
    assert len(meme.argvs) == 2


# --------------------------------------------------------------------------
# SEA / AME docstrings
# --------------------------------------------------------------------------


def test_read_sea_header_only_is_a_typed_empty_frame_the_readme_filter_works_on(
    tmp_path,
):
    """sea docstring: "`read_sea` therefore returns an empty frame WITH typed
    columns for a header-only file, so `df[df.QVALUE < 0.05]` works either
    way." """
    full = tmp_path / "full.tsv"
    full.write_text(SEA_TSV)
    df = read_sea(full)
    assert list(df[df.QVALUE < 0.05]["ID"]) == ["PLANTED1"]  # positive control
    assert df["LOG_QVALUE"].tolist() == [-174.23, -0.01]

    empty = tmp_path / "empty.tsv"
    empty.write_text(SEA_HEADER + _tt_trailer("x").replace("Tomtom", "SEA"))
    e = read_sea(empty)
    assert len(e) == 0
    assert list(e.columns) == list(SEA_DTYPES)
    assert {c: e[c].dtype for c in e.columns} == {
        c: pd.api.types.pandas_dtype(t) for c, t in SEA_DTYPES.items()
    }
    assert len(e[e.QVALUE < 0.05]) == 0

    bad = tmp_path / "not_sea.tsv"
    bad.write_text("RANK\tID\n1\tX\n")
    with pytest.raises(ValueError) as err:
        read_sea(bad)
    assert str(err.value).startswith(f"{bad} is not a SEA results table: missing")


def test_sea_threshold_statistic_and_range_are_as_documented(tmp_path, meme):
    """run_sea docstring: `thresh` is an E-value unless `threshold_on` says
    otherwise; CHANGELOG 0.3.0: a q/p threshold above 1 is refused before
    launch."""
    fa = _fasta(tmp_path / "in.fa", ["s0"])
    db = tmp_path / "db.meme"
    db.write_text(MEME_DB + _motif("M1"))
    out = tmp_path / "sea"
    with pytest.raises(ValueError) as e:
        run_sea(fa, db, out, thresh=5, threshold_on="qvalue", meme_bin=meme.bin_dir)
    assert str(e.value) == (
        "thresh must be in (0, 1] when threshold_on='qvalue', got 5; "
        "only an E-value threshold may exceed 1"
    )
    assert meme.argvs == []
    run_sea(fa, db, out, thresh=5, meme_bin=meme.bin_dir)
    run_sea(fa, db, out, thresh=0.5, threshold_on="pvalue", meme_bin=meme.bin_dir)
    base = [meme.exe("sea"), "--text", "--p", str(fa), "--m", str(db)]
    assert meme.argvs == [
        [*base, "--thresh", "5"],
        [*base, "--thresh", "0.5", "--pvalue"],
    ]


def test_run_ame_control_is_required_and_each_documented_value_reaches_ame(
    tmp_path, meme
):
    """ame docstring: control is "a REQUIRED keyword here with no default: a
    path, `AME_SHUFFLE`, or an explicit `None`"."""
    fa = _fasta(tmp_path / "in.fa", ["s0"])
    db = tmp_path / "db.meme"
    db.write_text(MEME_DB + _motif("M1"))
    out = tmp_path / "ame"
    # The function's own name leads the message; a wrapper (mutmut's) renames
    # it, so the match is anchored at the end only.
    with pytest.raises(
        TypeError, match=r"\(\) missing 1 required keyword-only argument: 'control'$"
    ):
        run_ame(fa, db, out, meme_bin=meme.bin_dir)  # type: ignore[call-arg]
    assert meme.argvs == []
    for control in (fa, AME_SHUFFLE, None):
        assert run_ame(fa, db, out, control=control, meme_bin=meme.bin_dir) == (
            out / "ame.tsv"
        )
    exe = meme.exe("ame")
    assert meme.argvs == [
        [exe, "--text", "--control", str(fa), str(fa), str(db)],
        [exe, "--text", "--control", "--shuffle--", str(fa), str(db)],
        [exe, "--text", str(fa), str(db)],
    ]


# --------------------------------------------------------------------------
# Public API as documented
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="memewrap.tomtom.__all__ omits read_tomtom, a documented public "
    "function exported by memewrap.__all__, so `from memewrap.tomtom import *` "
    "does not bind it",
)
def test_each_submodule_star_import_gives_its_names_in_the_package_api():
    """memewrap.__all__ groups names by module ("# tomtom" ...); each submodule
    is documented as the place a function lives (README: `memewrap.sea`,
    `memewrap.fimo` ...). `from memewrap.<mod> import *` should bind them."""
    missing = {}
    for mod in ("tools", "streme", "tomtom", "fimo", "sea", "ame", "motifdb"):
        ns: dict = {}
        exec(f"from memewrap.{mod} import *", ns)
        module = getattr(memewrap, mod)
        ours = [
            n
            for n in memewrap.__all__
            if n != "__version__"
            and getattr(getattr(memewrap, n), "__module__", None) == module.__name__
        ]
        assert ours, f"no package names from {mod}"  # the lookup found something
        lost = [n for n in ours if n not in ns]
        if lost:
            missing[mod] = lost
    # Positive control: the module-level constants (no __module__) are checked
    # by name, and the tomtom wrappers that ARE listed bind.
    ns = {}
    exec("from memewrap.tomtom import *", ns)
    assert {"run_tomtom", "match_count", "TomtomError"} <= set(ns)
    exec("from memewrap.ame import *", ns)
    assert ns["AME_SHUFFLE"] == "--shuffle--"
    assert missing == {}


def test_the_bioconda_recipe_version_and_test_command_match_the_code(
    tmp_path, monkeypatch, empty_path
):
    """packaging/bioconda/meta.yaml: its version is the package's, and its test
    command (`require_tools(DEFAULT_TOOLS + ENRICHMENT_TOOLS)`) passes on a
    full install and names what is missing otherwise."""
    recipe = _doc("packaging/bioconda/meta.yaml").read_text()
    assert re.search(r'^  version: "([^"]+)"$', recipe, re.M).group(1) == (
        memewrap.__version__
    )
    url = re.search(r"^  url: (\S+)$", recipe, re.M).group(1)
    assert url.endswith(f"/memewrap-{memewrap.__version__}.tar.gz")
    cmd = re.search(r'^    - python -c "(.+)"$', recipe, re.M).group(1)
    assert cmd == (
        "from memewrap import require_tools, DEFAULT_TOOLS, ENRICHMENT_TOOLS; "
        "require_tools(DEFAULT_TOOLS + ENRICHMENT_TOOLS)"
    )

    partial = _make_bin(tmp_path / "old_meme", DEFAULT_TOOLS)  # MEME < 5.4.0
    monkeypatch.setenv("MEME_BIN", str(partial))
    # DEFAULT_TOOLS stays satisfiable without sea (tools.py, CHANGELOG 0.3.0).
    assert require_tools() == {t: partial / t for t in DEFAULT_TOOLS}
    with pytest.raises(MemeToolNotFound) as e:
        exec(cmd, {})
    assert str(e.value) == (
        f"missing MEME-suite tools: ['sea', 'ame'] (searched {partial} then PATH)"
    )
    full = _make_bin(tmp_path / "meme", DEFAULT_TOOLS + ENRICHMENT_TOOLS)
    monkeypatch.setenv("MEME_BIN", str(full))
    ns: dict = {}
    exec(cmd.replace("require_tools(", "found = require_tools("), ns)
    assert ns["found"] == {t: full / t for t in DEFAULT_TOOLS + ENRICHMENT_TOOLS}


def test_the_readme_dev_install_extra_provides_pytest():
    """README "Tests": `pip install -e '.[dev]'` then `pytest`."""
    from importlib.metadata import PackageNotFoundError, requires

    try:
        reqs = requires("memewrap") or []
    except PackageNotFoundError:  # pragma: no cover - not installed
        pytest.skip("memewrap is not installed; run `pip install -e .`")
    dev = sorted(r.split(";")[0].strip() for r in reqs if 'extra == "dev"' in r)
    assert dev == ["hypothesis>=6.100", "pytest>=8", "ruff>=0.6"]
    runtime = sorted(r for r in reqs if "extra ==" not in r)
    assert runtime == ["numpy>=1.24", "pandas>=2.0"]


# --------------------------------------------------------------------------
# Things the docs name that must exist
# --------------------------------------------------------------------------


def _test_functions(path: Path) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        n.name: n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
    }


def _collected(path: Path) -> int:
    """Items pytest collects from a test module: each test function, times the
    number of argvalues in each `parametrize` on it (a list/tuple display)."""
    total = 0
    for fn in _test_functions(path).values():
        n = 1
        for d in fn.decorator_list:
            if (
                isinstance(d, ast.Call)
                and isinstance(d.func, ast.Attribute)
                and d.func.attr == "parametrize"
            ):
                values = d.args[1] if len(d.args) > 1 else None
                for k in d.keywords:
                    if k.arg == "argvalues":
                        values = k.value
                assert isinstance(values, (ast.List, ast.Tuple)), (
                    f"{path.name}:{d.lineno}: argvalues is not a literal display"
                )
                n *= len(values.elts)
        total += n
    return total


def test_names_the_docs_cite_exist():
    """read_tomtom's docstring cites a test by name; MANIFEST.in lists the
    conftest fixtures the suite depends on; README cites test_fimo.py's
    verbatim source loop."""
    import memewrap.tomtom as tt

    cited = re.findall(r"`(test_\w+)`", tt.read_tomtom.__doc__)
    assert cited == ["test_the_trailing_comment_block_is_dropped"]
    tomtom_tests = _test_functions(TESTS / "test_tomtom.py")
    assert [c for c in cited if c not in tomtom_tests] == []
    # Negative control on the lookup: an invented name is not found.
    assert "test_no_such_test_here" not in tomtom_tests

    manifest = _doc("MANIFEST.in").read_text()
    names = re.search(r"\(([^)]*requires_meme[^)]*)\)", manifest).group(1)
    listed = [n.strip() for n in names.replace("\n#", " ").split(",")]
    assert listed == [
        "primary_fasta", "control_fasta", "small_fasta", "motif_db",
        "requires_meme", "PLANTED_MOTIF",
    ]  # fmt: skip
    conftest = ast.parse((TESTS / "conftest.py").read_text())
    defined = {n.name for n in conftest.body if isinstance(n, ast.FunctionDef)} | {
        t.id
        for n in conftest.body
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    assert [n for n in listed if n not in defined] == []

    assert "verbatim" in (TESTS / "test_fimo.py").read_text().split('"""')[1]


def test_the_benchmark_commands_use_flags_run_bench_defines():
    """BENCHMARK.md: `python bench/run_bench.py --quick`."""
    doc = _doc("BENCHMARK.md").read_text()
    used = set(re.findall(r"run_bench\.py((?: --[\w-]+)*)", doc))
    flags = {f for group in used for f in group.split()}
    tree = ast.parse(_doc("bench/run_bench.py").read_text())
    defined = {
        c.args[0].value
        for c in ast.walk(tree)
        if isinstance(c, ast.Call)
        and isinstance(c.func, ast.Attribute)
        and c.func.attr == "add_argument"
        and isinstance(c.args[0], ast.Constant)
    }
    assert "--quick" in flags  # the docs do use a flag
    assert flags - defined == set()
    assert "--no-such-flag" not in defined


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="README 'Tests' says '87 tests'; the suite (this file excluded) "
    "collects 179 as of 2026-12-15",
)
def test_the_readme_test_count_is_the_suites():
    files = sorted(p for p in TESTS.glob("test_*.py") if p != THIS_FILE)
    counted = sum(_collected(p) for p in files)
    # Positive control on the counter: test_packaging has three plain tests;
    # test_tomtom's one two-way parametrize adds one item.
    assert _collected(TESTS / "test_packaging.py") == 3
    tomtom = TESTS / "test_tomtom.py"
    assert _collected(tomtom) == len(_test_functions(tomtom)) + 1
    claimed = int(re.search(r"^(\d+) tests\.", _readme(), re.M).group(1))
    assert claimed == counted, f"README says {claimed}, the suite has {counted}"
