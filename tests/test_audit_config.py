"""Configuration audit: where each binary comes from, each keyword's default,
and what an invalid or conflicting setting does.

The configuration surface of this package is small and all of it is here:

- `MEME_BIN` (environment), the `meme_bin=` argument and `PATH`: which
  executable each wrapper runs. Read in `memewrap.tools.meme_bin_dir` and
  `find_tool`, and passed through by all seven entry points.
- `HOME`, through `os.path.expanduser` on both of the above.
- each wrapper's keyword defaults, which are only observable as the argv the
  binary receives;
- each wrapper's validation of its thresholds and counts, and its messages.

Every MEME binary is replaced at `subprocess.run` / `subprocess.Popen` by
`FakeMeme`, which replays output captured from bioconda MEME 5.5.9 on this
repository's corpus (`conftest.make_corpus`, PLANTED1 + DECOY1). No test here
launches a binary: this audit was scoped to mocks. The replayed bytes were
captured by running the real binaries with the commands named beside each
fixture; the per-module test files hold the `meme`-marked real-execution
tests. (A `meme`-marked xfail would also break CI's assert-real-execution-ran
step, whose junit count reports an xfail as "skipped".)

Tests marked `xfail(strict=True)` reproduce a defect on `main`. Each sets
`raises=` to the exception the defect produces today, so it can xfail only for
its stated reason, and it XPASSes (a failure) once the defect is fixed.
"""

from __future__ import annotations

import math
import os
import stat
import subprocess
from pathlib import Path

import pytest

from memewrap import (
    AME_SHUFFLE,
    AmeError,
    MemeToolNotFound,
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
from memewrap.ame import AME_DTYPES
from memewrap.fimo import split_fasta

DID_NOT_RAISE = pytest.fail.Exception  # what pytest.raises fails with

FIX_HINT = (
    "Point at the install with the MEME_BIN environment variable or the "
    "meme_bin= argument, e.g. MEME_BIN=~/miniconda3/envs/meme-suite/bin"
)


def not_found(name: str, *searched: object) -> str:
    """find_tool's whole message, for one search shape."""
    where = ", ".join(str(s) for s in searched)
    return f"MEME-suite tool {name!r} not found (searched: {where}). {FIX_HINT}"


# ---------------------------------------------------------------------------
# Output captured from bioconda MEME 5.5.9 (2026-12-15) on the conftest corpus:
# p.fa = make_corpus(200, 150, seed=1, PLANTED_MOTIF, 0.9), c.fa = seed=2,
# db.meme = PLANTED1 + DECOY1 as in conftest.enrichment_db.
# ---------------------------------------------------------------------------

REAL_TOMTOM_TSV = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\tOverlap\t"
    "Query_consensus\tTarget_consensus\tOrientation\n"
    "PLANTED1\tPLANTED1\t0\t2.86543e-05\t5.73085e-05\t0.000114617\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
    "PLANTED1\tDECOY1\t1\t0.964283\t1.92857\t0.999992\t7\tTGTCTCTC\tCTGTAATC\t-\n"
    "DECOY1\tDECOY1\t0\t3.68411e-05\t7.36822e-05\t0.000147364\t8\tGATTACAG\tGATTACAG\t+\n"
    "DECOY1\tPLANTED1\t1\t0.975457\t1.95091\t0.999997\t7\tGATTACAG\tGAGAGACA\t-\n"
    "\n"
    "# Tomtom (Motif Comparison Tool): Version 5.5.9 compiled on May 27 2026 at 12:41:21\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/tomtom-output-format.html.\n"
    "# tomtom -oc tt -no-ssc -thresh 1.0 -dist ed -min-overlap 4 db.meme db.meme\n"
)

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
REAL_FIMO_TEXT = (
    FIMO_HEADER
    + "PLANTED1\tplanted\tseq3\t83\t90\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    + "PLANTED1\tplanted\tseq4\t17\t24\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
)
FIMO_TRAILER = (
    "\n"
    "# FIMO (Find Individual Motif Occurrences): Version 5.5.9 compiled on May 27 2026 at 12:41:17\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/fimo-output-format.html#tsv_results.\n"
    "# fimo --oc oc --thresh 1e-4 db.meme p.fa\n"
)
REAL_FIMO_OC_TSV = (
    FIMO_HEADER
    + "PLANTED1\tplanted\tseq161\t1\t8\t+\t16\t1.47e-05\t0.00425\tTGTCTCTC\n"
    + "PLANTED1\tplanted\tseq93\t1\t8\t+\t16\t1.47e-05\t0.00425\tTGTCTCTC\n"
    + FIMO_TRAILER
)
# `fimo --oc oc --thresh abc`, `0`, `-1` or `nan`: exit 0, comments only.
# `fimo --text` with the same thresholds: exit 0, nothing on stdout.
REAL_FIMO_OC_NO_HITS = FIMO_TRAILER

REAL_SEA_TSV = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
    "1\tdb.meme\tPLANTED1\tplanted\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16\t"
    "1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23\n"
    "2\tdb.meme\tDECOY1\tdecoy\tGATTACAG\t12\t6.67\t24\t13.33\t0.52\t-1e-06\t"
    "9.89e-1\t-0.01\t1.98e0\t0.68\t9.89e-1\t-0.01\n"
    "\n"
    "# SEA (Simple Enrichment Analysis): Version 5.5.9 compiled on May 27 2026 at 12:41:20\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/sea-output-format.html.\n"
    "# sea --text --p p.fa --n c.fa --m db.meme\n"
)

AME_TRAILER = (
    "\n"
    "# AME (Analysis of Motif Enrichment): Version 5.5.9 compiled on May 27 2026 at 12:40:54\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/ame-output-format.html.\n"
)
REAL_AME_TSV = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
    "1\tdb.meme\tPLANTED1\tplanted\tTGTCTCTC\t4.37e-97\t8.08e-95\t1.62e-94\t185\t"
    "200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
    "2\tdb.meme\tDECOY1\tdecoy\tGATTACAG\t1.00e0\t1.00e0\t2.00e0\t1\t200\t200\t"
    "200\t224\t0\t0.00\t1\t0.50\n"
    + AME_TRAILER
    + "# ame --text --control c.fa p.fa db.meme\n"
)
# `ame --text --control c.fa --evalue-report-threshold 1e-300 p.fa db.meme`:
# exit 0, and NO header -- only the blank line and the provenance trailer. AME
# writes exactly this for -1, 0, nan and abc too.
REAL_AME_NONE_PASS = (
    AME_TRAILER
    + "# ame --text --control c.fa --evalue-report-threshold 1e-300 p.fa db.meme\n"
)

STREME_TXT = "MEME version 5.5.9\n\nALPHABET= ACGT\n\nMOTIF 1-TGTCTCTC STREME-1\n"


# ---------------------------------------------------------------------------
# The fake binaries
# ---------------------------------------------------------------------------


def _arg(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


class FakeMeme:
    """Stands in for every MEME binary at subprocess.run / subprocess.Popen.

    Records each argv, then answers as the real 5.5.9 binary did for the
    replayed fixtures: files into `--oc`/`-oc`, tables on stdout under
    `--text`. `reply[tool]` overrides one tool's (returncode, stdout, oc_file)
    where `oc_file` is what lands in the output directory (None: nothing).
    """

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.reply: dict[str, tuple[int, str, str | None]] = {}

    def _answer(self, argv: list[str]) -> tuple[int, str, str]:
        self.calls.append(list(argv))
        tool = os.path.basename(argv[0])
        defaults = {
            "streme": (0, "", STREME_TXT),
            "tomtom": (0, "", REAL_TOMTOM_TSV),
            "fimo": (0, REAL_FIMO_TEXT, REAL_FIMO_OC_TSV),
            "sea": (0, REAL_SEA_TSV, REAL_SEA_TSV),
            "ame": (0, REAL_AME_TSV, REAL_AME_TSV),
        }
        rc, stdout, oc_file = self.reply.get(tool, defaults[tool])
        text = "--text" in argv
        if text:
            oc_file = None
        else:
            stdout = ""
        names = {
            "streme": "streme.txt",
            "tomtom": "tomtom.tsv",
            "fimo": "fimo.tsv",
            "sea": "sea.tsv",
            "ame": "ame.tsv",
        }
        if oc_file is not None:
            flag = "-oc" if tool == "tomtom" else "--oc"
            d = Path(_arg(argv, flag))
            d.mkdir(parents=True, exist_ok=True)
            (d / names[tool]).write_text(oc_file)
        return rc, stdout, f"{tool} stderr\n"

    @staticmethod
    def _as_piped(data: str, kw: dict) -> str | bytes:
        """What the real subprocess hands back through a PIPE: str only in text
        mode (`text`, `encoding`, `errors` or `universal_newlines`), else bytes.
        The wrappers differ -- run_ame reads bytes, run_sea decodes with its own
        `errors=` -- so a fake that always answered str would test neither."""
        if any(kw.get(k) for k in ("text", "encoding", "errors", "universal_newlines")):
            return data
        return data.encode("utf-8")

    @staticmethod
    def _to_file(fh, data: str) -> None:
        """A file the wrapper opened itself takes what its mode takes."""
        fh.write(data.encode("utf-8") if "b" in getattr(fh, "mode", "") else data)
        fh.flush()

    def run(self, cmd, **kw):
        rc, out, err = self._answer(cmd)
        sink = kw.get("stdout")
        if hasattr(sink, "write"):
            self._to_file(sink, out)
            out = None
        elif kw.get("capture_output") or sink is subprocess.PIPE:
            out = self._as_piped(out, kw)
        else:
            out = None
        errs = kw.get("stderr")
        if hasattr(errs, "write"):
            self._to_file(errs, err)
            err = None
        elif kw.get("capture_output") or errs is subprocess.PIPE:
            err = self._as_piped(err, kw)
        else:
            err = None
        return subprocess.CompletedProcess(cmd, rc, out, err)

    def popen(self, cmd, stdout=None, stderr=None, **kw):
        fake = self

        class _Proc:
            def __init__(self) -> None:
                rc, out, err = fake._answer(cmd)
                if hasattr(stdout, "write"):
                    fake._to_file(stdout, out)
                self.returncode = rc
                self.args = cmd
                self._err = (
                    fake._as_piped(err, kw) if stderr is subprocess.PIPE else None
                )
                if hasattr(stderr, "write"):
                    fake._to_file(stderr, err)

            def communicate(self, *a, **k):
                return None, self._err

            def wait(self, *a, **k):
                return self.returncode

            def poll(self):
                return self.returncode

            def kill(self):
                pass

            terminate = kill

        return _Proc()

    def tools_run(self) -> list[str]:
        return [c[0] for c in self.calls]


def _exe(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


ALL_TOOLS = ("streme", "tomtom", "fimo", "sea", "ame")


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A host with nothing configured: MEME_BIN unset, PATH an empty directory
    (the real PATH lookup runs, so the host's own MEME cannot answer), HOME a
    scratch directory, cwd a scratch directory. Binaries are faked."""
    empty = tmp_path / "empty_PATH"
    empty.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(cwd)
    fake = FakeMeme()
    monkeypatch.setattr(subprocess, "run", fake.run)
    monkeypatch.setattr(subprocess, "Popen", fake.popen)
    fake.path_dir = empty
    fake.home = home
    fake.cwd = cwd
    return fake


@pytest.fixture
def inputs(tmp_path):
    """Input files every wrapper accepts. Their contents are never read by the
    fakes, except the FASTA, which run_fimo_parallel splits."""
    d = tmp_path / "in"
    d.mkdir()
    fa = d / "p.fa"
    fa.write_text("".join(f">seq{i}\nACGTACGTAC\n" for i in range(6)))
    ctl = d / "c.fa"
    ctl.write_text(">c0\nACGTACGTAC\n")
    db = d / "db.meme"
    db.write_text("MEME version 4\n\nMOTIF PLANTED1 planted\n")
    return {"p": fa, "c": ctl, "db": db}


# ---------------------------------------------------------------------------
# 1. Where the binary comes from: meme_bin=, MEME_BIN, PATH
# ---------------------------------------------------------------------------


def test_MEME_BIN_is_read_at_each_call_not_at_import(env, tmp_path, monkeypatch):
    """A notebook that sets os.environ["MEME_BIN"] after `import memewrap` must
    get that directory, and a later change must take effect too."""
    a = _exe(tmp_path / "a" / "streme")
    b = _exe(tmp_path / "b" / "streme")
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("streme")
    assert str(e.value) == not_found("streme", "PATH")

    monkeypatch.setenv("MEME_BIN", str(a.parent))
    assert find_tool("streme") == a
    monkeypatch.setenv("MEME_BIN", str(b.parent))
    assert find_tool("streme") == b
    monkeypatch.delenv("MEME_BIN")
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("streme")
    assert str(e.value) == not_found("streme", "PATH")


def test_an_empty_MEME_BIN_means_unset_and_PATH_alone_is_searched(env, monkeypatch):
    """`export MEME_BIN=` (or a CI matrix with an empty cell) is "not configured",
    not "the current directory"."""
    _exe(env.cwd / "streme")  # would be found if "" were read as "."
    monkeypatch.setenv("MEME_BIN", "")
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("streme")
    assert str(e.value) == not_found("streme", "PATH")
    with pytest.raises(MemeToolNotFound) as e:
        require_tools(("streme",))
    assert str(e.value) == "missing MEME-suite tools: ['streme'] (searched PATH)"

    # Positive control: with the tool on PATH, the empty variable is no obstacle.
    on_path = _exe(env.path_dir / "streme")
    assert find_tool("streme") == on_path


@pytest.mark.xfail(
    strict=True,
    raises=DID_NOT_RAISE,
    reason="meme_bin='' searches the current directory, where MEME_BIN='' means unset",
)
def test_an_empty_meme_bin_argument_means_unset_like_an_empty_MEME_BIN(
    env, monkeypatch
):
    """tools.py:59-63: `meme_bin is not None` admits "", and Path("") is ".".
    So `run_streme(..., meme_bin=cfg.get("meme_bin", ""))` searches whatever
    directory the process happens to be in -- often the data directory -- and
    runs a `streme` planted there, while `MEME_BIN=""` (tools.py:65-66) is
    treated as unset. The caller sees `find_tool` return `streme` from cwd."""
    planted = _exe(env.cwd / "streme")
    # Positive control: the environment variable's empty value means "unset".
    monkeypatch.setenv("MEME_BIN", "")
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("streme")
    assert str(e.value) == not_found("streme", "PATH")
    monkeypatch.delenv("MEME_BIN")
    assert planted.is_file()

    with pytest.raises(MemeToolNotFound) as e:
        find_tool("streme", meme_bin="")
    assert str(e.value) == not_found("streme", "PATH")


def test_a_tilde_in_MEME_BIN_or_meme_bin_expands_against_HOME(env, monkeypatch):
    """The error message itself suggests `MEME_BIN=~/miniconda3/...`; a shell
    does not expand a tilde inside quotes, so the wrapper has to."""
    exe = _exe(env.home / "meme" / "bin" / "fimo")
    monkeypatch.setenv("MEME_BIN", "~/meme/bin")
    assert find_tool("fimo") == exe
    monkeypatch.delenv("MEME_BIN")
    assert find_tool("fimo", meme_bin="~/meme/bin") == exe
    assert find_tool("fimo", meme_bin=Path("~/meme/bin")) == exe

    # The miss names the EXPANDED directory, which is the one actually searched.
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("fimo", meme_bin="~/elsewhere")
    assert str(e.value) == not_found("fimo", env.home / "elsewhere", "PATH")


def test_MEME_BIN_lacking_one_tool_falls_back_to_PATH_for_that_tool_only(
    env, tmp_path, monkeypatch
):
    """Resolution is per tool: an older MEME_BIN install without `sea` gets
    `sea` from PATH, and the others still come from MEME_BIN."""
    meme = tmp_path / "meme"
    streme = _exe(meme / "streme")
    fimo = _exe(meme / "fimo")
    sea = _exe(env.path_dir / "sea")
    _exe(env.path_dir / "streme")  # shadowed: MEME_BIN is searched first
    monkeypatch.setenv("MEME_BIN", str(meme))
    assert verify_tools(("streme", "fimo", "sea", "tomtom")) == {
        "streme": streme,
        "fimo": fimo,
        "sea": sea,
        "tomtom": None,
    }
    with pytest.raises(MemeToolNotFound) as e:
        require_tools(("streme", "tomtom", "ame"))
    assert str(e.value) == (
        f"missing MEME-suite tools: ['tomtom', 'ame'] (searched {meme} then PATH)"
    )


def test_a_meme_bin_argument_replaces_MEME_BIN_rather_than_preceding_it(
    env, tmp_path, monkeypatch
):
    """With meme_bin= given, MEME_BIN is not searched at all, not even as a
    fallback; both messages name only the directory actually searched (as
    test_tools.test_require_tools_names_EVERY_missing_tool decided)."""
    arg = tmp_path / "arg"
    arg.mkdir()
    in_env = _exe(tmp_path / "envdir" / "tomtom")
    monkeypatch.setenv("MEME_BIN", str(in_env.parent))
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("tomtom", meme_bin=arg)
    assert str(e.value) == not_found("tomtom", arg, "PATH")
    with pytest.raises(MemeToolNotFound) as e:
        require_tools(("tomtom",), meme_bin=arg)
    assert str(e.value) == (
        f"missing MEME-suite tools: ['tomtom'] (searched {arg} then PATH)"
    )
    # Positive control: without the argument the variable is honoured.
    assert find_tool("tomtom") == in_env


@pytest.mark.parametrize(
    "bad",
    ["missing_dir", "the_binary_itself", "a_plain_file"],
)
def test_a_MEME_BIN_that_is_not_a_directory_of_tools_names_itself_in_the_error(
    env, tmp_path, monkeypatch, bad
):
    """The common slips -- a typo, the binary's own path, a config file -- are
    each reported with the value the user set, so they can see the slip."""
    real = _exe(tmp_path / "meme" / "bin" / "streme")
    value = {
        "missing_dir": tmp_path / "meme" / "bni",
        "the_binary_itself": real,
        "a_plain_file": tmp_path / "meme.cfg",
    }[bad]
    if bad == "a_plain_file":
        value.write_text("MEME_BIN=/opt/meme/bin\n")
    monkeypatch.setenv("MEME_BIN", str(value))
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("streme")
    assert str(e.value) == not_found("streme", value, "PATH")
    with pytest.raises(MemeToolNotFound) as e:
        require_tools(("streme",))
    assert str(e.value) == (
        f"missing MEME-suite tools: ['streme'] (searched {value} then PATH)"
    )
    # Positive control: the directory that holds it.
    monkeypatch.setenv("MEME_BIN", str(real.parent))
    assert find_tool("streme") == real


# Each public entry point, called with valid inputs. `kw` carries meme_bin.
def _call(entry: str, inputs: dict, out: Path, **kw):
    p, c, db = inputs["p"], inputs["c"], inputs["db"]
    if entry == "run_streme":
        return run_streme(p, c, out, **kw)
    if entry == "run_tomtom":
        return run_tomtom(db, db, out, **kw)
    if entry == "match_count":
        return match_count(db, db, outdir=out, **kw)
    if entry == "run_fimo":
        return run_fimo(p, db, out / "hits.tsv", **kw)
    if entry == "run_fimo_text":
        return run_fimo(p, db, out / "hits.tsv", text=True, **kw)
    if entry == "run_fimo_parallel":
        with pytest.warns(UserWarning, match="q-value column is present but EMPTY"):
            return run_fimo_parallel(p, db, out, n_chunks=2, **kw)
    if entry == "run_sea":
        return run_sea(p, db, out, control=c, **kw)
    if entry == "run_ame":
        return run_ame(p, db, out, control=c, **kw)
    raise AssertionError(entry)


ENTRY_TOOL = {
    "run_streme": "streme",
    "run_tomtom": "tomtom",
    "match_count": "tomtom",
    "run_fimo": "fimo",
    "run_fimo_text": "fimo",
    "run_fimo_parallel": "fimo",
    "run_sea": "sea",
    "run_ame": "ame",
}


@pytest.mark.parametrize("entry", list(ENTRY_TOOL))
def test_every_entry_point_runs_the_binary_the_configuration_names(
    env, inputs, tmp_path, monkeypatch, entry
):
    """argument > MEME_BIN > PATH, as each wrapper actually launches it -- not
    only as find_tool answers. A wrapper that dropped `meme_bin=` on its way
    to find_tool would run MEME_BIN's binary here instead of the argument's."""
    tool = ENTRY_TOOL[entry]
    on_path = _exe(env.path_dir / tool)
    in_env = _exe(tmp_path / "env_bin" / tool)
    in_arg = _exe(tmp_path / "arg_bin" / tool)
    n = 2 if entry == "run_fimo_parallel" else 1

    _call(entry, inputs, tmp_path / "o1")
    assert env.tools_run() == [str(on_path)] * n

    monkeypatch.setenv("MEME_BIN", str(in_env.parent))
    env.calls.clear()
    _call(entry, inputs, tmp_path / "o2")
    assert env.tools_run() == [str(in_env)] * n

    env.calls.clear()
    _call(entry, inputs, tmp_path / "o3", meme_bin=in_arg.parent)
    assert env.tools_run() == [str(in_arg)] * n


@pytest.mark.parametrize("entry", list(ENTRY_TOOL))
def test_no_configured_binary_is_a_setup_error_before_anything_runs(
    env, inputs, tmp_path, monkeypatch, entry
):
    tool = ENTRY_TOOL[entry]
    with pytest.raises(MemeToolNotFound) as e:
        _call(entry, inputs, tmp_path / "o")
    assert str(e.value) == not_found(tool, "PATH")
    with pytest.raises(MemeToolNotFound) as e:
        _call(entry, inputs, tmp_path / "o", meme_bin=tmp_path / "nowhere")
    assert str(e.value) == not_found(tool, tmp_path / "nowhere", "PATH")
    assert env.calls == []

    # Positive control: the same call, once MEME_BIN names a directory with it.
    exe = _exe(tmp_path / "bin" / tool)
    monkeypatch.setenv("MEME_BIN", str(exe.parent))
    _call(entry, inputs, tmp_path / "o")
    assert set(env.tools_run()) == {str(exe)}


# ---------------------------------------------------------------------------
# 2. Defaults, as the binary receives them
# ---------------------------------------------------------------------------


@pytest.fixture
def meme_bin(env, tmp_path, monkeypatch):
    d = tmp_path / "meme_bin"
    for t in ALL_TOOLS:
        _exe(d / t)
    monkeypatch.setenv("MEME_BIN", str(d))
    return d


def test_run_streme_defaults_and_their_overrides(env, meme_bin, inputs, tmp_path):
    p, c = inputs["p"], inputs["c"]
    out = tmp_path / "s"
    run_streme(p, c, out)
    base = [str(meme_bin / "streme"), "--p", str(p), "--n", str(c), "--oc", str(out)]
    assert env.calls == [[*base, "--minw", "8", "--maxw", "15", "--dna"]]

    # Falsy but set values are sent: order=0 is a real order, not "unset".
    env.calls.clear()
    run_streme(p, c, out, minw=3, maxw=3, order=0, nmotifs=1, dna=False, extra=[])
    assert env.calls == [
        [*base, "--minw", "3", "--maxw", "3", "--order", "0", "--nmotifs", "1"]
    ]
    env.calls.clear()
    run_streme(p, c, out, thresh=0.01, extra=["--seed", "0"])
    assert env.calls == [
        [
            *base,
            "--minw",
            "8",
            "--maxw",
            "15",
            "--dna",
            "--thresh",
            "0.01",
            "--seed",
            "0",
        ]
    ]


def test_run_tomtom_and_match_count_defaults(env, meme_bin, inputs, tmp_path):
    db = inputs["db"]
    exe = str(meme_bin / "tomtom")
    out = tmp_path / "t"
    assert run_tomtom(db, db, out) == out / "tomtom.tsv"
    assert env.calls == [
        [
            exe,
            "-oc",
            str(out),
            "-thresh",
            "0.5",
            "-dist",
            "ed",
            "-min-overlap",
            "4",
            str(db),
            str(db),
        ]
    ]
    env.calls.clear()
    run_tomtom(db, [db, db], out, thresh=1, dist="pearson", min_overlap=0, no_ssc=True)
    assert env.calls == [
        [
            exe,
            "-oc",
            str(out),
            "-no-ssc",
            "-thresh",
            "1",
            "-dist",
            "pearson",
            "-min-overlap",
            "0",
            str(db),
            str(db),
            str(db),
        ]
    ]

    # match_count runs TOMTOM permissively (1.0, no-ssc) and filters at 0.1,
    # into a directory named for the target's directory and file, beside the query.
    env.calls.clear()
    assert match_count(db, db) == 2  # PLANTED1 and DECOY1 self-match, q < 1e-3
    default_out = db.parent / f"tomtom_vs_{db.parent.name}_{db.stem}"
    assert env.calls == [
        [
            exe,
            "-oc",
            str(default_out),
            "-no-ssc",
            "-thresh",
            "1.0",
            "-dist",
            "ed",
            "-min-overlap",
            "4",
            str(db),
            str(db),
        ]
    ]
    assert read_tomtom(default_out / "tomtom.tsv")["Query_ID"].tolist() == [
        "PLANTED1",
        "PLANTED1",
        "DECOY1",
        "DECOY1",
    ]
    # q_thresh is applied here, strictly: 0.000114617 counts at 0.000147364
    # (PLANTED1 only), and nothing counts at exactly PLANTED1's own q-value.
    assert match_count(db, db, q_thresh=0.000147364, outdir=tmp_path / "m") == 1
    assert match_count(db, db, q_thresh=0.000114617, outdir=tmp_path / "m") == 0


def test_match_count_default_outdir_for_a_target_with_no_parent_name(
    env, meme_bin, inputs, monkeypatch
):
    """A bare `streme.txt` in cwd has parent name "", so the stem names it."""
    db = inputs["db"]
    (env.cwd / "streme.txt").write_text(db.read_text())
    assert match_count(db, "streme.txt") == 2
    assert _arg(env.calls[0], "-oc") == str(db.parent / "tomtom_vs_streme")


def test_run_fimo_defaults_in_both_modes(env, meme_bin, inputs, tmp_path):
    p, db = inputs["p"], inputs["db"]
    exe = str(meme_bin / "fimo")
    out = tmp_path / "f" / "hits.tsv"
    run_fimo(p, db, out)
    work = out.parent / ".hits_fimo_oc"
    assert env.calls == [
        [
            exe,
            "--oc",
            str(work),
            "--thresh",
            "1e-4",
            "--max-stored-scores",
            "100000",
            str(db),
            str(p),
        ]
    ]
    assert out.read_text() == REAL_FIMO_OC_TSV.split("\n\n")[0] + "\n"

    # --text takes no cap: max_stored_scores is not sent there.
    env.calls.clear()
    run_fimo(p, db, out, text=True, thresh=1e-4, max_stored_scores=7)
    assert env.calls == [[exe, "--text", "--thresh", "0.0001", str(db), str(p)]]
    assert out.read_text() == REAL_FIMO_TEXT


def test_run_fimo_parallel_default_chunking(env, meme_bin, inputs, tmp_path):
    p, db = inputs["p"], inputs["db"]
    out = tmp_path / "fp"
    with pytest.warns(UserWarning, match="q-value column is present but EMPTY"):
        merged = run_fimo_parallel(p, db, out)
    exe = str(meme_bin / "fimo")
    assert env.calls == [
        [exe, "--text", "--thresh", "1e-4", str(db), str(out / f"chunk_{i}.fa")]
        for i in range(4)
    ]
    assert merged.read_text() == FIMO_HEADER + "".join(
        REAL_FIMO_TEXT.splitlines(keepends=True)[1:] * 4
    )
    # More chunks than records: one per record, never an empty one.
    assert [c.name for c in split_fasta(p, tmp_path / "sp", 50)] == [
        f"chunk_{i}.fa" for i in range(6)
    ]


def test_run_sea_defaults_and_threshold_flags(env, meme_bin, inputs, tmp_path):
    p, c, db = inputs["p"], inputs["c"], inputs["db"]
    exe = str(meme_bin / "sea")
    out = tmp_path / "sea"
    assert run_sea(p, db, out) == out / "sea.tsv"
    assert env.calls == [[exe, "--text", "--p", str(p), "--m", str(db)]]
    assert read_sea(out / "sea.tsv")["ID"].tolist() == ["PLANTED1", "DECOY1"]

    cases = {
        "evalue": [],
        "qvalue": ["--qvalue"],
        "pvalue": ["--pvalue"],
    }
    for on, flag in cases.items():
        env.calls.clear()
        run_sea(p, db, out, control=c, thresh=0.5, threshold_on=on, order=0, seed=0)
        assert env.calls == [
            [
                exe,
                "--text",
                "--p",
                str(p),
                "--n",
                str(c),
                "--m",
                str(db),
                "--thresh",
                "0.5",
                *flag,
                "--order",
                "0",
                "--seed",
                "0",
            ]
        ], on
    # threshold_on without thresh still sends the flag. SEA 5.5.9's threshold
    # default is then 0.05 on that statistic (its --help: "default: E-value= 10
    # (0.05 if --qvalue or --pvalue given)"), not the E <= 10 that run_sea's
    # docstring states for thresh=None; on the corpus, DECOY1 (q = 0.989) is
    # reported without --qvalue and omitted with it.
    env.calls.clear()
    run_sea(p, db, out, threshold_on="qvalue", text=False)
    assert env.calls == [
        [exe, "--oc", str(out), "--p", str(p), "--m", str(db), "--qvalue"]
    ]


def test_run_ame_control_has_no_default(env, meme_bin, inputs, tmp_path):
    """AME without --control ranks by input order (ame.py docstring); the
    keyword is required so that cannot happen by omission."""
    p, c, db = inputs["p"], inputs["c"], inputs["db"]
    exe = str(meme_bin / "ame")
    out = tmp_path / "ame"
    with pytest.raises(TypeError) as e:
        run_ame(p, db, out)
    # Python's message names the function by its __name__, which is not ours to
    # pin: under mutmut it is the trampoline's `x_run_ame__mutmut_orig`, and the
    # whole-message form aborted the PR's mutation-smoke stats run. What IS ours
    # is which argument is required, and that nothing else is missing.
    assert str(e.value).endswith(
        "() missing 1 required keyword-only argument: 'control'"
    )
    assert env.calls == []

    run_ame(p, db, out, control=c)
    run_ame(p, db, out, control=AME_SHUFFLE, seed=0)
    run_ame(p, db, out, control=None, evalue_report_threshold=0.5, text=False)
    assert env.calls == [
        [exe, "--text", "--control", str(c), str(p), str(db)],
        [exe, "--text", "--control", "--shuffle--", "--seed", "0", str(p), str(db)],
        [exe, "--oc", str(out), "--evalue-report-threshold", "0.5", str(p), str(db)],
    ]


# ---------------------------------------------------------------------------
# 3. Invalid and conflicting values: refused before launch, message pinned
# ---------------------------------------------------------------------------


def test_run_streme_refusals_and_their_boundaries(env, meme_bin, inputs, tmp_path):
    p, c = inputs["p"], inputs["c"]
    out = tmp_path / "s"
    refused = {
        "nmotifs+thresh": (
            dict(nmotifs=3, thresh=0.05),
            "nmotifs and thresh are mutually exclusive: STREME's --nmotifs "
            "overrides --thresh when > 0, so passing both makes thresh inert "
            "and the run stops at a fixed count regardless of significance. "
            "Pass one.",
        ),
        "nmotifs=0": (dict(nmotifs=0), "nmotifs must be positive, got 0"),
        "minw=2": (dict(minw=2), "minw must be >= 3 (STREME's floor), got 2"),
        "maxw<minw": (dict(minw=9, maxw=8), "maxw (8) is below minw (9)"),
    }
    for name, (kw, msg) in refused.items():
        with pytest.raises(ValueError) as e:
            run_streme(p, c, out, **kw)
        assert str(e.value) == msg, name
    assert env.calls == []
    assert not out.exists(), "a refused configuration created outdir"

    # Positive controls: each boundary value itself is accepted.
    for kw in (dict(nmotifs=1), dict(minw=3, maxw=3), dict(minw=8, maxw=8)):
        assert run_streme(p, c, out, **kw) == out / "streme.txt"
    assert len(env.calls) == 3


def test_run_sea_refusals_and_their_boundaries(env, meme_bin, inputs, tmp_path):
    p, db = inputs["p"], inputs["db"]
    out = tmp_path / "sea"
    refused = [
        (
            dict(threshold_on="EVALUE"),
            "threshold_on must be one of ['evalue', 'pvalue', 'qvalue'], got 'EVALUE'",
        ),
        (dict(thresh=0), "thresh must be positive, got 0"),
        (dict(thresh=-1.0), "thresh must be positive, got -1.0"),
        (
            dict(thresh=1.5, threshold_on="qvalue"),
            "thresh must be in (0, 1] when threshold_on='qvalue', got 1.5; "
            "only an E-value threshold may exceed 1",
        ),
        (
            dict(thresh=2, threshold_on="pvalue"),
            "thresh must be in (0, 1] when threshold_on='pvalue', got 2; "
            "only an E-value threshold may exceed 1",
        ),
    ]
    for kw, msg in refused:
        with pytest.raises(ValueError) as e:
            run_sea(p, db, out, **kw)
        assert str(e.value) == msg, kw
    assert env.calls == []
    assert not out.exists()

    # Positive controls at each boundary.
    for kw in (
        dict(thresh=1, threshold_on="qvalue"),
        dict(thresh=1.0, threshold_on="pvalue"),
        dict(thresh=1000, threshold_on="evalue"),
        dict(thresh=5e-324),
    ):
        assert run_sea(p, db, out, **kw) == out / "sea.tsv"
    assert len(env.calls) == 4


def test_match_count_threshold_order_is_enforced(env, meme_bin, inputs, tmp_path):
    db = inputs["db"]
    with pytest.raises(ValueError) as e:
        match_count(db, db, q_thresh=0.5, tomtom_thresh=0.4, outdir=tmp_path / "m")
    assert str(e.value) == (
        "tomtom_thresh (0.4) is below q_thresh (0.5): TOMTOM would discard "
        "matches this function is meant to count, and the count would silently "
        "be a floor rather than the answer"
    )
    assert env.calls == []
    assert not (tmp_path / "m").exists()
    # Positive control: equal thresholds are consistent.
    assert match_count(db, db, q_thresh=0.5, tomtom_thresh=0.5, outdir=tmp_path / "m")
    assert _arg(env.calls[0], "-thresh") == "0.5"


def test_run_fimo_parallel_refuses_zero_chunks(env, meme_bin, inputs, tmp_path):
    p, db = inputs["p"], inputs["db"]
    for n in (0, -1):
        with (
            pytest.warns(UserWarning),
            pytest.raises(ValueError) as e,
        ):
            run_fimo_parallel(p, db, tmp_path / "fp", n_chunks=n)
        assert str(e.value) == f"n_chunks must be >= 1, got {n}"
    assert env.calls == []
    # Positive control: one chunk is one FIMO.
    with pytest.warns(UserWarning):
        run_fimo_parallel(p, db, tmp_path / "fp", n_chunks=1)
    assert len(env.calls) == 1


# A threshold FIMO 5.5.9 reads as zero (C atof: "le-4" with a letter l, any
# non-number, 0, a negative, NaN): it exits 0 having reported nothing, exactly
# as for a genuine no-hit scan, measured on 2026-12-15.
FIMO_ZERO_THRESHOLDS = ["le-4", "abc", 0, -1e-4, math.nan]


@pytest.mark.xfail(
    strict=True,
    raises=DID_NOT_RAISE,
    reason="run_fimo passes a thresh FIMO reads as 0; the scan returns 'no hits'",
)
def test_run_fimo_refuses_a_threshold_fimo_reads_as_zero(
    env, meme_bin, inputs, tmp_path
):
    """fimo.py:187 (--text) and :214 (--oc): `thresh` goes to FIMO as `str(thresh)` unchecked.
    FIMO reads `--thresh le-4` (a typo of 1e-4), `abc`, `0`, `-1e-4` or `nan`
    as 0, exits 0 and writes no hit, so run_fimo returns an empty table and
    build_feature_matrix the all-zero matrix: a "no motif occurs anywhere"
    result from a configuration slip. run_sea refuses `thresh <= 0`."""
    p, db = inputs["p"], inputs["db"]
    env.reply["fimo"] = (0, "", REAL_FIMO_OC_NO_HITS)
    out = tmp_path / "f" / "hits.tsv"
    # Today: each returns FIMO's empty "no hits" table (the replay above).
    for thresh in FIMO_ZERO_THRESHOLDS:
        for text in (False, True):
            assert run_fimo(p, db, out, thresh=thresh, text=text).read_text() == ""

    # Positive control: a real threshold runs and its hits come back.
    env.reply.clear()
    env.calls.clear()
    assert run_fimo(p, db, out, thresh="1e-4").read_text().startswith(FIMO_HEADER)
    assert len(env.calls) == 1

    env.calls.clear()
    for thresh in FIMO_ZERO_THRESHOLDS:
        for text in (False, True):
            with pytest.raises(ValueError):
                run_fimo(p, db, out, thresh=thresh, text=text)
    assert env.calls == []


@pytest.mark.xfail(
    strict=True,
    raises=DID_NOT_RAISE,
    reason="run_fimo_parallel passes a thresh FIMO reads as 0; merged table is empty",
)
def test_run_fimo_parallel_refuses_a_threshold_fimo_reads_as_zero(
    env, meme_bin, inputs, tmp_path
):
    """fimo.py:340, the same unchecked `str(thresh)` as run_fimo, sent to
    every chunk: the merged fimo.tsv is empty, which reads as no hits."""
    p, db = inputs["p"], inputs["db"]
    env.reply["fimo"] = (0, "", None)  # `fimo --text --thresh abc`: no stdout
    with pytest.warns(UserWarning):
        merged = run_fimo_parallel(p, db, tmp_path / "fp", thresh="abc")
    assert merged.read_text() == ""
    # Positive control.
    env.reply.clear()
    with pytest.warns(UserWarning):
        merged = run_fimo_parallel(p, db, tmp_path / "fp", thresh="1e-4")
    assert merged.read_text().startswith(FIMO_HEADER)

    env.calls.clear()
    for thresh in FIMO_ZERO_THRESHOLDS:
        with pytest.warns(UserWarning), pytest.raises(ValueError):
            run_fimo_parallel(p, db, tmp_path / "fp", thresh=thresh)
    assert env.calls == []


@pytest.mark.xfail(
    strict=True,
    raises=DID_NOT_RAISE,
    reason="run_fimo passes max_stored_scores < 1, which FIMO ignores: no cap at all",
)
def test_run_fimo_refuses_a_max_stored_scores_below_one(
    env, meme_bin, inputs, tmp_path
):
    """fimo.py:215-216 sends `--max-stored-scores` unchecked. FIMO 5.5.9 answers
    0 or a negative with "Warning: The maximum size of the heap cannot be
    decreased." and keeps its default heap, exit 0 -- so the docstring's "FIMO
    keeps at most `max_stored_scores` hits" silently does not hold (188 rows
    for `--max-stored-scores 0` on the corpus; 1 segfaults, rc -11)."""
    p, db = inputs["p"], inputs["db"]
    out = tmp_path / "hits.tsv"
    # Positive control: a cap reaches FIMO.
    run_fimo(p, db, out, max_stored_scores=10)
    assert _arg(env.calls[-1], "--max-stored-scores") == "10"
    env.calls.clear()
    for cap in (0, -5):
        with pytest.raises(ValueError):
            run_fimo(p, db, out, max_stored_scores=cap)
    assert env.calls == []


@pytest.mark.xfail(
    strict=True,
    raises=AmeError,
    reason="run_ame raises AmeError when no motif passes the report threshold",
)
def test_run_ame_with_no_motif_passing_the_threshold_is_an_empty_result(
    env, meme_bin, inputs, tmp_path
):
    """ame.py:164-175: when no motif passes `--evalue-report-threshold`, AME
    5.5.9 exits 0 and writes no header at all -- a blank line and its
    provenance trailer (REAL_AME_NONE_PASS). That is not `rank\\t...`, so
    run_ame raises "ame exited 0 but produced no results table". read_ame's
    and run_ame's docstrings promise an empty frame for "none passed", and
    run_sea returns one for the same configuration (SEA writes its header)."""
    p, c, db = inputs["p"], inputs["c"], inputs["db"]
    out = tmp_path / "ame"
    # Positive control: the default threshold, both motifs pass.
    tsv = run_ame(p, db, out, control=c)
    assert read_ame(tsv)["motif_ID"].tolist() == ["PLANTED1", "DECOY1"]

    env.reply["ame"] = (0, REAL_AME_NONE_PASS, None)
    tsv = run_ame(p, db, out, control=c, evalue_report_threshold=1e-300)
    df = read_ame(tsv)
    assert len(df) == 0
    assert set(AME_DTYPES) <= set(df.columns)


@pytest.mark.xfail(
    strict=True,
    raises=DID_NOT_RAISE,
    reason="run_ame launches AME with evalue_report_threshold <= 0 or NaN",
)
def test_run_ame_refuses_a_report_threshold_no_motif_can_pass(
    env, meme_bin, inputs, tmp_path
):
    """ame.py:146-147 sends `--evalue-report-threshold` unchecked. AME 5.5.9
    takes 0, -1 and nan (and `abc`) with exit 0 and reports nothing, the same
    bytes as a real "none passed" run. Today that surfaces as the misleading
    "exited 0 but produced no results table"; with the defect above fixed it
    would be a silent "nothing enriched". run_sea refuses the same values
    (`not thresh > 0`, NaN included, sea.py:155)."""
    p, c, db = inputs["p"], inputs["c"], inputs["db"]
    out = tmp_path / "ame"
    # Positive control: a strict but valid threshold reaches AME.
    run_ame(p, db, out, control=c, evalue_report_threshold=0.5)
    assert _arg(env.calls[-1], "--evalue-report-threshold") == "0.5"

    env.calls.clear()
    for bad in (0, -1.0, math.nan):
        with pytest.raises(ValueError):
            run_ame(p, db, out, control=c, evalue_report_threshold=bad)
    assert env.calls == []
