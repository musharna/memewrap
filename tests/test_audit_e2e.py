"""End-to-end audit: the public API driven across module boundaries.

Every test here enters through a name exported by `memewrap` and follows the
data into the next public call: `require_tools` -> `run_streme` ->
`verify_meme_db` -> `match_count` / `run_fimo` -> `build_feature_matrix`, and
`run_sea` / `run_ame` -> `read_sea` / `read_ame`. The per-module suites pin each
wrapper's own decisions; these pin what one stage hands the next.

## What is real and what is replayed

The MEME binaries are replaced at the subprocess boundary, `subprocess.run` and
`subprocess.Popen` both, by `FakeMeme`. It records each argv and then runs a
real stub process with the wrapper's OWN keyword arguments (`text=True`,
`capture_output=True`, `stdout=fh`, ...), so decoding, pipes and exit statuses
behave as they would around the real binary. The stub writes raw bytes, so
output that is not UTF-8 reaches the wrapper as it would from MEME.

The bytes replayed are MEME 5.5.9's: the table layouts, headers and trailers
are those the per-module suites captured from bioconda MEME 5.5.9 (see the
fixtures in test_sea.py, test_ame.py, test_tomtom.py, test_fimo.py and
test_streme.py), with motif and sequence names changed to this corpus's. Where
a replay encodes a belief about the binary that this file did not observe
itself, the comment beside it says whose observation it is. No real MEME binary
was run for this file.

## Strict xfails

Each `xfail(strict=True)` test reproduces a defect on `main`; `raises=` names
the exception the defect produces, so the test can only "xfail" for the stated
reason, and turns into a failure (XPASS) the day the defect is fixed. Each one
also carries a positive control that passes today.
"""

from __future__ import annotations

import contextlib
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from conftest import write_fasta
from memewrap import (
    DEFAULT_TOOLS,
    ENRICHMENT_TOOLS,
    AmeError,
    FimoError,
    MemeToolNotFound,
    MotifDb,
    SeaError,
    StremeError,
    TomtomError,
    build_feature_matrix,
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
    verify_meme_db,
)
from memewrap.fimo import NO_QVALUES_IN_TEXT_MODE

ALL_TOOLS = DEFAULT_TOOLS + ENRICHMENT_TOOLS

# --------------------------------------------------------------------------
# Replayed MEME 5.5.9 output
# --------------------------------------------------------------------------

# The opening lines of a STREME 5.5.9 streme.txt, verbatim from test_streme.py,
# then the MEME-format body STREME writes after them, for two motifs.
STREME_HEAD = (
    "*" * 80 + "\n"
    "STREME - Sensitive, Thorough, Rapid, Enriched Motif Elicitation\n"
    + "*"
    * 80
    + "\n"
    "MEME version 5.5.9 (Release date: Fri Nov 21 15:33:51 2025 -0800)\n"
)
M1, M2 = "1-TGTCTCTC", "2-GATTACAG"


def _pwm_rows(consensus: str) -> str:
    return "".join(
        " ".join("0.997" if b == base else "0.001" for b in "ACGT") + "\n"
        for base in consensus
    )


def _meme_body(motifs: dict[str, str]) -> str:
    out = (
        "\nALPHABET= ACGT\n\nstrands: + -\n\n"
        "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
    )
    for name, consensus in motifs.items():
        out += (
            f"MOTIF {name} alt_{name}\n"
            f"letter-probability matrix: alength= 4 w= {len(consensus)} "
            f"nsites= 100 E= 1e-30\n{_pwm_rows(consensus)}\n"
        )
    return out


STREME_TXT = STREME_HEAD + _meme_body({M1: "TGTCTCTC", M2: "GATTACAG"})


def write_db(path: Path, motifs: dict[str, str]) -> Path:
    """A hand-written MEME version 4 database, as conftest writes its own."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("MEME version 4\n" + _meme_body(motifs))
    return path


# TOMTOM 5.5.9's tomtom.tsv: header, rows, a blank line, provenance.
TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)
TT_TRAILER = (
    "\n"
    "# Tomtom (Motif Comparison Tool): Version 5.5.9 compiled on May 27 2026 at 12:41:21\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/tomtom-output-format.html.\n"
    "# tomtom -oc o q.meme t.meme\n"
)


def tt_table(rows: list[tuple[str, str, str]]) -> str:
    """(query, target, q-value) rows in TOMTOM 5.5.9's layout."""
    body = "".join(
        f"{q}\t{t}\t0\t3.05173e-05\t3.05173e-05\t{qv}\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
        for q, t, qv in rows
    )
    return TT_HEADER + body + TT_TRAILER


# FIMO 5.5.9: the same header in both modes; --text leaves q-value empty, --oc
# fills it and appends a blank line and provenance, which run_fimo strips.
FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
FIMO_TRAILER = (
    "\n"
    "# FIMO (Find Individual Motif Occurrences): Version 5.5.9 compiled on May 27 2026 at 12:41:17\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/fimo-output-format.html#tsv_results.\n"
    "# fimo --oc oc --thresh 1e-4 --max-stored-scores 100000 m.meme s.fa\n"
)

# (motif, sequence, score, q-value) per hit. s1 carries M1 twice, the weaker
# site first, so the matrix must take the MAX (16), not the first (9.5); s3
# carries nothing.
HITS = [
    (M1, "s1", "9.5", "0.0131"),
    (M1, "s1", "16", "0.00022"),
    (M1, "s2", "12.25", "0.00071"),
    (M2, "s2", "7.5", "0.0402"),
]


def fimo_rows(hits, *, text: bool) -> str:
    """FIMO's rows for `hits`, or "" (no header either) when there are none --
    what FIMO 5.5.9 writes for a scan without a hit (LESSONS.md, 2026-12-12)."""
    if not hits:
        return ""
    return FIMO_HEADER + "".join(
        f"{m}\talt_{m}\t{s}\t5\t12\t+\t{sc}\t1.47e-05\t{'' if text else qv}\tACGTACGT\n"
        for m, s, sc, qv in hits
    )


# SEA 5.5.9 and AME 5.5.9 --text tables. Both copy the motif file's path into
# a column (SEA's DB, AME's motif_DB) as it was given on the command line:
# test_sea.py's and test_ame.py's fixtures show `db.meme` for `--m db.meme`,
# and memewrap/_table.py records the same measurement.
SEA_HEADER = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
)
SEA_STATS = [
    "156\t86.67\t0\t0.00\t157\t16\t1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23",
    "12\t6.67\t24\t13.33\t0.52\t-1e-06\t9.89e-1\t-0.01\t1.98e0\t0.68\t9.89e-1\t-0.01",
]
SEA_TRAILER = (
    "\n"
    "# SEA (Simple Enrichment Analysis): Version 5.5.9 compiled on May 27 2026 at 12:41:20\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/sea-output-format.html.\n"
    "# sea --text --p p.fa --n c.fa --m db.meme\n"
)
AME_HEADER = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
)
AME_STATS = [
    "4.37e-97\t8.08e-95\t1.62e-94\t185\t200\t200\t200\t222\t185\t92.50\t0\t0.00",
    "1.00e0\t1.00e0\t2.00e0\t1\t200\t200\t200\t224\t0\t0.00\t1\t0.50",
]
AME_TRAILER = (
    "\n"
    "# AME (Analysis of Motif Enrichment): Version 5.5.9 compiled on May 27 2026 at 12:40:54\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/ame-output-format.html.\n"
    "# ame --text --control c.fa p.fa db.meme\n"
)


def sea_table(db: str, ids: list[str]) -> str:
    rows = "".join(
        f"{i + 1}\t{db}\t{m}\talt_{m}\tTGTCTCTC\t{SEA_STATS[i]}\n"
        for i, m in enumerate(ids)
    )
    return SEA_HEADER + rows + SEA_TRAILER


def ame_table(db: str, ids: list[str]) -> str:
    rows = "".join(
        f"{i + 1}\t{db}\t{m}\talt_{m}\tTGTCTCTC\t{AME_STATS[i]}\n"
        for i, m in enumerate(ids)
    )
    return AME_HEADER + rows + AME_TRAILER


# --------------------------------------------------------------------------
# The fake MEME suite
# --------------------------------------------------------------------------

_REAL_RUN = subprocess.run
_REAL_POPEN = subprocess.Popen

# Writes the bytes it is handed (hex-encoded, so any byte survives argv) and
# exits with the status it is handed.
_STUB = (
    "import sys; sys.stdout.buffer.write(bytes.fromhex(sys.argv[1])); "
    "sys.stderr.buffer.write(bytes.fromhex(sys.argv[2])); sys.exit(int(sys.argv[3]))"
)


@dataclass
class Reply:
    """What one MEME invocation does: its streams, its exit status, and the
    files it writes into its --oc / -oc directory."""

    stdout: str | bytes = ""
    stderr: str | bytes = ""
    returncode: int = 0
    oc_files: dict[str, str] = field(default_factory=dict)


def _bytes(x: str | bytes) -> bytes:
    return x if isinstance(x, bytes) else x.encode()


def _after(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


@dataclass
class FakeMeme:
    """Stands in for every MEME binary at `subprocess.run` and `subprocess.Popen`.

    `replies[tool]` is a Reply, or a function of the argv returning one. The
    tool is the argv[0] BASENAME, so the fake answers whichever path the
    wrapper resolved; tests that care which path that was assert `argvs`.
    """

    bindir: Path
    replies: dict[str, Reply | Callable[[list[str]], Reply]] = field(
        default_factory=dict
    )
    argvs: list[list[str]] = field(default_factory=list)

    def exe(self, tool: str) -> str:
        return str(self.bindir / tool)

    def _stub(self, cmd) -> list[str]:
        argv = [str(a) for a in cmd]
        self.argvs.append(argv)
        reply = self.replies[Path(argv[0]).name]
        if callable(reply):
            reply = reply(argv)
        for flag in ("--oc", "-oc"):
            if flag in argv:
                oc = Path(_after(argv, flag))
                oc.mkdir(parents=True, exist_ok=True)
                for name, body in reply.oc_files.items():
                    (oc / name).write_text(body)
        return [
            sys.executable,
            "-I",
            "-S",
            "-c",
            _STUB,
            _bytes(reply.stdout).hex(),
            _bytes(reply.stderr).hex(),
            str(reply.returncode),
        ]

    def run(self, cmd, **kwargs):
        return _REAL_RUN(self._stub(cmd), **kwargs)

    def popen(self, cmd, **kwargs):
        # subprocess.run itself calls the module's Popen, which is this
        # function while patched: the stub it launches goes straight through.
        if list(cmd)[:1] == [sys.executable]:
            return _REAL_POPEN(cmd, **kwargs)
        return _REAL_POPEN(self._stub(cmd), **kwargs)


def _streme_reply(argv: list[str]) -> Reply:
    return Reply(stderr="", oc_files={"streme.txt": STREME_TXT})


def _tomtom_reply(argv: list[str]) -> Reply:
    # The STREME motif matches the planted reference; the second STREME motif
    # matches the decoy only weakly (q = 0.2) and the reference not at all.
    rows = [
        (M1, "PLANTED1", "6.10347e-05"),
        (M2, "DECOY1", "0.2"),
        (M2, "PLANTED1", "0.999992"),
    ]
    return Reply(oc_files={"tomtom.tsv": tt_table(rows)})


def _fimo_reply(hits) -> Callable[[list[str]], Reply]:
    def reply(argv: list[str]) -> Reply:
        names = {
            line[1:].split()[0]
            for line in Path(argv[-1]).read_text().splitlines()
            if line.startswith(">")
        }
        mine = [h for h in hits if h[1] in names]
        if "--text" in argv:
            return Reply(stdout=fimo_rows(mine, text=True))
        body = fimo_rows(mine, text=False)
        return Reply(
            oc_files={"fimo.tsv": body + FIMO_TRAILER if body else FIMO_TRAILER}
        )

    return reply


def _sea_reply(ids: list[str]) -> Callable[[list[str]], Reply]:
    return lambda argv: Reply(stdout=sea_table(_after(argv, "--m"), ids))


def _ame_reply(ids: list[str]) -> Callable[[list[str]], Reply]:
    # AME takes the motif files last, positionally.
    return lambda argv: Reply(stdout=ame_table(argv[-1], ids))


def _make_tools(d: Path) -> Path:
    """Executable files named like the MEME tools, so the real find_tool
    resolves them. Each exits 99 if it is ever run: a patch that did not bind
    fails loudly instead of reaching a real binary."""
    d.mkdir(parents=True, exist_ok=True)
    for t in ALL_TOOLS:
        exe = d / t
        exe.write_text(
            "#!/bin/sh\necho 'stub ran: subprocess is not patched' >&2\nexit 99\n"
        )
        exe.chmod(0o755)
    return d


@pytest.fixture
def meme(tmp_path, monkeypatch) -> FakeMeme:
    fake = FakeMeme(_make_tools(tmp_path / "meme_bin"))
    fake.replies = {
        "streme": _streme_reply,
        "tomtom": _tomtom_reply,
        "fimo": _fimo_reply(HITS),
        "sea": _sea_reply(["PLANTED1", "DECOY1"]),
        "ame": _ame_reply(["PLANTED1", "DECOY1"]),
    }
    # Only meme_bin= or MEME_BIN can find a tool: PATH holds none.
    empty = tmp_path / "empty_path"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setattr(subprocess, "run", fake.run)
    monkeypatch.setattr(subprocess, "Popen", fake.popen)
    return fake


@dataclass
class Inputs:
    root: Path
    primary: Path
    control: Path
    db: Path


@pytest.fixture
def inputs(tmp_path) -> Inputs:
    seqs = [("s1", "ACGT" * 10), ("s2", "TGCA" * 10), ("s3", "GGCC" * 10)]
    return Inputs(
        root=tmp_path,
        primary=write_fasta(tmp_path / "primary.fa", seqs),
        control=write_fasta(tmp_path / "control.fa", [("c1", "AATT" * 10)]),
        db=write_db(
            tmp_path / "db" / "planted.meme",
            {"PLANTED1": "TGTCTCTC", "DECOY1": "GATTACAG"},
        ),
    )


def _not_found(tool: str) -> str:
    return (
        f"MEME-suite tool {tool!r} not found (searched: PATH). "
        f"Point at the install with the MEME_BIN environment variable or the "
        f"meme_bin= argument, e.g. MEME_BIN=~/miniconda3/envs/meme-suite/bin"
    )


# --------------------------------------------------------------------------
# Tool resolution reaches the process every entry point launches
# --------------------------------------------------------------------------

ENTRY_POINTS = {
    "run_streme": (
        "streme",
        lambda i, **kw: run_streme(i.primary, i.control, i.root / "o", **kw),
    ),
    "run_tomtom": (
        "tomtom",
        lambda i, **kw: run_tomtom(i.db, i.db, i.root / "o", **kw),
    ),
    "match_count": (
        "tomtom",
        lambda i, **kw: match_count(i.db, i.db, outdir=i.root / "o", **kw),
    ),
    "run_fimo": (
        "fimo",
        lambda i, **kw: run_fimo(i.primary, i.db, i.root / "h.tsv", **kw),
    ),
    "run_fimo_parallel": (
        "fimo",
        lambda i, **kw: run_fimo_parallel(
            i.primary, i.db, i.root / "par", n_chunks=1, **kw
        ),
    ),
    "run_sea": (
        "sea",
        lambda i, **kw: run_sea(i.primary, i.db, i.root / "o", control=i.control, **kw),
    ),
    "run_ame": (
        "ame",
        lambda i, **kw: run_ame(i.primary, i.db, i.root / "o", control=i.control, **kw),
    ),
}


@pytest.mark.filterwarnings(f"ignore:{NO_QVALUES_IN_TEXT_MODE[:40]}:UserWarning")
@pytest.mark.parametrize("entry", sorted(ENTRY_POINTS))
def test_every_entry_point_launches_the_binary_its_lookup_resolved(
    entry, meme, inputs, monkeypatch, tmp_path
):
    """No MEME_BIN and no meme_bin: the setup error, whole, and nothing
    launched. MEME_BIN set: argv[0] is that directory's tool. meme_bin= given
    as well: argv[0] is meme_bin's tool, not MEME_BIN's."""
    tool, call = ENTRY_POINTS[entry]

    with pytest.raises(MemeToolNotFound) as e:
        call(inputs)
    assert str(e.value) == _not_found(tool)
    assert meme.argvs == []

    monkeypatch.setenv("MEME_BIN", str(meme.bindir))
    call(inputs)
    assert [a[0] for a in meme.argvs] == [meme.exe(tool)]

    pinned = _make_tools(tmp_path / "pinned")
    call(inputs, meme_bin=pinned)
    assert [a[0] for a in meme.argvs] == [meme.exe(tool), str(pinned / tool)]


def test_require_tools_reports_the_suite_every_wrapper_then_runs(meme, inputs):
    """require_tools is the setup check; the paths it returns are the ones the
    wrappers launch. A tool missing from meme_bin is named, and the check
    passes again once it is back."""
    found = require_tools(ALL_TOOLS, meme_bin=meme.bindir)
    assert found == {t: meme.bindir / t for t in ALL_TOOLS}

    run_sea(inputs.primary, inputs.db, inputs.root / "sea", meme_bin=meme.bindir)
    assert meme.argvs[-1][0] == str(found["sea"])

    (meme.bindir / "ame").unlink()
    with pytest.raises(MemeToolNotFound) as e:
        require_tools(ALL_TOOLS, meme_bin=meme.bindir)
    assert str(e.value) == (
        f"missing MEME-suite tools: ['ame'] (searched {meme.bindir} then PATH)"
    )


# --------------------------------------------------------------------------
# Discovery -> database check -> comparison
# --------------------------------------------------------------------------


def test_streme_motifs_pass_the_database_check_and_are_counted_by_tomtom(meme, inputs):
    """STREME's streme.txt is a MEME database to verify_meme_db, and match_count
    counts the STREME motifs matching the reference at q < q_thresh: M1 (q=6e-5)
    counts, M2 (best q=0.2) does not. TOMTOM ran permissively, so the table on
    disk still holds M2's match for a looser threshold."""
    bindir = meme.bindir
    out = inputs.root / "streme_out"
    streme_txt = run_streme(
        inputs.primary, inputs.control, out, nmotifs=2, meme_bin=bindir
    )
    assert streme_txt == out / "streme.txt"
    assert meme.argvs[-1] == [
        meme.exe("streme"),
        *("--p", str(inputs.primary), "--n", str(inputs.control), "--oc", str(out)),
        *("--minw", "8", "--maxw", "15", "--dna", "--nmotifs", "2"),
    ]

    db = verify_meme_db(streme_txt)
    assert db == MotifDb(path=streme_txt, n_motifs=2, meme_version="5.5.9", exists=True)
    assert db.require(expect_min=2) is db
    with pytest.raises(ValueError) as e:
        db.require(expect_min=3)
    assert str(e.value) == (
        f"{streme_txt} has 2 motifs, expected at least 3. A truncated download "
        f"parses cleanly and simply finds fewer hits, which reads as a biological result."
    )

    assert match_count(streme_txt, inputs.db, q_thresh=0.1, meme_bin=bindir) == 1
    tt_out = out / "tomtom_vs_db"
    assert meme.argvs[-1] == [
        meme.exe("tomtom"),
        *("-oc", str(tt_out), "-no-ssc", "-thresh", "1.0", "-dist", "ed"),
        *("-min-overlap", "4", str(streme_txt), str(inputs.db)),
    ]
    table = read_tomtom(tt_out / "tomtom.tsv")
    assert list(table["Query_ID"]) == [M1, M2, M2]
    assert list(table["Target_ID"]) == ["PLANTED1", "DECOY1", "PLANTED1"]
    assert table.loc[table["q-value"] < 0.5, "Query_ID"].nunique() == 2


def test_a_floor_threshold_is_refused_before_tomtom_runs_or_outdir_exists(meme, inputs):
    out = inputs.root / "never"
    with pytest.raises(ValueError) as e:
        match_count(
            inputs.db,
            inputs.db,
            q_thresh=0.5,
            tomtom_thresh=0.1,
            outdir=out,
            meme_bin=meme.bindir,
        )
    assert str(e.value) == (
        "tomtom_thresh (0.1) is below q_thresh (0.5): TOMTOM would discard "
        "matches this function is meant to count, and the count would silently "
        "be a floor rather than the answer"
    )
    assert meme.argvs == []
    assert not out.exists()

    assert (
        match_count(
            inputs.db,
            inputs.db,
            q_thresh=0.5,
            tomtom_thresh=0.5,
            outdir=out,
            meme_bin=meme.bindir,
        )
        == 2
    )
    assert meme.argvs[-1][meme.argvs[-1].index("-thresh") + 1] == "0.5"


# --------------------------------------------------------------------------
# Discovery -> scan -> feature matrix
# --------------------------------------------------------------------------

EXPECTED_X = [[16.0, 0.0], [12.25, 7.5], [0.0, 0.0]]


def test_streme_motifs_scanned_by_fimo_in_either_mode_give_one_feature_matrix(
    meme, inputs
):
    """The --oc scan (q-values) and the --text scan (none) of the same motifs
    give the same MAX-score matrix; s3, with no hit, is a zero row, and a gene
    the scan never saw is a zero row too."""
    bindir = meme.bindir
    motifs = run_streme(
        inputs.primary, inputs.control, inputs.root / "st", meme_bin=bindir
    )

    oc = run_fimo(inputs.primary, motifs, inputs.root / "hits.tsv", meme_bin=bindir)
    assert meme.argvs[-1] == [
        meme.exe("fimo"),
        *("--oc", str(inputs.root / ".hits_fimo_oc"), "--thresh", "1e-4"),
        *("--max-stored-scores", "100000", str(motifs), str(inputs.primary)),
    ]
    assert oc.read_text() == fimo_rows(HITS, text=False)  # trailer stripped

    text = run_fimo(
        inputs.primary, motifs, inputs.root / "text.tsv", text=True, meme_bin=bindir
    )
    assert meme.argvs[-1] == [
        meme.exe("fimo"),
        *("--text", "--thresh", "1e-4", str(motifs), str(inputs.primary)),
    ]
    assert text.read_text() == fimo_rows(HITS, text=True)

    genes, mot = ["s1", "s2", "s3"], [M1, M2]
    np.testing.assert_array_equal(build_feature_matrix(oc, genes, mot), EXPECTED_X)
    np.testing.assert_array_equal(build_feature_matrix(text, genes, mot), EXPECTED_X)
    np.testing.assert_array_equal(
        build_feature_matrix(oc, ["unscanned", "s2"], [M2, "no-such-motif"]),
        [[0.0, 0.0], [7.5, 0.0]],
    )


def test_a_parallel_scan_with_an_empty_first_chunk_gives_the_single_scan_matrix(
    meme, tmp_path
):
    """Round-robin dealing over three chunks puts s3 and s4 (no hits) in chunk
    0, for which FIMO writes nothing, not even its header; chunks 1 (s1) and 2
    (s2) each write a header. The merge must take ONE header, from chunk 1,
    and the matrix must equal the single-process scan's."""
    fa = write_fasta(
        tmp_path / "four.fa",
        # split_fasta deals records[i::3]: chunk 0 = s3, s4; 1 = s1; 2 = s2.
        [
            ("s3", "GGCC" * 10),
            ("s1", "ACGT" * 10),
            ("s2", "TGCA" * 10),
            ("s4", "CCGG" * 10),
        ],
    )
    motifs = write_db(tmp_path / "m.meme", {M1: "TGTCTCTC", M2: "GATTACAG"})
    outdir = tmp_path / "par"

    with pytest.warns(UserWarning) as w:
        merged = run_fimo_parallel(fa, motifs, outdir, n_chunks=3, meme_bin=meme.bindir)
    assert [str(x.message) for x in w] == [NO_QVALUES_IN_TEXT_MODE]
    assert merged == outdir / "fimo.tsv"
    assert meme.argvs == [
        [
            meme.exe("fimo"),
            "--text",
            "--thresh",
            "1e-4",
            str(motifs),
            str(outdir / f"chunk_{i}.fa"),
        ]
        for i in (0, 1, 2)
    ]
    assert (outdir / "fimo_0.txt").read_text() == ""
    assert (outdir / "fimo_2.txt").read_text() == fimo_rows(HITS[2:], text=True)
    assert merged.read_text() == fimo_rows(HITS, text=True)

    single = run_fimo(fa, motifs, tmp_path / "one.tsv", text=True, meme_bin=meme.bindir)
    genes = ["s1", "s2", "s3", "s4"]
    expected = [*EXPECTED_X, [0.0, 0.0]]
    np.testing.assert_array_equal(
        build_feature_matrix(single, genes, [M1, M2]), expected
    )
    np.testing.assert_array_equal(
        build_feature_matrix(merged, genes, [M1, M2]), expected
    )


# --------------------------------------------------------------------------
# Enrichment -> reader
# --------------------------------------------------------------------------


@pytest.mark.parametrize("tool", ["sea", "ame"])
def test_enrichment_tables_keep_the_motif_path_and_ids_as_the_run_gave_them(
    tool, meme, inputs
):
    """The motif file's path reaches the table's DB column as given, `#`
    included, and IDs that look like numbers or NA stay text. Regression guard
    for main's 098aff8 at the run -> read boundary; the decoy (q ~ 0.99) is
    present in the table and filtered out by the caller's threshold."""
    db = write_db(
        inputs.root / "run#2" / "db.meme", {"007": "TGTCTCTC", "NA": "GATTACAG"}
    )
    ids = ["007", "NA"]
    out = inputs.root / tool
    if tool == "sea":
        meme.replies["sea"] = _sea_reply(ids)
        tsv = run_sea(
            inputs.primary, db, out, control=inputs.control, meme_bin=meme.bindir
        )
        assert meme.argvs[-1] == [
            meme.exe("sea"),
            *(
                "--text",
                "--p",
                str(inputs.primary),
                "--n",
                str(inputs.control),
                "--m",
                str(db),
            ),
        ]
        df = read_sea(tsv)
        id_col, db_col, sig = "ID", "DB", "QVALUE"
        assert list(df["TP"]) == [156, 12]
        assert list(df["QVALUE"]) == pytest.approx([2.16e-76, 0.989], rel=1e-9, abs=0)
    else:
        meme.replies["ame"] = _ame_reply(ids)
        tsv = run_ame(
            inputs.primary, db, out, control=inputs.control, meme_bin=meme.bindir
        )
        assert meme.argvs[-1] == [
            meme.exe("ame"),
            *("--text", "--control", str(inputs.control), str(inputs.primary), str(db)),
        ]
        df = read_ame(tsv)
        id_col, db_col, sig = "motif_ID", "motif_DB", "adj_p-value"
        assert list(df["tests"]) == [185, 1]
        assert list(df["adj_p-value"]) == pytest.approx(
            [8.08e-95, 1.0], rel=1e-9, abs=0
        )

    assert tsv == out / f"{tool}.tsv"
    assert list(df[id_col]) == ids
    assert list(df[db_col]) == [str(db), str(db)]
    assert list(df.loc[df[sig] < 0.05, id_col]) == ["007"]


# --------------------------------------------------------------------------
# A failing stage leaves the next stage nothing to read
# --------------------------------------------------------------------------

FATAL = "FATAL: An error occurred reading the motif file."

FAILING = {
    # (tool, error type, call returning the output path, path the next stage reads)
    "run_streme": (
        "streme",
        StremeError,
        lambda i, b: run_streme(i.primary, i.control, i.root / "o", meme_bin=b),
    ),
    "run_tomtom": (
        "tomtom",
        TomtomError,
        lambda i, b: run_tomtom(i.db, i.db, i.root / "o", meme_bin=b),
    ),
    "run_fimo": (
        "fimo",
        FimoError,
        lambda i, b: run_fimo(i.primary, i.db, i.root / "h.tsv", meme_bin=b),
    ),
    "run_fimo_text": (
        "fimo",
        FimoError,
        lambda i, b: run_fimo(i.primary, i.db, i.root / "h.tsv", text=True, meme_bin=b),
    ),
    "run_sea": (
        "sea",
        SeaError,
        lambda i, b: run_sea(i.primary, i.db, i.root / "o", meme_bin=b),
    ),
    "run_ame": (
        "ame",
        AmeError,
        lambda i, b: run_ame(i.primary, i.db, i.root / "o", control=None, meme_bin=b),
    ),
}
OUTPUT = {
    "run_streme": "o/streme.txt",
    "run_tomtom": "o/tomtom.tsv",
    "run_fimo": "h.tsv",
    "run_fimo_text": "h.tsv",
    "run_sea": "o/sea.tsv",
    "run_ame": "o/ame.tsv",
}


@pytest.mark.parametrize("entry", sorted(FAILING))
def test_a_failed_rerun_raises_its_own_error_and_leaves_no_earlier_table(
    entry, meme, inputs
):
    """A good run, then a failing rerun into the same place. The rerun's error
    is the wrapper's own type carrying the binary's stderr, and the earlier
    run's table is gone, so the next stage cannot read it as this run's."""
    tool, err, call = FAILING[entry]
    good = call(inputs, meme.bindir)
    assert good == inputs.root / OUTPUT[entry]
    assert good.is_file()

    # STREME 5.5.9 truncates streme.txt to 0 bytes on a bad input
    # (test_streme.py); TOMTOM, FIMO, SEA and AME --text write nothing.
    files = {"streme.txt": ""} if tool == "streme" else {}
    meme.replies[tool] = Reply(stderr=f"{FATAL}\n", returncode=1, oc_files=files)
    with pytest.raises(err) as e:
        call(inputs, meme.bindir)
    assert str(e.value) == (
        f"{tool} exited 1\n  command: {' '.join(meme.argvs[-1])}\n  stderr: {FATAL}"
    )
    assert not good.exists()


# --------------------------------------------------------------------------
# Defects on main, as strict xfails
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="match_count's default outdir is keyed on the target's directory name, so targets in one directory overwrite each other's tomtom.tsv",
)
def test_match_count_keeps_each_targets_detail_when_targets_share_a_directory(
    meme, tmp_path
):
    """tomtom.py:191. The docstring: "outdir defaults to a directory beside
    the query, named for the target, so repeated calls with one query and many
    targets do not overwrite each other." A permutation test's null sets are
    usually files in ONE directory (nulls/null_1.meme, nulls/null_2.meme); both
    calls write query.parent/tomtom_vs_nulls, and the observed comparison's
    detail is replaced by the next null's."""
    meme.replies["tomtom"] = lambda argv: Reply(
        oc_files={
            "tomtom.tsv": tt_table([("PLANTED1", Path(argv[-1]).stem, "6.1e-05")])
        }
    )
    q = write_db(tmp_path / "q" / "query.meme", {"PLANTED1": "TGTCTCTC"})

    # Positive control: STREME outputs, one directory per target.
    a = write_db(tmp_path / "targ_a" / "streme.txt", {"A": "TGTCTCTC"})
    b = write_db(tmp_path / "targ_b" / "streme.txt", {"B": "TGTCTCTC"})
    assert match_count(q, a, meme_bin=meme.bindir) == 1
    assert match_count(q, b, meme_bin=meme.bindir) == 1
    assert [_after(argv, "-oc") for argv in meme.argvs] == [
        str(tmp_path / "q" / "tomtom_vs_targ_a"),
        str(tmp_path / "q" / "tomtom_vs_targ_b"),
    ]

    meme.argvs.clear()
    n1 = write_db(tmp_path / "nulls" / "null_1.meme", {"N1": "TGTCTCTC"})
    n2 = write_db(tmp_path / "nulls" / "null_2.meme", {"N2": "TGTCTCTC"})
    assert match_count(q, n1, meme_bin=meme.bindir) == 1
    assert match_count(q, n2, meme_bin=meme.bindir) == 1
    first, second = (_after(argv, "-oc") for argv in meme.argvs)
    assert first != second, f"both comparisons wrote {first}"
    assert list(read_tomtom(Path(first) / "tomtom.tsv")["Target_ID"]) == ["null_1"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="meme_bin='.' verifies ./streme but launches the bare name 'streme', which exec resolves on PATH",
)
def test_meme_bin_dot_launches_the_binary_it_verified(meme, inputs, monkeypatch):
    """tools.py:84-86. Path('.') / 'streme' is Path('streme'); find_tool checks
    the file in the working directory and returns the relative Path, and
    run_streme hands str() of it -- 'streme', no slash -- to subprocess.
    POSIX exec searches PATH for a name without a slash, so a different
    `streme` from the one verified runs, or none does."""
    cwd = inputs.root / "here"
    _make_tools(cwd)
    monkeypatch.chdir(cwd)

    # Positive control: an absolute meme_bin launches exactly its file.
    run_streme(inputs.primary, inputs.control, inputs.root / "a", meme_bin=str(cwd))
    assert meme.argvs[-1][0] == str(cwd / "streme")

    run_streme(inputs.primary, inputs.control, inputs.root / "b", meme_bin=".")
    argv0 = meme.argvs[-1][0]
    assert "/" in argv0, f"exec would search PATH for {argv0!r}"
    assert Path(argv0).resolve() == (cwd / "streme").resolve()


@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason="run_streme decodes STREME's stderr as strict UTF-8, so a bad-letter error naming a non-ASCII byte escapes as UnicodeDecodeError, not StremeError",
)
def test_a_streme_error_naming_a_non_ascii_byte_is_a_streme_error(meme, inputs):
    """streme.py:152 (`text=True`). STREME 5.5.9 names a bad sequence letter by
    its first byte alone, so a FASTA holding `µ` gets `unknown letter '\\xc2'`
    -- observed against real STREME 5.5.9 in open PR #37 and not re-run here.
    The caller gets UnicodeDecodeError from inside subprocess, with STREME's
    message lost and its truncated 0-byte streme.txt left in outdir."""
    out = inputs.root / "o"

    def bad_letter(letter: bytes) -> Reply:
        return Reply(
            stderr=b"ERROR: unknown letter '"
            + letter
            + b"' in sequence 1 of FASTA file.\n"
            b"ERROR: There was a problem reading the primary sequence file 'bad.fa'.\n",
            returncode=1,
            oc_files={"streme.txt": ""},
        )

    # Positive control: an ASCII bad letter is a StremeError, and no table.
    meme.replies["streme"] = bad_letter(b"o")
    with pytest.raises(StremeError) as e:
        run_streme(inputs.primary, inputs.control, out, meme_bin=meme.bindir)
    assert str(e.value).endswith(
        "  stderr: ERROR: unknown letter 'o' in sequence 1 of FASTA file.\n"
        "ERROR: There was a problem reading the primary sequence file 'bad.fa'."
    )
    assert not (out / "streme.txt").exists()

    meme.replies["streme"] = bad_letter(b"\xc2")
    with pytest.raises(StremeError) as e:
        run_streme(inputs.primary, inputs.control, out, meme_bin=meme.bindir)
    assert "in sequence 1 of FASTA file." in str(e.value)
    assert not (out / "streme.txt").exists()


@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason="run_sea decodes SEA's stdout as strict UTF-8, so a Latin-1 motif name SEA copies into its table crashes a successful run",
)
def test_a_sea_table_with_a_latin1_motif_name_is_returned_not_a_crash(meme, inputs):
    """sea.py:194 (`text=True`). SEA copies motif names into its --text table
    byte for byte (observed against real SEA 5.5.9 in open PR #32, not re-run
    here). A database written in Latin-1 (`caf\\xe9`) makes a run that exited 0
    raise UnicodeDecodeError, and no sea.tsv is written."""
    out = inputs.root / "sea"

    # Positive control: the same name in UTF-8 round-trips into read_sea.
    meme.replies["sea"] = _sea_reply(["café", "DECOY1"])
    tsv = run_sea(inputs.primary, inputs.db, out, meme_bin=meme.bindir)
    assert list(read_sea(tsv)["ID"]) == ["café", "DECOY1"]

    latin1 = sea_table(str(inputs.db), ["café", "DECOY1"]).encode("latin-1")
    meme.replies["sea"] = Reply(stdout=latin1)
    tsv = run_sea(inputs.primary, inputs.db, out, meme_bin=meme.bindir)
    assert tsv.read_bytes() == latin1


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_streme creates outdir before looking STREME up, so a missing binary leaves a new empty directory tree",
)
def test_a_missing_streme_leaves_outdir_as_it_was(meme, inputs):
    """streme.py:118 runs before streme.py:121. The docstring: "Arguments
    refused before launch leave `outdir` as it was." MemeToolNotFound is such
    a refusal, but outdir (and any missing parents) now exist."""
    out = inputs.root / "deep" / "streme_out"

    # Positive control: with STREME found, outdir is made and holds the table.
    run_streme(inputs.primary, inputs.control, out, meme_bin=meme.bindir)
    assert sorted(p.name for p in out.iterdir()) == ["streme.txt"]

    fresh = inputs.root / "deep2" / "streme_out"
    with pytest.raises(MemeToolNotFound) as e:
        run_streme(inputs.primary, inputs.control, fresh)
    assert str(e.value) == _not_found("streme")
    assert not (inputs.root / "deep2").exists()


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_fimo unlinks out_tsv before FIMO starts, so an out_tsv that names the motif file destroys the database",
)
def test_run_fimo_never_destroys_its_motif_database(meme, inputs):
    """fimo.py:171. Both input checks pass, then `out_tsv.unlink()` deletes the
    motif file, and the --oc copy writes FIMO's hits table where the database
    was. A swapped or copy-pasted argument costs the caller the database."""
    original = inputs.db.read_text()

    # Positive control: a separate out_tsv leaves the database untouched.
    hits = run_fimo(
        inputs.primary, inputs.db, inputs.root / "hits.tsv", meme_bin=meme.bindir
    )
    assert hits.read_text() == fimo_rows(HITS, text=False)
    assert inputs.db.read_text() == original

    with contextlib.suppress(ValueError, FimoError):
        run_fimo(inputs.primary, inputs.db, inputs.db, meme_bin=meme.bindir)
    assert inputs.db.read_text() == original


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="build_feature_matrix maps each ID to its LAST position, so a repeated gene ID's earlier rows read as no hit",
)
def test_a_repeated_gene_id_gets_its_scores_in_every_row(meme, inputs):
    """fimo.py:339. `{str(g): i for i, g in enumerate(gene_ids)}` keeps the
    last index of a repeated ID. The docstring promises rows "follow gene_ids
    exactly, so the caller's label vectors stay aligned"; with s1 listed twice
    (a gene in two label groups), the first s1 row is all zero."""
    hits = run_fimo(
        inputs.primary, inputs.db, inputs.root / "hits.tsv", meme_bin=meme.bindir
    )

    # Positive control: distinct IDs.
    np.testing.assert_array_equal(
        build_feature_matrix(hits, ["s1", "s2"], [M1]), [[16.0], [12.25]]
    )

    X = build_feature_matrix(hits, ["s1", "s2", "s1"], [M1])
    assert X.tolist() == [[16.0], [12.25], [16.0]]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_fimo's --oc copy drops every line starting with '#', so hits of a motif whose ID starts with '#' vanish",
)
def test_a_motif_id_starting_with_hash_survives_the_default_scan(meme, inputs):
    """fimo.py:210. FIMO's provenance trailer follows a blank line at the end of
    fimo.tsv, but run_fimo strips every `#` line, and a data row for motif `#1`
    begins with `#`. The --text scan keeps the row (positive control), the
    default --oc scan loses it, and build_feature_matrix reads "no hit"."""
    motifs = write_db(inputs.root / "hash.meme", {"#1": "TGTCTCTC"})
    meme.replies["fimo"] = _fimo_reply([("#1", "s1", "16", "0.00022")])

    text = run_fimo(
        inputs.primary, motifs, inputs.root / "t.tsv", text=True, meme_bin=meme.bindir
    )
    assert build_feature_matrix(text, ["s1"], ["#1"]).tolist() == [[16.0]]

    oc = run_fimo(inputs.primary, motifs, inputs.root / "o.tsv", meme_bin=meme.bindir)
    assert build_feature_matrix(oc, ["s1"], ["#1"]).tolist() == [[16.0]]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="read_tomtom drops every line starting with '#', so match_count returns 0 for a query motif whose ID starts with '#'",
)
def test_match_count_counts_a_query_motif_whose_id_starts_with_hash(meme, inputs):
    """_table.py:72, reached through match_count. TOMTOM's trailer follows a
    blank line, but every `#`-led line is dropped, and a row for query `#1`
    begins with `#`. _table.py's docstring acknowledges the case; match_count's
    does not, and returns 0 for a motif matching at q = 6.1e-05. `M#1`, with
    the `#` inside, is counted (positive control: main's 098aff8)."""
    for qid, expected_ok in (("M#1", True), ("#1", False)):
        meme.replies["tomtom"] = Reply(
            oc_files={"tomtom.tsv": tt_table([(qid, "PLANTED1", "6.1e-05")])}
        )
        q = write_db(inputs.root / f"{expected_ok}" / "q.meme", {qid: "TGTCTCTC"})
        assert match_count(q, inputs.db, meme_bin=meme.bindir) == 1, qid


@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason="match_count accepts q_thresh=nan (every comparison with NaN is False) and returns 0 matches instead of raising",
)
def test_match_count_refuses_a_nan_threshold(meme, inputs):
    """tomtom.py:180. `tomtom_thresh < nan` is False, so the guard passes, TOMTOM
    runs, and `q-value < nan` keeps no row: the count is 0 for a self-match at
    q = 6.1e-05, indistinguishable from "nothing matched"."""
    out = inputs.root / "o"
    # Positive control: the same run at a real threshold counts both motifs.
    assert (
        match_count(
            inputs.db, inputs.db, q_thresh=0.5, outdir=out, meme_bin=meme.bindir
        )
        == 2
    )

    with pytest.raises(ValueError):
        match_count(
            inputs.db,
            inputs.db,
            q_thresh=float("nan"),
            outdir=out,
            meme_bin=meme.bindir,
        )
