"""Persistence audit: what each wrapper leaves on disk, and what it reads back.

Every test here drives a wrapper with its MEME binary replaced at the
subprocess boundary: the argv is recorded, any file the binary would write into
its output directory is written, and the reply (stdout, stderr, exit status)
comes back through the REAL subprocess.run / Popen with the wrapper's own
keyword arguments. The tables replayed are MEME 5.5.9's own output, as captured
in the per-module test files; where a test needs a variant (a motif ID with a
`#`, a numeric sequence name) the variant is noted beside it.

Three kinds of check:

- a run that RAISES must leave no table at the path the caller reads, whether
  that table is an earlier run's or the failed binary's partial output;
- a run that RETURNS must return what THIS run produced, not a file an earlier
  run left in a reused directory;
- a table read back must hold the values the binary wrote: IDs stay the
  strings they were, and no field is cut short.

Tests marked `xfail(strict=True)` reproduce a defect in the current code; each
reason names it. Each also holds a positive control that passes today, so the
xfail cannot be satisfied by a broken fixture.
"""

from __future__ import annotations

import locale
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from memewrap import (
    AmeError,
    FimoError,
    MotifDb,
    SeaError,
    build_feature_matrix,
    match_count,
    read_ame,
    read_sea,
    read_tomtom,
    run_ame,
    run_fimo,
    run_fimo_parallel,
    run_sea,
    verify_meme_db,
)

_REAL_RUN = subprocess.run
_REAL_POPEN = subprocess.Popen

# Prints argv[1] to stdout, argv[2] to stderr, exits argv[3].
_STUB = (
    "import sys; sys.stdout.write(sys.argv[1]); sys.stderr.write(sys.argv[2]); "
    "sys.exit(int(sys.argv[3]))"
)

# --------------------------------------------------------------------------
# MEME 5.5.9 output, verbatim (from test_sea.py, test_ame.py, test_fimo.py,
# test_tomtom.py, where each is recorded against its command line).
# --------------------------------------------------------------------------

SEA_HEADER = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
)
SEA_ROWS = (
    "1\t{db}\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16\t"
    "1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23\n"
    "2\t{db}\tDECOY1\talt_DECOY1\tGATTACAG\t12\t6.67\t24\t13.33\t0.52\t-1e-06\t"
    "9.89e-1\t-0.01\t1.98e0\t0.68\t9.89e-1\t-0.01\n"
)
SEA_TRAILER = (
    "\n"
    "# SEA (Simple Enrichment Analysis): Version 5.5.9 compiled on May 27 2026 at 12:41:20\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/sea-output-format.html.\n"
    "# sea --text --p p.fa --n c.fa --m db.meme\n"
)
REAL_SEA_TSV = SEA_HEADER + SEA_ROWS.format(db="db.meme") + SEA_TRAILER
# bioconda MEME 5.5.9 (pl5321he99cc7f_1) `sea --oc`: computes, fails rendering
# HTML, exits 1 -- and leaves a header-only sea.tsv (memewrap/sea.py docstring).
SEA_BROKEN_TEMPLATE_STDERR = "FATAL: Template does not contain data section.\n"

AME_HEADER = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
)
REAL_AME_TSV = (
    AME_HEADER
    + "1\tdb.meme\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t4.37e-97\t8.08e-95\t1.62e-94\t"
    "185\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
    "2\tdb.meme\tDECOY1\talt_DECOY1\tGATTACAG\t1.00e0\t1.00e0\t2.00e0\t"
    "1\t200\t200\t200\t224\t0\t0.00\t1\t0.50\n"
    "\n"
    "# AME (Analysis of Motif Enrichment): Version 5.5.9 compiled on May 27 2026 at 12:40:54\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/ame-output-format.html.\n"
    "# ame --text --control c.fa p.fa db.meme\n"
)
# bioconda MEME 5.5.9 `ame --oc`, observed 2026-12-09 (test_ame.py): a 0-byte
# ame.tsv, this stderr, exit 1.
AME_BROKEN_TEMPLATE_STDERR = (
    "Bad file name.\nFATAL: Template does not contain data section.\n\n"
)

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
FIMO_OC_ROWS = (
    FIMO_HEADER
    + "PLANTED1\tplanted\ts1\t5\t12\t+\t16\t1.47e-05\t0.00022\tTGTCTCTC\n"
    + "PLANTED1\tplanted\ts2\t3\t10\t-\t16\t1.47e-05\t0.00022\tTGTCTCTC\n"
)
FIMO_OC_TRAILER = (
    "\n"
    "# FIMO (Find Individual Motif Occurrences): Version 5.5.9 compiled on May 27 2026 at 12:41:17\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/fimo-output-format.html#tsv_results.\n"
    "# fimo --oc oc --thresh 1e-3 --max-stored-scores 100000 planted.meme two.fa\n"
)
REAL_FIMO_OC_TSV = FIMO_OC_ROWS + FIMO_OC_TRAILER

TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\tOverlap\t"
    "Query_consensus\tTarget_consensus\tOrientation\n"
)
TT_SELF_ROW = (
    "{q}\t{t}\t0\t3.05173e-05\t3.05173e-05\t6.10347e-05\t8\tTGTCTCTC\tTGTCTCTC\t+\n"
)
TT_TRAILER = (
    "\n"
    "# Tomtom (Motif Comparison Tool): Version 5.5.9 compiled on May 27 2026 at 12:41:21\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/tomtom-output-format.html.\n"
    "# tomtom -oc self -thresh 0.5 -dist ed -min-overlap 4 planted.meme planted.meme\n"
)


def _tt_table(query_id: str = "PLANTED1", target_id: str = "PLANTED1") -> str:
    return TT_HEADER + TT_SELF_ROW.format(q=query_id, t=target_id) + TT_TRAILER


# --------------------------------------------------------------------------
# The binary, replaced at subprocess.run
# --------------------------------------------------------------------------


@dataclass
class FakeTool:
    """Records each argv; writes `table` to <oc>/<table_name> as the binary
    would under its output-directory flag; replies through the real
    subprocess.run with the stdout, stderr and exit status it holds."""

    exe: Path
    oc_flag: str
    table_name: str
    table: str | bytes | None = None
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    argvs: list[list[str]] = field(default_factory=list)

    def run(self, cmd, **kwargs):
        argv = list(cmd)
        assert argv[0] == str(self.exe), f"ran {argv[0]}, not the fake {self.exe}"
        self.argvs.append(argv)
        if self.table is not None and self.oc_flag in argv:
            oc = Path(argv[argv.index(self.oc_flag) + 1])
            oc.mkdir(parents=True, exist_ok=True)
            dest = oc / self.table_name
            if isinstance(self.table, bytes):
                dest.write_bytes(self.table)
            else:
                dest.write_text(self.table)
        stub = [sys.executable, "-I", "-S", "-c", _STUB]
        stub += [self.stdout, self.stderr, str(self.returncode)]
        return _REAL_RUN(stub, **kwargs)


def _install(tmp_path, monkeypatch, name, oc_flag, table_name) -> FakeTool:
    bindir = tmp_path / "meme_bin"
    bindir.mkdir(exist_ok=True)
    exe = bindir / name
    # Resolvable by the real find_tool; exits 99 if a patch ever fails to bind.
    exe.write_text(f"#!/bin/sh\necho 'unpatched {name} ran' >&2\nexit 99\n")
    exe.chmod(0o755)
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty_PATH"))
    fake = FakeTool(exe=exe, oc_flag=oc_flag, table_name=table_name)
    monkeypatch.setattr(subprocess, "run", fake.run)
    return fake


@pytest.fixture
def fake_sea(tmp_path, monkeypatch) -> FakeTool:
    return _install(tmp_path, monkeypatch, "sea", "--oc", "sea.tsv")


@pytest.fixture
def fake_ame(tmp_path, monkeypatch) -> FakeTool:
    return _install(tmp_path, monkeypatch, "ame", "--oc", "ame.tsv")


@pytest.fixture
def fake_fimo(tmp_path, monkeypatch) -> FakeTool:
    return _install(tmp_path, monkeypatch, "fimo", "--oc", "fimo.tsv")


@pytest.fixture
def fake_tomtom(tmp_path, monkeypatch) -> FakeTool:
    return _install(tmp_path, monkeypatch, "tomtom", "-oc", "tomtom.tsv")


def _inputs(tmp_path) -> tuple[Path, Path, Path]:
    """A primary FASTA, a control FASTA and a motif file. They must exist;
    nothing reads them but the (replaced) binary."""
    p = tmp_path / "p.fa"
    p.write_text(">a\n" + "ACGT" * 20 + "\n")
    c = tmp_path / "c.fa"
    c.write_text(">b\n" + "TGCA" * 20 + "\n")
    m = tmp_path / "db.meme"
    m.write_text("MEME version 4\n")
    return p, c, m


# --------------------------------------------------------------------------
# SEA
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="run_sea(text=False) leaves the header-only sea.tsv a failed `sea --oc` wrote",
)
def test_a_failed_sea_oc_run_leaves_no_header_only_table(tmp_path, fake_sea):
    """sea.py's docstring: the bioconda 5.5.9 `sea --oc` exits 1 and leaves a
    header-only sea.tsv, "indistinguishable from nothing was enriched". run_sea
    raises SeaError -- and leaves that file where the caller reads results."""
    p, c, m = _inputs(tmp_path)
    out = tmp_path / "out"
    tsv = out / "sea.tsv"

    # Positive control: an intact install's --oc run returns SEA's table.
    fake_sea.table = REAL_SEA_TSV
    assert (
        run_sea(p, m, out, control=c, text=False, meme_bin=fake_sea.exe.parent) == tsv
    )
    assert tsv.read_text() == REAL_SEA_TSV

    fake_sea.table = SEA_HEADER
    fake_sea.stderr, fake_sea.returncode = SEA_BROKEN_TEMPLATE_STDERR, 1
    with pytest.raises(SeaError) as e:
        run_sea(p, m, out, control=c, text=False, meme_bin=fake_sea.exe.parent)
    assert str(e.value) == (
        "sea exited 1\n"
        f"  command: {fake_sea.exe} --oc {out} --p {p} --n {c} --m {m}\n"
        "  stderr: FATAL: Template does not contain data section."
    )
    # The earlier table is gone (run_sea unlinks it before launch) ...
    assert tsv.read_text() != REAL_SEA_TSV
    # ... but the failed run's header-only table, which read_sea reads as
    # "no motif enriched", is left in its place.
    assert not tsv.exists(), f"a failed run left sea.tsv: {tsv.read_text()!r}"


@pytest.mark.xfail(
    strict=True,
    reason="read_enrichment_tsv (read_sea, read_ame) uses comment='#', which cuts a row at a '#' inside a field",
)
def test_a_hash_in_the_motif_file_name_is_read_back_as_written(tmp_path):
    """SEA's DB column is the motif file's name. pandas' comment='#' drops the
    rest of a LINE at any '#', not only lines that begin with one, so a motif
    file named `jaspar#2024.meme` cuts every data row after its DB field."""
    # Positive control: the same table with a '#'-free name reads in full.
    plain = tmp_path / "plain.tsv"
    plain.write_text(SEA_HEADER + SEA_ROWS.format(db="jaspar_2024.meme") + SEA_TRAILER)
    df = read_sea(plain)
    assert df["DB"].tolist() == ["jaspar_2024.meme"] * 2
    assert df["ID"].tolist() == ["PLANTED1", "DECOY1"]
    assert df["TP"].tolist() == [156, 12]

    hashed = tmp_path / "hashed.tsv"
    hashed.write_text(SEA_HEADER + SEA_ROWS.format(db="jaspar#2024.meme") + SEA_TRAILER)
    # Today: ValueError, "Integer column has NA values" -- TP was cut off.
    df = read_sea(hashed)
    assert df["DB"].tolist() == ["jaspar#2024.meme"] * 2
    assert df["ID"].tolist() == ["PLANTED1", "DECOY1"]
    assert df["TP"].tolist() == [156, 12]


# --------------------------------------------------------------------------
# AME
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="run_ame(text=True) writes non-table stdout to ame.tsv, then raises 'no results table'",
)
def test_an_ame_exit_0_without_a_table_leaves_no_ame_tsv(tmp_path, fake_ame):
    """`--version` in `extra` makes AME 5.5.9 print `5.5.9` and exit 0. run_ame
    writes stdout to ame.tsv BEFORE checking it is a table, raises "produced no
    results table at <ame.tsv>", and leaves that file there. run_sea fixed this
    (sea.py: "Written only after a zero exit AND only when it is a table")."""
    p, c, m = _inputs(tmp_path)
    out = tmp_path / "out"
    tsv = out / "ame.tsv"

    # Positive control, and the table a failed rerun must not leave behind.
    fake_ame.stdout = REAL_AME_TSV
    assert run_ame(p, m, out, control=c, meme_bin=fake_ame.exe.parent) == tsv
    assert tsv.read_text() == REAL_AME_TSV

    fake_ame.stdout = "5.5.9\n"
    with pytest.raises(AmeError) as e:
        run_ame(p, m, out, control=c, extra=["--version"], meme_bin=fake_ame.exe.parent)
    assert str(e.value) == (
        f"ame exited 0 but produced no results table at {tsv}\n"
        f"  command: {fake_ame.exe} --text --control {c} --version {p} {m}\n"
        "  stderr: "
    )
    assert not tsv.exists(), f"a run that raised left ame.tsv: {tsv.read_text()!r}"


@pytest.mark.xfail(
    strict=True,
    reason="run_ame(text=False) leaves the 0-byte ame.tsv a failed `ame --oc` wrote",
)
def test_a_failed_ame_oc_run_leaves_no_ame_tsv(tmp_path, fake_ame):
    """The bioconda 5.5.9 `ame --oc` truncates ame.tsv to 0 bytes and exits 1.
    run_ame raises AmeError and leaves the empty file, which read_ame then fails
    on with pandas' EmptyDataError rather than "no such table"."""
    p, c, m = _inputs(tmp_path)
    out = tmp_path / "out"
    tsv = out / "ame.tsv"

    fake_ame.table = REAL_AME_TSV  # positive control: an intact --oc run
    assert (
        run_ame(p, m, out, control=c, text=False, meme_bin=fake_ame.exe.parent) == tsv
    )
    assert read_ame(tsv)["motif_ID"].tolist() == ["PLANTED1", "DECOY1"]

    fake_ame.table = ""
    fake_ame.stderr, fake_ame.returncode = AME_BROKEN_TEMPLATE_STDERR, 1
    with pytest.raises(AmeError) as e:
        run_ame(p, m, out, control=c, text=False, meme_bin=fake_ame.exe.parent)
    assert str(e.value) == (
        "ame exited 1\n"
        f"  command: {fake_ame.exe} --oc {out} --control {c} {p} {m}\n"
        "  stderr: Bad file name.\nFATAL: Template does not contain data section."
    )
    assert not tsv.exists(), f"a failed run left ame.tsv ({tsv.stat().st_size} bytes)"


# --------------------------------------------------------------------------
# FIMO
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="run_fimo --oc returns an earlier run's fimo.tsv left in its reused workdir",
)
def test_an_oc_run_that_writes_no_table_does_not_return_the_previous_runs(
    tmp_path, fake_fimo
):
    """run_fimo's `--oc` workdir (`.<stem>_fimo_oc`) is reused across runs into
    one out_tsv and never cleared, so its "fimo exited 0 but wrote no fimo.tsv"
    check finds the PREVIOUS run's fimo.tsv and copies it out as this run's
    hits. The check only works on a first run (test_fimo.py tests that one)."""
    fa = tmp_path / "two.fa"
    fa.write_text(">s1\nCCCCTGTCTCTCGGGG\n")
    db = tmp_path / "planted.meme"
    db.write_text("MEME version 4\n")
    other_db = tmp_path / "other.meme"
    other_db.write_text("MEME version 4\n")
    out = tmp_path / "hits.tsv"
    produced = tmp_path / ".hits_fimo_oc" / "fimo.tsv"

    # Positive control: a run that writes its table returns it.
    fake_fimo.table = REAL_FIMO_OC_TSV
    assert run_fimo(fa, db, out, meme_bin=fake_fimo.exe.parent) == out
    assert out.read_text() == FIMO_OC_ROWS

    # A second scan, with a different motif file, whose FIMO exits 0 and
    # writes nothing.
    fake_fimo.table = None
    with pytest.raises(FimoError) as e:
        returned = run_fimo(fa, other_db, out, meme_bin=fake_fimo.exe.parent)
        pytest.fail(
            f"returned {returned} holding the first scan's hits: "
            f"{returned.read_text()!r}"
        )
    cmd = " ".join(fake_fimo.argvs[-1])
    assert str(e.value) == f"fimo exited 0 but wrote no {produced}\n  command: {cmd}"
    assert not out.exists()


def _utf8_locale() -> bool:
    return locale.getpreferredencoding(False).lower().replace("-", "") == "utf8"


@pytest.mark.xfail(
    strict=True,
    reason="run_fimo --oc copy fails on a non-UTF-8 byte after opening out_tsv, leaving an empty (no-hit) table",
)
def test_an_oc_copy_that_fails_part_way_leaves_no_partial_table(tmp_path, fake_fimo):
    """run_fimo copies <workdir>/fimo.tsv to out_tsv line by line, writing
    out_tsv in place. FIMO copies sequence names byte for byte from the FASTA,
    so a latin-1 header (`>gène2` saved as latin-1) puts a byte that is not
    UTF-8 into fimo.tsv; reading it raises UnicodeDecodeError with out_tsv
    already opened for writing. What is left is whatever was flushed -- here
    0 bytes, which is FIMO's own no-hit table (build_feature_matrix reads it as
    all zeros). The docstring promises "A run that raises leaves nothing at
    out_tsv". Either outcome is acceptable here: the run
    raises and leaves nothing, or it succeeds and keeps every row."""
    if not _utf8_locale():
        pytest.skip("the decode failure needs a UTF-8 default encoding")
    fa = tmp_path / "two.fa"
    fa.write_bytes(b">s1\nCCCCTGTCTCTCGGGG\n>g\xe8ne2\nTGTCTCTCAAAA\n")
    db = tmp_path / "planted.meme"
    db.write_text("MEME version 4\n")
    out = tmp_path / "hits.tsv"

    # Positive control: a UTF-8 non-ASCII name round-trips.
    utf8_rows = FIMO_OC_ROWS.replace("\ts2\t", "\tgène2\t")
    fake_fimo.table = utf8_rows + FIMO_OC_TRAILER
    run_fimo(fa, db, out, meme_bin=fake_fimo.exe.parent)
    assert out.read_text(encoding="utf-8") == utf8_rows

    latin1_rows = FIMO_OC_ROWS.replace("\ts2\t", "\tgène2\t").encode("latin-1")
    fake_fimo.table = latin1_rows + FIMO_OC_TRAILER.encode()
    try:
        run_fimo(fa, db, out, meme_bin=fake_fimo.exe.parent)
    except (UnicodeError, FimoError):
        assert not out.exists(), f"a run that raised left {out.read_bytes()!r}"
    else:
        assert out.read_bytes() == latin1_rows


@pytest.mark.xfail(
    strict=True,
    reason="build_feature_matrix reads numeric-looking sequence names as ints; the matrix is silently all zero",
)
def test_numeric_looking_sequence_names_are_matched_as_written(tmp_path):
    """FIMO writes sequence_name as the FASTA ID, a string. build_feature_matrix
    reads the TSV with pandas type inference, so IDs `007`/`008` come back as
    7/8, match none of the caller's gene_ids, and the matrix is all zero --
    the "no hits" answer, with no error. read_enrichment_tsv (sea.py) declares
    its ID dtypes for exactly this; build_feature_matrix does not."""

    def table(a: str, b: str) -> str:
        return (
            FIMO_HEADER
            + f"PLANTED1\tplanted\t{a}\t5\t12\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
            + f"PLANTED1\tplanted\t{b}\t3\t10\t-\t12.5\t3.1e-05\t\tTGTCTCTC\n"
        )

    # Positive control: the same hits under non-numeric names.
    named = tmp_path / "named.tsv"
    named.write_text(table("g007", "g008"))
    X = build_feature_matrix(named, ["g007", "g008"], ["PLANTED1"])
    assert X.tolist() == [[16.0], [12.5]]

    numbered = tmp_path / "numbered.tsv"
    numbered.write_text(table("007", "008"))
    X = build_feature_matrix(numbered, ["007", "008"], ["PLANTED1"])
    assert X.tolist() == [[16.0], [12.5]]


def _fasta_driven_fimo(cmd, **kwargs):
    """`fimo --text` stood in for at Popen: one hit row per record of the chunk
    FASTA it is handed (its last argument), header first, as FIMO 5.5.9 does."""
    script = (
        "import sys\n"
        "names = [l[1:].split()[0] for l in open(sys.argv[1]) if l.startswith('>')]\n"
        f"sys.stdout.write({FIMO_HEADER!r})\n"
        "for n in names:\n"
        "    sys.stdout.write(f'PLANTED1\\tplanted\\t{n}\\t1\\t8\\t+\\t16\\t1e-05\\t\\tTGTCTCTC\\n')\n"
    )
    return _REAL_POPEN([sys.executable, "-I", "-S", "-c", script, cmd[-1]], **kwargs)


def test_a_parallel_rerun_with_fewer_chunks_merges_only_its_own_chunks(
    tmp_path, monkeypatch
):
    """run_fimo_parallel leaves chunk_<i>.fa and fimo_<i>.txt in outdir. A rerun
    into the same outdir with fewer chunks leaves the earlier run's higher-
    numbered chunk outputs there; the merged table must hold only this run's."""
    bindir = tmp_path / "meme_bin"
    bindir.mkdir()
    exe = bindir / "fimo"
    exe.write_text("#!/bin/sh\necho 'unpatched fimo ran' >&2\nexit 99\n")
    exe.chmod(0o755)
    monkeypatch.setattr(subprocess, "Popen", _fasta_driven_fimo)
    db = tmp_path / "planted.meme"
    db.write_text("MEME version 4\n")
    out = tmp_path / "scan"

    first = tmp_path / "first.fa"
    first.write_text("".join(f">old{i}\nACGTACGT\n" for i in range(4)))
    with pytest.warns(UserWarning):
        merged = run_fimo_parallel(first, db, out, n_chunks=4, meme_bin=bindir)
    names = [ln.split("\t")[2] for ln in merged.read_text().splitlines()[1:]]
    assert names == ["old0", "old1", "old2", "old3"]

    second = tmp_path / "second.fa"
    second.write_text(">new0\nACGTACGT\n>new1\nACGTACGT\n")
    with pytest.warns(UserWarning):
        merged = run_fimo_parallel(second, db, out, n_chunks=2, meme_bin=bindir)
    # The first run's chunk outputs 2 and 3 are still there ...
    assert (out / "fimo_3.txt").read_text().splitlines()[1].split("\t")[2] == "old3"
    # ... and are not merged into this run's table.
    assert merged.read_text() == (
        FIMO_HEADER
        + "PLANTED1\tplanted\tnew0\t1\t8\t+\t16\t1e-05\t\tTGTCTCTC\n"
        + "PLANTED1\tplanted\tnew1\t1\t8\t+\t16\t1e-05\t\tTGTCTCTC\n"
    )
    X = build_feature_matrix(merged, ["new0", "new1", "old3"], ["PLANTED1"])
    assert X.tolist() == [[16.0], [16.0], [0.0]]


# --------------------------------------------------------------------------
# TOMTOM
# --------------------------------------------------------------------------


def _meme_file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("MEME version 4\n")
    return path


def _oc(argv: list[str]) -> Path:
    return Path(argv[argv.index("-oc") + 1])


@pytest.mark.xfail(
    strict=True,
    reason="match_count's default outdir is keyed on the target's directory: targets sharing one overwrite each other's tomtom.tsv",
)
def test_targets_in_one_directory_get_their_own_default_outdirs(tmp_path, fake_tomtom):
    """tomtom.py promises the default outdir is derived "from both query and
    target" so that "repeated calls with one query and many targets do not
    overwrite each other". It is named for the target's PARENT directory, so
    every target file in one directory -- null sets written as
    nulls/null_001.meme, nulls/null_002.meme -- lands in one outdir, and each
    call overwrites the previous call's match detail."""
    bindir = fake_tomtom.exe.parent
    q = _meme_file(tmp_path / "q" / "query.meme")

    # Positive control: targets in separate directories get separate outdirs.
    a = _meme_file(tmp_path / "run_a" / "streme.txt")
    b = _meme_file(tmp_path / "run_b" / "streme.txt")
    fake_tomtom.table = _tt_table(target_id="A1")
    assert match_count(q, a, meme_bin=bindir) == 1
    fake_tomtom.table = _tt_table(target_id="B1")
    assert match_count(q, b, meme_bin=bindir) == 1
    oc_a, oc_b = _oc(fake_tomtom.argvs[0]), _oc(fake_tomtom.argvs[1])
    assert oc_a != oc_b
    assert read_tomtom(oc_a / "tomtom.tsv")["Target_ID"].tolist() == ["A1"]

    n1 = _meme_file(tmp_path / "nulls" / "null_001.meme")
    n2 = _meme_file(tmp_path / "nulls" / "null_002.meme")
    fake_tomtom.table = _tt_table(target_id="N1")
    assert match_count(q, n1, meme_bin=bindir) == 1
    fake_tomtom.table = _tt_table(target_id="N2")
    assert match_count(q, n2, meme_bin=bindir) == 1
    oc_1, oc_2 = _oc(fake_tomtom.argvs[2]), _oc(fake_tomtom.argvs[3])
    # Today both are <q>/tomtom_vs_nulls.
    assert oc_1 != oc_2, f"both comparisons wrote to {oc_1}"
    assert read_tomtom(oc_1 / "tomtom.tsv")["Target_ID"].tolist() == ["N1"]


@pytest.mark.xfail(
    strict=True,
    reason="read_tomtom (comment='#') cuts a row at a '#' in a motif ID; match_count silently drops that match",
)
def test_a_hash_in_a_target_motif_id_does_not_lose_the_match(tmp_path, fake_tomtom):
    """MEME motif IDs are any non-whitespace string. read_tomtom's comment='#'
    ends the row at the '#' in Target_ID `MA#1`, every later column is NaN,
    `NaN < q_thresh` is False, and match_count reports 0 matches for a query
    TOMTOM matched at q = 6.1e-05. No error is raised."""
    bindir = fake_tomtom.exe.parent
    q = _meme_file(tmp_path / "query.meme")
    t = _meme_file(tmp_path / "target.meme")

    # Positive control: the identical row with a '#'-free target ID.
    fake_tomtom.table = _tt_table(target_id="MA_1")
    assert match_count(q, t, outdir=tmp_path / "plain", meme_bin=bindir) == 1

    fake_tomtom.table = _tt_table(target_id="MA#1")
    out = tmp_path / "hashed"
    n = match_count(q, t, outdir=out, meme_bin=bindir)
    df = read_tomtom(out / "tomtom.tsv")
    assert df["Target_ID"].tolist() == ["MA#1"]
    assert df["q-value"].tolist() == [6.10347e-05]
    assert n == 1


@pytest.mark.xfail(
    strict=True,
    reason="read_tomtom infers dtypes, so motif ID '007' is read back as the integer 7",
)
def test_read_tomtom_keeps_numeric_looking_motif_ids_as_written(tmp_path):
    """read_sea keeps a motif ID of `007` a string (test_sea.py). read_tomtom
    reads the same kind of file with inference, so `007` becomes 7 and a join
    of its Query_ID/Target_ID against the database's motif names finds nothing."""
    plain = tmp_path / "plain.tsv"
    plain.write_text(_tt_table("PLANTED1", "M007"))  # positive control
    df = read_tomtom(plain)
    assert df["Query_ID"].tolist() == ["PLANTED1"]
    assert df["Target_ID"].tolist() == ["M007"]

    numeric = tmp_path / "numeric.tsv"
    numeric.write_text(_tt_table("1", "007"))
    df = read_tomtom(numeric)
    assert df["Query_ID"].tolist() == ["1"]
    assert df["Target_ID"].tolist() == ["007"]


# --------------------------------------------------------------------------
# Motif databases
# --------------------------------------------------------------------------


def test_a_crlf_database_reads_the_same_as_its_lf_original(tmp_path):
    """A MEME database round-tripped through a Windows editor or a CRLF git
    checkout must verify the same: same motif count, same version, and the
    version string must not carry the '\\r'."""
    text = (
        "MEME version 5.5.9\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
        "MOTIF PLANTED1 planted\nletter-probability matrix: alength= 4 w= 1\n"
        "0.25 0.25 0.25 0.25\n\nMOTIF DECOY1 decoy\n"
        "letter-probability matrix: alength= 4 w= 1\n0.25 0.25 0.25 0.25\n"
    )
    lf = tmp_path / "lf.meme"
    lf.write_bytes(text.encode())
    crlf = tmp_path / "crlf.meme"
    crlf.write_bytes(text.replace("\n", "\r\n").encode())

    assert verify_meme_db(lf) == MotifDb(
        path=lf, n_motifs=2, meme_version="5.5.9", exists=True
    )
    assert verify_meme_db(crlf) == MotifDb(
        path=crlf, n_motifs=2, meme_version="5.5.9", exists=True
    )
    # A truncated copy (the download cut before the second motif) is caught
    # only by require(expect_min=...); the positive control is the full file.
    cut = tmp_path / "cut.meme"
    cut.write_bytes(text.split("MOTIF DECOY1")[0].replace("\n", "\r\n").encode())
    assert verify_meme_db(crlf).require(expect_min=2).n_motifs == 2
    with pytest.raises(ValueError) as e:
        verify_meme_db(cut).require(expect_min=2)
    assert str(e.value) == (
        f"{cut} has 1 motifs, expected at least 2. A truncated download parses "
        f"cleanly and simply finds fewer hits, which reads as a biological result."
    )
