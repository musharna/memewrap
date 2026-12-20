"""Audit: time, timezone and locale.

## What there is to audit

`memewrap/` reads no clock and parses no date: no `datetime`, `time` or
`zoneinfo` import, no `parse_dates=` in any `read_csv`, and the release dates in
MEME's provenance lines are `#` comments every reader drops. So DST and
naive-vs-aware bugs have no code to live in, and nothing here tests for them.

What the package does have is text crossing a process boundary in both
directions, and that is where a locale or a platform shows:

- A POSIX path is BYTES. Python hands a non-UTF-8 one around as a str with
  surrogate escapes (`os.fsdecode(b"caf\\xe9")` == "caf\\udce9"), and the argv
  round-trip is exact. MEME then quotes that path back -- in its diagnostics
  (STREME 5.5.9 names the primary file, TOMTOM 5.5.9 the query file), in SEA's
  `DB` and AME's `motif_DB` columns, and in every `# <tool> <argv>` provenance
  trailer -- as the same raw bytes. Every wrapper decodes those strictly as
  UTF-8 (`subprocess.run(text=True)`, `open()`, `pd.read_csv`), so the caller
  gets a UnicodeDecodeError: in place of the wrapper's own error with MEME's
  reason, or in place of a result from a run that succeeded.
- A FASTA saved by a Windows editor as "UTF-8 with BOM" starts with EF BB BF.
- `open()` with no `encoding=` uses the locale's codec (Python 3.10-3.14 outside
  UTF-8 mode), while `build_feature_matrix`'s `pd.read_csv` always reads
  UTF-8: one table, two codecs, in one process.

## How MEME is replaced

Every MEME binary is a stand-in: an executable that exits 99 if anything ever
runs it, with `subprocess.run` / `subprocess.Popen` patched to record the argv,
write what the tool would have written, and then hand the wrapper's own keyword
arguments to the REAL `subprocess.run` / `Popen` around a stub process that
emits raw bytes. So `text=True`, `capture_output=` and `stdout=fh` keep their
real meaning: the decoding under test is the standard library's, not a belief
encoded in a fake. No network is touched.

Each known bug is a `strict=True` xfail whose `raises=` names the exception the
bug produces, so a test that starts failing for any other reason is an error,
not a quiet xfail. Each sits beside a positive control in the same test: the
same call, with input that differs only in the property under test, succeeding
with an exact value.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

import memewrap
from memewrap import (
    StremeError,
    TomtomError,
    build_feature_matrix,
    match_count,
    read_ame,
    read_sea,
    run_ame,
    run_fimo,
    run_fimo_parallel,
    run_sea,
    run_streme,
    run_tomtom,
)
from memewrap.fimo import split_fasta

_REAL_RUN = subprocess.run
_REAL_POPEN = subprocess.Popen

# The stand-in process: writes the stdout and stderr BYTES it is handed (hex, so
# no codec on either side of the pipe touches them), exits with the status it
# is handed.
_STUB = (
    "import sys; o, e, rc = sys.argv[1:]; "
    "sys.stdout.buffer.write(bytes.fromhex(o)); "
    "sys.stderr.buffer.write(bytes.fromhex(e)); sys.exit(int(rc))"
)


def _stub(stdout: bytes, stderr: bytes, rc: int) -> list[str]:
    return [
        sys.executable,
        "-I",
        "-S",
        "-c",
        _STUB,
        stdout.hex(),
        stderr.hex(),
        str(rc),
    ]


# --------------------------------------------------------------------------
# Recorded MEME 5.5.9 output (copied verbatim from the sibling test modules,
# where each is documented with the command that produced it)
# --------------------------------------------------------------------------


def _streme_bad_letter(primary: str) -> str:
    """STREME 5.5.9's whole stderr, exit 1, for a primary FASTA holding a
    non-DNA letter. It names the primary file as it was passed."""
    return (
        "ERROR: unknown letter 'o' in sequence 1 of FASTA file.\n"
        f"ERROR: There was a problem reading the primary sequence file '{primary}'.\n"
    )


def _tt_fail_stderr(query: str) -> str:
    """TOMTOM 5.5.9's stderr, exit 1, with a FASTA file given as the query."""
    return (
        "There were no convincing matches to any MEME Suite motif format.\n"
        f"Warning: Motif file '{query}' contains no valid motifs.\n"
        f"Warning: Motif file '{query}' contains no loadable motifs.\n"
        "FATAL: The query motif you specified was not valid.\n"
    )


TT_HEADER = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
    "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
)
# A motif file against itself: the one self-match.
TT_SELF_ROWS = (
    TT_HEADER + "PLANTED1\tPLANTED1\t0\t3.05173e-05\t3.05173e-05\t6.10347e-05\t8\t"
    "TGTCTCTC\tTGTCTCTC\t+\n"
)


def _tt_trailer(command: str) -> str:
    return (
        "\n"
        "# Tomtom (Motif Comparison Tool): Version 5.5.9 compiled on May 27 2026 at 12:41:21\n"
        "# The format of this file is described at https://meme-suite.org/meme/doc/tomtom-output-format.html.\n"
        f"# tomtom {command}\n"
    )


def _sea_tsv(db: str, cmd: str) -> str:
    """`sea --text` 5.5.9 on the fixture corpus. DB is the motif file as it was
    passed (test_sea's real run asserts `df["DB"] == [str(motif_db), ...]`)."""
    return (
        "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
        "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
        f"1\t{db}\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16\t"
        "1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23\n"
        f"2\t{db}\tDECOY1\talt_DECOY1\tGATTACAG\t12\t6.67\t24\t13.33\t0.52\t-1e-06\t"
        "9.89e-1\t-0.01\t1.98e0\t0.68\t9.89e-1\t-0.01\n"
        "\n"
        "# SEA (Simple Enrichment Analysis): Version 5.5.9 compiled on May 27 2026 at 12:41:20\n"
        "# The format of this file is described at https://meme-suite.org/meme/doc/sea-output-format.html.\n"
        f"# sea {cmd}\n"
    )


def _ame_tsv(db: str, cmd: str) -> str:
    """`ame --text` 5.5.9 on the fixture corpus; motif_DB is the motif file."""
    return (
        "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
        "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
        f"1\t{db}\tPLANTED1\talt_PLANTED1\tTGTCTCTC\t4.37e-97\t8.08e-95\t1.62e-94\t"
        "185\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
        f"2\t{db}\tDECOY1\talt_DECOY1\tGATTACAG\t1.00e0\t1.00e0\t2.00e0\t"
        "1\t200\t200\t200\t224\t0\t0.00\t1\t0.50\n"
        "\n"
        "# AME (Analysis of Motif Enrichment): Version 5.5.9 compiled on May 27 2026 at 12:40:54\n"
        "# The format of this file is described at https://meme-suite.org/meme/doc/ame-output-format.html.\n"
        f"# ame {cmd}\n"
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
FIMO_TEXT = (
    FIMO_HEADER
    + "PLANTED1\tplanted\ts1\t5\t12\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    + "PLANTED1\tplanted\ts2\t3\t10\t-\t16\t1.47e-05\t\tTGTCTCTC\n"
)


def _fimo_oc_trailer(cmd: str) -> str:
    return (
        "\n"
        "# FIMO (Find Individual Motif Occurrences): Version 5.5.9 compiled on May 27 2026 at 12:41:17\n"
        "# The format of this file is described at https://meme-suite.org/meme/doc/fimo-output-format.html#tsv_results.\n"
        f"# fimo {cmd}\n"
    )


MEME_DB = (
    "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
    "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
    "MOTIF PLANTED1 planted\n"
    "letter-probability matrix: alength= 4 w= 8 nsites= 100 E= 1e-30\n"
    + "\n".join(
        " ".join("0.997" if b == base else "0.001" for b in "ACGT")
        for base in "TGTCTCTC"
    )
    + "\n"
)


# --------------------------------------------------------------------------
# The fake MEME install
# --------------------------------------------------------------------------


def _b(text: str) -> bytes:
    """What MEME writes for `text`: a path inside it goes out as its raw bytes."""
    return os.fsencode(text)


@dataclass
class FakeMeme:
    """`subprocess.run` for every wrapper: records each argv, writes the files
    the tool would write, then replies with raw bytes through the REAL
    subprocess.run, called with the wrapper's own keyword arguments."""

    bindir: Path
    stdout: bytes = b""
    stderr: bytes = b""
    returncode: int = 0
    # argv -> {path: bytes} the tool writes before it exits.
    writes: object = None
    argvs: list[list[str]] = field(default_factory=list)

    def run(self, cmd, **kwargs):
        argv = list(cmd)
        self.argvs.append(argv)
        if self.writes is not None:
            for path, data in self.writes(argv).items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
        return _REAL_RUN(_stub(self.stdout, self.stderr, self.returncode), **kwargs)


@pytest.fixture
def fake_meme(tmp_path, monkeypatch):
    bindir = tmp_path / "meme_bin"
    bindir.mkdir()
    for tool in ("streme", "tomtom", "sea", "ame", "fimo"):
        exe = bindir / tool
        # Executable, so the real find_tool resolves it through meme_bin=. It
        # exits 99 if anything ever runs it: a patch that did not bind fails loud.
        exe.write_text(f"#!/bin/sh\necho 'stub {tool} ran: not patched' >&2\nexit 99\n")
        exe.chmod(0o755)
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty_PATH"))
    fake = FakeMeme(bindir)
    monkeypatch.setattr(subprocess, "run", fake.run)
    return fake


def _utf8_dir(parent: Path) -> Path:
    """A non-ASCII directory name that IS valid UTF-8: the positive control."""
    d = parent / "café"
    d.mkdir()
    assert os.fsencode(str(d)).endswith(b"caf\xc3\xa9")
    return d


def _latin1_dir(parent: Path) -> Path:
    """The same name written by a Latin-1 tool: one byte, 0xE9, not UTF-8."""
    name = os.fsdecode(b"caf\xe9")
    try:
        d = parent / name
        d.mkdir()
    except (OSError, UnicodeEncodeError) as e:  # e.g. APFS refuses non-UTF-8 names
        pytest.skip(f"filesystem refuses a non-UTF-8 file name: {e!r}")
    # Precondition: the name really is undecodable, so text=True must choke on it.
    with pytest.raises(UnicodeDecodeError):
        os.fsencode(str(d)).decode("utf-8")
    return d


def _decodings(raw: bytes) -> set[str]:
    """Every reasonable way a fixed wrapper could render bytes MEME echoed.

    surrogateescape gives back exactly the str the caller passed; replace and
    backslashreplace are lossy but readable. Each is a defensible fix.
    """
    return {
        raw.decode("utf-8", h)
        for h in ("surrogateescape", "replace", "backslashreplace")
    }


def _fastas(d: Path) -> tuple[Path, Path]:
    p, c = d / "p.fa", d / "c.fa"
    p.write_text(">a\n" + "ACGT" * 20 + "\n")
    c.write_text(">b\n" + "TGCA" * 20 + "\n")
    return p, c


# --------------------------------------------------------------------------
# Failure path: MEME quotes a non-UTF-8 path in its diagnostic
# --------------------------------------------------------------------------


# Was xfail(strict=True) until #37 fixed the bug; now a regression guard.
def test_streme_failure_quoting_a_non_utf8_path_is_a_StremeError(tmp_path, fake_meme):
    fake_meme.returncode = 1

    # Positive control: a non-ASCII but UTF-8 path. STREME's message comes back
    # whole, inside StremeError, and no streme.txt is left behind.
    p, c = _fastas(_utf8_dir(tmp_path))
    out = tmp_path / "ok_out"
    fake_meme.stderr = _b(_streme_bad_letter(str(p)))
    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, meme_bin=fake_meme.bindir)
    argv = fake_meme.argvs.pop()
    assert argv[:3] == [str(fake_meme.bindir / "streme"), "--p", str(p)]
    assert str(e.value) == (
        f"streme exited 1\n  command: {' '.join(argv)}\n"
        f"  stderr: {_streme_bad_letter(str(p)).strip()}"
    )
    assert sorted(x.name for x in out.iterdir()) == []

    # The same failure, the same file name written in Latin-1.
    p, c = _fastas(_latin1_dir(tmp_path))
    out = tmp_path / "bad_out"
    raw = _b(_streme_bad_letter(str(p)))
    fake_meme.stderr = raw
    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, meme_bin=fake_meme.bindir)
    argv = fake_meme.argvs.pop()
    prefix = f"streme exited 1\n  command: {' '.join(argv)}\n  stderr: "
    assert str(e.value) in {prefix + s.strip() for s in _decodings(raw)}
    assert sorted(x.name for x in out.iterdir()) == []


@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason="run_tomtom decodes TOMTOM's stderr as strict UTF-8, so a diagnostic "
    "quoting a non-UTF-8 query path raises UnicodeDecodeError, not TomtomError",
)
def test_tomtom_failure_quoting_a_non_utf8_path_is_a_TomtomError(tmp_path, fake_meme):
    fake_meme.returncode = 1
    target = tmp_path / "planted.meme"
    target.write_text(MEME_DB)

    # Positive control: UTF-8 directory, TomtomError with TOMTOM's whole reason.
    q = _utf8_dir(tmp_path) / "q.fa"
    q.write_text(">a\nACGT\n")
    fake_meme.stderr = _b(_tt_fail_stderr(str(q)))
    with pytest.raises(TomtomError) as e:
        run_tomtom(q, target, tmp_path / "ok", meme_bin=fake_meme.bindir)
    argv = fake_meme.argvs.pop()
    assert argv[-2:] == [str(q), str(target)]
    assert str(e.value) == (
        f"tomtom exited 1\n  command: {' '.join(argv)}\n"
        f"  stderr: {_tt_fail_stderr(str(q)).strip()}"
    )

    q = _latin1_dir(tmp_path) / "q.fa"
    q.write_text(">a\nACGT\n")
    raw = _b(_tt_fail_stderr(str(q)))
    fake_meme.stderr = raw
    with pytest.raises(TomtomError) as e:
        run_tomtom(q, target, tmp_path / "bad", meme_bin=fake_meme.bindir)
    argv = fake_meme.argvs.pop()
    prefix = f"tomtom exited 1\n  command: {' '.join(argv)}\n  stderr: "
    assert str(e.value) in {prefix + s.strip() for s in _decodings(raw)}


# --------------------------------------------------------------------------
# Success path: MEME's output table quotes a non-UTF-8 path
# --------------------------------------------------------------------------


def test_sea_success_with_a_non_utf8_motif_path_returns_the_table(tmp_path, fake_meme):
    def reply(d: Path) -> tuple[Path, Path, bytes]:
        p, _ = _fastas(d)
        db = d / "db.meme"
        db.write_text(MEME_DB)
        return p, db, _b(_sea_tsv(str(db), f"--text --p {p} --m {db}"))

    # Positive control: the motif file in a UTF-8 directory.
    p, db, fake_meme.stdout = reply(_utf8_dir(tmp_path))
    tsv = run_sea(p, db, tmp_path / "ok", meme_bin=fake_meme.bindir)
    assert fake_meme.argvs.pop()[1:] == ["--text", "--p", str(p), "--m", str(db)]
    assert tsv == tmp_path / "ok" / "sea.tsv"
    assert tsv.read_bytes() == fake_meme.stdout  # byte for byte
    df = read_sea(tsv)
    assert list(df["ID"]) == ["PLANTED1", "DECOY1"]
    assert list(df["DB"]) == [str(db), str(db)]

    # SEA succeeds the same way; only the bytes of the directory name differ.
    p, db, fake_meme.stdout = reply(_latin1_dir(tmp_path))
    tsv = run_sea(p, db, tmp_path / "bad", meme_bin=fake_meme.bindir)
    assert tsv == tmp_path / "bad" / "sea.tsv"
    df = read_sea(tsv)
    assert list(df["ID"]) == ["PLANTED1", "DECOY1"]
    assert set(df["DB"]) <= _decodings(_b(str(db)))


def test_ame_success_with_a_non_utf8_motif_path_returns_the_table(tmp_path, fake_meme):
    def reply(d: Path) -> tuple[Path, Path, Path, bytes]:
        p, c = _fastas(d)
        db = d / "db.meme"
        db.write_text(MEME_DB)
        return p, c, db, _b(_ame_tsv(str(db), f"--text --control {c} {p} {db}"))

    p, c, db, fake_meme.stdout = reply(_utf8_dir(tmp_path))
    tsv = run_ame(p, db, tmp_path / "ok", control=c, meme_bin=fake_meme.bindir)
    assert fake_meme.argvs.pop()[1:] == ["--text", "--control", str(c), str(p), str(db)]
    assert tsv.read_bytes() == fake_meme.stdout
    df = read_ame(tsv)
    assert list(df["motif_ID"]) == ["PLANTED1", "DECOY1"]
    assert list(df["motif_DB"]) == [str(db), str(db)]

    p, c, db, fake_meme.stdout = reply(_latin1_dir(tmp_path))
    tsv = run_ame(p, db, tmp_path / "bad", control=c, meme_bin=fake_meme.bindir)
    assert tsv == tmp_path / "bad" / "ame.tsv"
    df = read_ame(tsv)
    assert list(df["motif_ID"]) == ["PLANTED1", "DECOY1"]
    assert set(df["motif_DB"]) <= _decodings(_b(str(db)))


_READ_SEA_CHILD = """
import json, locale, sys
from memewrap import read_sea
out = {"codec": locale.getpreferredencoding(False)}
for tsv in sys.argv[1:]:
    try:
        df = read_sea(tsv)
        out[tsv] = {"DB": list(df["DB"]), "EVALUE": list(df["EVALUE"])}
    except Exception as e:
        out[tsv] = {"error": repr(e)}
print(json.dumps(out))
"""


def _locale_env(tmp_path: Path, which: str) -> tuple[dict[str, str], str]:
    """The environment of a child whose locale codec is not UTF-8, and that codec.

    "C" is ASCII; "latin1" is ISO-8859-1, built with localedef into a private
    LOCPATH (no root needed). The latin-1 one matters because its codec, unlike
    ASCII, turns MEME's UTF-8 bytes into DIFFERENT characters rather than
    undecodable ones."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LC_", "PYTHON"))}
    env.update(
        PYTHONCOERCECLOCALE="0",
        PYTHONUTF8="0",
        PYTHONPATH=str(Path(memewrap.__file__).resolve().parent.parent),
    )
    # mutmut's stats pass sets MUTANT_UNDER_TEST=stats; inherited, it makes the
    # child's trampolines look up a mutmut config the child cannot find (see
    # test_fimo's EMFILE probe). Hits in a child never reach mutmut: run the
    # original code there. A named mutant is still inherited, and checked.
    if env.get("MUTANT_UNDER_TEST") == "stats":
        env["MUTANT_UNDER_TEST"] = ""
    if which == "C":
        env.update(LC_ALL="C", LANG="C")
        return env, "ANSI_X3.4-1968"
    locpath = tmp_path / "locales"
    locpath.mkdir()
    try:
        built = _REAL_RUN(
            ["localedef", "-i", "en_US", "-f", "ISO-8859-1", str(locpath / "l1")],
            capture_output=True,
            check=False,
        )
    except OSError as e:
        pytest.skip(f"localedef is not runnable here: {e!r}")
    if not (locpath / "l1").is_dir():
        pytest.skip(f"localedef could not build ISO-8859-1: {built.stderr!r}")
    env.update(LOCPATH=str(locpath), LC_ALL="l1", LANG="l1")
    return env, "ISO-8859-1"


@pytest.mark.parametrize("which", ["C", "latin1"])
def test_read_sea_decodes_the_table_as_utf8_under_a_non_utf8_locale(tmp_path, which):
    """read_meme_table reads MEME's bytes as UTF-8 with surrogateescape, as
    run_sea writes them, whatever the locale: a UTF-8 motif path is still
    `café`, and a latin-1 byte survives as its stand-in character."""
    tables = {
        "ascii.tsv": b"plain/db.meme",  # positive control
        "utf8.tsv": b"caf\xc3\xa9/db.meme",
        "latin1.tsv": b"caf\xe9/db.meme",
    }
    for name, db in tables.items():
        (tmp_path / name).write_bytes(
            _sea_tsv("DBPATH", "--text").encode().replace(b"DBPATH", db)
        )
    env, codec = _locale_env(tmp_path, which)
    proc = _REAL_RUN(
        [sys.executable, "-X", "utf8=0", "-c", _READ_SEA_CHILD]
        + [str(tmp_path / name) for name in tables],
        capture_output=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    got = json.loads(proc.stdout)
    # Precondition: the child's locale codec is the non-UTF-8 one asked for.
    assert got["codec"] == codec, got
    evalues = [2.16e-76, 1.98]
    assert got[str(tmp_path / "ascii.tsv")] == {
        "DB": ["plain/db.meme"] * 2,
        "EVALUE": evalues,
    }
    assert got[str(tmp_path / "utf8.tsv")] == {
        "DB": ["café/db.meme"] * 2,
        "EVALUE": evalues,
    }
    assert got[str(tmp_path / "latin1.tsv")] == {
        "DB": ["caf\udce9/db.meme"] * 2,
        "EVALUE": evalues,
    }
    # This process (UTF-8 mode under pytest) reads the same three tables the
    # same way: the result does not depend on the locale.
    for name in tables:
        df = read_sea(tmp_path / name)
        here = {"DB": list(df["DB"]), "EVALUE": list(df["EVALUE"])}
        assert here == got[str(tmp_path / name)], name


def _fimo_oc_writes(argv: list[str]) -> dict[Path, bytes]:
    """`fimo --oc DIR ...` writes DIR/fimo.tsv: rows, then a trailer echoing argv."""
    oc = Path(argv[argv.index("--oc") + 1])
    return {oc / "fimo.tsv": _b(FIMO_OC_ROWS + _fimo_oc_trailer(" ".join(argv[1:])))}


def test_fimo_oc_success_under_a_non_utf8_directory_writes_the_rows(
    tmp_path, fake_meme
):
    fake_meme.writes = _fimo_oc_writes

    def inputs(d: Path) -> tuple[Path, Path]:
        fa, db = d / "in.fa", d / "db.meme"
        fa.write_text(">s1\nACGT\n>s2\nACGT\n")
        db.write_text(MEME_DB)
        return fa, db

    # Positive control: UTF-8 directory. The output is the rows, trailer gone.
    d = _utf8_dir(tmp_path)
    fa, db = inputs(d)
    out = run_fimo(fa, db, d / "hits.tsv", meme_bin=fake_meme.bindir)
    assert fake_meme.argvs.pop()[1:3] == ["--oc", str(d / ".hits_fimo_oc")]
    assert out.read_text() == FIMO_OC_ROWS

    # The trailer is dropped either way, so the expected output is exact.
    d = _latin1_dir(tmp_path)
    fa, db = inputs(d)
    out = run_fimo(fa, db, d / "hits.tsv", meme_bin=fake_meme.bindir)
    assert out == d / "hits.tsv"
    assert out.read_bytes() == FIMO_OC_ROWS.encode()


def test_fimo_text_mode_under_a_non_utf8_directory_is_byte_exact(tmp_path, fake_meme):
    """The contrast to the test above: `--text` streams FIMO's stdout to a file
    descriptor, so no codec ever sees it, and the same directory works."""
    for d in (_utf8_dir(tmp_path), _latin1_dir(tmp_path)):
        fa, db = d / "in.fa", d / "db.meme"
        fa.write_text(">s1\nACGT\n")
        db.write_text(MEME_DB)
        fake_meme.stdout = FIMO_TEXT.encode()
        fake_meme.stderr = b"Warning: text mode turns off computation of q-values\n"
        out = run_fimo(fa, db, d / "hits.tsv", text=True, meme_bin=fake_meme.bindir)
        assert fake_meme.argvs.pop()[1:] == [
            "--text",
            "--thresh",
            "1e-4",
            str(db),
            str(fa),
        ]
        assert out == d / "hits.tsv"
        assert out.read_bytes() == FIMO_TEXT.encode()
        assert sorted(x.name for x in d.iterdir()) == ["db.meme", "hits.tsv", "in.fa"]


@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason="match_count reads tomtom.tsv through read_tomtom, which decodes it "
    "strictly (open() in _table.read_meme_table); TOMTOM's provenance trailer quotes -oc and the motif paths, so a "
    "SUCCESSFUL comparison under a non-UTF-8 directory raises UnicodeDecodeError",
)
def test_match_count_under_a_non_utf8_directory_counts(tmp_path, fake_meme):
    def writes(argv: list[str]) -> dict[Path, bytes]:
        oc = Path(argv[argv.index("-oc") + 1])
        return {oc / "tomtom.tsv": _b(TT_SELF_ROWS + _tt_trailer(" ".join(argv[1:])))}

    fake_meme.writes = writes
    for_positive = _utf8_dir(tmp_path) / "planted.meme"
    for_positive.write_text(MEME_DB)
    # Positive control: one query motif matches, at q = 6.1e-05 < 0.1.
    n = match_count(for_positive, for_positive, meme_bin=fake_meme.bindir)
    assert n == 1
    oc = for_positive.parent / f"tomtom_vs_{for_positive.parent.name}_planted"
    assert fake_meme.argvs.pop()[1:3] == ["-oc", str(oc)]

    q = _latin1_dir(tmp_path) / "planted.meme"
    q.write_text(MEME_DB)
    assert match_count(q, q, meme_bin=fake_meme.bindir) == 1


# --------------------------------------------------------------------------
# A FASTA written on Windows
# --------------------------------------------------------------------------

_BOM = b"\xef\xbb\xbf"


@dataclass
class FakeFimoPopen:
    """`subprocess.Popen` for run_fimo_parallel: one FIMO hit row per record in
    the chunk it is given (header only when there is a row, as fimo --text
    does), through the REAL Popen with the wrapper's stdout=fh / stderr / text."""

    argvs: list[list[str]] = field(default_factory=list)

    def popen(self, cmd, **kwargs):
        argv = list(cmd)
        self.argvs.append(argv)
        names = [
            line[1:].strip()
            for line in Path(argv[-1]).read_text().splitlines()
            if line.startswith(">")
        ]
        rows = "".join(
            f"PLANTED1\tplanted\t{n}\t1\t8\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
            for n in names
        )
        out = (FIMO_HEADER + rows).encode() if rows else b""
        return _REAL_POPEN(_stub(out, b"", 0), **kwargs)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="split_fasta reads FASTA as UTF-8 without stripping a BOM, so a "
    "Windows 'UTF-8 with BOM' file's first line is '\\ufeff>s1', not a header: "
    "run_fimo_parallel silently never scans s1",
)
def test_a_bom_fasta_loses_no_record_in_run_fimo_parallel(
    tmp_path, fake_meme, monkeypatch
):
    fake = FakeFimoPopen()
    monkeypatch.setattr("memewrap.fimo.subprocess.Popen", fake.popen)
    db = tmp_path / "db.meme"
    db.write_text(MEME_DB)
    body = b">s1\nACGTACGT\n>s2\nACGTACGT\n"
    want = np.array([[16.0], [16.0]])

    def scan(name: str, data: bytes) -> np.ndarray:
        fa = tmp_path / f"{name}.fa"
        fa.write_bytes(data)
        with pytest.warns(UserWarning):  # the documented no-q-values warning
            merged = run_fimo_parallel(
                fa, db, tmp_path / name, n_chunks=2, meme_bin=fake_meme.bindir
            )
        return build_feature_matrix(merged, ["s1", "s2"], ["PLANTED1"])

    # Positive control: the same records without a BOM. Both are scanned, in
    # one chunk each, and both hits reach the matrix.
    assert np.array_equal(scan("plain", body), want)
    assert [Path(a[-1]).name for a in fake.argvs] == ["chunk_0.fa", "chunk_1.fa"]
    fake.argvs.clear()

    got = scan("bom", _BOM + body)
    # Each record has to reach FIMO, as it does without the BOM.
    assert len(fake.argvs) == 2
    assert np.array_equal(got, want), f"s1 never scanned: {got.tolist()}"


def test_a_crlf_fasta_splits_exactly_as_its_lf_twin(tmp_path):
    """Windows line endings: universal-newline reading must leave no '\\r' in a
    header or a sequence, or FIMO reports '\\r' as an unknown letter and the
    sequence name `s1\\r` matches no gene id downstream."""
    lf = b">s1 first\nACGT\nAC\n>s2\nTTTT\n>s3\nGGGG\n"
    crlf = lf.replace(b"\n", b"\r\n")
    assert b"\r" not in lf and crlf.count(b"\r\n") == lf.count(b"\n")

    def chunks(name: str, data: bytes) -> list[bytes]:
        fa = tmp_path / f"{name}.fa"
        fa.write_bytes(data)
        return [p.read_bytes() for p in split_fasta(fa, tmp_path / name, 2)]

    want = [b">s1 first\nACGTAC\n>s3\nGGGG\n", b">s2\nTTTT\n"]
    assert chunks("lf", lf) == want  # positive control: the LF file
    assert chunks("crlf", crlf) == want


# --------------------------------------------------------------------------
# A process whose locale codec is not UTF-8
# --------------------------------------------------------------------------
#
# Driven in a child interpreter, because the codec open() picks is fixed at
# startup: LC_ALL=C with UTF-8 mode off (-X utf8=0, and PYTHONCOERCECLOCALE=0
# so Python does not swap C for C.UTF-8) gives ASCII on glibc. This is the
# codec of a C/POSIX process on Python 3.10-3.14 whenever UTF-8 mode is off,
# and stands in for any locale that cannot decode UTF-8 (Windows' cp1252 leaves
# 0x81, 0x8D, 0x8F, 0x90 and 0x9D undefined, so e.g. "Á" = C3 81 fails there).
# FIMO writes its tables in whatever bytes the FASTA held: UTF-8 here.

_CHILD = r"""
import json, locale, subprocess, sys
from pathlib import Path
from memewrap import build_feature_matrix, read_tomtom, run_fimo
from memewrap.fimo import merge_fimo_tsvs, split_fasta

# Hex, because this process would decode a non-ASCII argv with its own codec.
case, work = sys.argv[1:3]
header, rows = (bytes.fromhex(a).decode("utf-8") for a in sys.argv[3:])
work = Path(work)
real_run = subprocess.run

def fake_run(cmd, **kwargs):
    oc = Path(cmd[cmd.index("--oc") + 1])
    oc.mkdir(parents=True, exist_ok=True)
    (oc / "fimo.tsv").write_bytes(rows.encode("utf-8"))
    return real_run([sys.executable, "-I", "-S", "-c", "pass"], **kwargs)

subprocess.run = fake_run
result = {"codec": locale.getpreferredencoding(False)}
# The package's own pandas reader, on the same UTF-8 table, in this process.
(work / "table.tsv").write_bytes(rows.encode("utf-8"))
result["matrix"] = build_feature_matrix(
    work / "table.tsv", ["s1", "s2"], ["PLANTED1"]).tolist()
try:
    if case == "run_fimo":
        fa, db = work / "in.fa", work / "db.meme"
        fa.write_bytes(b">s1\nACGT\n"); db.write_bytes(b"MEME version 4\n")
        exe = work / "bin"
        out = run_fimo(fa, db, work / "hits.tsv", meme_bin=exe)
        result["out"] = out.read_bytes().decode("utf-8")
    elif case == "split_fasta":
        fa = work / "in.fa"
        fa.write_bytes(f">{header}\nACGT\n>s2\nTTTT\n".encode("utf-8"))
        parts = split_fasta(fa, work / "chunks", 1)
        result["out"] = parts[0].read_bytes().decode("utf-8")
    elif case == "merge_fimo_tsvs":
        part = work / "fimo_0.txt"
        part.write_bytes(rows.encode("utf-8"))
        result["out"] = merge_fimo_tsvs([part], work / "fimo.tsv").read_bytes().decode("utf-8")
    elif case == "read_tomtom":
        tt = work / "tomtom.tsv"
        tt.write_bytes((
            "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\t"
            "Overlap\tQuery_consensus\tTarget_consensus\tOrientation\n"
            f"{header}\tPLANTED1\t0\t3.05173e-05\t3.05173e-05\t6.10347e-05\t8\t"
            "TGTCTCTC\tTGTCTCTC\t+\n").encode("utf-8"))
        result["out"] = "|".join(read_tomtom(tt)["Query_ID"])
except Exception as e:
    result["error"] = f"{type(e).__name__}: {e}"
print(json.dumps(result))
"""


def _run_in_c_locale(tmp_path: Path, case: str, header: str) -> dict:
    work = tmp_path / f"{case}_{header.encode().hex()}"
    work.mkdir()
    exe = work / "bin" / "fimo"
    exe.parent.mkdir()
    exe.write_text("#!/bin/sh\necho 'stub fimo ran: not patched' >&2\nexit 99\n")
    exe.chmod(0o755)
    rows = (
        FIMO_HEADER
        + f"PLANTED1\tplanted\t{header}\t5\t12\t+\t16\t1.47e-05\t0.00022\tTGTCTCTC\n"
        + "PLANTED1\tplanted\ts2\t3\t10\t-\t12\t1.47e-05\t0.00022\tTGTCTCTC\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LC_", "PYTHON"))}
    env.update(
        LC_ALL="C",
        LANG="C",
        PYTHONCOERCECLOCALE="0",
        PYTHONUTF8="0",
        PYTHONPATH=str(Path(memewrap.__file__).resolve().parent.parent),
    )
    # mutmut's stats pass sets MUTANT_UNDER_TEST=stats; inherited, every
    # trampoline in this child looks up a mutmut config it cannot find and
    # raises before the code under test (see test_fimo.py). Run the original.
    if env.get("MUTANT_UNDER_TEST") == "stats":
        env["MUTANT_UNDER_TEST"] = ""
    proc = _REAL_RUN(
        [
            *(sys.executable, "-X", "utf8=0", "-c", _CHILD, case, str(work)),
            *(header.encode().hex(), rows.encode().hex()),
        ],
        capture_output=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    result = json.loads(proc.stdout)
    # Precondition: the child really runs with a codec that cannot read UTF-8.
    assert result["codec"] == "ANSI_X3.4-1968", result
    return {"rows": rows, **result}


def _expected(case: str, header: str, rows: str) -> str:
    if case == "split_fasta":
        return f">{header}\nACGT\n>s2\nTTTT\n"
    if case == "read_tomtom":
        return header  # the one row's Query_ID
    return rows


_LOCALE_CODEC = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="fimo.py's and _table.py's open() calls take the locale codec while "
    "build_feature_matrix reads UTF-8: under a non-UTF-8 locale a UTF-8 "
    "sequence or motif name raises UnicodeDecodeError here, though "
    "build_feature_matrix reads the same table in the same process",
)


@pytest.mark.parametrize(
    "case",
    [
        "run_fimo",
        *(
            pytest.param(c, marks=_LOCALE_CODEC)
            for c in ("split_fasta", "merge_fimo_tsvs", "read_tomtom")
        ),
    ],
)
def test_text_io_under_a_non_utf8_locale_round_trips_utf8(tmp_path, case):
    # Positive control: an ASCII sequence name passes through exactly, in the
    # same child, and build_feature_matrix reads the table.
    ok = _run_in_c_locale(tmp_path, case, "s1")
    assert "error" not in ok, ok["error"]
    assert ok["out"] == _expected(case, "s1", ok["rows"])
    assert ok["matrix"] == [[16.0], [12.0]]

    # "Ábaco-1": a UTF-8 name (C3 81 ...). pandas still reads the table: the
    # gene id is not s1, so its row is zero and s2's hit is intact.
    got = _run_in_c_locale(tmp_path, case, "Ábaco-1")
    assert got["matrix"] == [[0.0], [12.0]]
    assert "error" not in got, f"{case}: {got['error']}"
    assert got["out"] == _expected(case, "Ábaco-1", got["rows"])
