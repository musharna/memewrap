"""Security audit: how the wrappers build commands, handle paths and read bytes.

Scope: subprocess and shell construction, path handling, secrets in error
messages, file handling, URL inputs and decoding of untrusted bytes. Source
modules are not edited here; each real bug found is kept as a strict xfail whose
`raises=` names the exception it fails with today, so it cannot pass or fail for
some other reason without the suite saying so.

## How the binaries are replaced

The binary-free tests do not mock `subprocess.run`. They point `meme_bin` at a
directory of executable Python scripts named `streme`, `sea`, `ame`, `tomtom`
and `fimo` (`FakeMeme`), so the wrapper's own `subprocess.run` / `Popen` call
really executes a process. Each script appends its argv to a log and replays
bytes from a spec: stdout, stderr, exit status and files written into `--oc`.
The bytes replayed are ones captured from MEME 5.5.9; the `meme`-marked tests at
the bottom run the real binaries and assert that they do produce them, so the
replay is a checked belief, not an assumed one.

Those real-binary tests are all passing tests. The xfails stay binary-free:
pytest reports an xfail as skipped in JUnit XML, and tests.yml's
assert-real-execution-ran step fails the build on any skipped `meme` test.
"""

from __future__ import annotations

import ast
import codecs
import errno
import json
import locale
import socket
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import requires_enrichment, requires_meme
from memewrap import (
    AME_SHUFFLE,
    FimoError,
    StremeError,
    find_tool,
    match_count,
    read_ame,
    read_sea,
    require_tools,
    run_ame,
    run_fimo,
    run_fimo_parallel,
    run_sea,
    run_streme,
    run_tomtom,
    verify_meme_db,
    verify_tools,
)
from memewrap.motifdb import MotifDb

PKG = Path(__file__).resolve().parent.parent / "memewrap"

# --------------------------------------------------------------------------
# Captured MEME 5.5.9 bytes
# --------------------------------------------------------------------------

SEA_HEADER = (
    "RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR\t"
    "PVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
)


def _sea_row(alt: str) -> str:
    return (
        f"1\tdb.meme\tPLANTED1\t{alt}\tTGTCTCTC\t3\t100.00\t1\t33.33\t2\t6.3\t"
        "2.00e-1\t-1.61\t2.00e-1\t-1.61\t2.00e-1\t-1.61\n"
    )


AME_HEADER = (
    "rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value\t"
    "E-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
)


def _ame_row(alt: str) -> str:
    return (
        f"1\tdb.meme\tPLANTED1\t{alt}\tTGTCTCTC\t2.37e-8\t4.98e-7\t4.98e-7\t21\t3\t"
        "3\t1002\t1.63e+03\t3\t100.00\t1\t0.10\n"
    )


TOMTOM_TSV = (
    "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\tOverlap\t"
    "Query_consensus\tTarget_consensus\tOrientation\n"
    "PLANTED1\tPLANTED1\t0\t3.05173e-05\t3.05173e-05\t6.10347e-05\t8\t"
    "TGTCTCTC\tTGTCTCTC\t+\n"
)

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)
FIMO_ROW = "PLANTED1\tplanted\ts0\t5\t12\t+\t16\t1.47e-05\t\tTGTCTCTC\n"

STREME_TXT = "MEME version 5.5.9\n\nMOTIF 1-TGTCTCTC STREME-1\n"

# STREME 5.5.9's warning for a too-short sequence quotes the FASTA header raw.
# In latin-1 a header like `>short\xe9` puts a byte on stderr that is not UTF-8.
# Kept as a str of code points < 256; the fake writes it with latin-1, so
# "\xe9" leaves the process as the single byte 0xE9.
STREME_LATIN1_WARNING = (
    "# Warning: Ignoring sequence '>short\xe9' because it is too short (2 < 8).\n"
)
STREME_ASCII_WARNING = (
    "# Warning: Ignoring sequence '>short' because it is too short (2 < 8).\n"
)
STREME_NO_SEQS = (
    "ERROR: No (valid) sequences in multiple FASTA file.\n"
    "ERROR: There was a problem reading the primary sequence file 'p.fa'.\n"
)

# --------------------------------------------------------------------------
# FakeMeme: real executables standing in for the MEME binaries
# --------------------------------------------------------------------------

_FAKE = r"""
import json, sys
from pathlib import Path

here = Path(__file__).resolve().parent
tool = Path(sys.argv[0]).name
with open(here / "argv.jsonl", "a") as fh:
    fh.write(json.dumps([tool, *sys.argv[1:]]) + "\n")
spec = json.loads((here / "spec.json").read_text()).get(tool, {})

if tool == "fimo":
    # Real FIMO's first act: open both positional inputs.
    for p in sys.argv[-2:]:
        if not Path(p).is_file():
            sys.stderr.write(f"FATAL: Couldn't open the file {p}.\n")
            sys.exit(1)

oc = None
for flag in ("--oc", "-oc"):
    if flag in sys.argv:
        oc = Path(sys.argv[sys.argv.index(flag) + 1])
for name, body in spec.get("oc_files", {}).items() if oc else ():
    oc.mkdir(parents=True, exist_ok=True)
    (oc / name).write_bytes(body.encode("latin-1"))
sys.stdout.buffer.write(spec.get("stdout", "").encode("latin-1"))
sys.stderr.buffer.write(spec.get("stderr", "").encode("latin-1"))
sys.exit(spec.get("rc", 0))
"""

# Specs under which each wrapper's default call succeeds.
_OK_SPECS: dict[str, dict] = {
    "streme": {"oc_files": {"streme.txt": STREME_TXT}},
    "sea": {"stdout": SEA_HEADER + _sea_row("planted")},
    "ame": {"stdout": AME_HEADER + _ame_row("planted")},
    "tomtom": {"oc_files": {"tomtom.tsv": TOMTOM_TSV}},
    "fimo": {"stdout": FIMO_HEADER + FIMO_ROW, "oc_files": {"fimo.tsv": FIMO_HEADER}},
}


class FakeMeme:
    def __init__(self, bindir: Path) -> None:
        self.bin = bindir
        bindir.mkdir(parents=True, exist_ok=True)
        for tool in _OK_SPECS:
            exe = bindir / tool
            exe.write_text(f"#!{sys.executable} -I\n{_FAKE}")
            exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
        self.specs = {k: dict(v) for k, v in _OK_SPECS.items()}
        self._write()

    def _write(self) -> None:
        (self.bin / "spec.json").write_text(json.dumps(self.specs))

    def set(self, tool: str, **spec) -> None:
        self.specs[tool] = spec
        self._write()

    def argvs(self, tool: str) -> list[list[str]]:
        log = self.bin / "argv.jsonl"
        if not log.exists():
            return []
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        return [r[1:] for r in rows if r[0] == tool]


@pytest.fixture
def fake(tmp_path, monkeypatch):
    # MEME_BIN pointed at the fakes too, so nothing on this host's PATH or
    # environment can stand in for them.
    f = FakeMeme(tmp_path / "fakebin")
    monkeypatch.setenv("MEME_BIN", str(f.bin))
    return f


def _meme_db(path: Path, alt: str = "planted") -> Path:
    rows = "\n".join(
        " ".join("0.997" if b == x else "0.001" for b in "ACGT") for x in "TGTCTCTC"
    )
    path.write_bytes(
        (
            "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
            "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
            f"MOTIF PLANTED1 {alt}\n"
            "letter-probability matrix: alength= 4 w= 8 nsites= 100 E= 1e-30\n"
            f"{rows}\n"
        ).encode("latin-1")
    )
    return path


def _fasta(path: Path, n: int = 3) -> Path:
    path.write_text("".join(f">s{i}\nAAAATGTCTCTCGGGGAAAATTTTCCCC\n" for i in range(n)))
    return path


@pytest.fixture
def utf8_locale():
    """The untrusted-bytes bugs are strict-UTF-8 decode errors.

    `subprocess.run(text=True)` decodes with the locale's encoding; under a
    latin-1 locale every byte decodes and those xfails would XPASS for a reason
    unrelated to a fix. CI (ubuntu, C.UTF-8) and UTF-8 mode both decode UTF-8.
    """
    enc = codecs.lookup(locale.getpreferredencoding(False)).name
    if enc != "utf-8":
        pytest.skip(f"locale encoding is {enc}, not utf-8")


# ==========================================================================
# 1. Subprocess construction: no shell, one argv element per path
# ==========================================================================

# Each piece would do something if a shell ever saw it: word splitting on the
# spaces, a second command after `;`, command substitution in `$(..)` and
# backticks, and unbalanced quotes.
HOSTILE = "a b;touch PWNED_SEMI;$(touch PWNED_SUBST)`touch PWNED_TICK`'\""


def _hostile_case(which, d):
    """(call, expected argv after the exe, expected return) for one wrapper."""
    p, c = _fasta(d / "p.fa"), _fasta(d / "c.fa")
    m = _meme_db(d / "m.meme")
    out = d / "out"
    if which == "streme":
        argv = ["--p", str(p), "--n", str(c), "--oc", str(out)]
        argv += ["--minw", "8", "--maxw", "15", "--dna"]
        return (lambda: run_streme(p, c, out)), argv, out / "streme.txt"
    if which == "sea":
        argv = ["--text", "--p", str(p), "--n", str(c), "--m", str(m)]
        return (lambda: run_sea(p, m, out, control=c)), argv, out / "sea.tsv"
    if which == "ame":
        argv = ["--text", "--control", str(c), str(p), str(m)]
        return (lambda: run_ame(p, m, out, control=c)), argv, out / "ame.tsv"
    if which == "tomtom":
        argv = ["-oc", str(out), "-thresh", "0.5", "-dist", "ed"]
        argv += ["-min-overlap", "4", str(m), str(m)]
        return (lambda: run_tomtom(m, m, out)), argv, out / "tomtom.tsv"
    if which == "fimo_text":
        argv = ["--text", "--thresh", "1e-4", str(m), str(p)]
        t = d / "hits.tsv"
        return (lambda: run_fimo(p, m, t, text=True)), argv, t
    if which == "fimo_oc":
        t = d / "hits.tsv"
        argv = ["--oc", str(d / ".hits_fimo_oc"), "--thresh", "1e-4"]
        argv += ["--max-stored-scores", "100000", str(m), str(p)]
        return (lambda: run_fimo(p, m, t)), argv, t
    assert which == "fimo_parallel"
    argv = ["--text", "--thresh", "1e-4", str(m), str(out / "chunk_0.fa")]
    return (lambda: run_fimo_parallel(p, m, out, n_chunks=1)), argv, out / "fimo.tsv"


_WRAPPERS = ["streme", "sea", "ame", "tomtom", "fimo_text", "fimo_oc", "fimo_parallel"]


@pytest.mark.filterwarnings("ignore:fimo --text streams hits")
@pytest.mark.parametrize("which", _WRAPPERS)
def test_shell_metacharacters_in_paths_reach_the_binary_verbatim_and_no_shell_runs(
    tmp_path, monkeypatch, fake, which
):
    """Every wrapper passes a list argv, never `shell=True`, and each path is one
    element, byte for byte. The positive control is the run itself: it returns
    the output path, which only happens if the binary got usable paths."""
    monkeypatch.chdir(tmp_path)
    d = tmp_path / HOSTILE
    d.mkdir()
    # The outermost call only: subprocess.run itself calls Popen.
    seen: list[tuple[object, dict]] = []
    depth = [0]
    for name in ("run", "Popen"):
        real = getattr(subprocess, name)

        def spy(cmd, *a, _real=real, **kw):
            if depth[0] == 0:
                seen.append((cmd, kw))
            depth[0] += 1
            try:
                return _real(cmd, *a, **kw)
            finally:
                depth[0] -= 1

        monkeypatch.setattr(subprocess, name, spy)

    call, expected_argv, expected_out = _hostile_case(which, d)
    assert call() == expected_out
    assert expected_out.is_file()

    tool = "fimo" if which.startswith("fimo") else which
    assert fake.argvs(tool) == [expected_argv]
    assert len(seen) == 1
    cmd, kw = seen[0]
    assert isinstance(cmd, list)
    assert kw.get("shell", False) is False
    assert cmd == [str(fake.bin / tool), *expected_argv]
    # Nothing a shell would have created exists anywhere under tmp_path.
    assert sorted(p.name for p in tmp_path.rglob("PWNED*")) == []


def test_a_secret_in_the_environment_does_not_reach_the_error_message(
    tmp_path, monkeypatch, fake
):
    """A failed run's message is the command and the tail of stderr, exactly:
    nothing from the environment the binary inherited."""
    secret = "AKIA-not-a-real-key-7f3e9c"
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", secret)
    p, c = _fasta(tmp_path / "p.fa"), _fasta(tmp_path / "c.fa")
    out = tmp_path / "out"
    assert run_streme(p, c, out) == out / "streme.txt"  # positive control

    fake.set("streme", stderr="ERROR: bad alphabet\n", rc=2)
    with pytest.raises(StremeError) as e:
        run_streme(p, c, out)
    argv = [str(fake.bin / "streme"), *fake.argvs("streme")[-1]]
    assert str(e.value) == (
        f"streme exited 2\n  command: {' '.join(argv)}\n  stderr: ERROR: bad alphabet"
    )
    assert secret not in str(e.value)


# ==========================================================================
# 2. Argument injection: a path that starts with "-"
# ==========================================================================
#
# TOMTOM and AME take their inputs as positional arguments, and both parse a
# positional that starts with "-" as an option (real 5.5.9 behaviour, asserted
# in test_real_tomtom_reads_a_target_named_dash_evalue_as_the_flag and
# test_real_ame_refuses_a_sequence_file_named_dash_x). The wrapper checks
# is_file() first, so the file exists; it is then handed to the binary in a
# slot where it is not read as a file. "./-x" is no workaround for a caller:
# pathlib normalises it back to "-x" before the wrapper sees it.


def test_pathlib_drops_the_dot_slash_a_caller_would_use_to_escape_a_dash():
    assert str(Path("./-evalue")) == "-evalue"
    assert str(Path("/abs/-evalue")) == "/abs/-evalue"  # control: absolute survives


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_tomtom passes a query/target path starting with '-' bare; "
    "TOMTOM parses it as an option (a target named -evalue makes -thresh an "
    "E-value threshold and exits 0)",
)
def test_tomtom_never_puts_a_dash_leading_path_where_tomtom_reads_options(
    tmp_path, monkeypatch, fake
):
    monkeypatch.chdir(tmp_path)
    q = _meme_db(tmp_path / "q.meme")
    t = _meme_db(tmp_path / "t.meme")
    dash = _meme_db(tmp_path / "-evalue")

    # Positive control: ordinary names arrive as given, after the options.
    assert run_tomtom("q.meme", ["t.meme"], "o1") == Path("o1/tomtom.tsv")
    assert fake.argvs("tomtom")[-1][-2:] == ["q.meme", "t.meme"]

    run_tomtom(q.name, [dash.name, t.name], "o2")
    positional = fake.argvs("tomtom")[-1][8:]
    assert [Path(a).resolve() for a in positional] == [q, dash, t]
    assert [a for a in positional if a.startswith("-")] == []


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_ame passes a sequence/motif path starting with '-' bare; AME "
    "parses it as an option and exits 1 with its usage text",
)
def test_ame_never_puts_a_dash_leading_path_where_ame_reads_options(
    tmp_path, monkeypatch, fake
):
    monkeypatch.chdir(tmp_path)
    seqs = _fasta(tmp_path / "-x.fa")
    m = _meme_db(tmp_path / "-m.meme")
    _fasta(tmp_path / "ok.fa")
    _meme_db(tmp_path / "ok.meme")

    assert run_ame("ok.fa", "ok.meme", "o1", control=AME_SHUFFLE) == Path("o1/ame.tsv")
    assert fake.argvs("ame")[-1][-2:] == ["ok.fa", "ok.meme"]  # positive control

    run_ame(seqs.name, m.name, "o2", control=AME_SHUFFLE)
    positional = fake.argvs("ame")[-1][-2:]
    assert [Path(a).resolve() for a in positional] == [seqs, m]
    assert [a for a in positional if a.startswith("-")] == []


def test_streme_and_sea_take_dash_leading_paths_as_option_values(
    tmp_path, monkeypatch, fake
):
    """STREME and SEA take every path as the VALUE of a flag (--p, --n, --m),
    which getopt never reads as an option. Not a bug; pinned so a refactor
    that moves a path to a positional slot is seen."""
    monkeypatch.chdir(tmp_path)
    p, c = _fasta(tmp_path / "-p.fa"), _fasta(tmp_path / "-c.fa")
    m = _meme_db(tmp_path / "-m.meme")
    assert run_streme(p.name, c.name, "so") == Path("so/streme.txt")
    assert fake.argvs("streme")[-1][:4] == ["--p", "-p.fa", "--n", "-c.fa"]
    assert run_sea(p.name, m.name, "se") == Path("se/sea.tsv")
    assert fake.argvs("sea")[-1] == ["--text", "--p", "-p.fa", "--m", "-m.meme"]


# ==========================================================================
# 3. Untrusted bytes: a non-UTF-8 byte from the binary
# ==========================================================================
#
# FASTA headers and motif names come from files the caller did not write
# (downloads, collaborators, upstream tools). MEME copies them to its output
# raw. The wrappers decode the binary's output with `text=True`, i.e. strictly,
# so one latin-1 byte turns a finished run into a UnicodeDecodeError.


@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason="run_streme decodes stderr strictly; a STREME warning quoting a "
    "latin-1 FASTA header makes a successful run raise UnicodeDecodeError",
)
def test_streme_returns_its_motifs_when_a_warning_quotes_a_latin1_header(
    tmp_path, fake, utf8_locale
):
    p, c = _fasta(tmp_path / "p.fa"), _fasta(tmp_path / "c.fa")
    out = tmp_path / "out"
    ok = {"oc_files": {"streme.txt": STREME_TXT}}
    fake.set("streme", stderr=STREME_ASCII_WARNING, **ok)
    assert run_streme(p, c, out) == out / "streme.txt"  # positive control

    fake.set("streme", stderr=STREME_LATIN1_WARNING, **ok)
    assert run_streme(p, c, out) == out / "streme.txt"
    assert (out / "streme.txt").read_text() == STREME_TXT


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_streme: a failed STREME whose stderr quotes a latin-1 header "
    "raises UnicodeDecodeError, not StremeError, and skips the cleanup, leaving "
    "STREME's 0-byte streme.txt (reads as 'no motifs')",
)
def test_a_failed_streme_with_latin1_stderr_is_a_StremeError_and_leaves_no_table(
    tmp_path, fake, utf8_locale
):
    p, c = _fasta(tmp_path / "p.fa"), _fasta(tmp_path / "c.fa")
    out = tmp_path / "out"
    # STREME 5.5.9 truncates streme.txt to 0 bytes and exits 1 on this input.
    failed = {"oc_files": {"streme.txt": ""}, "rc": 1}

    fake.set("streme", stderr=STREME_ASCII_WARNING + STREME_NO_SEQS, **failed)
    with pytest.raises(StremeError) as e:  # positive control: the ASCII case
        run_streme(p, c, out)
    assert str(e.value).endswith(
        "stderr: " + (STREME_ASCII_WARNING + STREME_NO_SEQS).strip()
    )
    assert sorted(x.name for x in out.iterdir()) == []

    fake.set("streme", stderr=STREME_LATIN1_WARNING + STREME_NO_SEQS, **failed)
    # Both exception types are named so one assertion shows both symptoms:
    # which error the caller got, and what it left at the output path.
    try:
        run_streme(p, c, out)
        got = None
    except (StremeError, UnicodeDecodeError) as err:
        got = type(err)
    left = sorted(x.name for x in out.iterdir())
    assert (got, left) == (StremeError, [])


@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason="run_sea decodes stdout strictly; a motif alt-ID with a latin-1 byte "
    "turns SEA's exit-0 table into UnicodeDecodeError",
)
def test_sea_returns_the_table_when_a_motif_name_is_latin1(tmp_path, fake, utf8_locale):
    p = _fasta(tmp_path / "p.fa")
    m = _meme_db(tmp_path / "m.meme")
    out = tmp_path / "out"
    fake.set("sea", stdout=SEA_HEADER + _sea_row("plante"))
    assert read_sea(run_sea(p, m, out))["ID"].tolist() == ["PLANTED1"]  # control

    fake.set("sea", stdout=SEA_HEADER + _sea_row("plant\xe9"))
    tsv = run_sea(p, m, out)
    assert read_sea(tsv)["ID"].tolist() == ["PLANTED1"]


@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason="run_ame decodes stdout strictly; a motif alt-ID with a latin-1 byte "
    "turns AME's exit-0 table into UnicodeDecodeError",
)
def test_ame_returns_the_table_when_a_motif_name_is_latin1(tmp_path, fake, utf8_locale):
    p = _fasta(tmp_path / "p.fa")
    m = _meme_db(tmp_path / "m.meme")
    out = tmp_path / "out"
    fake.set("ame", stdout=AME_HEADER + _ame_row("plante"))
    df = read_ame(run_ame(p, m, out, control=AME_SHUFFLE))
    assert df["motif_ID"].tolist() == ["PLANTED1"]  # positive control

    fake.set("ame", stdout=AME_HEADER + _ame_row("plant\xe9"))
    tsv = run_ame(p, m, out, control=AME_SHUFFLE)
    assert read_ame(tsv)["motif_ID"].tolist() == ["PLANTED1"]


def test_a_latin1_byte_on_fimo_text_stdout_is_copied_not_decoded(tmp_path, fake):
    """run_fimo(text=True) hands FIMO a file as stdout, so the bytes go to disk
    undecoded. Pinned: the contrast that shows the decode is a choice."""
    p = _fasta(tmp_path / "p.fa")
    m = _meme_db(tmp_path / "m.meme")
    fake.set("fimo", stdout=FIMO_HEADER + FIMO_ROW.replace("planted", "plant\xe9"))
    t = run_fimo(p, m, tmp_path / "hits.tsv", text=True)
    assert t.read_bytes() == (FIMO_HEADER + FIMO_ROW).encode().replace(
        b"planted", b"plant\xe9"
    )


# ==========================================================================
# 4. Path handling
# ==========================================================================


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_fimo unlinks out_tsv before checking it is not an input, so "
    "run_fimo(x.fa, db, out_tsv=x.fa) deletes the caller's FASTA (or motif file)",
)
@pytest.mark.parametrize("clobbered", ["fasta", "motifs"])
def test_run_fimo_never_deletes_an_input_given_as_out_tsv(tmp_path, fake, clobbered):
    fa = _fasta(tmp_path / "in.fa")
    db = _meme_db(tmp_path / "db.meme")
    before = {"fasta": fa.read_bytes(), "motifs": db.read_bytes()}

    out = tmp_path / "hits.tsv"  # positive control: a distinct out_tsv
    assert run_fimo(fa, db, out) == out
    assert out.read_text() == FIMO_HEADER

    target = fa if clobbered == "fasta" else db
    # Refusing up front (ValueError) or failing in FIMO are both acceptable;
    # what is not is the input being gone afterwards.
    with pytest.raises((ValueError, FimoError)):
        run_fimo(fa, db, target)
    assert target.is_file(), f"run_fimo deleted its {clobbered} input"
    assert target.read_bytes() == before[clobbered]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="match_count's default outdir is keyed on the target's PARENT dir "
    "name, so targets sharing a directory (dbs/a.meme, dbs/b.meme) all write "
    "tomtom_vs_dbs and each overwrites the last one's detail",
)
def test_match_count_default_outdirs_do_not_collide_for_targets_in_one_directory(
    tmp_path, fake
):
    for d in ("query", "run1", "run2", "dbs"):
        (tmp_path / d).mkdir()
    q = _meme_db(tmp_path / "query" / "streme.txt")
    r1 = _meme_db(tmp_path / "run1" / "streme.txt").parent
    r2 = _meme_db(tmp_path / "run2" / "streme.txt").parent

    def oc_of_last_call():
        argv = fake.argvs("tomtom")[-1]
        return Path(argv[argv.index("-oc") + 1])

    # Positive control: the case the docstring was written for.
    assert match_count(q, r1 / "streme.txt") == 1
    assert oc_of_last_call() == tmp_path / "query" / "tomtom_vs_run1"
    assert match_count(q, r2 / "streme.txt") == 1
    assert oc_of_last_call() == tmp_path / "query" / "tomtom_vs_run2"

    a = _meme_db(tmp_path / "dbs" / "a.meme")
    b = _meme_db(tmp_path / "dbs" / "b.meme")
    match_count(q, a)
    oc_a = oc_of_last_call()
    match_count(q, b)
    oc_b = oc_of_last_call()
    assert oc_a != oc_b, f"both comparisons wrote {oc_a}"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_fimo(text=True) opens its fixed-name temp file .<name>.part "
    "with open('w'), following a symlink planted there: FIMO's output "
    "overwrites the link's target (needs write access to out_tsv's directory)",
)
def test_run_fimo_text_does_not_write_through_a_symlink_at_its_part_file(
    tmp_path, fake
):
    fa = _fasta(tmp_path / "in.fa")
    db = _meme_db(tmp_path / "db.meme")
    shared = tmp_path / "shared"
    shared.mkdir()
    out = shared / "hits.tsv"

    assert run_fimo(fa, db, out, text=True) == out  # positive control
    assert out.read_text() == FIMO_HEADER + FIMO_ROW

    victim = tmp_path / "victim.txt"
    victim.write_text("do not overwrite\n")
    (shared / ".hits.tsv.part").symlink_to(victim)
    run_fimo(fa, db, out, text=True)
    assert victim.read_text() == "do not overwrite\n"
    assert not out.is_symlink()
    assert out.read_text() == FIMO_HEADER + FIMO_ROW


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="find_tool promises an absolute path but returns a relative one for "
    "a relative MEME_BIN or meme_bin=, which names a different file after a chdir",
)
def test_find_tool_returns_an_absolute_path_for_a_relative_meme_bin(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    exe = tmp_path / "bin" / "streme"
    exe.parent.mkdir()
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)

    # Positive control: an absolute meme_bin comes back as given.
    assert find_tool("streme", tmp_path / "bin") == exe

    monkeypatch.setenv("MEME_BIN", "bin")
    found = {
        "env": find_tool("streme"),
        "arg": find_tool("streme", "bin"),
        "verify": verify_tools(("streme",))["streme"],
        "require": require_tools(("streme",))["streme"],
    }
    assert found == dict.fromkeys(found, exe)


# ==========================================================================
# 5. Process and file-handle hygiene
# ==========================================================================


@pytest.mark.filterwarnings("ignore:fimo --text streams hits")
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_fimo_parallel: when launching chunk k fails (EMFILE/EAGAIN at "
    "open() or Popen), chunks 0..k-1 keep running unwaited and their output "
    "handles stay open",
)
def test_a_failed_chunk_launch_reaps_the_chunks_already_running(
    tmp_path, monkeypatch, fake
):
    fa = _fasta(tmp_path / "in.fa", n=3)
    db = _meme_db(tmp_path / "db.meme")
    real_popen = subprocess.Popen
    launched: list[tuple[subprocess.Popen, object]] = []

    def popen(cmd, *a, fail_at=None, sleep="0", **kw):
        if len(launched) == fail_at:
            raise OSError(errno.EMFILE, "Too many open files")
        stub = [sys.executable, "-I", "-S", "-c", f"import time; time.sleep({sleep})"]
        p = real_popen(stub, *a, **kw)
        launched.append((p, kw["stdout"]))
        return p

    # Positive control: every launch succeeds, every child is waited and every
    # handle closed.
    monkeypatch.setattr(subprocess, "Popen", popen)
    assert run_fimo_parallel(fa, db, tmp_path / "ok", n_chunks=3) == (
        tmp_path / "ok" / "fimo.tsv"
    )
    assert [(p.returncode, fh.closed) for p, fh in launched] == [(0, True)] * 3

    launched.clear()
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda cmd, *a, **kw: popen(cmd, *a, fail_at=2, sleep="60", **kw),
    )
    try:
        with pytest.raises((OSError, FimoError)):
            run_fimo_parallel(fa, db, tmp_path / "bad", n_chunks=3)
        state = [(p.returncode is not None, fh.closed) for p, fh in launched]
    finally:
        for p, fh in launched:
            p.kill()
            p.wait()
            fh.close()
    assert len(state) == 2
    assert state == [(True, True), (True, True)]


# ==========================================================================
# 6. URLs and other non-file inputs: refused locally, nothing fetched
# ==========================================================================


@pytest.fixture
def no_network(monkeypatch):
    def refuse(self, *a, **kw):
        raise AssertionError(f"network access attempted: {a}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


URL = "https://example.invalid/JASPAR2024_CORE_plants.meme"


def _url_cases(tmp_path):
    p, m = _fasta(tmp_path / "p.fa"), _meme_db(tmp_path / "m.meme")
    o = tmp_path / "o"
    u = Path(URL)  # what the wrapper prints: pathlib folds the "//"
    return [
        ("streme", lambda: run_streme(URL, p, o), f"primary FASTA does not exist: {u}"),
        ("sea", lambda: run_sea(p, URL, o), f"motif file does not exist: {u}"),
        (
            "ame",
            lambda: run_ame(p, m, o, control=URL),
            f"control FASTA does not exist: {URL}",
        ),
        (
            "tomtom",
            lambda: run_tomtom(m, URL, o),
            f"target motif file does not exist: {u}",
        ),
        ("fimo", lambda: run_fimo(URL, m, o / "h.tsv"), f"FASTA does not exist: {u}"),
    ]


def test_url_inputs_are_refused_as_missing_files_before_any_process_or_socket(
    tmp_path, fake, no_network
):
    for tool, call, message in _url_cases(tmp_path):
        with pytest.raises(FileNotFoundError) as e:
            call()
        assert str(e.value) == message, tool
        assert fake.argvs(tool) == [], f"{tool} launched for a URL input"
    # Positive control: the same wrapper with a local file runs the fake.
    p, m = _fasta(tmp_path / "p.fa"), _meme_db(tmp_path / "m.meme")
    assert run_sea(p, m, tmp_path / "o") == tmp_path / "o" / "sea.tsv"
    assert len(fake.argvs("sea")) == 1


def test_verify_meme_db_reads_local_files_and_never_fetches_a_url(tmp_path, no_network):
    db = _meme_db(tmp_path / "m.meme")
    assert verify_meme_db(db) == MotifDb(
        path=db, n_motifs=1, meme_version="4", exists=True
    )
    assert verify_meme_db(URL) == MotifDb(
        path=Path(URL), n_motifs=0, meme_version=None, exists=False
    )


def test_a_NUL_in_a_path_is_a_missing_file_not_a_crash_and_launches_nothing(
    tmp_path, fake
):
    p, m = _fasta(tmp_path / "p.fa"), _meme_db(tmp_path / "m.meme")
    with pytest.raises(FileNotFoundError) as e:
        run_sea(str(p) + "\0.fa", m, tmp_path / "o")
    assert str(e.value) == f"primary FASTA does not exist: {p}\0.fa"
    assert fake.argvs("sea") == []
    assert run_sea(p, m, tmp_path / "o") == tmp_path / "o" / "sea.tsv"  # control


# ==========================================================================
# 7. Static tripwire: no shell, no eval, no unpickling in the package
# ==========================================================================

_BANNED_CALLS = {
    "eval",
    "exec",
    "os.system",
    "os.popen",
    "pickle.load",
    "pickle.loads",
    "marshal.loads",
    "yaml.load",
    "shelve.open",
    "subprocess.getoutput",
    "subprocess.getstatusoutput",
}


def _risky_calls(source: str) -> list[str]:
    hits = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func)
        if name in _BANNED_CALLS:
            hits.append(name)
        for kw in node.keywords:
            if kw.arg == "shell" and not (
                isinstance(kw.value, ast.Constant) and kw.value.value is False
            ):
                hits.append(f"{name}(shell=...)")
    return hits


def test_the_package_never_spawns_a_shell_or_deserialises_with_code_execution():
    # Positive control: the scanner sees each construct it looks for.
    planted = (
        "import os, pickle, subprocess\n"
        "subprocess.run('x', shell=True)\nos.system('x')\npickle.loads(b'')\n"
        "eval('1')\nsubprocess.run(['x'], shell=False)\n"
    )
    assert _risky_calls(planted) == [
        "subprocess.run(shell=...)",
        "os.system",
        "pickle.loads",
        "eval",
    ]
    found = {f.name: _risky_calls(f.read_text()) for f in sorted(PKG.glob("*.py"))}
    assert "fimo.py" in found
    assert {k: v for k, v in found.items() if v} == {}


# ==========================================================================
# 8. Real MEME 5.5.9: the bytes and behaviour the fakes above replay
# ==========================================================================


def _bin(tool: str) -> str:
    return str(find_tool(tool))


def _target_dbs(xml: str) -> int:
    return xml.split("<target_dbs>")[1].split("</target_dbs>")[0].count("<db ")


@requires_meme
@pytest.mark.meme
def test_real_tomtom_reads_a_target_named_dash_evalue_as_the_flag(tmp_path):
    """Why the run_tomtom xfail matters: exit 0, a different threshold."""
    db = _meme_db(tmp_path / "db.meme")
    _meme_db(tmp_path / "-evalue")
    base = [_bin("tomtom"), "-no-ssc", "-thresh", "0.5", "-dist", "ed"]
    base += ["-min-overlap", "4", "db.meme"]

    def run(oc, *targets):
        r = subprocess.run(
            [*base[:1], "-oc", oc, *base[1:], *targets],
            cwd=tmp_path,
            capture_output=True,
        )
        return r.returncode, (tmp_path / oc / "tomtom.xml").read_text()

    rc, xml = run("as_path", str(tmp_path / "-evalue"), "db.meme")
    assert rc == 0
    assert '<threshold type="qvalue">0.5</threshold>' in xml  # control
    assert _target_dbs(xml) == 2

    rc, xml = run("as_flag", "-evalue", "db.meme")
    assert rc == 0
    assert '<threshold type="evalue">0.5</threshold>' in xml
    assert _target_dbs(xml) == 1
    assert db.is_file()


@requires_enrichment
@pytest.mark.meme
def test_real_ame_refuses_a_sequence_file_named_dash_x(tmp_path):
    _fasta(tmp_path / "-x.fa")
    _meme_db(tmp_path / "db.meme")
    cmd = [_bin("ame"), "--text", "--control", "--shuffle--"]
    ok = subprocess.run(
        [*cmd, str(tmp_path / "-x.fa"), "db.meme"], cwd=tmp_path, capture_output=True
    )
    assert ok.returncode == 0  # control: the same file by absolute path
    assert ok.stdout.startswith(AME_HEADER.encode())

    bad = subprocess.run([*cmd, "-x.fa", "db.meme"], cwd=tmp_path, capture_output=True)
    assert bad.returncode == 1
    assert bad.stdout == b""
    assert bad.stderr.startswith(
        b"Error: Must specify a sequence file and motif file(s)."
    )


@requires_meme
@pytest.mark.meme
def test_real_fimo_reads_a_dash_leading_positional_as_a_file(tmp_path):
    """Why run_fimo is NOT in the argument-injection list."""
    _fasta(tmp_path / "-x.fa")
    _meme_db(tmp_path / "db.meme")
    r = subprocess.run(
        [_bin("fimo"), "--text", "db.meme", "-x.fa"], cwd=tmp_path, capture_output=True
    )
    assert r.returncode == 0
    assert r.stdout.startswith(FIMO_HEADER.encode())
    assert r.stdout.count(b"\tTGTCTCTC\n") == 3


def _streme_inputs(tmp_path, short_header: bytes, n: int):
    seq = b"ACGTTGCAGGCATTACGATCGATCGGATCCATGCAAGCTTGCAT" * 2
    planted = seq[:40] + b"TGTCTCTC" + seq[48:]
    p = tmp_path / "p.fa"
    p.write_bytes(
        b"".join(b">s%d\n%s\n" % (i, planted) for i in range(n))
        + b">"
        + short_header
        + b"\nAC\n"
    )
    c = tmp_path / "c.fa"
    c.write_bytes(
        b"".join(b">c%d\n%s\n" % (i, seq[i % 7 :] + seq[: i % 7]) for i in range(n))
    )
    return p, c


@requires_meme
@pytest.mark.meme
def test_real_streme_quotes_a_latin1_header_raw_on_stderr(tmp_path):
    for header, n, rc in (
        (b"short", 20, 0),
        (b"short\xe9", 20, 0),
        (b"short\xe9", 0, 1),
    ):
        d = tmp_path / f"{header.hex()}_{n}"
        d.mkdir()
        p, c = _streme_inputs(d, header, n)
        r = subprocess.run(
            [
                _bin("streme"),
                "--p",
                str(p),
                "--n",
                str(c),
                "--oc",
                str(d / "o"),
                "--dna",
                "--nmotifs",
                "1",
            ],
            capture_output=True,
        )
        assert r.returncode == rc, r.stderr
        warning = (
            b"# Warning: Ignoring sequence '>"
            + header
            + b"' because it is too short (2 < 8).\n"
        )
        assert r.stderr.startswith(warning)
        size = (d / "o" / "streme.txt").stat().st_size
        assert (size > 0) if rc == 0 else (size == 0)
    # The bytes the fake replays are these bytes.
    assert STREME_LATIN1_WARNING.encode("latin-1") == (
        b"# Warning: Ignoring sequence '>short\xe9' because it is too short (2 < 8).\n"
    )


@requires_enrichment
@pytest.mark.meme
@pytest.mark.parametrize("tool", ["sea", "ame"])
def test_real_sea_and_ame_copy_a_latin1_motif_name_raw_to_stdout(tmp_path, tool):
    fa = _fasta(tmp_path / "p.fa")
    db = _meme_db(tmp_path / "db.meme", alt="plant\xe9")
    cmd = (
        [_bin("sea"), "--text", "--p", str(fa), "--m", str(db)]
        if tool == "sea"
        else [_bin("ame"), "--text", "--control", "--shuffle--", str(fa), str(db)]
    )
    r = subprocess.run(cmd, capture_output=True)
    assert r.returncode == 0
    header = SEA_HEADER if tool == "sea" else AME_HEADER
    assert r.stdout.startswith(header.encode())
    assert b"\tPLANTED1\tplant\xe9\tTGTCTCTC\t" in r.stdout
    with pytest.raises(UnicodeDecodeError):
        r.stdout.decode("utf-8")


def test_the_untrusted_bytes_xfails_fail_on_decoding_not_on_the_fake(tmp_path, fake):
    """Seen-to-fail control for section 3, independent of locale: the fake
    really emits byte 0xE9, and a strict UTF-8 decode of it is what raises."""
    fake.set("sea", stdout=SEA_HEADER + _sea_row("plant\xe9"))
    r = subprocess.run([str(fake.bin / "sea")], capture_output=True)
    assert r.returncode == 0
    assert b"\tplant\xe9\t" in r.stdout
    with pytest.raises(UnicodeDecodeError):
        r.stdout.decode("utf-8")
    assert r.stdout.decode("latin-1") == SEA_HEADER + _sea_row("plant\xe9")
