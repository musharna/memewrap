"""Guards for the STREME wrapper.

The headline guard is `test_nmotifs_and_thresh_cannot_both_be_given`. The source
passed both at one call site; STREME's own help states that `--nmotifs`
overrides `--thresh` when positive, so that call was requesting a significance
filter and receiving a fixed count. Nothing reports this -- the run succeeds and
the output looks the same either way.
"""

from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from conftest import PLANTED_MOTIF, make_corpus, requires_meme, write_fasta
from memewrap import MemeToolNotFound, StremeError, run_streme

# --------------------------------------------------------------------------
# STREME mocked at subprocess.run
# --------------------------------------------------------------------------
#
# The real-execution tests at the bottom are the ones that say the wrapper
# works, and they skip where MEME is absent. The nightly mutation job is such a
# place: with nothing reaching past find_tool, 92 of run_streme's 117 mutants
# survived (issue #15). The tests above the real ones pin what the WRAPPER
# decides -- the exact argv, where the output lands, each exception and its
# whole message -- with or without the binaries. The argv they pin meets the
# real binary in test_streme_receives_the_command_line_the_mocked_tests_pin.

_REAL_RUN = subprocess.run

# The stand-in for STREME: writes the stdout and stderr BYTES it is handed (as
# hex), exits with the status it is handed. Bytes, not text: STREME copies an
# offending input byte into its message verbatim, so its output need not be
# valid UTF-8.
_STUB = (
    "import sys; sys.stdout.buffer.write(bytes.fromhex(sys.argv[1])); "
    "sys.stderr.buffer.write(bytes.fromhex(sys.argv[2])); sys.exit(int(sys.argv[3]))"
)


def _hex(s: str | bytes) -> str:
    return (s.encode() if isinstance(s, str) else s).hex()


# The opening lines of <oc>/streme.txt from STREME 5.5.9 (`--nmotifs 1` on the
# conftest corpus). The wrapper does not read the file; tests check that the
# path it returns is the file this run wrote.
REAL_STREME_TXT = (
    "*" * 80 + "\n"
    "STREME - Sensitive, Thorough, Rapid, Enriched Motif Elicitation\n"
    + "*"
    * 80
    + "\n"
    "MEME version 5.5.9 (Release date: Fri Nov 21 15:33:51 2025 -0800)\n"
)

# STREME 5.5.9's whole stderr for a primary FASTA holding a non-DNA letter:
# exit 1, and <oc>/streme.txt truncated to 0 bytes.
STREME_BAD_LETTER = (
    "ERROR: unknown letter 'o' in sequence 1 of FASTA file.\n"
    "ERROR: There was a problem reading the primary sequence file 'bad.fa'.\n"
)
# 2001 characters once stripped. A StremeError carries the LAST 2000 -- the end
# is where STREME says what went wrong -- so of these only the leading "#" is
# dropped.
LONG_STDERR = "\n#" + "." * (1999 - len(STREME_BAD_LETTER.strip())) + "\n"
LONG_STDERR += STREME_BAD_LETTER + "\n"
STDERR_TAIL = LONG_STDERR.strip()[1:]
assert len(LONG_STDERR.strip()) == 2001 and len(STDERR_TAIL) == 2000


@dataclass
class FakeStreme:
    """`subprocess.run` for run_streme: records each argv, answers as STREME would.

    The call's own keyword arguments go to the REAL subprocess.run, around a
    stub process. So capture_output, text and check keep their real meaning:
    drop one and the wrapper gets None, bytes or CalledProcessError, exactly as
    it would from STREME -- the fake does not have to believe anything about
    them.
    """

    exe: Path
    # What STREME writes to <oc>/streme.txt; None leaves the directory alone,
    # as STREME 5.5.9 does for `--text`, `--o elsewhere`, and an option it
    # rejects. By default, a successful run.
    streme_txt: str | None = REAL_STREME_TXT
    stdout: str | bytes = ""
    stderr: str | bytes = ""
    returncode: int = 0
    argvs: list[list[str]] = field(default_factory=list)

    def run(self, cmd, **kwargs):
        argv = list(cmd)
        self.argvs.append(argv)
        if self.streme_txt is not None:
            oc = Path(argv[argv.index("--oc") + 1])
            (oc / "streme.txt").write_text(self.streme_txt)
        stub = [sys.executable, "-I", "-S", "-c", _STUB]
        stub += [_hex(self.stdout), _hex(self.stderr), str(self.returncode)]
        return _REAL_RUN(stub, **kwargs)

    def fail(self, stderr: str | bytes, streme_txt: str | None = "") -> None:
        """Answer the next calls as a STREME that exits 1. By default it leaves
        <oc>/streme.txt at 0 bytes, as 5.5.9 does for a bad sequence letter."""
        self.streme_txt, self.stderr, self.returncode = streme_txt, stderr, 1

    def succeed(self) -> None:
        self.streme_txt, self.stderr, self.returncode = REAL_STREME_TXT, "", 0


@pytest.fixture
def fake_streme(tmp_path, monkeypatch):
    bindir = tmp_path / "meme_bin"
    bindir.mkdir()
    exe = bindir / "streme"
    # An executable file, so the real find_tool resolves it through meme_bin=.
    # It exits 99 if anything ever runs it: a patch that did not bind fails loud.
    exe.write_text(
        "#!/bin/sh\necho 'stub streme ran: subprocess.run is not patched' >&2\n"
        "exit 99\n"
    )
    exe.chmod(0o755)
    fake = FakeStreme(exe)
    monkeypatch.setattr(subprocess, "run", fake.run)
    return fake


def _argv(fake: FakeStreme, *args) -> list[str]:
    """The argv run_streme must hand to subprocess.run: the resolved streme, then args."""
    return [str(fake.exe), *(str(a) for a in args)]


def _fastas(tmp_path):
    """A primary and a control FASTA. They have to exist; the fake reads neither."""
    return (
        write_fasta(tmp_path / "p.fa", [("a", "ACGT" * 20)]),
        write_fasta(tmp_path / "c.fa", [("b", "TGCA" * 20)]),
    )


def _flags(minw=8, maxw=15):
    return ["--minw", minw, "--maxw", maxw]


# --------------------------------------------------------------------------
# Argument validation
# --------------------------------------------------------------------------

BOTH_GIVEN = (
    "nmotifs and thresh are mutually exclusive: STREME's --nmotifs "
    "overrides --thresh when > 0, so passing both makes thresh inert "
    "and the run stops at a fixed count regardless of significance. "
    "Pass one."
)


def test_nmotifs_and_thresh_cannot_both_be_given(tmp_path, fake_streme):
    p, c = _fastas(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(ValueError) as e:
        run_streme(p, c, out, nmotifs=5, thresh=0.05, meme_bin=fake_streme.exe.parent)
    assert str(e.value) == BOTH_GIVEN
    assert fake_streme.argvs == []

    # Positive control: a function that refused BOTH arguments unconditionally
    # would satisfy the assertion above. Each alone reaches STREME, as itself.
    base = _argv(fake_streme, "--p", p, "--n", c, "--oc", out, *_flags(), "--dna")
    for kwargs, flags in (
        ({"nmotifs": 5}, ["--nmotifs", "5"]),
        ({"thresh": 0.05}, ["--thresh", "0.05"]),
    ):
        got = run_streme(p, c, out, meme_bin=fake_streme.exe.parent, **kwargs)
        assert got == out / "streme.txt"
        assert fake_streme.argvs.pop() == base + flags


def test_a_missing_streme_leaves_outdir_as_it_was(tmp_path, fake_streme, monkeypatch):
    """The docstring promises that a run refused before launch leaves `outdir`
    as it was. find_tool ran after `outdir.mkdir`, so a missing STREME left a
    new, empty output directory (and its parents) behind."""
    p, c = _fastas(tmp_path)
    empty = tmp_path / "empty_bin"
    empty.mkdir()
    monkeypatch.delenv("MEME_BIN", raising=False)
    monkeypatch.setenv("PATH", str(empty))
    out = tmp_path / "runs" / "out"
    with pytest.raises(MemeToolNotFound) as e:
        run_streme(p, c, out, meme_bin=empty)
    assert str(e.value).startswith(
        f"MEME-suite tool 'streme' not found (searched: {empty}, PATH). "
    )
    assert not (tmp_path / "runs").exists()
    assert fake_streme.argvs == []

    # An existing outdir's earlier streme.txt is not touched either.
    out.mkdir(parents=True)
    (out / "streme.txt").write_text(REAL_STREME_TXT)
    with pytest.raises(MemeToolNotFound):
        run_streme(p, c, out, meme_bin=empty)
    assert (out / "streme.txt").read_text() == REAL_STREME_TXT

    # Positive control: with STREME found, the same call creates outdir and runs.
    out2 = tmp_path / "runs2" / "out"
    assert (
        run_streme(p, c, out2, meme_bin=fake_streme.exe.parent) == out2 / "streme.txt"
    )
    assert len(fake_streme.argvs) == 1


def test_each_missing_fasta_is_named(tmp_path, fake_streme):
    p, c = _fastas(tmp_path)
    absent = tmp_path / "absent.fa"
    bindir = fake_streme.exe.parent
    with pytest.raises(FileNotFoundError) as e:
        run_streme(absent, c, tmp_path / "out", meme_bin=bindir)
    assert str(e.value) == f"primary FASTA does not exist: {absent}"
    with pytest.raises(FileNotFoundError) as e:
        run_streme(p, absent, tmp_path / "out", meme_bin=bindir)
    assert str(e.value) == f"control FASTA does not exist: {absent}"
    assert fake_streme.argvs == []

    # Positive control: both present (and given as str), the run goes ahead.
    out = run_streme(str(p), str(c), tmp_path / "out", meme_bin=bindir)
    assert out.read_text() == REAL_STREME_TXT
    assert len(fake_streme.argvs) == 1


@pytest.mark.parametrize(
    "kwargs, message, boundary",
    [
        # Each refusal sits next to the nearest value that must be accepted.
        ({"minw": 2}, "minw must be >= 3 (STREME's floor), got 2", {"minw": 3}),
        (
            {"minw": 10, "maxw": 9},
            "maxw (9) is below minw (10)",
            {"minw": 10, "maxw": 10},
        ),
        ({"nmotifs": 0}, "nmotifs must be positive, got 0", {"nmotifs": 1}),
        ({"nmotifs": -1}, "nmotifs must be positive, got -1", {"nmotifs": 1}),
    ],
)
def test_invalid_widths_and_counts_are_refused_before_launching(
    tmp_path, fake_streme, kwargs, message, boundary
):
    p, c = _fastas(tmp_path)
    bindir = fake_streme.exe.parent
    with pytest.raises(ValueError) as e:
        run_streme(p, c, tmp_path / "out", meme_bin=bindir, **kwargs)
    assert str(e.value) == message
    assert fake_streme.argvs == []

    out = run_streme(p, c, tmp_path / "out", meme_bin=bindir, **boundary)
    assert out == tmp_path / "out" / "streme.txt"
    assert len(fake_streme.argvs) == 1


@pytest.mark.parametrize(
    "bad", [True, False, 0.5, 2.5, -0.5, float("nan"), float("inf"), "3", np.True_]
)
def test_an_nmotifs_that_is_not_a_whole_number_is_refused_before_launching(
    tmp_path, fake_streme, bad
):
    """STREME 5.5.9 reads `--nmotifs` as a C integer prefix: "True", "0.5",
    "nan" and "inf" read as 0, which means "no count, stop on --thresh", and
    "2.5" reads as 2. So nmotifs=True or nmotifs=0.5 asked for a count-based run
    and silently got a significance-based one (4 motifs, not 1, on the conftest
    corpus) -- the swap this module exists to refuse."""
    p, c = _fastas(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(ValueError) as e:
        run_streme(p, c, out, nmotifs=bad, meme_bin=fake_streme.exe.parent)
    assert str(e.value) == f"nmotifs must be a whole number, got {bad!r}"
    assert fake_streme.argvs == []
    assert not out.exists()


@pytest.mark.parametrize(
    "good, sent",
    [
        (1, "1"),
        (1.0, "1"),
        (np.int64(3), "3"),
        (np.float64(2.0), "2"),
        (10**6, "1000000"),
    ],
)
def test_a_whole_nmotifs_reaches_streme_as_the_integer_it_reads(
    tmp_path, fake_streme, good, sent
):
    """The positive control for the refusal above: a whole number of any
    numeric type is sent as the decimal integer STREME parses."""
    p, c = _fastas(tmp_path)
    out = tmp_path / "out"
    got = run_streme(p, c, out, nmotifs=good, meme_bin=fake_streme.exe.parent)
    assert got == out / "streme.txt"
    assert fake_streme.argvs == [
        _argv(fake_streme, "--p", p, "--n", c, "--oc", out, *_flags(), "--dna",
              "--nmotifs", sent)
    ]  # fmt: skip


# --------------------------------------------------------------------------
# The command line
# --------------------------------------------------------------------------


def test_the_default_run_is_this_argv_and_returns_the_file_streme_wrote(
    tmp_path, fake_streme
):
    p, c = _fastas(tmp_path)
    # Nested and absent: STREME's --oc is handed a directory that exists.
    out = tmp_path / "runs" / "a" / "streme"
    got = run_streme(p, c, out, meme_bin=fake_streme.exe.parent)
    assert fake_streme.argvs == [
        _argv(fake_streme, "--p", p, "--n", c, "--oc", out, *_flags(8, 15), "--dna")
    ]
    assert got == out / "streme.txt"
    assert got.read_text() == REAL_STREME_TXT
    # An outdir that already exists is reused, not refused.
    assert run_streme(p, c, out, meme_bin=fake_streme.exe.parent) == got


def test_every_option_reaches_the_command_line_once_and_in_order(tmp_path, fake_streme):
    p, c = _fastas(tmp_path)
    out = tmp_path / "o"
    bindir = fake_streme.exe.parent
    # order=0, not None: a truthiness test would drop it. `extra` as a tuple:
    # it is copied into the argv, not concatenated as given.
    run_streme(
        p, c, out, minw=6, maxw=10, order=0, nmotifs=1, dna=False,
        extra=("--seed", "7"), meme_bin=bindir,
    )  # fmt: skip
    run_streme(
        p, c, out, order=1, thresh=0.01, extra=["--patience", "2"], meme_bin=bindir
    )
    head = ["--p", p, "--n", c, "--oc", out]
    assert fake_streme.argvs == [
        _argv(fake_streme, *head, *_flags(6, 10), "--order", "0", "--nmotifs", "1",
              "--seed", "7"),
        _argv(fake_streme, *head, *_flags(), "--dna", "--order", "1", "--thresh",
              "0.01", "--patience", "2"),
    ]  # fmt: skip


# --------------------------------------------------------------------------
# The failure contract
# --------------------------------------------------------------------------


def test_a_failed_run_raises_with_the_command_and_stderr_tail(tmp_path, fake_streme):
    """The source used check=True, whose message is the command and exit code
    only -- STREME's actual complaint never reaches the reader."""
    p, c = _fastas(tmp_path)
    out = tmp_path / "out"
    bindir = fake_streme.exe.parent
    assert run_streme(p, c, out, meme_bin=bindir) == out / "streme.txt"

    fake_streme.fail(LONG_STDERR)
    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, meme_bin=bindir)
    argv = _argv(fake_streme, "--p", p, "--n", c, "--oc", out, *_flags(), "--dna")
    assert fake_streme.argvs == [argv, argv]
    assert str(e.value) == (
        f"streme exited 1\n  command: {' '.join(argv)}\n  stderr: {STDERR_TAIL}"
    )


def test_exit_zero_without_streme_txt_is_an_error_not_a_result(tmp_path, fake_streme):
    """STREME 5.5.9 exits 0 and writes nothing under --oc when `extra` carries
    `--text` (the motifs go to stdout) or `--o elsewhere`."""
    p, c = _fastas(tmp_path)
    bindir = fake_streme.exe.parent
    good = run_streme(p, c, tmp_path / "good", meme_bin=bindir)
    assert good.read_text() == REAL_STREME_TXT

    out = tmp_path / "out"
    out.mkdir()
    for name in ("sites.tsv", "notes.txt"):
        (out / name).write_text("")
    fake_streme.streme_txt = None
    fake_streme.stdout = REAL_STREME_TXT
    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, extra=["--text"], meme_bin=bindir)
    assert str(e.value) == (
        f"streme exited 0 but wrote no streme.txt in {out} "
        "(contents: ['notes.txt', 'sites.tsv'])\n"
        f"  command: {' '.join(fake_streme.argvs[-1])}\n  stderr: "
    )


def test_a_failed_run_leaves_no_streme_txt_not_even_an_earlier_runs(
    tmp_path, fake_streme
):
    """A caller that catches StremeError and later reads <outdir>/streme.txt
    must not read an earlier run's motifs, or a 0-byte file, as this run's."""
    p, c = _fastas(tmp_path)
    out = tmp_path / "out"
    bindir = fake_streme.exe.parent
    assert run_streme(p, c, out, meme_bin=bindir).read_text() == REAL_STREME_TXT

    # STREME 5.5.9 leaves --oc alone when it rejects an option (`--maxw 31`),
    # and truncates streme.txt to 0 bytes for a bad sequence letter.
    for left_by_streme in (None, ""):
        fake_streme.fail(STREME_BAD_LETTER, streme_txt=left_by_streme)
        with pytest.raises(StremeError, match=r"^streme exited 1\n"):
            run_streme(p, c, out, meme_bin=bindir)
        assert sorted(out.iterdir()) == []

    fake_streme.succeed()
    assert run_streme(p, c, out, meme_bin=bindir).read_text() == REAL_STREME_TXT


# STREME 5.5.9's whole stderr for a primary FASTA whose sequence holds "µ"
# (UTF-8 C2 B5): it names the first byte alone, so the message is not UTF-8.
# Exit 1, and <oc>/streme.txt truncated to 0 bytes.
STREME_NON_ASCII_LETTER = (
    b"ERROR: unknown letter '\xc2' in sequence 1 of FASTA file.\n"
    b"ERROR: There was a problem reading the primary sequence file 'bad.fa'.\n"
)


def test_a_non_utf8_stderr_is_a_stremeerror_and_leaves_no_streme_txt(
    tmp_path, fake_streme
):
    """Decoding STREME's stderr strictly raised UnicodeDecodeError from inside
    subprocess.run: STREME's complaint was lost, the exception was not
    StremeError, and the 0-byte streme.txt STREME leaves stayed at the output
    path, to be read as "no motifs found"."""
    p, c = _fastas(tmp_path)
    out = tmp_path / "out"
    bindir = fake_streme.exe.parent
    assert run_streme(p, c, out, meme_bin=bindir).read_text() == REAL_STREME_TXT

    fake_streme.fail(STREME_NON_ASCII_LETTER)
    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, meme_bin=bindir)
    argv = _argv(fake_streme, "--p", p, "--n", c, "--oc", out, *_flags(), "--dna")
    # The byte STREME named is shown as itself, not dropped or guessed at.
    assert str(e.value) == (
        f"streme exited 1\n  command: {' '.join(argv)}\n  stderr: "
        "ERROR: unknown letter '\\xc2' in sequence 1 of FASTA file.\n"
        "ERROR: There was a problem reading the primary sequence file 'bad.fa'."
    )
    assert sorted(out.iterdir()) == []

    # Positive control: a successful run whose stdout and stderr are not UTF-8
    # (STREME echoes sequence names) still returns this run's file.
    fake_streme.succeed()
    fake_streme.stdout = b"# seq \xff\xfe\n"
    fake_streme.stderr = b"# Warning: name '\xe9'\n"
    assert run_streme(p, c, out, meme_bin=bindir).read_text() == REAL_STREME_TXT


def test_exit_zero_over_an_earlier_run_is_an_error_not_the_earlier_result(
    tmp_path, fake_streme
):
    """STREME 5.5.9 with `--text` in `extra` exits 0 and leaves --oc alone. The
    earlier run's streme.txt there is not this run's result."""
    p, c = _fastas(tmp_path)
    out = tmp_path / "out"
    bindir = fake_streme.exe.parent
    assert run_streme(p, c, out, nmotifs=1, meme_bin=bindir) == out / "streme.txt"

    fake_streme.streme_txt = None
    fake_streme.stdout = REAL_STREME_TXT
    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, thresh=0.05, extra=["--text"], meme_bin=bindir)
    assert str(e.value) == (
        f"streme exited 0 but wrote no streme.txt in {out} (contents: [])\n"
        f"  command: {' '.join(fake_streme.argvs[-1])}\n  stderr: "
    )
    assert sorted(out.iterdir()) == []

    fake_streme.succeed()
    assert run_streme(p, c, out, meme_bin=bindir).read_text() == REAL_STREME_TXT


# --------------------------------------------------------------------------
# Invariants, table-driven
# --------------------------------------------------------------------------
#
# Each invariant is checked over a seeded sample of a product of the edge
# values worth naming, so a failure names its case; the Hypothesis tests after
# them draw the inputs a table would not think of.

_RNG_SEED = 20261215


def _expected_argv(fake, p, c, out, kw) -> list[str]:
    """An independent model of run_streme's argv, written from its docstring."""
    argv = ["--p", p, "--n", c, "--oc", out]
    argv += ["--minw", kw.get("minw", 8), "--maxw", kw.get("maxw", 15)]
    if kw.get("dna", True):
        argv.append("--dna")
    if kw.get("order") is not None:
        argv += ["--order", kw["order"]]
    if kw.get("nmotifs") is not None:
        argv += ["--nmotifs", int(kw["nmotifs"])]
    if kw.get("thresh") is not None:
        argv += ["--thresh", kw["thresh"]]
    return _argv(fake, *argv, *(kw.get("extra") or ()))


def _valid_kwargs() -> list[dict]:
    widths = [(3, 3), (3, 30), (8, 15), (29, 30), (30, 30)]
    stops = [{}, {"nmotifs": 1}, {"nmotifs": 1000}, {"nmotifs": 7.0},
             {"thresh": 1e-12}, {"thresh": 0.05}, {"thresh": 1.0}]  # fmt: skip
    orders = [None, 0, 2, 5]
    extras = [None, [], ("--seed", "7"), ["--text"], ["--nmotifs", "2"]]
    cases = [
        {"minw": w[0], "maxw": w[1], **s, "order": o, "dna": d, "extra": e}
        for w in widths for s in stops for o in orders
        for d in (True, False) for e in extras
    ]  # fmt: skip
    import random

    return random.Random(_RNG_SEED).sample(cases, 40)


@pytest.mark.parametrize("kw", _valid_kwargs(), ids=repr)
def test_every_valid_call_sends_the_modelled_argv_and_returns_this_runs_file(
    tmp_path, fake_streme, kw
):
    p, c = _fastas(tmp_path)
    out = tmp_path / "out"
    got = run_streme(p, c, out, meme_bin=fake_streme.exe.parent, **kw)
    assert got == out / "streme.txt"
    assert got.read_text() == REAL_STREME_TXT
    (argv,) = fake_streme.argvs
    assert argv == _expected_argv(fake_streme, p, c, out, kw)
    # The wrapper's own flags appear once each, before anything from `extra`;
    # it never sends both stopping rules itself.
    own = argv[: len(argv) - len(kw.get("extra") or ())]
    for flag in ("--p", "--n", "--oc", "--minw", "--maxw"):
        assert own.count(flag) == 1
    assert not ("--nmotifs" in own and "--thresh" in own)


def _invalid_kwargs() -> list[tuple[dict, str]]:
    cases: list[tuple[dict, str]] = []
    for n in (1, 5):
        for t in (0.0, 0.05, 1.0):
            cases.append(({"nmotifs": n, "thresh": t}, BOTH_GIVEN))
    for minw in (-(10**9), -1, 0, 1, 2):
        cases.append(
            ({"minw": minw}, f"minw must be >= 3 (STREME's floor), got {minw}")
        )
    for minw, maxw in ((4, 3), (15, 14), (30, 8), (10**6, 3)):
        cases.append(
            ({"minw": minw, "maxw": maxw}, f"maxw ({maxw}) is below minw ({minw})")
        )
    for n in (0, -1, -(10**12), 0.0, -3.0):
        cases.append(({"nmotifs": n}, f"nmotifs must be positive, got {n}"))
    for n in (True, 1.5, 1e-300, float("-inf"), "2", [1]):
        cases.append(({"nmotifs": n}, f"nmotifs must be a whole number, got {n!r}"))
    return cases


@pytest.mark.parametrize("kw, message", _invalid_kwargs(), ids=repr)
def test_every_refused_call_raises_valueerror_and_touches_nothing(
    tmp_path, fake_streme, kw, message
):
    p, c = _fastas(tmp_path)
    bindir = fake_streme.exe.parent
    fresh = tmp_path / "fresh" / "out"
    with pytest.raises(ValueError) as e:
        run_streme(p, c, fresh, meme_bin=bindir, **kw)
    assert str(e.value) == message
    assert not (tmp_path / "fresh").exists()

    used = tmp_path / "used"
    assert run_streme(p, c, used, meme_bin=bindir) == used / "streme.txt"
    with pytest.raises(ValueError):
        run_streme(p, c, used, meme_bin=bindir, **kw)
    assert (used / "streme.txt").read_text() == REAL_STREME_TXT
    assert len(fake_streme.argvs) == 1


def _endings() -> list[tuple[int, str | None, bytes]]:
    """Ways STREME can end: exit status x what it leaves at <oc>/streme.txt x
    stderr bytes, including bytes that are not UTF-8 and CR line ends."""
    import random

    rng = random.Random(_RNG_SEED)
    stderrs = [
        b"",
        STREME_BAD_LETTER.encode(),
        STREME_NON_ASCII_LETTER,
        b"x\r\ny\rz\n",
        bytes(range(256)),
        bytes(rng.randrange(256) for _ in range(3000)),
        ("µ" * 1500).encode(),
    ]
    return [
        (rc, txt, err)
        for rc in (0, 1, 2, 255)
        for txt in (None, "", "MOTIF 1-AAA\n")
        for err in stderrs
    ]


def _stderr_seen(err: bytes) -> str:
    """What a StremeError shows of `err`: decoded with undecodable bytes as
    \\xNN escapes, line ends normalised as text mode does, then the last 2000
    characters once stripped."""
    text = err.decode("utf-8", "backslashreplace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()[-2000:]


@pytest.mark.parametrize("rc, streme_txt, err", _endings())
def test_every_run_returns_this_runs_file_or_raises_and_leaves_none(
    tmp_path, fake_streme, rc, streme_txt, err
):
    """Between two good runs into one outdir, a run either returns the file
    THIS run wrote or raises StremeError and leaves no streme.txt."""
    p, c = _fastas(tmp_path)
    out = tmp_path / "out"
    bindir = fake_streme.exe.parent
    assert run_streme(p, c, out, meme_bin=bindir).read_text() == REAL_STREME_TXT

    fake_streme.streme_txt, fake_streme.returncode = streme_txt, rc
    fake_streme.stderr = fake_streme.stdout = err
    argv = _argv(fake_streme, "--p", p, "--n", c, "--oc", out, *_flags(), "--dna")
    if rc == 0 and streme_txt is not None:
        got = run_streme(p, c, out, meme_bin=bindir)
        assert got == out / "streme.txt" and got.read_text() == streme_txt
    else:
        with pytest.raises(StremeError) as e:
            run_streme(p, c, out, meme_bin=bindir)
        assert not (out / "streme.txt").exists()
        if rc:
            assert str(e.value) == (
                f"streme exited {rc}\n  command: {' '.join(argv)}\n"
                f"  stderr: {_stderr_seen(err)}"
            )
        else:
            assert str(e.value) == (
                f"streme exited 0 but wrote no streme.txt in {out} (contents: [])\n"
                f"  command: {' '.join(argv)}\n  stderr: {_stderr_seen(err)}"
            )

    fake_streme.succeed()
    fake_streme.stdout = ""
    assert run_streme(p, c, out, meme_bin=bindir).read_text() == REAL_STREME_TXT
    assert fake_streme.argvs == [argv, argv, argv]


_FUZZ = settings(
    max_examples=200,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


@_FUZZ
@given(
    n=st.one_of(
        st.integers(-(10**15), 10**15),
        st.floats(allow_nan=True, allow_infinity=True),
        st.booleans(),
        st.integers(-5, 50).map(float),
        st.integers(-5, 50).map(np.int64),
    )
)
def test_nmotifs_is_sent_as_the_integer_streme_reads_or_refused(
    tmp_path, fake_streme, n
):
    """For any numeric nmotifs: either STREME is sent the decimal integer
    equal to it -- text a C integer parse reads back as the same count -- or
    the call raises ValueError and launches nothing."""
    fake_streme.argvs.clear()
    p, c = _fastas(tmp_path)
    out = tmp_path / "out"
    whole = not isinstance(n, bool) and math.isfinite(n) and n == int(n)
    if not whole or n <= 0:
        with pytest.raises(ValueError):
            run_streme(p, c, out, nmotifs=n, meme_bin=fake_streme.exe.parent)
        assert fake_streme.argvs == []
        return
    run_streme(p, c, out, nmotifs=n, meme_bin=fake_streme.exe.parent)
    (argv,) = fake_streme.argvs
    assert argv[-2] == "--nmotifs"
    assert argv[-1].isdigit() and int(argv[-1]) == n


@_FUZZ
@given(
    err=st.binary(max_size=4000),
    rc=st.integers(1, 255),
    txt=st.sampled_from([None, ""]),
)
def test_any_failure_output_is_a_stremeerror_carrying_it(
    tmp_path, fake_streme, err, rc, txt
):
    """Whatever bytes STREME prints before a non-zero exit, the run raises
    StremeError showing the tail of them, and leaves no streme.txt."""
    fake_streme.argvs.clear()
    fake_streme.succeed()
    p, c = _fastas(tmp_path)
    out = tmp_path / "out"
    bindir = fake_streme.exe.parent
    assert run_streme(p, c, out, meme_bin=bindir).read_text() == REAL_STREME_TXT
    fake_streme.streme_txt, fake_streme.returncode = txt, rc
    fake_streme.stderr = fake_streme.stdout = err
    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, meme_bin=bindir)
    head = f"streme exited {rc}\n  command: "
    assert str(e.value).startswith(head)
    assert str(e.value).endswith(f"  stderr: {_stderr_seen(err)}")
    assert not (out / "streme.txt").exists()


# --------------------------------------------------------------------------
# Real execution
# --------------------------------------------------------------------------


@requires_meme
@pytest.mark.meme
def test_streme_recovers_a_planted_motif(tmp_path, primary_fasta, control_fasta):
    """The end-to-end positive control for this whole package.

    Everything else asserts that a wrapper refuses bad input or parses an
    output. This asserts that the flags reach STREME and that STREME does its
    job on data whose answer is known: a motif planted in 90% of the primary
    sequences and none of the controls comes back.
    """
    out = run_streme(
        primary_fasta, control_fasta, tmp_path / "streme", nmotifs=1, minw=6, maxw=10
    )
    assert out.is_file() and out.name == "streme.txt"
    motifs = [ln for ln in out.read_text().splitlines() if ln.startswith("MOTIF")]
    assert motifs, "STREME reported no motif at all"
    assert PLANTED_MOTIF in motifs[0], (
        f"the planted motif {PLANTED_MOTIF} was not recovered; got {motifs[0]!r}"
    )


@requires_meme
@pytest.mark.meme
def test_nmotifs_bounds_the_number_reported(tmp_path, primary_fasta, control_fasta):
    """Confirms the flag is actually reaching the binary.

    Without this, `test_streme_recovers_a_planted_motif` would pass even if
    every keyword were dropped on the floor -- STREME's defaults would still
    find the motif.
    """
    out = run_streme(
        primary_fasta, control_fasta, tmp_path / "s1", nmotifs=1, minw=6, maxw=10
    )
    n = sum(ln.startswith("MOTIF") for ln in out.read_text().splitlines())
    assert n == 1, f"asked for 1 motif, got {n}"


@requires_meme
@pytest.mark.meme
def test_a_streme_failure_carries_its_stderr(tmp_path):
    """The source used check=True, whose message is the command and exit code
    only -- STREME's actual complaint never reaches the reader."""
    bad = write_fasta(tmp_path / "bad.fa", [("a", "not-a-sequence!!")])
    ctrl = write_fasta(tmp_path / "c.fa", make_corpus(5, 50, seed=9))
    with pytest.raises(StremeError) as e:
        run_streme(bad, ctrl, tmp_path / "out", nmotifs=1, minw=6, maxw=8)
    msg = str(e.value)
    assert "streme exited" in msg
    assert "stderr:" in msg and "command:" in msg


def _command_line(streme_txt: Path) -> str:
    """The argv STREME parsed, as it records it in streme.txt (argv[0] as `streme`)."""
    (line,) = [
        ln for ln in streme_txt.read_text().splitlines() if ln.startswith("COMMAND:")
    ]
    return line.removeprefix("COMMAND:\t")


@requires_meme
@pytest.mark.meme
def test_streme_receives_the_command_line_the_mocked_tests_pin(
    tmp_path, primary_fasta, control_fasta
):
    """The second argv of test_every_option_reaches_the_command_line_once_and_in_order,
    sent to the real STREME: it exits 0, and the command line it records is that
    argv. So the flags the mocks pin are flags STREME accepts and reads."""
    out = tmp_path / "o"
    got = run_streme(
        primary_fasta,
        control_fasta,
        out,
        order=1,
        thresh=0.01,
        extra=["--patience", "2"],
    )
    assert got == out / "streme.txt"
    head = ["streme", "--p", primary_fasta, "--n", control_fasta, "--oc", out]
    flags = ["--minw", 8, "--maxw", 15, "--dna", "--order", 1, "--thresh", 0.01]
    assert _command_line(got) == " ".join(map(str, [*head, *flags, "--patience", 2]))
    # STREME names a motif by either strand; at these widths it reports this
    # corpus's planted motif as its reverse complement.
    revcomp = PLANTED_MOTIF[::-1].translate(str.maketrans("ACGT", "TGCA"))
    motifs = [ln for ln in got.read_text().splitlines() if ln.startswith("MOTIF")]
    assert motifs and (PLANTED_MOTIF in motifs[0] or revcomp in motifs[0])


@requires_meme
@pytest.mark.meme
def test_a_real_streme_run_that_raises_leaves_no_streme_txt_over_a_good_one(
    tmp_path, primary_fasta, control_fasta
):
    """The three ways STREME 5.5.9 was seen to end without writing this run's
    streme.txt, each over a good run's: `--text` (exit 0, --oc untouched),
    `--maxw 31` (exit 1, --oc untouched), a non-DNA letter (exit 1, streme.txt
    truncated to 0 bytes). Each raises and leaves no streme.txt; a good run
    after them writes its own."""
    out = tmp_path / "o"
    good = run_streme(primary_fasta, control_fasta, out, nmotifs=1, minw=6, maxw=10)
    assert "--nmotifs 1" in _command_line(good)

    bad = write_fasta(tmp_path / "bad.fa", [("a", "not-a-sequence!!")])
    for primary, kwargs in (
        (primary_fasta, {"maxw": 10, "extra": ["--text"]}),
        (primary_fasta, {"maxw": 31}),
        (bad, {"maxw": 10}),
    ):
        with pytest.raises(StremeError, match=r"^streme exited "):
            run_streme(primary, control_fasta, out, thresh=0.05, minw=6, **kwargs)
        assert not (out / "streme.txt").exists(), kwargs

    again = run_streme(primary_fasta, control_fasta, out, thresh=0.05, minw=6, maxw=10)
    assert "--thresh 0.05" in _command_line(again)


@requires_meme
@pytest.mark.meme
def test_a_real_streme_run_on_a_non_ascii_letter_raises_stremeerror(
    tmp_path, primary_fasta, control_fasta
):
    """STREME names the first byte of a non-ASCII letter alone, which is not
    UTF-8. The run raises StremeError carrying that complaint and leaves no
    streme.txt over a good run's."""
    out = tmp_path / "o"
    run_streme(primary_fasta, control_fasta, out, nmotifs=1, minw=6, maxw=10)

    bad = write_fasta(tmp_path / "bad.fa", [("a", "ACGTµACGTACGT")])
    with pytest.raises(StremeError) as e:
        run_streme(bad, control_fasta, out, nmotifs=1, minw=6, maxw=10)
    assert "ERROR: unknown letter '\\xc2' in sequence 1 of FASTA file." in str(e.value)
    assert not (out / "streme.txt").exists()


@requires_meme
@pytest.mark.meme
def test_a_float_nmotifs_reaches_real_streme_as_a_count(
    tmp_path, primary_fasta, control_fasta
):
    """nmotifs=1.0 is sent as "1", which STREME reads as a count: one motif,
    where the significance rule finds four on this corpus."""
    got = run_streme(
        primary_fasta, control_fasta, tmp_path / "o", nmotifs=1.0, minw=6, maxw=10
    )
    assert _command_line(got).endswith(" --dna --nmotifs 1")
    assert sum(ln.startswith("MOTIF") for ln in got.read_text().splitlines()) == 1
