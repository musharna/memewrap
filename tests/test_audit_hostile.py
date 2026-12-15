"""Hostile and malformed input at every public entry point.

Truncated, oversized, wrong-type, unicode, path-traversal and injection-shaped
inputs, driven into each wrapper with the MEME binary replaced at the subprocess
boundary. No test here launches a MEME binary.

## How the binary is replaced

As in test_sea.py: `subprocess.run` (or `Popen`) is patched so each argv the
wrapper builds is recorded, and the reply comes back through the REAL
subprocess machinery, called with the wrapper's own keyword arguments. A small
Python child writes the canned stdout/stderr BYTES and exits with the canned
status, so decoding, capture and file redirection are the stdlib's, not a model
of them. That matters here: several findings are about bytes the stdlib refuses
to decode.

## Where the replies come from

Every reply below was captured from MEME 5.5.9 (bioconda), run on the input the
test describes, on 2026-12-15. Where a reply is trimmed, the comment says to
what. A reply is evidence only of what that binary did on that input; the
`xfail` tests record what the WRAPPER then does with it.

## The xfail tests

Each `xfail(strict=True)` test reproduces a bug found in this audit. The
`raises=` argument pins the failure to the stated cause, so a test that starts
failing for some other reason is reported as a failure, not as the expected
one. When a bug is fixed the test XPASSes, strict mode turns that into a
failure, and the marker comes off. Each test checks the legitimate path
(the positive control) before the hostile input.
"""

from __future__ import annotations

import itertools
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from conftest import write_fasta
from memewrap import (
    AmeError,
    FimoError,
    MemeToolNotFound,
    MotifDb,
    SeaError,
    StremeError,
    TomtomError,
    build_feature_matrix,
    find_tool,
    match_count,
    read_ame,
    read_sea,
    read_tomtom,
    run_ame,
    run_fimo,
    run_fimo_parallel,
    run_sea,
    run_streme,
    run_tomtom,
    verify_meme_db,
)
from memewrap.fimo import split_fasta

# --------------------------------------------------------------------------
# The fake binary
# --------------------------------------------------------------------------

_REAL_RUN = subprocess.run
_REAL_POPEN = subprocess.Popen
_REPLAY = (
    "import sys\n"
    "out, err, rc = sys.argv[1:4]\n"
    "sys.stdout.buffer.write(open(out, 'rb').read())\n"
    "sys.stdout.flush()\n"
    "sys.stderr.buffer.write(open(err, 'rb').read())\n"
    "sys.exit(int(rc))\n"
)


@dataclass
class Reply:
    stdout: bytes = b""
    stderr: bytes = b""
    returncode: int = 0
    # Files the binary leaves in its `--oc` / `-oc` directory.
    oc_files: dict[str, bytes] = field(default_factory=dict)


class FakeMeme:
    """Records each argv; replays a canned reply through real subprocess."""

    def __init__(self, root: Path, tool: str) -> None:
        self.root = root
        self.bin_dir = root / "bin"
        self.bin_dir.mkdir(parents=True)
        exe = self.bin_dir / tool
        # find_tool resolves this for real. Nothing runs it while the patch
        # binds; if the patch stops binding, this runs and says so.
        exe.write_text(f"#!/bin/sh\necho 'fake {tool}: not patched' >&2\nexit 97\n")
        exe.chmod(0o755)
        self.exe = str(exe)
        self.argvs: list[list[str]] = []
        self.reply = Reply()
        # Optional per-argv override: return a Reply, or None for self.reply.
        self.rule: Callable[[list[str]], Reply | None] | None = None
        self._n = itertools.count()

    def _replay_argv(self, cmd) -> list[str]:
        argv = [str(a) for a in cmd]
        self.argvs.append(argv)
        r = (self.rule(argv) if self.rule else None) or self.reply
        for flag in ("--oc", "-oc"):
            if flag in argv and r.oc_files:
                oc = Path(argv[argv.index(flag) + 1])
                oc.mkdir(parents=True, exist_ok=True)
                for name, data in r.oc_files.items():
                    (oc / name).write_bytes(data)
        n = next(self._n)
        out, err = self.root / f"reply{n}.out", self.root / f"reply{n}.err"
        out.write_bytes(r.stdout)
        err.write_bytes(r.stderr)
        rc = str(r.returncode)
        return [sys.executable, "-I", "-c", _REPLAY, str(out), str(err), rc]

    def run(self, cmd, **kwargs):
        return _REAL_RUN(self._replay_argv(cmd), **kwargs)

    def popen(self, cmd, **kwargs):
        return _REAL_POPEN(self._replay_argv(cmd), **kwargs)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """`fake("sea")` -> a FakeMeme bound in place of subprocess.run.

    `popen=True` binds subprocess.Popen instead (run_fimo_parallel). Only one
    is bound per fake: the real subprocess.run calls Popen internally, so
    binding both would route each replay through the fake a second time.
    """

    def make(tool: str, *, popen: bool = False) -> FakeMeme:
        f = FakeMeme(tmp_path / f"fake_{tool}", tool)
        if popen:
            monkeypatch.setattr("memewrap.fimo.subprocess.Popen", f.popen)
        else:
            monkeypatch.setattr("subprocess.run", f.run)
        return f

    return make


# --------------------------------------------------------------------------
# Captured MEME 5.5.9 output
# --------------------------------------------------------------------------

_SEA_HEADER = (
    b"RANK\tDB\tID\tALT_ID\tCONSENSUS\tTP\tTP%\tFP\tFP%\tENR_RATIO\tSCORE_THR"
    b"\tPVALUE\tLOG_PVALUE\tEVALUE\tLOG_EVALUE\tQVALUE\tLOG_QVALUE\n"
)
_SEA_TRAILER = (
    b"\n# SEA (Simple Enrichment Analysis): Version 5.5.9 compiled on May 27 "
    b"2026 at 12:41:20\n# The format of this file is described at "
    b"https://meme-suite.org/meme/doc/sea-output-format.html.\n"
)
# `sea --text --p p.fa --n c.fa --m hash.meme`: a database whose first motif is
# named `M#1`, a legal MEME motif name. SEA echoes it verbatim.
SEA_HASH = (
    _SEA_HEADER + b"1\thash.meme\tM#1\tplanted\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16"
    b"\t1.08e-76\t-174.92\t2.16e-76\t-174.23\t2.16e-76\t-174.23\n"
    b"2\thash.meme\tDECOY1\tdecoy\tGATTACAG\t12\t6.67\t24\t13.33\t0.52\t-1e-06"
    b"\t9.89e-1\t-0.01\t1.98e0\t0.68\t9.89e-1\t-0.01\n" + _SEA_TRAILER
)
# The same run with a motif named `NA`.
SEA_NA = (
    _SEA_HEADER + b"1\tna.meme\tNA\tplanted\tTGTCTCTC\t156\t86.67\t0\t0.00\t157\t16"
    b"\t1.08e-76\t-174.92\t1.08e-76\t-174.92\t1.08e-76\t-174.92\n" + _SEA_TRAILER
)
# The same run with the motif's ALT name `plant\xe9`, written in Latin-1 (as an
# older database or a Windows editor leaves it). SEA echoes the raw byte.
SEA_LATIN1 = (
    _SEA_HEADER
    + b"1\tlatin.meme\tPLANTED1\tplant\xe9\tTGTCTCTC\t156\t86.67\t0\t0.00\t157"
    b"\t16\t1.08e-76\t-174.92\t1.08e-76\t-174.92\t1.08e-76\t-174.92\n" + _SEA_TRAILER
)

_AME_HEADER = (
    b"rank\tmotif_DB\tmotif_ID\tmotif_alt_ID\tconsensus\tp-value\tadj_p-value"
    b"\tE-value\ttests\tFASTA_max\tpos\tneg\tPWM_min\tTP\t%TP\tFP\t%FP\n"
)
_AME_TRAILER = (
    b"\n# AME (Analysis of Motif Enrichment): Version 5.5.9 compiled on May 27 "
    b"2026 at 12:40:54\n# The format of this file is described at "
    b"https://meme-suite.org/meme/doc/ame-output-format.html.\n"
)
# `ame --text --control c.fa p.fa hash.meme`
AME_HASH = (
    _AME_HEADER
    + b"1\thash.meme\tM#1\tplanted\tTGTCTCTC\t4.37e-97\t8.08e-95\t1.62e-94\t185"
    b"\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n"
    b"2\thash.meme\tDECOY1\tdecoy\tGATTACAG\t1.00e0\t1.00e0\t2.00e0\t1\t200"
    b"\t200\t200\t224\t0\t0.00\t1\t0.50\n" + _AME_TRAILER
)
# `ame --text --control c.fa p.fa latin.meme`
AME_LATIN1 = (
    _AME_HEADER + b"1\tlatin.meme\tPLANTED1\tplant\xe9\tTGTCTCTC\t4.37e-97\t8.08e-95"
    b"\t8.08e-95\t185\t200\t200\t200\t222\t185\t92.50\t0\t0.00\n" + _AME_TRAILER
)

_TOMTOM_HEADER = (
    b"Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\tOverlap"
    b"\tQuery_consensus\tTarget_consensus\tOrientation\n"
)
_TOMTOM_TRAILER = (
    b"\n# Tomtom (Motif Comparison Tool): Version 5.5.9 compiled on May 27 2026"
    b" at 12:41:21\n# The format of this file is described at "
    b"https://meme-suite.org/meme/doc/tomtom-output-format.html.\n"
)
# `tomtom -no-ssc -oc tt -thresh 1 -dist ed -min-overlap 4 hash.meme hash.meme`
TOMTOM_HASH = (
    _TOMTOM_HEADER + b"M#1\tM#1\t0\t2.86543e-05\t5.73085e-05\t0.000114617\t8\tTGTCTCTC"
    b"\tTGTCTCTC\t+\n"
    b"M#1\tDECOY1\t1\t0.964283\t1.92857\t0.999992\t7\tTGTCTCTC\tCTGTAATC\t-\n"
    b"DECOY1\tDECOY1\t0\t3.68411e-05\t7.36822e-05\t0.000147364\t8\tGATTACAG"
    b"\tGATTACAG\t+\n"
    b"DECOY1\tM#1\t1\t0.975457\t1.95091\t0.999997\t7\tGATTACAG\tGAGAGACA\t-\n"
    + _TOMTOM_TRAILER
)
# The same, for a one-motif database whose motif is named `NA`.
TOMTOM_NA = (
    _TOMTOM_HEADER
    + b"NA\tNA\t0\t3.05173e-05\t3.05173e-05\t6.10347e-05\t8\tTGTCTCTC\tTGTCTCTC"
    b"\t+\n" + _TOMTOM_TRAILER
)

_FIMO_HEADER = (
    b"motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore"
    b"\tp-value\tq-value\tmatched_sequence\n"
)
# `fimo --oc DIR --thresh 1e-4 lead.meme num.fa`: DIR/fimo.tsv, for a motif
# named `#1` (legal in MEME format) scanning five sequences.
FIMO_OC_HASH = (
    _FIMO_HEADER + b"#1\tplanted\t1001\t10\t17\t+\t16\t1.47e-05\t0.00326\tTGTCTCTC\n"
    b"#1\tplanted\t1003\t19\t26\t+\t16\t1.47e-05\t0.00326\tTGTCTCTC\n"
    b"#1\tplanted\t1004\t29\t36\t+\t16\t1.47e-05\t0.00326\tTGTCTCTC\n"
    b"#1\tplanted\t1000\t39\t46\t+\t16\t1.47e-05\t0.00326\tTGTCTCTC\n"
    b"#1\tplanted\t1002\t100\t107\t+\t16\t1.47e-05\t0.00326\tTGTCTCTC\n"
    b"\n# FIMO (Find Individual Motif Occurrences): Version 5.5.9 compiled on "
    b"May 27 2026 at 12:41:17\n# The format of this file is described at "
    b"https://meme-suite.org/meme/doc/fimo-output-format.html#tsv_results.\n"
)
# `fimo --text --thresh 1e-4 db.meme num.fa`: sequences named 1000..1004.
FIMO_TEXT_NUMERIC = _FIMO_HEADER + b"".join(
    b"PLANTED1\tplanted\t%d\t%d\t%d\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    % (1000 + i, start, start + 7)
    for i, start in enumerate((39, 10, 100, 19, 29))
)
# `fimo --text --thresh 1e-4 db.meme nan.fa`: sequences named NA, null, g3.
FIMO_TEXT_NA = (
    _FIMO_HEADER + b"PLANTED1\tplanted\tNA\t39\t46\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    b"PLANTED1\tplanted\tnull\t10\t17\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
    b"PLANTED1\tplanted\tg3\t100\t107\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
)

# A FASTA with one Latin-1 byte (0xE9) in its header and one in its sequence.
LATIN1_FASTA = b">s\xe91\nACGT\xe9TGTCTCTCACGT\n"
# `fimo --text --thresh 1e-4 db.meme latin.fa`: exit 0. FIMO converts the
# byte to N, scans, and echoes the raw byte in its warnings and in the
# sequence name.
FIMO_TEXT_LATIN1_STDOUT = (
    _FIMO_HEADER + b"PLANTED1\tplanted\ts\xe91\t6\t13\t+\t16\t1.47e-05\t\tTGTCTCTC\n"
)
FIMO_TEXT_LATIN1_STDERR = (
    b"Warning: text mode turns off computation of q-values\n"
    b"Using motif +PLANTED1 of width 8.\nUsing motif -PLANTED1 of width 8.\n"
    b"Warning: \xe9 is not a valid character in DNA alphabet.\n"
    b"         Converting \xe9 to N.\n"
    b"Using motif +DECOY1 of width 8.\nUsing motif -DECOY1 of width 8.\n"
    b"Warning: \xe9 is not a valid character in DNA alphabet.\n"
    b"         Converting \xe9 to N.\n"
)
# `fimo --oc DIR ... db.meme latin.fa`: exit 1, from FIMO's XML writer.
# Trimmed to its last four lines.
FIMO_OC_LATIN1_STDERR = (
    b"Warning: \xe9 is not a valid character in DNA alphabet.\n"
    b"         Converting \xe9 to N.\n"
    b"Computing q-values.\n"
    b"Expected the bit pattern 10xxxxxx for a following byte of a UTF-8 "
    b"multibyte.\n"
)
# `streme --p latin.fa --n c.fa --oc DIR ...`: exit 1, whole stderr.
STREME_LATIN1_STDERR = (
    b"ERROR: unknown letter '\xe9' in sequence 1 of FASTA file.\n"
    b"ERROR: There was a problem reading the primary sequence file 'latin.fa'.\n"
)

# What each binary prints, exit 1, for a relative input path beginning with
# `-` (here `-db.meme`, `-p.fa`, `-c.fa`). Trimmed to the decisive lines;
# TOMTOM and AME follow theirs with the usage text. STREME and SEA accept the
# path as the argument of `--n`, then pass it on to fasta-get-markov, which
# takes it for an option.
DASH_STDERR = {
    "fimo": b"FATAL: Error processing command line options: -db.meme is not a "
    b"valid option\n",
    "tomtom": b"tomtom: unrecognized option '-db.meme'\n\nUsage:\n",
    "ame": b"Error: Must specify a sequence file and motif file(s).\n\n",
    "markov": b"fasta-get-markov: unrecognized option '-c.fa'\n"
    b"One or more unknown or ambiguous options were supplied.\n",
}

STREME_TXT = b"MEME version 5.5.9 (Release date: Fri Nov 21 15:33:51 2025 -0800)\n"

MOTIF_HEADER = (
    "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
    "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
)
MOTIF_ROWS = (
    "letter-probability matrix: alength= 4 w= 4 nsites= 100 E= 1e-30\n"
    "0.997 0.001 0.001 0.001\n0.001 0.997 0.001 0.001\n"
    "0.001 0.001 0.997 0.001\n0.001 0.001 0.001 0.997\n\n"
)


def _ascii(b: bytes) -> bytes:
    """The same reply with every Latin-1 byte replaced by ASCII `e`."""
    return b.replace(b"\xe9", b"e")


def _inputs(d: Path) -> tuple[Path, Path, Path]:
    d.mkdir(parents=True, exist_ok=True)
    p = write_fasta(d / "p.fa", [("s1", "ACGTTGTCTCTCACGT")])
    c = write_fasta(d / "c.fa", [("s2", "TTTTACGTACGTAAAA")])
    m = d / "db.meme"
    m.write_text(MOTIF_HEADER + "MOTIF M1 m1\n" + MOTIF_ROWS)
    return p, c, m


# ==========================================================================
# Part 1. Hostile input the wrappers already handle. Kept so they stay handled.
# ==========================================================================


@pytest.mark.parametrize("wrapper", ["streme", "tomtom", "fimo", "sea", "ame"])
def test_a_nul_byte_in_an_input_path_is_refused_before_launch(tmp_path, fake, wrapper):
    """A NUL cannot reach execve. Each wrapper refuses it as a missing file.

    Path.is_file() returns False for an embedded NUL (Python >= 3.8), so the
    refusal is FileNotFoundError naming the path, not a ValueError leaking
    out of os.stat. The binary is never launched.
    """
    p, c, m = _inputs(tmp_path / "in")
    out = tmp_path / "out"
    bad = tmp_path / "in" / "p\x00.fa"
    f = fake(wrapper)
    kw = {"meme_bin": f.bin_dir}
    calls = {
        "streme": (
            lambda x: run_streme(x, c, out, **kw),
            f"primary FASTA does not exist: {bad}",
            Reply(oc_files={"streme.txt": STREME_TXT}),
            out / "streme.txt",
        ),
        "tomtom": (
            lambda x: run_tomtom(x if x != p else m, m, out, **kw),
            f"query motif file does not exist: {bad}",
            Reply(oc_files={"tomtom.tsv": TOMTOM_NA}),
            out / "tomtom.tsv",
        ),
        "fimo": (
            lambda x: run_fimo(x, m, out / "f.tsv", **kw),
            f"FASTA does not exist: {bad}",
            Reply(oc_files={"fimo.tsv": FIMO_TEXT_NA}),
            out / "f.tsv",
        ),
        "sea": (
            lambda x: run_sea(x, m, out, control=c, **kw),
            f"primary FASTA does not exist: {bad}",
            Reply(stdout=SEA_NA),
            out / "sea.tsv",
        ),
        "ame": (
            lambda x: run_ame(x, m, out, control=c, **kw),
            f"sequence FASTA does not exist: {bad}",
            Reply(stdout=AME_HASH),
            out / "ame.tsv",
        ),
    }
    call, message, reply, result = calls[wrapper]
    f.reply = reply
    # Positive control: the same call with a real path runs.
    assert call(p) == result
    assert len(f.argvs) == 1
    with pytest.raises(FileNotFoundError) as e:
        call(bad)
    assert str(e.value) == message
    assert len(f.argvs) == 1, "the binary was launched for a NUL path"


def test_shell_metacharacters_and_unicode_in_paths_reach_the_binary_verbatim(
    tmp_path, fake
):
    """No shell is involved: each path is one argv element, byte for byte."""
    d = tmp_path / "in $(touch pwned); `id` 'q' \"dq\" δέλτα"
    p, c, m = _inputs(d)
    hostile = d / "a b;$(rm -rf ~)|&>x 'é'.fa"
    p.rename(hostile)
    out = tmp_path / "out ü"
    f = fake("sea")
    f.reply = Reply(stdout=SEA_NA)
    assert run_sea(hostile, m, out, control=c, meme_bin=f.bin_dir) == out / "sea.tsv"
    assert f.argvs == [
        [f.exe, "--text", "--p", str(hostile), "--n", str(c), "--m", str(m)]
    ]
    t = fake("tomtom")
    t.reply = Reply(oc_files={"tomtom.tsv": TOMTOM_NA})
    assert run_tomtom(m, [m, m], out, meme_bin=t.bin_dir) == out / "tomtom.tsv"
    flags = ["-thresh", "0.5", "-dist", "ed", "-min-overlap", "4"]
    assert t.argvs == [[t.exe, "-oc", str(out), *flags, str(m), str(m), str(m)]]
    assert not (tmp_path / "pwned").exists()


@pytest.mark.parametrize("wrapper", ["streme", "tomtom"])
def test_an_oversized_stderr_is_cut_to_its_last_2000_characters(
    tmp_path, fake, wrapper
):
    p, c, m = _inputs(tmp_path / "in")
    out = tmp_path / "out"
    f = fake(wrapper)
    if wrapper == "streme":
        cls, call = StremeError, lambda: run_streme(p, c, out, meme_bin=f.bin_dir)
    else:
        cls, call = TomtomError, lambda: run_tomtom(m, m, out, meme_bin=f.bin_dir)
    # Positive control: a short stderr is carried whole.
    f.reply = Reply(stderr=b"  FATAL: short\n", returncode=3)
    with pytest.raises(cls) as e:
        call()
    cmd = " ".join(f.argvs[-1])
    assert str(e.value) == (
        f"{wrapper} exited 3\n  command: {cmd}\n  stderr: FATAL: short"
    )
    # 1 MiB of noise, then a tail whose first character is the 2000th from end.
    tail = "T" + "".join(chr(ord("a") + i % 26) for i in range(1998)) + "Z"
    f.reply = Reply(stderr=b"x" * 2**20 + tail.encode() + b"\n", returncode=3)
    with pytest.raises(cls) as e:
        call()
    assert len(tail) == 2000
    assert str(e.value) == f"{wrapper} exited 3\n  command: {cmd}\n  stderr: {tail}"


@pytest.mark.parametrize(
    "stdout",
    [b"RAN", b"\n" + _SEA_HEADER, b"Usage: sea [options]\n"],
    ids=["truncated-header", "header-behind-blank-line", "usage-text"],
)
def test_a_zero_exit_sea_stdout_that_is_not_a_table_is_refused_and_not_left(
    tmp_path, fake, stdout
):
    """The contrast for the run_ame bug below: run_sea gets this right."""
    p, c, m = _inputs(tmp_path / "in")
    out = tmp_path / "out"
    f = fake("sea")
    f.reply = Reply(stdout=SEA_NA)
    tsv = run_sea(p, m, out, control=c, meme_bin=f.bin_dir)
    assert tsv.read_bytes() == SEA_NA
    f.reply = Reply(stdout=stdout)
    with pytest.raises(SeaError) as e:
        run_sea(p, m, out, control=c, meme_bin=f.bin_dir)
    assert str(e.value) == (
        f"sea exited 0 but produced no results table at {tsv}\n"
        f"  command: {' '.join(f.argvs[-1])}\n  stderr: "
    )
    assert not tsv.exists()


def test_read_sea_and_read_ame_refuse_each_others_tables_by_name(tmp_path):
    sea, ame = tmp_path / "sea.tsv", tmp_path / "ame.tsv"
    sea.write_bytes(SEA_HASH.replace(b"M#1", b"M1"))
    ame.write_bytes(AME_HASH.replace(b"M#1", b"M1"))
    # Positive control: each reader takes its own tool's table.
    assert read_sea(sea)["ID"].tolist() == ["M1", "DECOY1"]
    assert read_ame(ame)["motif_ID"].tolist() == ["M1", "DECOY1"]
    with pytest.raises(ValueError) as e:
        read_ame(sea)
    assert str(e.value) == (
        f"{sea} is not a AME results table: missing column(s) ['rank', "
        "'motif_DB', 'motif_ID', 'motif_alt_ID', 'consensus', 'p-value', "
        "'adj_p-value', 'E-value', 'tests']; found ['RANK', 'DB', 'ID', "
        "'ALT_ID', 'CONSENSUS', 'TP', 'TP%', 'FP', 'FP%', 'ENR_RATIO', "
        "'SCORE_THR', 'PVALUE', 'LOG_PVALUE', 'EVALUE', 'LOG_EVALUE', 'QVALUE', "
        "'LOG_QVALUE']"
    )


def test_split_fasta_refuses_input_with_no_records_and_a_non_positive_count(
    tmp_path,
):
    good = write_fasta(tmp_path / "g.fa", [("a", "AC"), ("b", "GT"), ("c", "TT")])
    # Positive control: three records dealt round-robin into two chunks.
    parts = split_fasta(good, tmp_path / "o", 2)
    assert parts == [tmp_path / "o" / "chunk_0.fa", tmp_path / "o" / "chunk_1.fa"]
    assert parts[0].read_text() == ">a\nAC\n>c\nTT\n"
    assert parts[1].read_text() == ">b\nGT\n"
    html = tmp_path / "404.fa"
    html.write_text("<html><body>404 Not Found</body></html>\n")
    with pytest.raises(ValueError) as e:
        split_fasta(html, tmp_path / "o2", 2)
    assert str(e.value) == f"no FASTA records in {html}"
    assert not (tmp_path / "o2").exists()
    with pytest.raises(ValueError) as e:
        split_fasta(good, tmp_path / "o3", 0)
    assert str(e.value) == "n_chunks must be >= 1, got 0"


def test_verify_meme_db_does_not_raise_on_hostile_paths_or_content(tmp_path):
    good = tmp_path / "good.meme"
    good.write_text(MOTIF_HEADER + "MOTIF M1 m1\n" + MOTIF_ROWS)
    db = verify_meme_db(good)
    assert db == MotifDb(path=good, n_motifs=1, meme_version="4", exists=True)
    assert db.ok is True
    html = tmp_path / "jaspar.meme"
    # An error page with undecodable bytes: no raise, no version, not ok.
    html.write_bytes(b"<html>\n<title>404</title>\nMOTIF \xff\xfe not here\n</html>\n")
    assert verify_meme_db(html) == MotifDb(
        path=html, n_motifs=1, meme_version=None, exists=True
    )
    assert verify_meme_db(html).ok is False
    nul = tmp_path / "a\x00b.meme"
    assert verify_meme_db(nul) == MotifDb(
        path=nul, n_motifs=0, meme_version=None, exists=False
    )
    # A directory is not a database, even one named like one.
    d = tmp_path / "dir.meme"
    d.mkdir()
    assert verify_meme_db(d) == MotifDb(
        path=d, n_motifs=0, meme_version=None, exists=False
    )
    with pytest.raises(ValueError) as e:
        verify_meme_db(html).require()
    assert str(e.value) == (
        f"{html} has no 'MEME version' header -- it is not a MEME-format "
        "database. A failed download often lands here as an HTML error page."
    )


def test_find_tool_treats_a_nul_in_the_name_as_not_found(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.delenv("MEME_BIN", raising=False)
    exe = tmp_path / "streme"
    exe.write_text("#!/bin/sh\nexit 97\n")
    exe.chmod(0o755)
    assert find_tool("streme", meme_bin=tmp_path) == exe
    with pytest.raises(MemeToolNotFound) as e:
        find_tool("str\x00eme", meme_bin=tmp_path)
    assert str(e.value) == (
        f"MEME-suite tool 'str\\x00eme' not found (searched: {tmp_path}, PATH). "
        "Point at the install with the MEME_BIN environment variable or the "
        "meme_bin= argument, e.g. MEME_BIN=~/miniconda3/envs/meme-suite/bin"
    )


def test_run_tomtom_refuses_an_empty_target_list_before_launch(tmp_path, fake):
    _, _, m = _inputs(tmp_path / "in")
    f = fake("tomtom")
    f.reply = Reply(oc_files={"tomtom.tsv": TOMTOM_NA})
    out = tmp_path / "out"
    # Positive control: a tuple of targets is accepted like a list.
    assert run_tomtom(m, (m,), out, meme_bin=f.bin_dir) == out / "tomtom.tsv"
    with pytest.raises(ValueError) as e:
        run_tomtom(m, [], tmp_path / "out2", meme_bin=f.bin_dir)
    assert str(e.value) == "no target motif files given"
    assert len(f.argvs) == 1
    assert not (tmp_path / "out2").exists()


# ==========================================================================
# Part 2. Bugs. Each is a strict xfail that reproduces it.
# ==========================================================================

# --- Bug 1: one non-UTF-8 byte from the binary crashes the wrapper --------
#
# Every wrapper calls subprocess with text=True, which decodes the binary's
# stdout/stderr as strict UTF-8. MEME echoes input bytes verbatim: FIMO and
# STREME quote an illegal sequence character in their warnings, SEA and AME
# copy motif names into their tables. One Latin-1 byte in a FASTA or motif
# file then surfaces as UnicodeDecodeError instead of a result or the
# wrapper's own error carrying the binary's reason.

_UTF8 = "subprocess text=True decodes the binary's output as strict UTF-8"


@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason=f"run_streme: {_UTF8}; a Latin-1 byte in the FASTA hides STREME's error",
)
def test_streme_failing_on_a_latin1_fasta_raises_StremeError_with_its_reason(
    tmp_path, fake
):
    p, c, _ = _inputs(tmp_path / "in")
    out = tmp_path / "out"
    f = fake("streme")
    f.reply = Reply(stderr=_ascii(STREME_LATIN1_STDERR), returncode=1)
    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, meme_bin=f.bin_dir)
    assert str(e.value) == (
        f"streme exited 1\n  command: {' '.join(f.argvs[-1])}\n  stderr: "
        + _ascii(STREME_LATIN1_STDERR).decode().strip()
    )
    f.reply = Reply(stderr=STREME_LATIN1_STDERR, returncode=1)
    with pytest.raises(StremeError) as e:
        run_streme(p, c, out, meme_bin=f.bin_dir)
    assert str(e.value).endswith(
        "ERROR: There was a problem reading the primary sequence file 'latin.fa'."
    )


@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason=f"run_fimo --text: {_UTF8}; a successful scan of a Latin-1 FASTA is lost",
)
def test_fimo_text_scan_of_a_latin1_fasta_returns_its_hits(tmp_path, fake):
    p, _, m = _inputs(tmp_path / "in")
    out = tmp_path / "out" / "hits.tsv"
    f = fake("fimo")
    f.reply = Reply(
        stdout=_ascii(FIMO_TEXT_LATIN1_STDOUT), stderr=_ascii(FIMO_TEXT_LATIN1_STDERR)
    )
    assert run_fimo(p, m, out, text=True, meme_bin=f.bin_dir) == out
    assert out.read_bytes() == _ascii(FIMO_TEXT_LATIN1_STDOUT)
    f.reply = Reply(stdout=FIMO_TEXT_LATIN1_STDOUT, stderr=FIMO_TEXT_LATIN1_STDERR)
    assert run_fimo(p, m, out, text=True, meme_bin=f.bin_dir) == out
    assert out.read_bytes() == FIMO_TEXT_LATIN1_STDOUT


@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason=f"run_fimo --oc: {_UTF8}; FIMO's own error on a Latin-1 FASTA is hidden",
)
def test_fimo_oc_failing_on_a_latin1_fasta_raises_FimoError_with_its_reason(
    tmp_path, fake
):
    p, _, m = _inputs(tmp_path / "in")
    out = tmp_path / "out" / "hits.tsv"
    f = fake("fimo")
    f.reply = Reply(stderr=_ascii(FIMO_OC_LATIN1_STDERR), returncode=1)
    with pytest.raises(FimoError) as e:
        run_fimo(p, m, out, meme_bin=f.bin_dir)
    assert str(e.value) == (
        f"fimo exited 1\n  command: {' '.join(f.argvs[-1])}\n  stderr: "
        + _ascii(FIMO_OC_LATIN1_STDERR).decode().strip()
    )
    f.reply = Reply(stderr=FIMO_OC_LATIN1_STDERR, returncode=1)
    with pytest.raises(FimoError) as e:
        run_fimo(p, m, out, meme_bin=f.bin_dir)
    assert str(e.value).endswith(
        "Expected the bit pattern 10xxxxxx for a following byte of a UTF-8 multibyte."
    )
    assert not out.exists()


@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason="run_fimo_parallel: split_fasta, the Popen stderr pipe and "
    "merge_fimo_tsvs all decode as strict UTF-8; a Latin-1 FASTA FIMO accepts "
    "crashes",
)
def test_fimo_parallel_scan_of_a_latin1_fasta_returns_its_hits(tmp_path, fake):
    _, _, m = _inputs(tmp_path / "in")
    fasta = tmp_path / "in" / "latin.fa"
    f = fake("fimo", popen=True)
    # Positive control: the ASCII twin of the same input and reply.
    fasta.write_bytes(_ascii(LATIN1_FASTA))
    f.reply = Reply(
        stdout=_ascii(FIMO_TEXT_LATIN1_STDOUT), stderr=_ascii(FIMO_TEXT_LATIN1_STDERR)
    )
    with pytest.warns(UserWarning):
        merged = run_fimo_parallel(
            fasta, m, tmp_path / "o1", n_chunks=1, meme_bin=f.bin_dir
        )
    assert merged.read_bytes() == _ascii(FIMO_TEXT_LATIN1_STDOUT)
    fasta.write_bytes(LATIN1_FASTA)
    f.reply = Reply(stdout=FIMO_TEXT_LATIN1_STDOUT, stderr=FIMO_TEXT_LATIN1_STDERR)
    with pytest.warns(UserWarning):
        merged = run_fimo_parallel(
            fasta, m, tmp_path / "o2", n_chunks=1, meme_bin=f.bin_dir
        )
    assert merged == tmp_path / "o2" / "fimo.tsv"
    assert merged.read_bytes() == FIMO_TEXT_LATIN1_STDOUT


@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason=f"run_sea: {_UTF8}; a Latin-1 motif name in the database crashes the run",
)
def test_sea_on_a_database_with_a_latin1_motif_name_returns_its_table(tmp_path, fake):
    p, c, m = _inputs(tmp_path / "in")
    f = fake("sea")
    f.reply = Reply(stdout=_ascii(SEA_LATIN1))
    tsv = run_sea(p, m, tmp_path / "o1", control=c, meme_bin=f.bin_dir)
    assert read_sea(tsv)["ALT_ID"].tolist() == ["plante"]
    f.reply = Reply(stdout=SEA_LATIN1)
    tsv = run_sea(p, m, tmp_path / "o2", control=c, meme_bin=f.bin_dir)
    assert tsv == tmp_path / "o2" / "sea.tsv"
    assert tsv.read_bytes().split(b"\n")[1].split(b"\t")[:3] == [
        b"1",
        b"latin.meme",
        b"PLANTED1",
    ]


@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason=f"run_ame: {_UTF8}; a Latin-1 motif name in the database crashes the run",
)
def test_ame_on_a_database_with_a_latin1_motif_name_returns_its_table(tmp_path, fake):
    p, c, m = _inputs(tmp_path / "in")
    f = fake("ame")
    f.reply = Reply(stdout=_ascii(AME_LATIN1))
    tsv = run_ame(p, m, tmp_path / "o1", control=c, meme_bin=f.bin_dir)
    assert read_ame(tsv)["motif_alt_ID"].tolist() == ["plante"]
    f.reply = Reply(stdout=AME_LATIN1)
    tsv = run_ame(p, m, tmp_path / "o2", control=c, meme_bin=f.bin_dir)
    assert tsv == tmp_path / "o2" / "ame.tsv"
    assert tsv.read_bytes().split(b"\n")[1].split(b"\t")[:3] == [
        b"1",
        b"latin.meme",
        b"PLANTED1",
    ]


# --- Bug 2: a `#` inside a field truncates the row ------------------------
#
# read_tomtom and read_enrichment_tsv (read_sea, read_ame) pass comment="#"
# to pandas, which cuts every LINE at its first `#`, not just lines starting
# with one. A motif named `M#1` is legal MEME format, and TOMTOM, SEA and AME
# all echo it verbatim (captured above), as SEA and AME do the motif file's
# path in DB / motif_DB, so a directory named `run#2` hits it too.


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="read_tomtom: comment='#' truncates rows whose motif ID contains '#'; "
    "match_count undercounts",
)
def test_match_count_counts_a_query_motif_whose_name_contains_a_hash(tmp_path, fake):
    _, _, m = _inputs(tmp_path / "in")
    f = fake("tomtom")
    f.reply = Reply(oc_files={"tomtom.tsv": TOMTOM_HASH.replace(b"M#1", b"M1")})
    assert match_count(m, m, outdir=tmp_path / "o1", meme_bin=f.bin_dir) == 2
    f.reply = Reply(oc_files={"tomtom.tsv": TOMTOM_HASH})
    assert match_count(m, m, outdir=tmp_path / "o2", meme_bin=f.bin_dir) == 2
    df = read_tomtom(tmp_path / "o2" / "tomtom.tsv")
    assert df["Query_ID"].tolist() == ["M#1", "M#1", "DECOY1", "DECOY1"]
    assert df["q-value"].isna().sum() == 0


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="read_sea: comment='#' truncates a row whose ID contains '#'; the "
    "int64 TP column then raises",
)
def test_read_sea_reads_a_motif_whose_name_contains_a_hash(tmp_path):
    ok, bad = tmp_path / "ok.tsv", tmp_path / "bad.tsv"
    ok.write_bytes(SEA_HASH.replace(b"M#1", b"M1"))
    bad.write_bytes(SEA_HASH)
    assert read_sea(ok)["ID"].tolist() == ["M1", "DECOY1"]
    assert read_sea(bad)["ID"].tolist() == ["M#1", "DECOY1"]


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="read_ame: comment='#' truncates a row whose motif_ID contains '#'; "
    "the int64 tests column then raises",
)
def test_read_ame_reads_a_motif_whose_name_contains_a_hash(tmp_path):
    ok, bad = tmp_path / "ok.tsv", tmp_path / "bad.tsv"
    ok.write_bytes(AME_HASH.replace(b"M#1", b"M1"))
    bad.write_bytes(AME_HASH)
    assert read_ame(ok)["motif_ID"].tolist() == ["M1", "DECOY1"]
    assert read_ame(bad)["motif_ID"].tolist() == ["M#1", "DECOY1"]


# --- Bug 3: run_fimo drops every hit of a motif whose ID starts with `#` --


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_fimo (--oc mode) strips every line starting with '#' as a "
    "comment, including hit rows of a motif named '#1'",
)
def test_run_fimo_keeps_the_hits_of_a_motif_whose_name_starts_with_a_hash(
    tmp_path, fake
):
    p, _, m = _inputs(tmp_path / "in")
    out = tmp_path / "out" / "hits.tsv"
    f = fake("fimo")
    renamed = FIMO_OC_HASH.replace(b"#1\t", b"M1\t")
    f.reply = Reply(oc_files={"fimo.tsv": renamed})
    assert run_fimo(p, m, out, meme_bin=f.bin_dir) == out
    assert out.read_bytes() == b"".join(renamed.splitlines(keepends=True)[:6])
    f.reply = Reply(oc_files={"fimo.tsv": FIMO_OC_HASH})
    assert run_fimo(p, m, out, meme_bin=f.bin_dir) == out
    assert out.read_bytes() == b"".join(FIMO_OC_HASH.splitlines(keepends=True)[:6])


# --- Bug 4: NA-like and numeric-looking IDs are coerced by pandas ---------
#
# read_tomtom, read_enrichment_tsv and build_feature_matrix let pandas apply
# its default NA strings and type inference to ID columns. A motif or
# sequence named NA, null, None or nan becomes missing; a sequence named
# 1001 becomes the integer 1001. sea.py's own comment names the hazard
# ("inference would already have turned a motif ID of "007" into 7").


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="read_tomtom: a motif named 'NA' parses as NaN and nunique() drops "
    "it; match_count returns 0",
)
def test_match_count_counts_a_query_motif_named_NA(tmp_path, fake):
    _, _, m = _inputs(tmp_path / "in")
    f = fake("tomtom")
    f.reply = Reply(oc_files={"tomtom.tsv": TOMTOM_NA.replace(b"NA\t", b"N1\t")})
    assert match_count(m, m, outdir=tmp_path / "o1", meme_bin=f.bin_dir) == 1
    f.reply = Reply(oc_files={"tomtom.tsv": TOMTOM_NA})
    assert match_count(m, m, outdir=tmp_path / "o2", meme_bin=f.bin_dir) == 1


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="read_sea: a motif named 'NA' is read as <NA> in the ID column",
)
def test_read_sea_keeps_a_motif_named_NA(tmp_path):
    ok, na = tmp_path / "ok.tsv", tmp_path / "na.tsv"
    ok.write_bytes(SEA_NA.replace(b"\tNA\t", b"\tN1\t"))
    na.write_bytes(SEA_NA)
    assert read_sea(ok)["ID"].tolist() == ["N1"]
    ids = read_sea(na)["ID"]
    assert ids.isna().tolist() == [False]
    assert ids.iloc[0] == "NA"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="build_feature_matrix: numeric sequence names parse as int64 and "
    "match no string gene ID; the matrix is all zeros",
)
def test_build_feature_matrix_matches_numeric_sequence_names(tmp_path):
    named = tmp_path / "named.tsv"
    named.write_bytes(FIMO_TEXT_NUMERIC.replace(b"\tplanted\t1", b"\tplanted\tg1"))
    genes = [str(1000 + i) for i in range(5)]
    X = build_feature_matrix(named, ["g" + g for g in genes], ["PLANTED1"])
    assert X.tolist() == [[16.0]] * 5
    numeric = tmp_path / "numeric.tsv"
    numeric.write_bytes(FIMO_TEXT_NUMERIC)
    X = build_feature_matrix(numeric, genes, ["PLANTED1"])
    assert X.tolist() == [[16.0]] * 5


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="build_feature_matrix: sequences named 'NA' or 'null' parse as NaN; "
    "their hits score 0",
)
def test_build_feature_matrix_keeps_sequences_named_NA_and_null(tmp_path):
    named = tmp_path / "named.tsv"
    named.write_bytes(
        FIMO_TEXT_NA.replace(b"\tNA\t", b"\tg1\t").replace(b"\tnull\t", b"\tg2\t")
    )
    X = build_feature_matrix(named, ["g1", "g2", "g3"], ["PLANTED1"])
    assert X.tolist() == [[16.0], [16.0], [16.0]]
    na = tmp_path / "na.tsv"
    na.write_bytes(FIMO_TEXT_NA)
    X = build_feature_matrix(na, ["NA", "null", "g3"], ["PLANTED1"])
    assert X.tolist() == [[16.0], [16.0], [16.0]]


# --- Bug 5: a relative input path beginning with `-` is read as an option -
#
# The wrappers check the file exists, then pass the path string unchanged.
# FIMO, TOMTOM and AME take their inputs as positional arguments, so
# `-db.meme` is parsed as an option. STREME and SEA take `--n -c.fa` but pass
# the control on to fasta-get-markov positionally, which fails the same way.
# Captured from each binary above. The fake fails exactly when an argv
# element after argv[0] starts with `-` and names an existing file.


def _dash_rule(stderr: bytes) -> Callable[[list[str]], Reply | None]:
    def rule(argv: list[str]) -> Reply | None:
        if any(a.startswith("-") and Path(a).is_file() for a in argv[1:]):
            return Reply(stderr=stderr, returncode=1)
        return None

    return rule


def _dash_inputs(d: Path, monkeypatch) -> dict[str, Path]:
    p, c, m = _inputs(d)
    monkeypatch.chdir(d)
    for src in (p, c, m):
        (d / f"-{src.name}").write_bytes(src.read_bytes())
    return {
        "p": Path("p.fa"),
        "c": Path("c.fa"),
        "m": Path("db.meme"),
        "-p": Path("-p.fa"),
        "-c": Path("-c.fa"),
        "-m": Path("-db.meme"),
    }


_DASH = "a relative input path starting with '-' reaches the binary as an option"


@pytest.mark.xfail(strict=True, raises=FimoError, reason=f"run_fimo: {_DASH}")
def test_run_fimo_scans_a_motif_file_whose_relative_name_starts_with_a_dash(
    tmp_path, fake, monkeypatch
):
    i = _dash_inputs(tmp_path / "in", monkeypatch)
    f = fake("fimo")
    f.reply = Reply(oc_files={"fimo.tsv": FIMO_TEXT_NA})
    f.rule = _dash_rule(DASH_STDERR["fimo"])
    assert run_fimo(i["p"], i["m"], Path("o.tsv"), meme_bin=f.bin_dir) == Path("o.tsv")
    assert run_fimo(i["p"], i["-m"], Path("d.tsv"), meme_bin=f.bin_dir) == Path("d.tsv")
    assert Path("d.tsv").read_bytes() == FIMO_TEXT_NA


@pytest.mark.xfail(strict=True, raises=TomtomError, reason=f"run_tomtom: {_DASH}")
def test_run_tomtom_compares_motif_files_whose_relative_names_start_with_a_dash(
    tmp_path, fake, monkeypatch
):
    i = _dash_inputs(tmp_path / "in", monkeypatch)
    f = fake("tomtom")
    f.reply = Reply(oc_files={"tomtom.tsv": TOMTOM_NA})
    f.rule = _dash_rule(DASH_STDERR["tomtom"])
    assert run_tomtom(i["m"], i["m"], "o1", meme_bin=f.bin_dir) == Path("o1/tomtom.tsv")
    assert run_tomtom(i["-m"], i["-m"], "o2", meme_bin=f.bin_dir) == Path(
        "o2/tomtom.tsv"
    )


@pytest.mark.xfail(strict=True, raises=AmeError, reason=f"run_ame: {_DASH}")
def test_run_ame_tests_inputs_whose_relative_names_start_with_a_dash(
    tmp_path, fake, monkeypatch
):
    i = _dash_inputs(tmp_path / "in", monkeypatch)
    f = fake("ame")
    f.reply = Reply(stdout=AME_HASH)
    f.rule = _dash_rule(DASH_STDERR["ame"])
    kw = {"control": i["c"], "meme_bin": f.bin_dir}
    assert run_ame(i["p"], i["m"], "o1", **kw) == Path("o1/ame.tsv")
    assert run_ame(i["-p"], i["-m"], "o2", **kw) == Path("o2/ame.tsv")


@pytest.mark.xfail(strict=True, raises=SeaError, reason=f"run_sea: {_DASH}")
def test_run_sea_uses_a_control_whose_relative_name_starts_with_a_dash(
    tmp_path, fake, monkeypatch
):
    i = _dash_inputs(tmp_path / "in", monkeypatch)
    f = fake("sea")
    f.reply = Reply(stdout=SEA_NA)
    f.rule = _dash_rule(DASH_STDERR["markov"])
    assert run_sea(i["p"], i["m"], "o1", control=i["c"], meme_bin=f.bin_dir) == Path(
        "o1/sea.tsv"
    )
    assert run_sea(i["p"], i["m"], "o2", control=i["-c"], meme_bin=f.bin_dir) == Path(
        "o2/sea.tsv"
    )


@pytest.mark.xfail(strict=True, raises=StremeError, reason=f"run_streme: {_DASH}")
def test_run_streme_uses_a_control_whose_relative_name_starts_with_a_dash(
    tmp_path, fake, monkeypatch
):
    i = _dash_inputs(tmp_path / "in", monkeypatch)
    f = fake("streme")
    f.reply = Reply(oc_files={"streme.txt": STREME_TXT})
    f.rule = _dash_rule(DASH_STDERR["markov"])
    assert run_streme(i["p"], i["c"], "o1", meme_bin=f.bin_dir) == Path("o1/streme.txt")
    assert run_streme(i["p"], i["-c"], "o2", meme_bin=f.bin_dir) == Path(
        "o2/streme.txt"
    )


# --- Bug 6: run_fimo deletes its own input when out_tsv names it ----------


@pytest.mark.xfail(
    strict=True,
    raises=FimoError,
    reason="run_fimo unlinks out_tsv before FIMO starts, so out_tsv equal to "
    "the FASTA or motif file deletes the caller's input",
)
@pytest.mark.parametrize("victim", ["fasta", "motifs"])
def test_run_fimo_refuses_an_out_tsv_that_is_one_of_its_inputs(tmp_path, fake, victim):
    p, _, m = _inputs(tmp_path / "in")
    f = fake("fimo")
    f.reply = Reply(oc_files={"fimo.tsv": FIMO_TEXT_NA})

    def rule(argv: list[str]) -> Reply | None:
        # FIMO 5.5.9, exit 1, for an input that is not there.
        if not Path(argv[-1]).is_file():
            return Reply(
                stderr=f"Error opening file {argv[-1]}.\n"
                f"FATAL: Couldn't open the file {argv[-1]}.\n".encode(),
                returncode=1,
            )
        if not Path(argv[-2]).is_file():
            return Reply(
                stderr=f"FATAL: Failed to open motif file: {argv[-2]}\n".encode(),
                returncode=1,
            )
        return None

    f.rule = rule
    before = {p: p.read_bytes(), m: m.read_bytes()}
    out = tmp_path / "out.tsv"
    assert run_fimo(p, m, out, meme_bin=f.bin_dir) == out
    assert {k: k.read_bytes() for k in before} == before
    target = p if victim == "fasta" else m
    with pytest.raises(ValueError):
        run_fimo(p, m, target, meme_bin=f.bin_dir)
    assert target.is_file(), f"run_fimo deleted its input {victim}"
    assert {k: k.read_bytes() for k in before} == before


# --- Bug 7: match_count's default outdir collides for targets in one dir --


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="match_count names its default outdir after the target's parent "
    "directory, so two targets in one directory overwrite each other's table",
)
def test_match_count_default_outdirs_do_not_collide_for_targets_in_one_directory(
    tmp_path, fake
):
    q = tmp_path / "run" / "streme.txt"
    q.parent.mkdir()
    q.write_text(MOTIF_HEADER + "MOTIF M1 m1\n" + MOTIF_ROWS)
    f = fake("tomtom")
    table = {
        "a": TOMTOM_NA.replace(b"NA\t", b"A1\t"),
        "b": TOMTOM_NA.replace(b"NA\t", b"B1\t"),
    }
    f.rule = lambda argv: Reply(oc_files={"tomtom.tsv": table[Path(argv[-1]).stem]})

    def tables() -> dict[str, bytes]:
        return {
            d.name: (d / "tomtom.tsv").read_bytes()
            for d in sorted(q.parent.glob("tomtom_vs_*"))
        }

    # Positive control: the documented case, one target per directory. Only
    # survival is asserted, not the names: a fix may rename the directories.
    for name in ("a", "b"):
        t = tmp_path / f"null_{name}" / f"{name}.meme"
        t.parent.mkdir()
        t.write_bytes(q.read_bytes())
        assert match_count(q, t, meme_bin=f.bin_dir) == 1
    assert sorted(tables().values()) == sorted(table.values())
    for d in q.parent.glob("tomtom_vs_*"):
        (d / "tomtom.tsv").unlink()
        d.rmdir()
    # Two databases side by side in one directory.
    for name in ("a", "b"):
        t = tmp_path / "dbs" / f"{name}.meme"
        t.parent.mkdir(exist_ok=True)
        t.write_bytes(q.read_bytes())
        assert match_count(q, t, meme_bin=f.bin_dir) == 1
    assert sorted(tables().values()) == sorted(table.values())


# --- Bug 8: a str passed as `extra` is split into single characters -------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="extra: `cmd += list(extra)` splits a str into one argv element per "
    "character; the flags never reach the binary as flags",
)
@pytest.mark.parametrize("wrapper", ["streme", "sea", "ame"])
def test_a_str_extra_is_refused_or_passed_whole(tmp_path, fake, wrapper):
    """Measured on MEME 5.5.9: STREME and SEA exit 0 and ignore the characters
    (SEA with extra="--thresh 0.001" still reported a motif at E=1.98); AME
    exits 1 printing its usage. Either fix is accepted: refuse the str before
    launch, or pass it as the flags it spells."""
    p, c, m = _inputs(tmp_path / "in")
    out = tmp_path / "out"
    f = fake(wrapper)
    call = {
        "streme": lambda x: run_streme(p, c, out, extra=x, meme_bin=f.bin_dir),
        "sea": lambda x: run_sea(p, m, out, control=c, extra=x, meme_bin=f.bin_dir),
        "ame": lambda x: run_ame(p, m, out, control=c, extra=x, meme_bin=f.bin_dir),
    }[wrapper]
    f.reply = {
        "streme": Reply(oc_files={"streme.txt": STREME_TXT}),
        "sea": Reply(stdout=SEA_NA),
        "ame": Reply(stdout=AME_HASH),
    }[wrapper]

    def flags_in(argv: list[str]) -> bool:
        return any(argv[k : k + 2] == ["--verbosity", "1"] for k in range(len(argv)))

    call(["--verbosity", "1"])
    assert flags_in(f.argvs[-1])
    assert "-" not in f.argvs[-1]  # what a str's first character becomes
    launched = len(f.argvs)
    try:
        call("--verbosity 1")
    except TypeError:
        assert len(f.argvs) == launched, "refused, but only after launching"
    else:
        assert flags_in(f.argvs[-1]), f"argv was {f.argvs[-1]}"


# --- Bug 9: run_ame leaves a non-table stdout behind as ame.tsv -----------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="run_ame writes AME's stdout to ame.tsv before checking it is a "
    "table, so the AmeError it then raises leaves that file behind",
)
def test_run_ame_leaves_no_ame_tsv_when_a_zero_exit_prints_no_table(tmp_path, fake):
    """`ame --text --version ...` prints `5.5.9` and exits 0 (MEME 5.5.9).

    run_sea writes stdout only once it is a table (see the passing
    test_a_zero_exit_sea_stdout_... above); run_ame writes it first.
    """
    p, c, m = _inputs(tmp_path / "in")
    out = tmp_path / "out"
    f = fake("ame")
    f.reply = Reply(stdout=AME_HASH)
    tsv = run_ame(p, m, out, control=c, meme_bin=f.bin_dir)
    assert tsv.read_bytes() == AME_HASH
    f.reply = Reply(stdout=b"5.5.9\n")
    with pytest.raises(AmeError) as e:
        run_ame(p, m, out, control=c, extra=["--version"], meme_bin=f.bin_dir)
    assert str(e.value) == (
        f"ame exited 0 but produced no results table at {tsv}\n"
        f"  command: {' '.join(f.argvs[-1])}\n  stderr: "
    )
    assert not tsv.exists(), f"ame.tsv left holding {tsv.read_bytes()!r}"


# --- Bug 10: find_tool(meme_bin="") returns a relative, slash-free path ---


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="find_tool: meme_bin='' becomes Path('.'), so it checks ./streme and "
    "returns Path('streme'), which subprocess then looks up on PATH",
)
def test_find_tool_with_an_empty_meme_bin_returns_the_path_it_checked(
    tmp_path, fake, monkeypatch
):
    """The docstring promises an absolute path. `Path("") / "streme"` is the
    slash-free `streme`, and execvp resolves a slash-free name on PATH, not
    in the directory find_tool checked: the launch runs a different binary,
    or none. MEME_BIN="" is already treated as unset; meme_bin="" is not."""
    p, c, _ = _inputs(tmp_path / "in")
    f = fake("streme")
    f.reply = Reply(oc_files={"streme.txt": STREME_TXT})
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.delenv("MEME_BIN", raising=False)
    found = find_tool("streme", meme_bin=f.bin_dir)
    assert found == Path(f.exe)
    assert found.is_absolute()
    monkeypatch.chdir(f.bin_dir)
    run_streme(p, c, tmp_path / "out", meme_bin="")
    argv0 = f.argvs[-1][0]
    assert Path(argv0).is_absolute(), f"launched {argv0!r}"


# --- Bug 11, 12: verify_meme_db reports ok for files MEME rejects ---------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="verify_meme_db: `^MOTIF\\s+\\S` lets \\s+ cross a newline, so a "
    "nameless MOTIF line counts as a motif",
)
def test_verify_meme_db_does_not_count_a_MOTIF_line_with_no_name(tmp_path):
    """TOMTOM 5.5.9 on this file: "Motif file ... contains no valid motifs",
    exit 1. verify_meme_db says ok."""
    named = tmp_path / "named.meme"
    named.write_text(MOTIF_HEADER + "MOTIF M1 m1\n" + MOTIF_ROWS)
    assert verify_meme_db(named).n_motifs == 1
    nameless = tmp_path / "nameless.meme"
    nameless.write_text(MOTIF_HEADER + "MOTIF\n" + MOTIF_ROWS)
    db = verify_meme_db(nameless)
    assert db == MotifDb(path=nameless, n_motifs=0, meme_version="4", exists=True)
    assert db.ok is False


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="verify_meme_db: `^MEME version\\s+(\\S+)` lets \\s+ cross a "
    "newline, so a header with no version takes the next line's first word",
)
def test_verify_meme_db_reads_no_version_from_a_header_without_one(tmp_path):
    """TOMTOM 5.5.9 on this file: "contains no valid motifs", exit 1.
    verify_meme_db reports meme_version='ALPHABET=' and ok."""
    good = tmp_path / "good.meme"
    good.write_text(MOTIF_HEADER + "MOTIF M1 m1\n" + MOTIF_ROWS)
    assert verify_meme_db(good).meme_version == "4"
    bare = tmp_path / "bare.meme"
    bare.write_text(
        MOTIF_HEADER.replace("MEME version 4\n", "MEME version\n")
        + "MOTIF M1 m1\n"
        + MOTIF_ROWS
    )
    db = verify_meme_db(bare)
    assert db == MotifDb(path=bare, n_motifs=1, meme_version=None, exists=True)
    assert db.ok is False
