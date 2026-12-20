"""Property tests (Hypothesis) over memewrap's public entry points.

Every MEME binary is replaced at the subprocess boundary: `subprocess.run` by
an in-process fake that answers as the binary would (exit status, stdout,
stderr, files written into `--oc`), and `subprocess.Popen` by one that refuses
to run anything unless a test installs its own. The binaries' real outputs are
pinned by the per-module tests and the `meme`-marked real-execution tests; what
this file adds is the inputs nobody thought to write down -- names with `#` or
digits in them, empty chunks, exit codes and stdouts in every combination --
checked against each function's documented contract.

Deterministic: `derandomize=True`, no example database, bounded examples.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from memewrap import (
    AME_SHUFFLE,
    AmeError,
    FimoError,
    MemeToolNotFound,
    SeaError,
    StremeError,
    TomtomError,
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
    verify_meme_db,
    verify_tools,
)
from memewrap.ame import AME_DTYPES
from memewrap.fimo import merge_fimo_tsvs, split_fasta
from memewrap.sea import SEA_DTYPES
from memewrap.tools import DEFAULT_TOOLS, ENRICHMENT_TOOLS, meme_bin_dir

FUZZ = settings(
    max_examples=100,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

# --------------------------------------------------------------------------
# Strategies
# --------------------------------------------------------------------------

# A MEME motif identifier or FASTA sequence name: any run of printable,
# non-whitespace ASCII. The MEME format allows every one of these characters,
# `#` included, and FIMO/TOMTOM/SEA/AME copy the name into their tables.
_NAME_CHARS = st.characters(min_codepoint=33, max_codepoint=126)
names = st.one_of(
    # Not starting with `#`: a ROW starting with `#` is MEME's provenance
    # trailer to every reader here (memewrap._table), and TOMTOM's and FIMO's
    # rows start with a motif ID. Mid-name `#` is generated and must survive.
    st.text(_NAME_CHARS, min_size=1, max_size=8).filter(lambda s: s[0] != "#"),
    # Gene IDs that are numbers (Entrez, numbered contigs, MEME 4's "MOTIF 1").
    st.from_regex(r"0?[0-9]{1,4}(\.[0-9])?", fullmatch=True),
    # pandas' default missing-value spellings, which are legal names too.
    st.sampled_from(["NA", "null", "None", "nan", "N/A", "<NA>"]),
)
tool_names = st.sampled_from(DEFAULT_TOOLS + ENRICHMENT_TOOLS)
dna = st.text(st.sampled_from("ACGTN"), max_size=30)
stdouts = st.one_of(
    st.just(""),
    st.text(max_size=40),
    st.builds(
        lambda h, t: h + t,
        st.sampled_from(["RANK\t", "rank\t", "\n"]),
        st.text(max_size=20),
    ),
)


# What `--oc` leaves as sea.tsv/ame.tsv: nothing, or the binary's own table
# (header-only included). That file is the binary's; the wrapper is held to
# not passing it off as a result when the run fails, not to deleting it.
def oc_tables(header: str):
    return st.builds(lambda t: header + t, st.text(max_size=20))


returncodes = st.sampled_from([0, 0, 1, 2, -9, 255])
finite = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)


@contextmanager
def _workdir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def _bindir(root: Path) -> Path:
    """A meme_bin directory whose five tools resolve through find_tool.

    Each exits 99 if anything actually executes it: a fake that did not bind
    fails loud instead of running something.
    """
    b = root / "bin"
    b.mkdir()
    for t in DEFAULT_TOOLS + ENRICHMENT_TOOLS:
        exe = b / t
        exe.write_text(f"#!/bin/sh\necho 'stub {t} ran' >&2\nexit 99\n")
        exe.chmod(0o755)
    return b


def _verbatim(path: Path) -> str:
    """The file's text with no newline translation (`\r` stays `\r`)."""
    with open(path, newline="") as fh:
        return fh.read()


def _file(path: Path, text: str = "x\n") -> Path:
    path.write_text(text)
    return path


class FakeRun:
    """`subprocess.run` as a MEME binary answers it, without a process.

    Honours the call's own keywords the way the real function does: a file
    object as `stdout` receives the output, `capture_output`/`PIPE` return it,
    anything else returns None, and `check=True` raises on a non-zero exit.
    `oc_files` are written into the `--oc`/`-oc` directory before returning,
    whatever the exit status, as a binary that fails part-way does.
    """

    def __init__(self, returncode=0, stdout="", stderr="", oc_files=None):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.oc_files = dict(oc_files or {})
        self.calls: list[list[str]] = []

    def __call__(self, cmd, **kw):
        argv = [str(a) for a in cmd]
        self.calls.append(argv)
        for flag in ("--oc", "-oc"):
            if flag in argv:
                oc = Path(argv[argv.index(flag) + 1])
                oc.mkdir(parents=True, exist_ok=True)
                for name, text in self.oc_files.items():
                    (oc / name).write_text(text)
        # Text only when the call asks for it, as subprocess.run decides;
        # otherwise the binary's output comes back as bytes.
        as_text = any(
            kw.get(k) for k in ("text", "universal_newlines", "encoding", "errors")
        )
        stdout, stderr = (
            (self.stdout, self.stderr)
            if as_text
            else (self.stdout.encode(), self.stderr.encode())
        )
        sink = kw.get("stdout")
        if hasattr(sink, "write"):
            sink.write(stdout)
            out = None
        elif kw.get("capture_output") or sink is subprocess.PIPE:
            out = stdout
        else:
            out = None
        piped = kw.get("capture_output") or kw.get("stderr") is subprocess.PIPE
        err = stderr if piped else None
        if kw.get("check") and self.returncode:
            raise subprocess.CalledProcessError(self.returncode, argv, out, err)
        return subprocess.CompletedProcess(argv, self.returncode, out, err)


def _no_popen(*a, **kw):
    raise AssertionError(f"unexpected subprocess.Popen{a!r}")


@contextmanager
def _patched(fake_run, fake_popen=_no_popen):
    with (
        mock.patch("subprocess.run", fake_run),
        mock.patch("subprocess.Popen", fake_popen),
    ):
        yield


# --------------------------------------------------------------------------
# tools: find_tool / verify_tools / require_tools / meme_bin_dir
# --------------------------------------------------------------------------


@FUZZ
@given(name=st.text(max_size=12))
def test_find_tool_returns_an_executable_or_raises_its_own_error(name):
    """Any name: a path to an executable file, or MemeToolNotFound naming it."""
    with (
        _workdir() as root,
        mock.patch("memewrap.tools.shutil.which", return_value=None),
    ):
        b = _bindir(root)
        try:
            p = find_tool(name, b)
        except MemeToolNotFound as e:
            assert repr(name) in str(e)
            assert str(b) in str(e)
        else:
            assert p.is_file() and os.access(p, os.X_OK)
        # Positive control: a real tool name in that directory resolves.
        assert find_tool("fimo", b) == b / "fimo"


@FUZZ
@given(present=st.sets(tool_names), wanted=st.lists(tool_names, max_size=6))
def test_verify_and_require_tools_agree_on_what_is_missing(present, wanted):
    wanted = tuple(wanted)
    with (
        _workdir() as root,
        mock.patch("memewrap.tools.shutil.which", return_value=None),
    ):
        b = root / "bin"
        b.mkdir()
        for t in present:
            _file(b / t, "#!/bin/sh\nexit 99\n").chmod(0o755)
        found = verify_tools(wanted, b)
        assert list(found) == list(dict.fromkeys(wanted))
        assert all((p is None) == (n not in present) for n, p in found.items())
        missing = [n for n in found if n not in present]
        if missing:
            with pytest.raises(MemeToolNotFound) as e:
                require_tools(wanted, b)
            assert str(e.value) == (
                f"missing MEME-suite tools: {missing} (searched {b} then PATH)"
            )
        else:
            assert require_tools(wanted, b) == {n: b / n for n in found}


@FUZZ
# os.environ holds no NUL and no lone surrogate, so no MEME_BIN value does.
@given(
    arg=st.one_of(st.none(), st.text(max_size=10)),
    env=st.text(
        st.characters(exclude_characters="\x00", exclude_categories=("Cs",)),
        max_size=10,
    ),
)
def test_meme_bin_dir_prefers_the_argument_then_the_environment(arg, env):
    with mock.patch.dict(os.environ, {"MEME_BIN": env}):
        d = meme_bin_dir(arg)
    if arg:  # "" is unset, like an empty MEME_BIN
        assert d == Path(os.path.expanduser(arg))
    elif env:
        assert d == Path(os.path.expanduser(env))
    else:
        assert d is None


# --------------------------------------------------------------------------
# motifdb: verify_meme_db / MotifDb.require
# --------------------------------------------------------------------------


@FUZZ
@given(
    body=st.lists(
        st.one_of(
            st.text(max_size=20),
            st.builds(lambda n: f"MOTIF {n}", names),
            st.just("MEME version 5"),
        ),
        max_size=8,
    ),
    junk=st.binary(max_size=8),
    expect_min=st.integers(0, 5),
)
def test_verify_meme_db_never_raises_and_require_matches_ok(body, junk, expect_min):
    with _workdir() as root:
        p = root / "db.meme"
        p.write_bytes("\n".join(body).encode("utf-8", "surrogatepass") + junk)
        db = verify_meme_db(p)
        assert db.exists is True and db.path == p
        assert db.n_motifs >= 0
        try:
            db.require(1)
        except ValueError:
            assert not db.ok
        else:
            assert db.ok
        if db.ok and db.n_motifs >= expect_min:
            assert db.require(expect_min) is db
        # Positive control: an absent file is reported, not raised.
        gone = verify_meme_db(root / "absent.meme")
        assert gone.exists is False and not gone.ok
        with pytest.raises(FileNotFoundError):
            gone.require()


# --------------------------------------------------------------------------
# streme
# --------------------------------------------------------------------------


@FUZZ
@given(
    minw=st.integers(-2, 20),
    maxw=st.integers(-2, 30),
    nmotifs=st.one_of(st.none(), st.integers(-2, 20)),
    thresh=st.one_of(st.none(), st.floats(1e-9, 1.0)),
    returncode=returncodes,
    writes=st.booleans(),
    stale=st.booleans(),
)
def test_run_streme_returns_this_runs_output_or_raises_and_leaves_none(
    minw, maxw, nmotifs, thresh, returncode, writes, stale
):
    with _workdir() as root:
        b = _bindir(root)
        p, c = _file(root / "p.fa", ">a\nACGT\n"), _file(root / "c.fa", ">b\nACGT\n")
        out = root / "o"
        out.mkdir()
        if stale:
            _file(out / "streme.txt", "EARLIER RUN\n")
        fake = FakeRun(
            returncode, oc_files={"streme.txt": "MEME version 5\n"} if writes else {}
        )
        bad_args = (
            (nmotifs is not None and thresh is not None)
            or (nmotifs is not None and nmotifs <= 0)
            or minw < 3
            or maxw < minw
        )
        with _patched(fake):
            if bad_args:
                with pytest.raises(ValueError):
                    run_streme(
                        p,
                        c,
                        out,
                        minw=minw,
                        maxw=maxw,
                        nmotifs=nmotifs,
                        thresh=thresh,
                        meme_bin=b,
                    )
                assert fake.calls == []
                return
            try:
                got = run_streme(
                    p,
                    c,
                    out,
                    minw=minw,
                    maxw=maxw,
                    nmotifs=nmotifs,
                    thresh=thresh,
                    meme_bin=b,
                )
            except StremeError:
                assert returncode != 0 or not writes
                assert not (out / "streme.txt").exists()
            else:
                assert returncode == 0 and writes
                assert got == out / "streme.txt"
                assert got.read_text() == "MEME version 5\n"
        argv = fake.calls[0]
        assert argv[argv.index("--minw") + 1] == str(minw)
        assert argv[argv.index("--maxw") + 1] == str(maxw)


# --------------------------------------------------------------------------
# tomtom
# --------------------------------------------------------------------------

TOMTOM_COLUMNS = [
    "Query_ID",
    "Target_ID",
    "Optimal_offset",
    "p-value",
    "E-value",
    "q-value",
    "Overlap",
    "Query_consensus",
    "Target_consensus",
    "Orientation",
]
TOMTOM_TRAILER = (
    "\n# Tomtom (Motif Comparison Tool): Version 5.5.9\n"
    "# The format of this file is described at https://meme-suite.org/meme/doc/tomtom-output-format.html.\n"
    "# tomtom -no-ssc -oc o -thresh 1.0 q.meme t.meme\n"
)

tomtom_rows = st.lists(
    st.tuples(names, names, st.floats(0, 1), st.integers(1, 20)),
    max_size=8,
)


def _tomtom_tsv(rows) -> str:
    lines = ["\t".join(TOMTOM_COLUMNS)]
    for q, t, qv, overlap in rows:
        lines.append(f"{q}\t{t}\t0\t{qv!r}\t{qv!r}\t{qv!r}\t{overlap}\tACGT\tACGT\t+")
    return "\n".join(lines) + "\n" + TOMTOM_TRAILER


@FUZZ
@given(rows=tomtom_rows)
def test_read_tomtom_returns_every_row_with_its_ids_and_qvalues(rows):
    with _workdir() as root:
        tsv = _file(root / "tomtom.tsv", _tomtom_tsv(rows))
        df = read_tomtom(tsv)
    assert list(df.columns) == TOMTOM_COLUMNS
    assert [str(x) for x in df["Query_ID"]] == [q for q, *_ in rows]
    assert [str(x) for x in df["Target_ID"]] == [t for _, t, *_ in rows]
    assert list(df["q-value"]) == [qv for _, _, qv, _ in rows]
    assert list(df["Overlap"]) == [o for *_, o in rows]


@FUZZ
@given(rows=tomtom_rows, q_thresh=st.floats(0.001, 1.0))
def test_match_count_counts_distinct_query_motifs_below_the_threshold(rows, q_thresh):
    expected = len({q for q, _, qv, _ in rows if qv < q_thresh})
    with _workdir() as root:
        b = _bindir(root)
        (root / "q").mkdir()
        q, t = _file(root / "q" / "streme.txt"), _file(root / "t.meme")
        fake = FakeRun(0, oc_files={"tomtom.tsv": _tomtom_tsv(rows)})
        with _patched(fake):
            got = match_count(q, t, q_thresh=q_thresh, meme_bin=b)
    assert type(got) is int
    assert got == expected


@FUZZ
@given(returncode=returncodes, writes=st.booleans(), stale=st.booleans())
def test_run_tomtom_returns_this_runs_table_or_raises_and_leaves_none(
    returncode, writes, stale
):
    with _workdir() as root:
        b = _bindir(root)
        q, t = _file(root / "q.meme"), _file(root / "t.meme")
        out = root / "o"
        out.mkdir()
        if stale:
            _file(out / "tomtom.tsv", "EARLIER RUN\n")
        # A failing TOMTOM leaves -oc as it found it (tomtom.py); a zero exit
        # may or may not have written the table.
        files = {"tomtom.tsv": _tomtom_tsv([])} if writes and returncode == 0 else {}
        with _patched(FakeRun(returncode, oc_files=files)):
            try:
                got = run_tomtom(q, [t], out, meme_bin=b)
            except TomtomError:
                assert returncode != 0 or not writes
                assert not (out / "tomtom.tsv").exists()
            else:
                assert got == out / "tomtom.tsv"
                assert got.read_text() == _tomtom_tsv([])


# --------------------------------------------------------------------------
# fimo: split_fasta / merge_fimo_tsvs / run_fimo / run_fimo_parallel /
# build_feature_matrix
# --------------------------------------------------------------------------

FIMO_HEADER = (
    "motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\t"
    "p-value\tq-value\tmatched_sequence\n"
)

fasta_records = st.lists(
    st.tuples(
        st.text(
            st.characters(exclude_characters="\r\n", exclude_categories=("Cs",)),
            max_size=10,
        ),
        dna,
    ),
    min_size=1,
    max_size=12,
)


def _fasta_text(records, width) -> str:
    out = []
    for h, s in records:
        out.append(f">{h}\n")
        out.extend(s[i : i + width] + "\n" for i in range(0, len(s), width))
    return "".join(out)


def _names_in(fasta: Path) -> set[str]:
    lines = fasta.read_text().splitlines(keepends=True)
    return {ln[1:].rstrip("\n") for ln in lines if ln.startswith(">")}


@FUZZ
@given(records=fasta_records, n_chunks=st.integers(1, 15), width=st.integers(1, 12))
def test_split_fasta_deals_every_record_into_nonempty_chunks(records, n_chunks, width):
    with _workdir() as root:
        fa = _file(root / "in.fa", _fasta_text(records, width))
        paths = split_fasta(fa, root / "chunks", n_chunks)
        chunks = [_verbatim(p) for p in paths]
    assert len(paths) == min(n_chunks, len(records))
    # Round-robin: record k lands in chunk k % n, in input order, one line of
    # sequence per record; so no chunk is empty.
    for i, chunk in enumerate(chunks):
        assert chunk == "".join(f">{h}\n{s}\n" for h, s in records[i::n_chunks])


@FUZZ
@given(
    parts=st.lists(
        st.lists(
            st.text(
                st.characters(exclude_characters="\r\n", exclude_categories=("Cs",)),
                min_size=1,
                max_size=10,
            ).filter(lambda s: not s.startswith(("motif_id", "#"))),
            max_size=4,
        ),
        min_size=1,
        max_size=5,
    )
)
def test_merge_fimo_tsvs_keeps_one_header_and_every_row(parts):
    with _workdir() as root:
        paths = []
        for i, rows in enumerate(parts):
            text = FIMO_HEADER + "".join(r + "\n" for r in rows) if rows else ""
            paths.append(_file(root / f"fimo_{i}.txt", text))
        merged = merge_fimo_tsvs(paths, root / "merged.tsv").read_text()
    all_rows = [r + "\n" for rows in parts for r in rows]
    expected = (FIMO_HEADER if any(parts) else "") + "".join(all_rows)
    assert merged == expected


fimo_hits = st.lists(st.tuples(names, names, finite), max_size=15)


def _fimo_table(hits) -> str:
    rows = [f"{m}\t\t{g}\t1\t8\t+\t{s!r}\t1e-05\t\tACGTACGT\n" for g, m, s in hits]
    return FIMO_HEADER + "".join(rows) if rows else ""


def _expected_matrix(hits, gene_ids, motif_ids):
    X = np.zeros((len(gene_ids), len(motif_ids)))
    for i, g in enumerate(gene_ids):
        for j, m in enumerate(motif_ids):
            scores = [s for gg, mm, s in hits if gg == g and mm == m]
            if scores:
                X[i, j] = max(scores)
    return X


@FUZZ
@given(
    hits=fimo_hits,
    extra_genes=st.lists(names, max_size=3),
    extra_motifs=st.lists(names, max_size=3),
    data=st.data(),
)
def test_build_feature_matrix_is_the_max_score_per_named_gene_and_motif(
    hits, extra_genes, extra_motifs, data
):
    genes = list(dict.fromkeys([g for g, _, _ in hits] + extra_genes))
    motifs = list(dict.fromkeys([m for _, m, _ in hits] + extra_motifs))
    gene_ids = data.draw(st.permutations(genes))
    motif_ids = data.draw(st.permutations(motifs))
    with _workdir() as root:
        tsv = _file(root / "fimo.tsv", _fimo_table(hits))
        X = build_feature_matrix(tsv, gene_ids, motif_ids)
    assert X.shape == (len(gene_ids), len(motif_ids))
    np.testing.assert_array_equal(X, _expected_matrix(hits, gene_ids, motif_ids))


@FUZZ
@given(
    text=st.booleans(),
    returncode=returncodes,
    stdout=st.one_of(st.just(""), st.builds(_fimo_table, fimo_hits)),
    writes=st.booleans(),
    stale=st.booleans(),
)
def test_run_fimo_returns_this_runs_table_or_raises_and_leaves_none(
    text, returncode, stdout, writes, stale
):
    oc_table = "# comment only\n" if not stdout else stdout + "\n# FIMO provenance\n"
    with _workdir() as root:
        b = _bindir(root)
        fa, m = _file(root / "in.fa", ">a\nACGT\n"), _file(root / "m.meme")
        out = root / "res" / "hits.tsv"
        out.parent.mkdir()
        if stale:
            _file(out, "EARLIER RUN\n")
        fake = FakeRun(
            returncode, stdout=stdout, oc_files={"fimo.tsv": oc_table} if writes else {}
        )
        with _patched(fake):
            try:
                got = run_fimo(fa, m, out, text=text, meme_bin=b)
            except FimoError:
                assert returncode != 0 or (not text and not writes)
                assert not out.exists()
            else:
                assert returncode == 0
                assert got == out
                assert _verbatim(got) == stdout
        assert not list(out.parent.glob(".*.part"))


class FakePopen:
    """`subprocess.Popen` for run_fimo_parallel: one FIMO --text per chunk.

    Writes the hits whose sequence is in that chunk to the stdout file, as
    FIMO would: a header only when there is at least one row.
    """

    def __init__(self, hits):
        self.hits = hits
        self.argvs: list[list[str]] = []

    def __call__(self, cmd, stdout=None, stderr=None, text=None):
        argv = [str(a) for a in cmd]
        self.argvs.append(argv)
        names_in_chunk = _names_in(Path(argv[-1]))
        stdout.write(_fimo_table([h for h in self.hits if h[0] in names_in_chunk]))
        stdout.flush()
        proc = mock.Mock()
        proc.returncode = 0
        proc.communicate.return_value = (None, "")
        return proc


@FUZZ
@given(
    genes=st.lists(
        st.from_regex(r"[A-Za-z0-9_.]{1,6}", fullmatch=True),
        min_size=1,
        max_size=8,
        unique=True,
    ),
    motifs=st.lists(names, min_size=1, max_size=3, unique=True),
    n_chunks=st.integers(1, 6),
    data=st.data(),
)
def test_run_fimo_parallel_merges_every_chunks_hits_under_one_header(
    genes, motifs, n_chunks, data
):
    hits = data.draw(
        st.lists(
            st.tuples(st.sampled_from(genes), st.sampled_from(motifs), finite),
            max_size=12,
        )
    )
    with _workdir() as root:
        b = _bindir(root)
        fa = _file(root / "in.fa", "".join(f">{g}\nACGTACGT\n" for g in genes))
        m = _file(root / "m.meme")
        fake = FakePopen(hits)
        with _patched(FakeRun(99), fake), pytest.warns(UserWarning, match="q-value"):
            merged = run_fimo_parallel(fa, m, root / "o", n_chunks=n_chunks, meme_bin=b)
        assert len(fake.argvs) == min(n_chunks, len(genes))
        body = merged.read_text()
        X = build_feature_matrix(merged, genes, motifs)
    if hits:
        assert body.startswith(FIMO_HEADER)
        assert body.count("motif_id\t") == 1
        assert body.count("\n") == 1 + len(hits)
    else:
        assert body == ""
    np.testing.assert_array_equal(X, _expected_matrix(hits, genes, motifs))


# --------------------------------------------------------------------------
# sea / ame
# --------------------------------------------------------------------------


def _enrichment_tsv(columns, rows, trailer) -> str:
    lines = ["\t".join(columns)]
    lines += ["\t".join(r) for r in rows]
    return "\n".join(lines) + "\n\n" + trailer


def _sea_rows(ids, data):
    rows = []
    for rank, (db, mid) in enumerate(ids, start=1):
        tp, fp = data.draw(st.integers(0, 500)), data.draw(st.integers(0, 500))
        p = data.draw(st.floats(1e-300, 1.0))
        rows.append(
            [
                str(rank),
                db,
                mid,
                "alt",
                "ACGT",
                str(tp),
                "1.5",
                str(fp),
                "0.5",
                "3.0",
                "7.1",
                repr(p),
                "-1.0",
                repr(p),
                "-1.0",
                repr(p),
                "-1.0",
            ]
        )
    return rows


@FUZZ
@given(ids=st.lists(st.tuples(names, names), max_size=6), data=st.data())
def test_read_sea_returns_every_row_typed_with_its_ids_intact(ids, data):
    rows = _sea_rows(ids, data)
    with _workdir() as root:
        tsv = _file(
            root / "sea.tsv",
            _enrichment_tsv(
                list(SEA_DTYPES),
                rows,
                "# SEA (Simple Enrichment Analysis): Version 5.5.9\n",
            ),
        )
        df = read_sea(tsv)
    assert {c: str(df[c].dtype) for c in SEA_DTYPES} == SEA_DTYPES
    assert list(df["DB"]) == [db for db, _ in ids]
    assert list(df["ID"]) == [mid for _, mid in ids]
    assert list(df["TP"]) == [int(r[5]) for r in rows]
    assert list(df["QVALUE"]) == [float(r[15]) for r in rows]


@FUZZ
@given(ids=st.lists(st.tuples(names, names), max_size=6), data=st.data())
def test_read_ame_returns_every_row_typed_with_its_ids_intact(ids, data):
    rows = []
    for rank, (db, mid) in enumerate(ids, start=1):
        p = data.draw(st.floats(1e-300, 1.0))
        tests = data.draw(st.integers(1, 500))
        rows.append(
            [str(rank), db, mid, "alt", "ACGT", repr(p), repr(p), repr(p), str(tests)]
        )
    with _workdir() as root:
        tsv = _file(
            root / "ame.tsv",
            _enrichment_tsv(
                list(AME_DTYPES),
                rows,
                "# AME (Analysis of Motif Enrichment): Version 5.5.9\n",
            ),
        )
        df = read_ame(tsv)
    assert {c: str(df[c].dtype) for c in AME_DTYPES} == AME_DTYPES
    assert list(df["motif_DB"]) == [db for db, _ in ids]
    assert list(df["motif_ID"]) == [mid for _, mid in ids]
    assert list(df["tests"]) == [int(r[8]) for r in rows]
    assert list(df["p-value"]) == [float(r[5]) for r in rows]


@FUZZ
@given(
    thresh=st.one_of(st.none(), st.floats(-1.0, 20.0, allow_nan=False)),
    threshold_on=st.sampled_from(["evalue", "qvalue", "pvalue", "EVALUE", ""]),
    text=st.booleans(),
    returncode=returncodes,
    stdout=stdouts,
    oc_table=st.one_of(st.none(), oc_tables("RANK\t")),
    stale=st.booleans(),
)
def test_run_sea_returns_a_table_or_raises_and_leaves_none(
    thresh, threshold_on, text, returncode, stdout, oc_table, stale
):
    with _workdir() as root:
        b = _bindir(root)
        p, m = _file(root / "p.fa", ">a\nACGT\n"), _file(root / "m.meme")
        out = root / "o"
        out.mkdir()
        if stale:
            _file(out / "sea.tsv", "RANK\tEARLIER RUN\n")
        files = {"sea.tsv": oc_table} if oc_table is not None else {}
        fake = FakeRun(returncode, stdout=stdout, oc_files=files)
        bad_args = threshold_on not in ("evalue", "qvalue", "pvalue") or (
            thresh is not None
            and (thresh <= 0 or (threshold_on != "evalue" and thresh > 1))
        )
        with _patched(fake):
            if bad_args:
                with pytest.raises(ValueError):
                    run_sea(
                        p,
                        m,
                        out,
                        thresh=thresh,
                        threshold_on=threshold_on,
                        text=text,
                        meme_bin=b,
                    )
                assert fake.calls == []
                return
            try:
                got = run_sea(
                    p,
                    m,
                    out,
                    thresh=thresh,
                    threshold_on=threshold_on,
                    text=text,
                    meme_bin=b,
                )
            except SeaError:
                left = out / "sea.tsv"
                if returncode == 0:
                    assert not left.exists()
                # A failed `--oc` run may leave the binary's own table; an
                # earlier run's never survives.
                assert not left.exists() or (not text and _verbatim(left) == oc_table)
            else:
                assert returncode == 0
                assert got == out / "sea.tsv"
                assert _verbatim(got) == (stdout if text else oc_table)
                assert got.read_text().startswith("RANK\t")


@FUZZ
@given(
    control=st.sampled_from(["file", "shuffle", "none"]),
    text=st.booleans(),
    returncode=returncodes,
    stdout=stdouts,
    oc_table=st.one_of(st.none(), oc_tables("rank\t")),
    stale=st.booleans(),
)
def test_run_ame_returns_a_table_or_raises_and_leaves_none(
    control, text, returncode, stdout, oc_table, stale
):
    with _workdir() as root:
        b = _bindir(root)
        s, m = _file(root / "s.fa", ">a\nACGT\n"), _file(root / "m.meme")
        ctl = {
            "file": _file(root / "c.fa", ">b\nACGT\n"),
            "shuffle": AME_SHUFFLE,
            "none": None,
        }[control]
        out = root / "o"
        out.mkdir()
        if stale:
            _file(out / "ame.tsv", "rank\tEARLIER RUN\n")
        files = {"ame.tsv": oc_table} if oc_table is not None else {}
        fake = FakeRun(returncode, stdout=stdout, oc_files=files)
        with _patched(fake):
            try:
                got = run_ame(s, m, out, control=ctl, text=text, meme_bin=b)
            except AmeError:
                left = out / "ame.tsv"
                if returncode == 0:
                    assert not left.exists()
                # A failed `--oc` run may leave the binary's own table; an
                # earlier run's never survives.
                assert not left.exists() or (not text and _verbatim(left) == oc_table)
            else:
                assert returncode == 0
                assert got == out / "ame.tsv"
                assert _verbatim(got) == (stdout if text else oc_table)
                assert got.read_text().startswith("rank\t")
        argv = fake.calls[0]
        assert ("--control" in argv) == (ctl is not None)
