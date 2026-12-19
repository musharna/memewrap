"""Guards for MEME-database validation.

The case this is really for: a JASPAR download that 404s, or returns an HTML
error page, and lands on disk looking like a file. `verify_meme_db` is what
stands between that and a scan that finds nothing and reads as a result.
"""

from __future__ import annotations

import os
import random
import shutil
import threading
from pathlib import Path

import pytest

from memewrap import MotifDb, verify_meme_db

VALID = (
    "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
    "Background letter frequencies\nA 0.25 C 0.25 G 0.25 T 0.25\n\n"
    "MOTIF M1 first\n"
    "letter-probability matrix: alength= 4 w= 2 nsites= 20 E= 1e-10\n"
    "0.9 0.1 0.0 0.0\n0.0 0.0 0.9 0.1\n\n"
    "MOTIF M2 second\n"
    "letter-probability matrix: alength= 4 w= 2 nsites= 20 E= 1e-10\n"
    "0.1 0.9 0.0 0.0\n0.0 0.0 0.1 0.9\n"
)


def test_a_valid_database_is_counted(tmp_path):
    p = tmp_path / "db.meme"
    p.write_text(VALID)
    db = verify_meme_db(p)
    # The whole record, `path` included: a check of the counts alone passed a
    # result whose path had been dropped to None.
    assert db == MotifDb(path=p, n_motifs=2, meme_version="4", exists=True)
    assert db.ok is True


def test_a_missing_file_is_not_ok(tmp_path):
    p = tmp_path / "absent.meme"
    db = verify_meme_db(p)
    assert db == MotifDb(path=p, n_motifs=0, meme_version=None, exists=False)
    # `is`, because `not db.exists` holds for None as well as for False.
    assert db.exists is False and db.ok is False
    with pytest.raises(FileNotFoundError) as e:
        db.require()
    assert str(e.value) == f"motif database does not exist: {p}"
    # Positive control: the same path, once the file is there.
    p.write_text(VALID)
    db = verify_meme_db(p)
    assert db == MotifDb(path=p, n_motifs=2, meme_version="4", exists=True)
    assert db.require() is db


def test_bytes_that_do_not_decode_are_replaced_not_raised(tmp_path):
    """`verify_meme_db` promises not to raise, and a database is not always UTF-8.

    Two alt names here carry bytes that a strict read rejects: `café` saved as
    Latin-1 (0xE9), and 0x90, which cp1252 leaves undefined as well, so the
    precondition holds under a UTF-8 or a Windows-1252 locale (under Latin-1,
    which decodes every byte, it fails: there is nothing to replace). With
    `errors="replace"` each byte that fails becomes U+FFFD, inside an alt name
    that neither the header pattern nor the MOTIF pattern reads, so the record
    is exactly the clean file's. Outside `-X dev`, Python looks the handler up,
    by exact name, only when a byte fails to decode, so a clean file cannot
    tell `"replace"` from `None`, `"REPLACE"` or a typo.
    """
    clean = tmp_path / "clean.meme"
    clean.write_text(VALID)
    dirty = tmp_path / "latin1.meme"
    dirty.write_bytes(
        VALID.replace("first", "caf\xe9").replace("second", "x\x90y").encode("latin-1")
    )
    with pytest.raises(UnicodeDecodeError):  # precondition: a strict read fails
        dirty.read_text()

    assert verify_meme_db(clean) == MotifDb(
        path=clean, n_motifs=2, meme_version="4", exists=True
    )
    assert verify_meme_db(dirty) == MotifDb(
        path=dirty, n_motifs=2, meme_version="4", exists=True
    )


def test_an_HTML_error_page_is_rejected(tmp_path):
    """The shape of a failed JASPAR download."""
    p = tmp_path / "db.meme"
    p.write_text("<html><head><title>404 Not Found</title></head></html>")
    db = verify_meme_db(p)
    assert not db.ok
    with pytest.raises(ValueError, match="not a MEME-format"):
        db.require()


def test_a_file_with_MOTIF_lines_but_no_MEME_HEADER_is_rejected(tmp_path):
    """The source counted `^MOTIF\\s` alone, so any file mentioning motifs at the
    start of a line -- a TOMTOM report, a notes file -- validated as a database.
    """
    p = tmp_path / "notes.txt"
    p.write_text("MOTIF M1 something\nMOTIF M2 another\n")
    db = verify_meme_db(p)
    assert db.n_motifs == 2, "precondition: the source's count is satisfied"
    assert not db.ok, "a file with no MEME version header is not a database"


def test_a_TRUNCATED_database_passes_ok_but_fails_expect_min(tmp_path):
    """`ok` cannot express 'I expected JASPAR plants CORE'. A truncated download
    parses cleanly, finds fewer hits, and looks like a biological result."""
    p = tmp_path / "db.meme"
    p.write_text(VALID)
    db = verify_meme_db(p)
    assert db.ok
    db.require(expect_min=2)  # positive control: the real count is accepted
    with pytest.raises(ValueError, match="expected at least 500"):
        db.require(expect_min=500)


def test_require_returns_self_so_it_can_be_chained(tmp_path):
    p = tmp_path / "db.meme"
    p.write_text(VALID)
    assert verify_meme_db(p).require().n_motifs == 2


# --- A header or MOTIF line is one line --------------------------------------
#
# Both patterns joined their keyword to the next token with `\s+`, which also
# matches a newline. So a bare `MEME version` line took the first word of the
# NEXT line as its version (`'ALPHABET='`), and a bare `MOTIF` line, which has no
# identifier and so is not a motif, was counted by borrowing the next line's
# first character. CRLF files were no different: `\s+` eats `\r\n` too.


@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_a_bare_MEME_version_line_has_no_version(tmp_path, eol):
    p = tmp_path / "bare_version.meme"
    p.write_bytes(
        eol.join(["MEME version", "", "ALPHABET= ACGT", "", "MOTIF M1 x", ""]).encode()
    )
    db = verify_meme_db(p)
    assert db == MotifDb(path=p, n_motifs=1, meme_version=None, exists=True)
    assert db.ok is False
    with pytest.raises(ValueError, match="no 'MEME version' header"):
        db.require()
    # Positive control: the same file with its version number is a database.
    p.write_bytes(
        eol.join(
            ["MEME version 4", "", "ALPHABET= ACGT", "", "MOTIF M1 x", ""]
        ).encode()
    )
    assert verify_meme_db(p) == MotifDb(
        path=p, n_motifs=1, meme_version="4", exists=True
    )


@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_a_bare_MOTIF_line_is_not_counted(tmp_path, eol):
    p = tmp_path / "bare_motif.meme"
    lines = [
        "MEME version 4",
        "",
        "MOTIF",  # no identifier: not a motif
        "letter-probability matrix: alength= 4 w= 1",
        "0.25 0.25 0.25 0.25",
        "MOTIF ",  # trailing blank only: still no identifier
        "",
        "MOTIF M2 second",  # positive control: a real motif line, counted
        "letter-probability matrix: alength= 4 w= 1",
        "0.25 0.25 0.25 0.25",
        "",
    ]
    p.write_bytes(eol.join(lines).encode())
    assert verify_meme_db(p) == MotifDb(
        path=p, n_motifs=1, meme_version="4", exists=True
    )


def test_a_tab_still_separates_the_keyword_from_its_value(tmp_path):
    """Positive control for the fix: horizontal whitespace other than a space
    is still a separator. Only a line break stops being one."""
    p = tmp_path / "tabs.meme"
    p.write_text("MEME version\t5.5.4\n\nMOTIF\tM1\tfirst\nMOTIF  \t M2\n")
    assert verify_meme_db(p) == MotifDb(
        path=p, n_motifs=2, meme_version="5.5.4", exists=True
    )


# --- The file vanishing mid-check --------------------------------------------
#
# `verify_meme_db` asked `is_file()` and then opened the path: check-then-act. A
# file removed (or replaced by a directory) between the two raised from
# `read_text`, breaking "Does not raise" for exactly the case the record has a
# field for. The patch below runs the real `os.path.isfile` (the check
# `verify_meme_db` makes) and then performs the change, which is the
# interleaving a concurrent cleanup or re-download makes. It returns the list of
# paths it fired on, so a test sees the injection happen rather than trusting it.


def _change_after_is_file(monkeypatch, target, change):
    real_isfile = os.path.isfile
    fired = []

    def isfile(path):
        answer = real_isfile(path)
        if Path(path) == target:
            fired.append(path)
            change(target)
        return answer

    monkeypatch.setattr(os.path, "isfile", isfile)
    return fired


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda p: p.unlink(), id="removed"),
        pytest.param(lambda p: (p.unlink(), p.mkdir()), id="replaced-by-a-directory"),
        pytest.param(
            lambda p: (shutil.rmtree(p.parent), p.parent.write_text("x")),
            id="parent-replaced-by-a-file",
        ),
    ],
)
def test_a_file_that_vanishes_after_the_check_is_reported_missing(
    tmp_path, monkeypatch, change
):
    p = tmp_path / "sub" / "db.meme"
    p.parent.mkdir()
    p.write_text(VALID)
    fired = _change_after_is_file(monkeypatch, p, change)
    db = verify_meme_db(p)
    assert fired, "the race was never injected: verify_meme_db skipped the check"
    assert db == MotifDb(path=p, n_motifs=0, meme_version=None, exists=False)
    with pytest.raises(FileNotFoundError):
        db.require()


def test_a_file_that_stays_put_is_read_through_the_same_patch(tmp_path, monkeypatch):
    """Positive control: the patch itself does not make a file look missing."""
    p = tmp_path / "db.meme"
    p.write_text(VALID)
    fired = _change_after_is_file(monkeypatch, p, lambda _p: None)
    assert verify_meme_db(p) == MotifDb(
        path=p, n_motifs=2, meme_version="4", exists=True
    )
    assert fired, "the patch never ran, so this control checked nothing"


def test_an_unreadable_file_still_raises_rather_than_reading_as_missing(
    tmp_path, monkeypatch
):
    """The race fix catches "the path no longer names a file" and nothing wider.
    A PermissionError is not a missing file, and `require`'s "does not exist"
    would be a lie about it, so it still propagates (see the PR's owner-decision
    note). Root reads everything, so the refusal is injected at `read_text`."""
    p = tmp_path / "db.meme"
    p.write_text(VALID)
    real_read_text = Path.read_text

    def read_text(self, *a, **kw):
        if self == p:
            raise PermissionError(13, "Permission denied", str(self))
        return real_read_text(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", read_text)
    with pytest.raises(PermissionError):
        verify_meme_db(p)
    other = tmp_path / "other.meme"  # positive control: other paths still read
    other.write_text(VALID)
    assert verify_meme_db(other).ok is True


# --- Invariants, table-driven ------------------------------------------------
#
# hypothesis is not a dev dependency, so the invariants run over seeded tables.
# Each seed builds a file from fragments chosen to sit on the patterns' edges:
# the keyword with and without a value, near-miss keywords, every kind of
# separator (none, space, tab, other Unicode whitespace) and every line ending.


def _oracle(text: str) -> tuple[int, str | None]:
    """The record's counts, worked out a line at a time with no regex."""

    def value_after(line: str, keyword: str) -> str | None:
        if not line.startswith(keyword):
            return None
        rest = line[len(keyword) :]
        if not rest or not rest[0].isspace() or rest[0] in "\r\n":
            return None
        return rest.split()[0] if rest.split() else None

    lines = text.split("\n")
    n = sum(value_after(line, "MOTIF") is not None for line in lines)
    versions = [v for v in (value_after(line, "MEME version") for line in lines) if v]
    return n, (versions[0] if versions else None)


_KEYWORDS = ["MOTIF", "MEME version", "motif", " MOTIF", "MOTIFS", "XMOTIF", "MEME"]
_SEPARATORS = ["", " ", "\t", " \t ", "\x0b", "\x0c", "\xa0", "\u2003"]
_VALUES = ["", "M1", "M1 alt", "4", "5.5.9 (Release date: x)", "café", "  "]
_FILLER = ["", "letter-probability matrix: alength= 4 w= 1", "0.25 0.25 0.25 0.25"]
_EOLS = ["\n", "\r\n", "\r"]


def _random_lines(seed: int) -> list[str]:
    rng = random.Random(seed)
    lines = []
    for _ in range(rng.randrange(0, 14)):
        if rng.random() < 0.3:
            lines.append(rng.choice(_FILLER))
        else:
            lines.append(
                rng.choice(_KEYWORDS) + rng.choice(_SEPARATORS) + rng.choice(_VALUES)
            )
    return lines


@pytest.mark.parametrize("seed", range(300))
def test_the_record_matches_a_line_by_line_reading(tmp_path, seed):
    lines = _random_lines(seed)
    eol = _EOLS[seed % len(_EOLS)]
    p = tmp_path / "db.meme"
    p.write_bytes(eol.join(lines).encode("utf-8"))
    # The oracle reads what Python's text layer hands the parser, so it is the
    # parsing that is checked against it, under whatever locale the suite runs.
    n, version = _oracle(p.read_text(errors="replace"))
    db = verify_meme_db(p)
    assert db == MotifDb(path=p, n_motifs=n, meme_version=version, exists=True)
    assert db.ok is (n >= 1 and version is not None)


def test_the_oracle_is_not_trivially_agreeing():
    """Control on the oracle above: across the seeds it must see motifs and
    versions and their absence, or 300 passes would prove nothing."""
    seen = {
        (n >= 1, v is not None)
        for n, v in map(_oracle, map("\n".join, map(_random_lines, range(300))))
    }
    assert seen == {(False, False), (False, True), (True, False), (True, True)}


@pytest.mark.parametrize("seed", range(60))
def test_the_line_ending_does_not_change_the_record(tmp_path, seed):
    lines = _random_lines(seed)
    records = set()
    for i, eol in enumerate(_EOLS):
        p = tmp_path / f"{i}.meme"
        p.write_bytes(eol.join(lines).encode("utf-8"))
        db = verify_meme_db(p)
        records.add((db.n_motifs, db.meme_version, db.exists))
    assert len(records) == 1


@pytest.mark.parametrize("copies", [0, 1, 2, 1000, 100_000])
def test_every_MOTIF_line_counts_duplicates_included(tmp_path, copies):
    """The count is of MOTIF lines, not of distinct identifiers: a database
    holding the same motif twice says so, and the count scales to a large file."""
    p = tmp_path / "db.meme"
    p.write_text("MEME version 4\n\n" + "MOTIF M1 same\n0.25 0.25 0.25 0.25\n" * copies)
    assert verify_meme_db(p) == MotifDb(
        path=p, n_motifs=copies, meme_version="4", exists=True
    )


def test_the_first_version_header_is_the_one_reported(tmp_path):
    p = tmp_path / "db.meme"
    p.write_text("MEME version 4\nMOTIF M1\nMEME version 5.5.9\nMOTIF M2\n")
    assert verify_meme_db(p).meme_version == "4"


def test_a_real_STREME_header_reports_the_release_number(tmp_path):
    """STREME 5.5.9's own header line, as recorded in test_streme.py."""
    p = tmp_path / "streme.txt"
    p.write_text(
        "MEME version 5.5.9 (Release date: Fri Nov 21 15:33:51 2025 -0800)\n\n"
        "MOTIF 1-TGTCTCTC STREME-1\n"
    )
    assert verify_meme_db(p) == MotifDb(
        path=p, n_motifs=1, meme_version="5.5.9", exists=True
    )


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"\n\n\r\n\r", id="line-endings-only"),
        pytest.param(b"\x00" * 64, id="NUL-bytes"),
        pytest.param(bytes(range(256)) * 8, id="every-byte"),
        pytest.param(b"\xff\xfeM\x00E\x00M\x00E\x00", id="UTF-16-BOM"),
        pytest.param(b"A" * 5_000_000, id="one-5MB-line"),
        pytest.param(random.Random(7).randbytes(65536), id="random-bytes"),
    ],
)
def test_hostile_content_is_inspected_not_raised_on(tmp_path, content):
    """Whatever the bytes, a regular file gives a record with `exists=True`,
    and `require` then refuses it as not a MEME database."""
    p = tmp_path / "db.meme"
    p.write_bytes(content)
    db = verify_meme_db(p)
    assert db == MotifDb(path=p, n_motifs=0, meme_version=None, exists=True)
    with pytest.raises(ValueError, match="no 'MEME version' header"):
        db.require()


@pytest.mark.parametrize(
    "name", ["db.meme", "with space.meme", "motifs-ü-é.meme", "日本.meme", "-leading"]
)
def test_str_and_Path_and_PathLike_give_the_same_record(tmp_path, name):
    p = tmp_path / name
    p.write_text(VALID)

    class Fspath:
        def __fspath__(self):
            return str(p)

    expected = MotifDb(path=p, n_motifs=2, meme_version="4", exists=True)
    for given in (p, str(p), Fspath()):
        db = verify_meme_db(given)
        assert db == expected
        assert type(db.path) is type(p)


def _a_directory(tmp_path):
    (p := tmp_path / "db.meme").mkdir()
    return p


def _a_dangling_link(tmp_path):
    (p := tmp_path / "db.meme").symlink_to(tmp_path / "nowhere")
    return p


def _a_link_to_itself(tmp_path):
    (p := tmp_path / "db.meme").symlink_to(p)
    return p


def _under_a_plain_file(tmp_path):
    (tmp_path / "file").write_text(VALID)
    return tmp_path / "file" / "db.meme"


@pytest.mark.parametrize(
    "make", [_a_directory, _a_dangling_link, _a_link_to_itself, _under_a_plain_file]
)
def test_a_path_that_is_not_a_regular_file_is_reported_missing(tmp_path, make):
    p = make(tmp_path)
    assert verify_meme_db(p) == MotifDb(
        path=p, n_motifs=0, meme_version=None, exists=False
    )


def test_a_symlink_to_a_database_is_read_through(tmp_path):
    """Positive control for the table above: a link to a real file is a file."""
    real = tmp_path / "real.meme"
    real.write_text(VALID)
    link = tmp_path / "link.meme"
    link.symlink_to(real)
    assert verify_meme_db(link) == MotifDb(
        path=link, n_motifs=2, meme_version="4", exists=True
    )


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a POSIX FIFO")
def test_a_FIFO_is_not_opened(tmp_path):
    """`is_file` is what keeps a named pipe from being read: opening one blocks
    until a writer comes. A writer is waiting here, so if the pipe WERE read the
    call would return its contents as a database (and fail this test) rather
    than hang the suite."""
    fifo = tmp_path / "db.meme"
    os.mkfifo(fifo)

    def write():
        with open(fifo, "w") as fh:  # blocks until a reader opens the pipe
            fh.write(VALID)

    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    try:
        db = verify_meme_db(fifo)
    finally:
        # Release the writer either way. Non-blocking, because if the pipe WAS
        # read the writer is already gone, and a blocking open would wait for a
        # writer that never comes. The read end stays open until the writer
        # finishes, so its write cannot hit a closed pipe.
        fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
        writer.join()
        os.close(fd)
    assert db == MotifDb(path=fifo, n_motifs=0, meme_version=None, exists=False)


@pytest.mark.parametrize("exists", [True, False])
@pytest.mark.parametrize("version", ["4", None])
@pytest.mark.parametrize("n", [0, 1, 2, 5])
def test_ok_and_require_agree_on_every_record(exists, version, n):
    """`ok` is exactly "exists, has a header, has a motif"; `require(k)` returns
    the record itself exactly when it exists, has a header and holds k or more,
    and otherwise raises the one error for the first thing missing."""
    p = Path("db.meme")
    db = MotifDb(path=p, n_motifs=n, meme_version=version, exists=exists)
    assert db.ok is (exists and version is not None and n >= 1)
    assert db.ok is _passes(db, 1)  # `ok` is `require()` with its default
    for k in (-1, 0, 1, 2, 3, 5, 6):
        if not exists:
            with pytest.raises(FileNotFoundError) as e:
                db.require(k)
            assert str(e.value) == f"motif database does not exist: {p}"
        elif version is None:
            with pytest.raises(ValueError) as e:
                db.require(k)
            assert str(e.value) == (
                f"{p} has no 'MEME version' header -- it is not a MEME-format "
                f"database. A failed download often lands here as an HTML error page."
            )
        elif n < k:
            with pytest.raises(ValueError) as e:
                db.require(k)
            assert str(e.value) == (
                f"{p} has {n} motifs, expected at least {k}. A truncated download "
                f"parses cleanly and simply finds fewer hits, which reads as a "
                f"biological result."
            )
        else:
            assert db.require(k) is db


def _passes(db: MotifDb, k: int) -> bool:
    try:
        db.require(k)
    except (FileNotFoundError, ValueError):
        return False
    return True
