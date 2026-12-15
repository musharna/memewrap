"""Guards for MEME-database validation.

The case this is really for: a JASPAR download that 404s, or returns an HTML
error page, and lands on disk looking like a file. `verify_meme_db` is what
stands between that and a scan that finds nothing and reads as a result.
"""

from __future__ import annotations

import shutil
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
# field for. The patch below runs the real `is_file` and then performs the
# change, which is the interleaving a concurrent cleanup or re-download makes.


def _change_after_is_file(monkeypatch, target, change):
    real_is_file = Path.is_file

    def is_file(self):
        answer = real_is_file(self)
        if self == target:
            change(self)
        return answer

    monkeypatch.setattr(Path, "is_file", is_file)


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
    _change_after_is_file(monkeypatch, p, change)
    db = verify_meme_db(p)
    assert db == MotifDb(path=p, n_motifs=0, meme_version=None, exists=False)
    with pytest.raises(FileNotFoundError):
        db.require()


def test_a_file_that_stays_put_is_read_through_the_same_patch(tmp_path, monkeypatch):
    """Positive control: the patch itself does not make a file look missing."""
    p = tmp_path / "db.meme"
    p.write_text(VALID)
    _change_after_is_file(monkeypatch, p, lambda _p: None)
    assert verify_meme_db(p) == MotifDb(
        path=p, n_motifs=2, meme_version="4", exists=True
    )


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
