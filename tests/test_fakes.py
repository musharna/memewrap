"""The test doubles' own contract, checked against the real thing they replace.

A fake encodes a belief about the boundary it stands in for, and a test that
drives only the fake cannot fail on that belief. `conftest.completed` is the
belief "subprocess.run returns bytes unless asked for text"; here it is held
against `subprocess.run` itself, launching a real child process.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
from conftest import completed

# ASCII so the text-mode decode does not depend on the locale's encoding.
OUT = "rank\tmotif_DB\n"
ERR = "warning: 1\n"
CHILD = [
    sys.executable,
    "-c",
    f"import sys; sys.stdout.write({OUT!r}); sys.stderr.write({ERR!r})",
]


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"text": False},
        {"text": True},
        {"universal_newlines": True},
        {"encoding": "utf-8"},
        {"errors": "replace"},
        {"text": True, "encoding": "utf-8", "errors": "backslashreplace"},
        {"encoding": "utf-8", "errors": "surrogateescape"},
    ],
    ids=repr,
)
def test_completed_returns_what_the_real_subprocess_run_returns(kwargs):
    real = subprocess.run(CHILD, capture_output=True, check=False, **kwargs)
    assert real.returncode == 0

    fake = completed(CHILD, 0, OUT, ERR, kwargs)

    assert (type(fake.stdout), fake.stdout) == (type(real.stdout), real.stdout)
    assert (type(fake.stderr), fake.stderr) == (type(real.stderr), real.stderr)


def test_completed_keeps_uncaptured_output_none_and_bytes_bytes():
    real = subprocess.run(CHILD, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    fake = completed(CHILD, 0, None, ERR.encode(), {})

    assert fake.stdout is None and real.stdout is None
    assert (type(fake.stderr), fake.stderr) == (type(real.stderr), real.stderr)
