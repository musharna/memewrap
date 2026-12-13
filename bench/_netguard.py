"""Refuse every outbound network connection for the whole benchmark run.

The benchmark must not depend on, or quietly talk to, any remote service:
ToolUniverse's MEMETool posts to meme-suite.org, memelite's CLI can `wget`
JASPAR, and several dependencies phone home on import. Replacing the one
function every TCP/UDP client ends in (`socket.connect`/`connect_ex`, plus
`getaddrinfo`, which a client calls first) makes a missed mock fail loudly
instead of silently measuring a web service.

Attempts are recorded, so the report can say "0 network attempts" as a
measured fact rather than an assumption. Unix-domain sockets (used by
multiprocessing and numba's caching) are allowed through.
"""

from __future__ import annotations

import socket

ATTEMPTS: list[str] = []


class NetworkBlocked(OSError):
    """A benchmark component tried to reach the network."""


_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_getaddrinfo = socket.getaddrinfo


def _is_local(sock: socket.socket) -> bool:
    return sock.family == getattr(socket, "AF_UNIX", object())


def _connect(self, address):
    if _is_local(self):
        return _real_connect(self, address)
    ATTEMPTS.append(f"connect {address!r}")
    raise NetworkBlocked(f"benchmark network guard: connect to {address!r} refused")


def _connect_ex(self, address):
    if _is_local(self):
        return _real_connect_ex(self, address)
    ATTEMPTS.append(f"connect_ex {address!r}")
    raise NetworkBlocked(f"benchmark network guard: connect to {address!r} refused")


def _getaddrinfo(host, *args, **kwargs):
    ATTEMPTS.append(f"getaddrinfo {host!r}")
    raise NetworkBlocked(f"benchmark network guard: lookup of {host!r} refused")


def install() -> None:
    socket.socket.connect = _connect
    socket.socket.connect_ex = _connect_ex
    socket.getaddrinfo = _getaddrinfo


def self_check() -> None:
    """Positive and negative control for the guard itself.

    Negative: a TCP connect to a public host must raise NetworkBlocked and be
    recorded. Positive: a Unix socketpair (what multiprocessing uses) must
    still work, so the guard does not break the tools it is guarding.
    """
    before = len(ATTEMPTS)
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.connect(("93.184.216.34", 443))
    except NetworkBlocked:
        pass
    else:  # pragma: no cover - the failure this check exists for
        raise AssertionError("network guard let a TCP connect through")
    finally:
        s.close()
    if len(ATTEMPTS) != before + 1:
        raise AssertionError("network guard did not record the blocked attempt")
    del ATTEMPTS[before:]  # the control's own attempt is not a tool's

    a, b = socket.socketpair()
    try:
        a.sendall(b"ok")
        if b.recv(2) != b"ok":
            raise AssertionError("network guard broke a local socketpair")
    finally:
        a.close()
        b.close()
