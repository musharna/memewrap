"""A stand-in for meme-suite.org, so ToolUniverse's MEMETool runs offline.

ToolUniverse's `MEMETool` (tooluniverse 1.6.3, `tooluniverse/meme_tool.py`)
has no local mode: every operation except `list_databases` POSTs a form to
https://meme-suite.org/meme/tools/<program>, scrapes a job id out of the
returned HTML, polls `/info/status`, then GETs `/opal-jobs/<id>/<file>`.

This module replaces the tool's `requests.Session` with `FakeSession`, which
answers those four URL shapes by running the SAME local MEME 5.5.9 binaries
every other tool in the benchmark is judged against. What that measures is
ToolUniverse's client: the form it builds, and how faithfully it parses what
comes back. It does not measure the web service (queueing, the server's own
MEME build), and no timing of this path is reported.

Form-to-command rule, kept deliberately simple so it can be checked: a field
ToolUniverse sends is translated to the matching CLI flag; a field it does not
send takes the CLI's default. The one substitution is TOMTOM's target
database: ToolUniverse can only name a server-side listing (e.g. JASPAR 2026
vertebrates), which this host cannot download, so the mock serves the
database passed to `FakeMemeWeb(tomtom_db=...)` in its place.

Every request is recorded in `FakeMemeWeb.requests` so the report can show
the exact parameters ToolUniverse chose (they differ from the CLI defaults).
"""

from __future__ import annotations

import itertools
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

BASE = "https://meme-suite.org/meme"


@dataclass
class FakeResponse:
    status_code: int
    text: str


@dataclass
class FakeMemeWeb:
    bin_dir: Path
    tomtom_db: Path | None = None
    workdir: Path = field(default_factory=lambda: Path(tempfile.mkdtemp()))
    requests: list[dict] = field(default_factory=list)
    commands: list[list[str]] = field(default_factory=list)
    _jobs: dict[str, Path] = field(default_factory=dict)
    _ids: itertools.count = field(default_factory=lambda: itertools.count(1))

    # -- request entry points -------------------------------------------------
    def post(self, url: str, files: dict, timeout=None) -> FakeResponse:
        form = {k: v[1] for k, v in files.items()}
        self.requests.append({"method": "POST", "url": url, "form": form})
        m = re.fullmatch(re.escape(BASE) + r"/tools/(fimo|tomtom|meme)", url)
        if not m:
            return FakeResponse(404, "not found")
        program = m.group(1)
        job_id = f"app{program.upper()}_5.5.9{next(self._ids):06d}"
        job = self.workdir / job_id
        job.mkdir(parents=True)
        getattr(self, f"_run_{program}")(form, job)
        self._jobs[job_id] = job
        # The verification page the real server returns carries the id as JSON.
        return FakeResponse(200, f'<script>var data = {{"id": "{job_id}"}};</script>')

    def get(self, url: str, timeout=None, allow_redirects=True) -> FakeResponse:
        self.requests.append({"method": "GET", "url": url})
        m = re.fullmatch(
            re.escape(BASE) + r"/info/status\?service=\w+&id=(\S+)&xml=1", url
        )
        if m:
            state = (
                "done"
                if (self._jobs.get(m.group(1), Path()) / ".ok").exists()
                else "failed"
            )
            return FakeResponse(200, f"<job><status>{state}</status></job>")
        m = re.fullmatch(re.escape(BASE) + r"/opal-jobs/([^/]+)/(.+)", url)
        if m and m.group(1) in self._jobs:
            p = self._jobs[m.group(1)] / m.group(2)
            if p.is_file():
                return FakeResponse(200, p.read_text())
        return FakeResponse(404, "not found")

    # -- programs -------------------------------------------------------------
    def _exec(self, cmd: list[str], job: Path) -> None:
        self.commands.append(cmd)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        (job / "stderr.txt").write_text(proc.stderr)
        if proc.returncode == 0:
            (job / ".ok").touch()

    def _run_fimo(self, form: dict, job: Path) -> None:
        (job / "motifs.meme").write_text(form["motifs_text"])
        (job / "seqs.fa").write_text(form["sequences_text"])
        cmd = [
            str(self.bin_dir / "fimo"),
            "--oc",
            str(job),
            "--thresh",
            form["output_pv"],
        ]
        if form.get("norc") == "1":
            cmd.append("--norc")
        if form.get("background_source") == "uniform":
            cmd += ["--bfile", "--uniform--"]
        cmd += [str(job / "motifs.meme"), str(job / "seqs.fa")]
        self._exec(cmd, job)

    def _run_tomtom(self, form: dict, job: Path) -> None:
        if self.tomtom_db is None:
            raise RuntimeError("FakeMemeWeb needs tomtom_db= to serve a TOMTOM target")
        (job / "query.meme").write_text(form["query_motifs_text"])
        cmd = [str(self.bin_dir / "tomtom"), "-oc", str(job)]
        cmd += ["-dist", form["comparison_function"]]
        if form.get("thresh_type") == "evalue":
            cmd.append("-evalue")
        cmd += ["-thresh", form["thresh"]]
        if form.get("complete_scoring") != "1":
            cmd.append("-incomplete-scores")
        cmd += [str(job / "query.meme"), str(self.tomtom_db)]
        self._exec(cmd, job)

    def _run_meme(self, form: dict, job: Path) -> None:
        (job / "seqs.fa").write_text(form["sequences_text"])
        cmd = [
            str(self.bin_dir / "meme"),
            str(job / "seqs.fa"),
            "-dna",
            "-oc",
            str(job),
        ]
        cmd += ["-mod", form["dist"], "-nmotifs", form["nmotifs"]]
        cmd += ["-minw", form["minw"], "-maxw", form["maxw"], "-nostatus"]
        cmd += ["-markov_order", form["background_source"]]
        if form.get("norc") != "1":
            cmd.append("-revcomp")
        self._exec(cmd, job)


class FakeSession:
    """Drop-in for the `requests.Session` MEMETool keeps on `self.session`."""

    def __init__(self, server: FakeMemeWeb):
        self.server = server
        self.headers: dict[str, str] = {}

    def post(self, url, files=None, timeout=None, **_):
        return self.server.post(url, files or {}, timeout)

    def get(self, url, timeout=None, allow_redirects=True, **_):
        return self.server.get(url, timeout, allow_redirects)
