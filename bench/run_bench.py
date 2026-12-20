"""Head-to-head benchmark: memewrap against the closest current alternatives.

    python bench/run_bench.py            # full run, rewrites the BENCHMARK.md tables
    python bench/run_bench.py --quick    # one repeat, skips the minutes-long tasks

Run it inside the environment from bench/environment.yml (MEME 5.5.9 plus
every competitor). Results go to bench/results.json and bench/results.md;
the tables between the `bench:results` markers in BENCHMARK.md are replaced
with results.md unless --no-doc is given.

Order of judgement: correctness against a known answer first, then coverage,
then speed. Every network connection is refused for the whole run
(`_netguard`), and ToolUniverse's meme-suite.org client is served by a local
fake (`_fake_meme_web`); the report states the number of blocked attempts.

Exit status: 0 when every task ran (a tool scoring badly is a RESULT, not a
failure of the run); 1 when the harness's own controls fail -- the network
guard, the planted-site judge, or the discovery judge -- because then no
number in the table can be trusted; 2 when any task raised.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _netguard  # noqa: E402

_netguard.install()  # before any tool is imported

import _inputs  # noqa: E402
import _tools  # noqa: E402

KLF_SP = re.compile(r"^(KLF|SP)\d", re.IGNORECASE)
TU = "ToolUniverse MEMETool"
DEBUG = False  # main() sets it from the parsed --debug (or a prefix argparse accepts)


# ------------------------------------------------------------------ runner
@dataclass
class Run:
    value: object = None
    times: list[float] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def timing(self) -> dict:
        if not self.ok:
            return {"error": self.error}
        warm = self.times[1:] or self.times
        return {
            "cold_s": self.times[0],
            "warm_s": statistics.median(warm),
            "runs": len(self.times),
        }


def _error(e: Exception) -> str:
    """The one-line record of a tool (or its judge) raising; the traceback too
    under --debug. Call from inside the `except` that caught `e`."""
    if DEBUG:
        traceback.print_exc()
    first = str(e).splitlines()[0][:160] if str(e) else ""
    return f"{type(e).__name__}: {first}"


def measure(fn: Callable[[], object], repeats: int = 1) -> Run:
    run = Run()
    for _ in range(repeats):
        t0 = time.perf_counter()
        try:
            run.value = fn()
        except Exception as e:  # a competitor failing is a result to report
            run.times.append(time.perf_counter() - t0)
            run.error = _error(e)
            return run
        run.times.append(time.perf_counter() - t0)
    return run


def judged(run: Run, judge: Callable[[object], dict]) -> dict:
    if not run.ok:
        return {"error": run.error}
    try:
        return judge(run.value)
    except Exception as e:  # output the judge cannot read is the tool's result
        return {"error": _error(e)}


def log(msg: str) -> None:
    print(f"[bench {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ------------------------------------------------------------------ judges
def judge_sites(hits: list[_tools.Hit], truth: set) -> dict:
    keys = {h.key for h in hits}
    return {
        "hits": len(hits),
        "true": len(keys & truth),
        "extra": len(keys - truth),
        "missed": len(truth - keys),
        "qvalues": sum(h.q is not None for h in hits),
    }


def judge_vs_reference(
    hits: list[_tools.Hit],
    refs: dict[str, list[_tools.Hit]],
    seqs: dict[str, str],
    widths: dict[str, int],
) -> dict:
    """Hit-set agreement with each FIMO reference run, the p-value agreement on
    shared hits, and how many hits outside the default reference lie on a
    window containing N (masked sequence, which FIMO never reports)."""
    a = {h.key: h.p for h in hits}
    out: dict = {"hits": len(a)}
    for label, ref in refs.items():
        b = {h.key: h.p for h in ref}
        shared, union = a.keys() & b.keys(), a.keys() | b.keys()
        d = sorted(
            abs(math.log10(a[k] / b[k])) for k in shared if a[k] > 0 and b[k] > 0
        )
        out[f"jaccard_{label}"] = len(shared) / len(union) if union else 1.0
        out[f"median_dlog10p_{label}"] = statistics.median(d) if d else None
        if label == "default":
            only = a.keys() - b.keys()
            out["only_tool"] = len(only)
            out["only_ref"] = len(b.keys() - a.keys())
            out["only_tool_on_N"] = sum(
                "N" in seqs[s][st - 1 : st - 1 + widths[m]] for m, s, st, _ in only
            )
    return out


def _rank(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=xs.__getitem__)
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x: list[float], y: list[float]) -> float:
    rx, ry = _rank(x), _rank(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    # One sqrt of the product: sqrt(Sxx)*sqrt(Syy) rounds twice and can land
    # below Sxx (n = 17: 407.99999999999994), putting rho above 1.
    return cov / math.sqrt(sxx * syy) if sxx and syy else float("nan")


def judge_tomtom(res: dict, truth: dict[str, str], ref: dict | None) -> dict:
    top1 = {q: min(v, key=lambda t: t[1])[0] for q, v in res.items() if v}
    out = {
        "top1_correct": sum(top1.get(q) == t for q, t in truth.items()),
        "queries": len(truth),
        "pairs": sum(len(v) for v in res.values()),
    }
    if ref is not None:
        a = {(q, t): p for q, v in res.items() for t, p in v}
        b = {(q, t): p for q, v in ref.items() for t, p in v}
        shared = sorted(a.keys() & b.keys())
        if shared:
            lx = [math.log10(max(a[k], 1e-300)) for k in shared]
            ly = [math.log10(max(b[k], 1e-300)) for k in shared]
            out["spearman_vs_ref"] = spearman(lx, ly)
            out["median_dlog10p"] = statistics.median(
                abs(x - y) for x, y in zip(lx, ly, strict=True)
            )
    return out


def _evalues(meme_file: Path) -> dict[str, float | None]:
    out = {}
    for mid, text in _inputs.meme_blocks(meme_file)[1]:
        m = re.search(r"\bE=\s*(\S+)", text)
        try:
            out[mid] = float(m.group(1)) if m else None
        except ValueError:
            out[mid] = None
    return out


def _stat_for(tool: str) -> str:
    """What the number in a tool's `E=` slot is (see tomtom_judge)."""
    if tool.startswith("memewrap run_streme"):
        return "streme"
    if tool.startswith("pystreme"):
        return "p"
    return "e"


def tomtom_judge(
    bin_dir: Path,
    discovered: Path,
    truth_db: Path,
    is_true: Callable[[str], bool],
    stat: str = "e",
) -> dict:
    """The shared discovery judge: TOMTOM (q < 0.05, 5+ overlapping columns)
    of each discovered motif, in the tool's reported order, against the truth
    database. Every tool's motifs go through the same call.

    A motif counts as significant when the p-value its tool's own stop rule
    uses is <= 0.05. That number sits in the `E=` slot in different forms:
    STREME writes its test-set E-value, which is the test p-value times the
    number of motifs in the file, so p = E / n ("streme"); pystreme writes the
    hold-out p-value itself ("p"); MEME writes an E-value and has no p ("e").
    STREME also writes the non-significant motifs that triggered its stop
    rule, which pystreme drops -- hence "motifs written" and "significant"."""
    ev = _evalues(discovered)
    ids = list(ev)
    n = len(ids)
    if stat == "streme":
        ev = {m: (e / n if e is not None else None) for m, e in ev.items()}
    if not ids:
        return {"motifs": 0, "significant": 0, "first_true_rank": None}
    cmd = [str(bin_dir / "tomtom"), "-text", "-no-ssc", "-dist", "ed",
           "-min-overlap", "5", "-thresh", "0.05", str(discovered), str(truth_db)]  # fmt: skip
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    matched: set[str] = set()
    for line in out.splitlines()[1:]:
        f = line.split("\t")
        if len(f) > 5 and not line.startswith("#") and is_true(f[1]):
            matched.add(f[0])
    sig = [m for m in ids if ev[m] is not None and ev[m] <= 0.05]
    ranks = [i + 1 for i, m in enumerate(ids) if m in matched]
    return {
        "motifs": len(ids),
        "significant": len(sig),
        "first_true_rank": ranks[0] if ranks else None,
        "significant_unmatched": sum(m not in matched for m in sig),
    }


def judge_controls(inp: _inputs.Inputs, truth: set) -> list[str]:
    """Positive and negative controls for the judges themselves."""
    failures = []
    perfect = [_tools.Hit(m, s, b, st, 1e-5, None) for m, s, b, st in truth]
    j = judge_sites(perfect, truth)
    if (j["true"], j["extra"], j["missed"]) != (len(truth), 0, 0):
        failures.append(f"site judge scored the truth itself as {j}")
    shifted = [_tools.Hit(m, s, b + 1, st, 1e-5, None) for m, s, b, st in truth]
    j = judge_sites(shifted, truth)
    if j["true"] != 0 or j["missed"] != len(truth):
        failures.append(f"site judge accepted off-by-one coordinates: {j}")

    # Discovery judge: the planted motif must match itself; the decoy must not.
    def first(db: Path) -> int | None:
        return tomtom_judge(
            inp.bin_dir, db, inp.planted_only_db, lambda t: t == "PLANTED1"
        )["first_true_rank"]

    if first(inp.planted_only_db) != 1:
        failures.append("discovery judge did not match PLANTED1 to itself")
    decoy_only = inp.work / "decoy_only.meme"
    decoy_only.write_text(
        _inputs.MEME_HEADER
        + _inputs._motif_block("DECOY1", "decoy", _inputs.DECOY_MOTIF)
    )
    if first(decoy_only) is not None:
        failures.append("discovery judge matched DECOY1 to PLANTED1")
    return failures


# ------------------------------------------------------------------- tasks
def run_all(inp: _inputs.Inputs, repeats: int, quick: bool) -> dict:
    R: dict = {"tasks": {}, "speed": {}, "notes": []}
    T, S = R["tasks"], R["speed"]
    b = inp.bin_dir
    thresh = 1e-4
    truth = _inputs.planted_sites(
        inp.primary, {"PLANTED1": _inputs.PLANTED_MOTIF, "DECOY1": _inputs.DECOY_MOTIF}
    )

    def web(db=None):
        root = inp.work / "fakeweb"
        root.mkdir(parents=True, exist_ok=True)
        return _tools.FakeMemeWeb(
            b, tomtom_db=db, workdir=Path(tempfile.mkdtemp(dir=root))
        )

    fimo_tools: dict[str, Callable] = {
        "MEME fimo CLI (reference)": lambda f, d, o: _tools.fimo_reference(b, f, d, thresh),
        "memewrap run_fimo": lambda f, d, o: _tools.fimo_memewrap(f, d, thresh, o, "oc"),
        "memewrap run_fimo(text=True)": lambda f, d, o: _tools.fimo_memewrap(f, d, thresh, o, "text"),
        "memewrap run_fimo_parallel(4)": lambda f, d, o: _tools.fimo_memewrap(f, d, thresh, o, "parallel"),
        "pymemesuite": lambda f, d, o: _tools.fimo_pymemesuite(f, d, thresh),
        "memelite": lambda f, d, o: _tools.fimo_memelite(f, d, thresh),
        "lightmotif": lambda f, d, o: _tools.fimo_lightmotif(f, d, thresh),
        TU: lambda f, d, o: _tools.fimo_tooluniverse(f, d, thresh, web()),
    }  # fmt: skip

    def scan(name: str, fasta: Path, db: Path, tag: str, reps: int = 1) -> Run:
        fn = fimo_tools[name]
        return measure(lambda: fn(fasta, db, inp.work / tag / _slug(name)), reps)

    # C1 FIMO, planted corpus: truth = every exact occurrence of each consensus.
    log("C1 FIMO planted")
    T["fimo_planted"] = {
        n: judged(
            scan(n, inp.primary, inp.planted_db, "c1"), lambda v: judge_sites(v, truth)
        )
        for n in fimo_tools
    }

    # C3 FIMO edge cases: a scan with no hits; a FASTA path that does not exist
    # (only for tools that take a path -- pymemesuite and lightmotif take
    # in-memory sequences, ToolUniverse takes FASTA text).
    log("C3 FIMO edge cases")
    T["fimo_nohit"] = {
        n: judged(scan(n, inp.nohit, inp.planted_db, "c3"), lambda v: {"hits": len(v)})
        for n in fimo_tools
    }
    from memewrap import build_feature_matrix, run_fimo

    fm = build_feature_matrix(
        run_fimo(inp.nohit, inp.planted_db, inp.work / "c3" / "fm.tsv"),
        ["nohit0"],
        ["PLANTED1"],
    )
    R["notes"].append(
        f"memewrap build_feature_matrix on the no-hit scan returns shape {fm.shape}, sum {fm.sum()}."
    )
    missing = inp.work / "does_not_exist.fa"
    T["fimo_missing_fasta"] = {}
    for n in fimo_tools:
        if n in ("pymemesuite", "lightmotif", TU):
            continue
        r = scan(n, missing, inp.planted_db, "c3m")
        T["fimo_missing_fasta"][n] = {
            "raised": r.error.split(":")[0] if r.error else None,
            "hits": None if r.error else len(r.value),
        }

    if inp.examples is None:
        R["notes"].append("MEME example datasets not found: public tasks skipped.")
        return R
    names = _motif_names(inp.jaspar)

    # C2 + speed: FIMO on 1,000 mm9 promoters x JASPAR subset, against two
    # FIMO references (default background; uniform background).
    log("C2 FIMO mm9 x JASPAR subset")
    seqs = dict(_inputs.read_fasta(inp.mm9))
    widths = {k: len(v) for k, v in _inputs.meme_matrices(inp.jaspar_sub).items()}
    refs = {
        "default": _tools.fimo_reference(b, inp.mm9, inp.jaspar_sub, thresh),
        "uniform": _tools.fimo_reference(
            b, inp.mm9, inp.jaspar_sub, thresh, uniform=True
        ),
    }
    T["fimo_public"], S["fimo"] = {}, {}
    for n in fimo_tools:
        # ToolUniverse is a client for a remote service: a timing would measure the mock.
        r = scan(n, inp.mm9, inp.jaspar_sub, "c2", 1 if n == TU else repeats)
        T["fimo_public"][n] = judged(
            r, lambda v: judge_vs_reference(v, refs, seqs, widths)
        )
        if n != TU:
            S["fimo"][n] = r.timing()
            log(f"  {n}: {S['fimo'][n]}")

    # C4 + speed: TOMTOM, trimmed JASPAR motifs must find the motif they came from.
    log("C4 TOMTOM")
    tt_ref = measure(
        lambda: _tools.tomtom_reference(b, inp.tomtom_queries, inp.jaspar), repeats
    )
    server = web(inp.jaspar)
    tt = {
        "MEME tomtom CLI (reference)": tt_ref,
        "memewrap run_tomtom": measure(
            lambda: _tools.tomtom_memewrap(
                inp.tomtom_queries, inp.jaspar, inp.work / "c4"
            ),
            repeats,
        ),
        "memelite": measure(
            lambda: _tools.tomtom_memelite(inp.tomtom_queries, inp.jaspar),
            max(repeats, 2),
        ),
        TU: measure(lambda: _tools.tomtom_tooluniverse(inp.tomtom_queries, server)),
    }
    ref_val = tt_ref.value if tt_ref.ok else None
    T["tomtom"] = {
        n: judged(r, lambda v: judge_tomtom(v, inp.tomtom_truth, ref_val))
        for n, r in tt.items()
    }
    S["tomtom"] = {n: r.timing() for n, r in tt.items() if n != TU}
    if server.commands:
        R["tooluniverse_tomtom_command"] = " ".join(
            Path(c).name if "/" in c else c for c in server.commands[-1]
        )

    # C5 + speed: discovery on the planted corpus.
    log("C5 discovery planted")
    disc = {
        "memewrap run_streme": lambda: _tools.streme_memewrap(
            inp.primary, inp.control, inp.work / "c5" / "mw"
        ),
        "pystreme, shared control": lambda: _tools.streme_pystreme(
            inp.primary, inp.control, inp.work / "c5" / "ps", 5
        ),
    }
    if not quick:
        disc[f"{TU} (MEME, takes no control)"] = lambda: _tools.meme_tooluniverse(
            inp.primary, inp.work / "c5" / "tu", 3, web()
        )[0]
    runs = {n: measure(fn) for n, fn in disc.items()}
    T["discover_planted"] = {
        n: judged(
            r,
            lambda v, n=n: tomtom_judge(
                b, v, inp.planted_only_db, lambda t: t == "PLANTED1", _stat_for(n)
            ),
        )
        for n, r in runs.items()
    }
    S["discover_planted"] = {
        n: r.timing() for n, r in runs.items() if not n.startswith(TU)
    }

    # C7: enrichment on the planted corpus, against two controls with known answers.
    log("C7 enrichment planted")
    enr = {
        "memewrap run_sea": lambda p, d, c, o: _tools.sea_memewrap(p, d, c, o),
        "memewrap run_ame": lambda p, d, c, o: _tools.ame_memewrap(p, d, c, o),
        "pystreme enrichment, shared control": lambda p, d, c, o: (
            _tools.enrichment_pystreme(p, d, c)
        ),
    }
    T["enrich_planted"] = {}
    for n, fn in enr.items():
        r1 = measure(
            lambda fn=fn, n=n: fn(
                inp.primary, inp.planted_db, inp.control, inp.work / "c7a" / _slug(n)
            )
        )
        r2 = measure(
            lambda fn=fn, n=n: fn(
                inp.primary,
                inp.planted_db,
                inp.control_planted,
                inp.work / "c7b" / _slug(n),
            )
        )
        if not (r1.ok and r2.ok):
            T["enrich_planted"][n] = {"error": r1.error or r2.error}
            continue
        T["enrich_planted"][n] = {
            "planted_vs_control": r1.value.get("PLANTED1"),
            "decoy_vs_control": r1.value.get("DECOY1"),
            "planted_vs_planted_control": r2.value.get("PLANTED1"),
            "decoy_vs_planted_control": r2.value.get("DECOY1"),
        }

    # C8 + speed: enrichment of all 1,404 JASPAR motifs in Klf1 peaks.
    log("C8 enrichment Klf1 x JASPAR")
    enr_public = dict(enr)
    enr_public["pystreme enrichment, its default control"] = lambda p, d, c, o: (
        _tools.enrichment_pystreme(p, d, None)
    )
    T["enrich_public"], S["enrich"] = {}, {}
    for n, fn in enr_public.items():
        r = measure(
            lambda fn=fn, n=n: fn(
                inp.klf1, inp.jaspar, inp.klf1_shuffled, inp.work / "c8" / _slug(n)
            ),
            1 if quick else 2,
        )
        S["enrich"][n] = r.timing()
        T["enrich_public"][n] = judged(r, lambda v: _judge_enrichment(v, names))
        log(f"  {n}: {S['enrich'][n]}")

    # C6 + speed: discovery on Klf1 peaks.
    if not quick:
        log("C6 discovery Klf1")
        disc = {
            "memewrap run_streme": lambda: _tools.streme_memewrap(
                inp.klf1, inp.klf1_shuffled, inp.work / "c6" / "mw"
            ),
            "pystreme, shared control": lambda: _tools.streme_pystreme(
                inp.klf1, inp.klf1_shuffled, inp.work / "c6" / "ps", 10
            ),
            "pystreme, its default control": lambda: _tools.streme_pystreme(
                inp.klf1, None, inp.work / "c6" / "psd", 10
            ),
        }
        is_klf = lambda t: bool(KLF_SP.match(names.get(t, "")))  # noqa: E731
        runs = {}
        for n, fn in disc.items():
            runs[n] = measure(fn)
            log(f"  {n}: {runs[n].timing()}")
        T["discover_public"] = {
            n: judged(
                r, lambda v, n=n: tomtom_judge(b, v, inp.jaspar, is_klf, _stat_for(n))
            )
            for n, r in runs.items()
        }
        S["discover"] = {n: r.timing() for n, r in runs.items()}

    n_klf = len(_inputs.read_fasta(inp.klf1))
    n_kept = sum(s.count("N") <= 0.2 * len(s) for _, s in _inputs.read_fasta(inp.klf1))
    R["notes"].append(
        f"pystreme's default max_n_frac=0.2 keeps {n_kept} of the {n_klf} Klf1 peaks (the rest are "
        "more than 20% N); every other tool scans all of them."
    )
    return R


def _judge_enrichment(v: dict, names: dict[str, str]) -> dict:
    ranked = sorted(v.items(), key=lambda kv: kv[1][2])
    fam = [kv[1][2] for kv in ranked if KLF_SP.match(names.get(kv[0], ""))]
    return {
        "reported": len(ranked),
        "significant": sum(1 for _, x in ranked if x[1] < 0.05),
        "first_klf_sp_rank": fam[0] if fam else None,
        "klf_sp_in_top10": sum(1 for x in fam if x <= 10),
        "top3": [f"{k} {names.get(k, '')}" for k, _ in ranked[:3]],
    }


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def _motif_names(db: Path) -> dict[str, str]:
    out = {}
    for line in Path(db).read_text().splitlines():
        if line.startswith("MOTIF"):
            f = line.split()
            out[f[1]] = f[2] if len(f) > 2 else ""
    return out


# ------------------------------------------------------------------ report
def _f(x, nd=2) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        if x == 0:
            return "0"
        if abs(x) < 1e-3 or abs(x) >= 1e4:
            return f"{x:.1e}"
        return f"{x:.{nd}f}"
    return str(x)


def _row(name: str, v: dict, cells: Callable[[dict], list[str]], ncols: int) -> str:
    if "error" in v:
        return f"| {name} | error: {v['error']} |" + " |" * (ncols - 1)
    return "| " + " | ".join([name, *cells(v)]) + " |"


def render(R: dict, meta: dict) -> str:
    T, S = R["tasks"], R["speed"]
    L = [
        f"_Run {meta['date']}: {meta['host']}; MEME {meta['meme']}; repeats={meta['repeats']}"
        f"{', --quick' if meta['quick'] else ''}. Network connections attempted (and refused) "
        f"during the run: {meta['net_attempts']}._",
        "",
        "Versions: " + ", ".join(f"{k} {v}" for k, v in meta["versions"].items()) + ".",
    ]

    def table(
        title: str, header: list[str], rows: dict, cells, note: str | None = None
    ):
        L.extend(["", f"#### {title}", ""])
        if note:
            L.extend([note, ""])
        L.append("| " + " | ".join(header) + " |")
        L.append("|---" * len(header) + "|")
        L.extend(_row(n, v, cells, len(header) - 1) for n, v in rows.items())

    table(
        "C1. FIMO on the planted corpus (known answer: 186 exact sites)",
        ["tool", "hits", "true", "extra", "missed", "q-values"],
        T["fimo_planted"],
        lambda v: [
            str(v["hits"]),
            str(v["true"]),
            str(v["extra"]),
            str(v["missed"]),
            "yes" if v["qvalues"] else "no",
        ],
    )
    if "fimo_public" in T:
        table(
            "C2. FIMO on 1,000 mm9 promoters x 101 JASPAR motifs, against fimo itself",
            [
                "tool",
                "hits",
                "Jaccard vs fimo (default bg)",
                "Jaccard vs fimo (uniform bg)",
                "extra hits on N-masked windows",
                "median abs log10(p ratio), default / uniform",
            ],
            T["fimo_public"],
            lambda v: [
                str(v["hits"]),
                _f(v["jaccard_default"], 4),
                _f(v["jaccard_uniform"], 4),
                f"{v['only_tool_on_N']} of {v['only_tool']}",
                f"{_f(v['median_dlog10p_default'], 3)} / {_f(v['median_dlog10p_uniform'], 3)}",
            ],
            "Jaccard = shared hits / all hits, keyed on (motif, sequence, start, strand), p < 1e-4.",
        )
    L.extend(["", "#### C3. FIMO edge cases", "",
              "| tool | scan with no hits | FASTA path that does not exist |", "|---|---|---|"])  # fmt: skip
    for n, v in T["fimo_nohit"].items():
        mf = T["fimo_missing_fasta"].get(n)
        if mf is None:
            miss = "n/a (takes sequences, not a path)"
        else:
            miss = (
                f"raises {mf['raised']}"
                if mf["raised"]
                else f"no error, {mf['hits']} hits"
            )
        nohit = (
            f"error: {v['error']}" if "error" in v else f"{v['hits']} hits, no error"
        )
        L.append(f"| {n} | {nohit} | {miss} |")
    if "tomtom" in T:
        table(
            "C4. TOMTOM: 31 JASPAR motifs with one column trimmed from each flank, against all 1,404 "
            "JASPAR 2018 motifs (known answer: the motif each was cut from)",
            [
                "tool",
                "top hit is the source motif",
                "pairs reported",
                "Spearman of log p vs tomtom",
                "median abs log10(p ratio)",
            ],
            T["tomtom"],
            lambda v: [
                f"{v['top1_correct']}/{v['queries']}",
                str(v["pairs"]),
                _f(v.get("spearman_vs_ref"), 4),
                _f(v.get("median_dlog10p"), 3),
            ],
        )
    disc_cells = lambda v: [str(v["motifs"]), str(v["significant"]), _f(v["first_true_rank"]),  # noqa: E731
                            str(v.get("significant_unmatched", 0))]  # fmt: skip
    disc_hdr = ["tool", "motifs written", "significant (own p <= 0.05; MEME: E)",
                "rank of first true match", "significant motifs matching no true motif"]  # fmt: skip
    table("C5. Discovery on the planted corpus, primary vs clean control "
          "(judge: TOMTOM q < 0.05 against PLANTED1)", disc_hdr, T["discover_planted"], disc_cells)  # fmt: skip
    if "discover_public" in T:
        table("C6. Discovery on 904 Klf1 ChIP-seq peaks vs dinucleotide-shuffled peaks "
              "(judge: TOMTOM q < 0.05 against any JASPAR KLF or SP motif)", disc_hdr, T["discover_public"], disc_cells)  # fmt: skip

    def pq(x):
        return "not reported" if x is None else f"{_f(x[0])} / {_f(x[1])}"

    table(
        "C7. Enrichment on the planted corpus (raw p / the statistic the tool's docs filter on)",
        [
            "tool",
            "PLANTED1 vs clean control",
            "DECOY1 vs clean control",
            "PLANTED1 vs control carrying PLANTED1",
            "DECOY1 vs control carrying PLANTED1",
        ],
        T["enrich_planted"],
        lambda v: [
            pq(v["planted_vs_control"]),
            pq(v["decoy_vs_control"]),
            pq(v["planted_vs_planted_control"]),
            pq(v["decoy_vs_planted_control"]),
        ],
        "Expected: PLANTED1 significant against the clean control; DECOY1 never; PLANTED1 not "
        "against a control that carries it as often. Headline statistic: SEA QVALUE, AME adj_p-value, "
        "pystreme p-value (its only one).",
    )
    if "enrich_public" in T:
        table(
            "C8. Enrichment: Klf1 peaks vs shuffled peaks, all 1,404 JASPAR 2018 motifs",
            [
                "tool",
                "motifs reported",
                "headline < 0.05",
                "rank of first KLF/SP",
                "KLF/SP in top 10",
                "top 3",
            ],
            T["enrich_public"],
            lambda v: [
                str(v["reported"]),
                str(v["significant"]),
                _f(v["first_klf_sp_rank"]),
                str(v["klf_sp_in_top10"]),
                "; ".join(v["top3"]),
            ],
        )
    L.extend(["", "#### Speed (wall-clock seconds)", "",
              "Cold = first call in the process, with an empty numba cache; warm = median of the later calls.",
              "", "| task | tool | cold | warm |", "|---|---|---:|---:|"])  # fmt: skip
    labels = {
        "fimo": "FIMO, 500 kb x 101 motifs",
        "tomtom": "TOMTOM, 31 x 1,404 motifs",
        "discover_planted": "discovery, planted 200 x 150 bp",
        "discover": "discovery, Klf1 904 x 500 bp",
        "enrich": "enrichment, Klf1 x 1,404 motifs",
    }
    for key, label in labels.items():
        for n, v in S.get(key, {}).items():
            if "error" in v:
                L.append(f"| {label} | {n} | error | |")
            else:
                warm = _f(v["warm_s"]) if v["runs"] > 1 else "(1 run)"
                L.append(f"| {label} | {n} | {_f(v['cold_s'])} | {warm} |")
    if R.get("tooluniverse_tomtom_command"):
        L.extend(
            [
                "",
                f"ToolUniverse's TOMTOM request, as the fake server ran it: `{R['tooluniverse_tomtom_command']}`",
            ]
        )
    L.extend(f"\nNote: {n}" for n in R["notes"])
    return "\n".join(L) + "\n"


# -------------------------------------------------------------------- main
def main() -> int:
    global DEBUG
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, default=HERE / ".work")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument(
        "--quick",
        action="store_true",
        help="1 repeat; skip MEME-via-ToolUniverse and Klf1 discovery",
    )
    ap.add_argument("--no-doc", action="store_true", help="do not rewrite BENCHMARK.md")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    if a.repeats < 1:  # zero runs leave nothing to time: Run.timing() needs one
        ap.error(f"argument --repeats: must be at least 1, got {a.repeats}")
    DEBUG = a.debug
    repeats = 1 if a.quick else a.repeats

    # An empty numba cache, so memelite's "cold" includes its JIT compile, as
    # on a fresh install. numba reads this when first imported (lazily, below).
    cache = a.work / "numba-cache"
    shutil.rmtree(cache, ignore_errors=True)
    os.environ["NUMBA_CACHE_DIR"] = str(cache)

    _netguard.self_check()
    from memewrap import MemeToolNotFound, find_tool

    try:
        bin_dir = find_tool("fimo").parent
    except MemeToolNotFound as e:
        print(f"MEME suite not found ({e}); every task needs it as the reference. "
              "Create the environment in bench/environment.yml.",
              file=sys.stderr)  # fmt: skip
        return 1
    meme_ver = subprocess.run(
        [str(bin_dir / "fimo"), "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()

    inp = _inputs.build(a.work, bin_dir)
    truth = _inputs.planted_sites(
        inp.primary, {"PLANTED1": _inputs.PLANTED_MOTIF, "DECOY1": _inputs.DECOY_MOTIF}
    )
    failures = judge_controls(inp, truth)
    if failures:
        print("harness controls FAILED:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1

    R = run_all(inp, repeats, a.quick)
    meta = {
        "date": time.strftime("%Y-%m-%d"),
        "host": f"Linux {platform.machine()}, {len(os.sched_getaffinity(0))} CPUs, Python {platform.python_version()}",
        "meme": meme_ver,
        "repeats": repeats,
        "quick": a.quick,
        "net_attempts": len(_netguard.ATTEMPTS),
        "versions": _versions(),
    }
    R["meta"] = meta
    (HERE / "results.json").write_text(json.dumps(R, indent=1, default=str) + "\n")
    md = render(R, meta)
    (HERE / "results.md").write_text(md)
    print(md)
    if not a.no_doc:
        _write_doc(md)
    errors = [
        f"{t}/{n}"
        for t, v in R["tasks"].items()
        for n, x in v.items()
        if isinstance(x, dict) and "error" in x
    ]
    if _netguard.ATTEMPTS:
        print(f"network attempts refused: {_netguard.ATTEMPTS}")
    if errors:
        print(f"tasks that raised: {errors}")
        return 2
    return 0


def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for p in (
        "memewrap",
        "pymemesuite",
        "memelite",
        "lightmotif",
        "pystreme",
        "tooluniverse",
        "torch",
    ):
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def _write_doc(md: str) -> None:
    doc = HERE.parent / "BENCHMARK.md"
    start, end = "<!-- bench:results:start -->", "<!-- bench:results:end -->"
    if not doc.is_file():
        return
    text = doc.read_text()
    if start not in text or end not in text:
        print("BENCHMARK.md has no bench:results markers; left unchanged")
        return
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    doc.write_text(f"{head}{start}\n{md}{end}{tail}")


if __name__ == "__main__":
    sys.exit(main())
