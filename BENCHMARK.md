# Benchmark: memewrap against the closest alternatives

This compares memewrap 0.3.0 with the four closest current tools that do the
same jobs, on one shared set of inputs. Correctness against a known answer
comes first, then what each tool can and cannot do, then speed. Every number
in the Results section is written by one command (below); the prose around it
was written from the run recorded there.

## What memewrap claims, and what was measured before

The README claims that memewrap runs the MEME binaries, "so the results are
MEME's"; that reimplementations are faster but may differ from MEME; that
`pymemesuite` is the better choice for FIMO when it installs; that
`run_fimo` returns q-values and `run_fimo_parallel` cannot; and that no other
Python package covers SEA or AME. Before this benchmark, the repository had
no benchmark document and no timing numbers. What had been measured was
correctness of each wrapper against the real binaries (the test suite, run in
CI against bioconda MEME 5.5.9) and mutation testing of the wrappers.

## Contenders

Found by searching PyPI, GitHub and the web (2026-12-12). Each was installed
here and driven through its documented public API.

| tool | version | installed from | overlaps memewrap on | how it works |
|---|---|---|---|---|
| [pymemesuite](https://pypi.org/project/pymemesuite/) | 0.1.0a4 | PyPI | FIMO | Cython bindings to MEME's C code, in process |
| [memelite](https://pypi.org/project/memelite/) | 0.5.0 | PyPI | FIMO, TOMTOM | reimplementation in numba |
| [lightmotif](https://pypi.org/project/lightmotif/) | 0.10.1 | PyPI | FIMO-style scanning | reimplementation in Rust (SIMD) |
| [pystreme](https://github.com/vmindel/pystreme) | 0.1.0 (`13967a3`) | `pip install git+https://...` (not on PyPI) | STREME, SEA-style enrichment | reimplementation in PyTorch; run here on CPU |
| [ToolUniverse](https://pypi.org/project/tooluniverse/) `MEMETool` | 1.6.3 | PyPI | FIMO, TOMTOM, MEME (not STREME) | agent tool (also served over MCP) that posts jobs to meme-suite.org |

lightmotif is not one of "the four": it scans, it does not reimplement FIMO's
statistics end to end. It is included because the README already names it and
it costs one row.

### Installed or found, but not scored

- **gimmemotifs 0.18.4** (bioconda): installed in a separate environment.
  Checked that it still ships no STREME wrapper (its `tools/` has `dreme.py`,
  `meme.py`, `memew.py`, `homer.py` and others, no `streme.py`), which is what
  the README says. Not scored: its scanner and motif comparison are its own
  code, and it needs its own environment (Python 3.11 and conflicting pins),
  so it would not fit the one-command run. This was a choice, not a failure.
- **pystreme on a GPU**: there is no GPU on the benchmark host. pystreme's
  README says `fit` is several times slower on CPU, so its discovery and
  enrichment times here are its slow path.
- **meme-suite.org itself**: not contacted. The benchmark refuses every
  network connection. ToolUniverse's client is served by a local fake of the
  four meme-suite.org URLs it uses, which runs the same MEME 5.5.9 binaries
  (`bench/_fake_meme_web.py`). That measures ToolUniverse's form-building and
  parsing, not the web service. Its TOMTOM target database had to be
  substituted: ToolUniverse can only name a server-side database (JASPAR 2026
  vertebrates by default), so the fake serves JASPAR 2018. No ToolUniverse
  timing is reported.
- **ToolUniverse's MCP server**: the `MEMETool` class was called directly,
  not through the MCP transport.
- **No other MCP server** for MEME tools was found.

## Task set

All inputs are built by `bench/_inputs.py`, from two sources:

- **The repository's own fixtures** (`tests/conftest.py`, the same seeds): 200
  random 150 bp sequences with `PLANTED1` (TGTCTCTC) planted in 90%; a clean
  control; a control that also carries `PLANTED1` in 90%; and a decoy motif,
  `DECOY1` (GATTACAG), planted nowhere.
- **Public data that ships with the MEME Suite** (`share/meme-5.5.9/doc/examples/example-datasets`
  in the bioconda package, so no download): JASPAR 2018 CORE non-redundant
  (1,404 motifs), 904 Klf1 ChIP-seq peaks and 1,000 mm9 promoters (500 bp
  each). Both FASTA files are heavily N-masked (11% and 25% of bases).

| check | input | known answer |
|---|---|---|
| C1 FIMO sites | planted corpus x {PLANTED1, DECOY1} | every exact occurrence of each consensus on either strand (186). FIMO 5.5.9 scores an exact match at p = 1.5e-5 and every one-mismatch window at p >= 1.1e-4, so at p < 1e-4 the exact matches are the full answer |
| C2 FIMO agreement | 1,000 mm9 promoters x 101 JASPAR motifs | `fimo --text` itself, run twice: default background and `--bfile --uniform--` |
| C3 edge cases | five sequences of (ACGT)^25 (no site can occur); a missing FASTA path | 0 hits; an error naming the missing file |
| C4 TOMTOM | 31 JASPAR motifs with one column trimmed from each flank, against all 1,404 | each query's best match is the motif it was cut from |
| C5 discovery | planted corpus vs clean control | a reported motif matches PLANTED1 (TOMTOM q < 0.05) |
| C6 discovery | Klf1 peaks vs the same peaks dinucleotide-shuffled (`fasta-shuffle-letters -kmer 2 -seed 1`) | a reported motif matches a JASPAR KLF or SP motif |
| C7 enrichment | planted corpus, {PLANTED1, DECOY1}, two controls | PLANTED1 significant against the clean control; DECOY1 never; PLANTED1 not against the control that carries it |
| C8 enrichment | Klf1 peaks vs shuffled, all 1,404 JASPAR motifs | a KLF/SP motif ranks first |

The public FASTA files are given new plain names (`mm9_0001`, ...); the
sequences are unchanged. Their original headers look like
`chr1:164816396-164816896(-)_Fmo2`, which FIMO turns into genome coordinates
(sequence `chr1`, start 164,816,xxx) while every other scanner reports the
header and an offset, so the hit sets could not be compared without this.

The harness checks its own judges before it runs anything: the site judge
must score the truth as perfect and the truth shifted by one base as all
wrong, the discovery judge must match PLANTED1 to itself and not DECOY1, and
the network guard must refuse a TCP connection while still allowing a local
socket pair. If any of these fails the run exits 1 and writes no table.

## How to reproduce

```bash
micromamba create -f bench/environment.yml -p .bench-env   # MEME 5.5.9 + every competitor
micromamba run -p .bench-env python bench/run_bench.py     # ~18 min on 4 CPUs
micromamba run -p .bench-env python bench/run_bench.py --quick   # ~6 min, 1 repeat, skips the slow tasks
```

It writes `bench/results.json` and `bench/results.md` and replaces the
Results section below. Exit status 0 means every task ran; a tool scoring
badly is a result, not a failure. Benchmark-only dependencies live in
`bench/requirements.txt` and `bench/environment.yml`; the package's own
dependencies and lockfiles are untouched.

## Results

<!-- bench:results:start -->
_Run 2026-12-12: Linux x86_64, 4 CPUs, Python 3.12.15; MEME 5.5.9; repeats=3. Network connections attempted (and refused) during the run: 0._

Versions: memewrap 0.3.0, pymemesuite 0.1.0a4, memelite 0.5.0, lightmotif 0.10.1, pystreme 0.1.0, tooluniverse 1.6.3, torch 2.15.0.

#### C1. FIMO on the planted corpus (known answer: 186 exact sites)

| tool | hits | true | extra | missed | q-values |
|---|---|---|---|---|---|
| MEME fimo CLI (reference) | 186 | 186 | 0 | 0 | no |
| memewrap run_fimo | 186 | 186 | 0 | 0 | yes |
| memewrap run_fimo(text=True) | 186 | 186 | 0 | 0 | no |
| memewrap run_fimo_parallel(4) | 186 | 186 | 0 | 0 | no |
| pymemesuite | 192 | 186 | 6 | 0 | yes |
| memelite | 186 | 186 | 0 | 0 | no |
| lightmotif | 186 | 186 | 0 | 0 | no |
| ToolUniverse MEMETool | 186 | 186 | 0 | 0 | yes |

#### C2. FIMO on 1,000 mm9 promoters x 101 JASPAR motifs, against fimo itself

Jaccard = shared hits / all hits, keyed on (motif, sequence, start, strand), p < 1e-4.

| tool | hits | Jaccard vs fimo (default bg) | Jaccard vs fimo (uniform bg) | extra hits on N-masked windows | median abs log10(p ratio), default / uniform |
|---|---|---|---|---|---|
| MEME fimo CLI (reference) | 11004 | 1.0000 | 0.6706 | 0 of 0 | 0 / 0.174 |
| memewrap run_fimo | 11004 | 1.0000 | 0.6706 | 0 of 0 | 0 / 0.174 |
| memewrap run_fimo(text=True) | 11004 | 1.0000 | 0.6706 | 0 of 0 | 0 / 0.174 |
| memewrap run_fimo_parallel(4) | 11004 | 1.0000 | 0.6706 | 0 of 0 | 0 / 0.174 |
| pymemesuite | 11021 | 0.9351 | 0.6569 | 0 of 378 | 0.023 / 0.179 |
| memelite | 385795 | 0.0206 | 0.0236 | 376041 of 377768 | 0.179 / 0.025 |
| lightmotif | 10377 | 0.6376 | 0.9200 | 0 of 2052 | 0.177 / 0.002 |
| ToolUniverse MEMETool | 9735 | 0.6706 | 1.0000 | 0 of 1410 | 0.174 / 0 |

#### C3. FIMO edge cases

| tool | scan with no hits | FASTA path that does not exist |
|---|---|---|
| MEME fimo CLI (reference) | 0 hits, no error | raises CalledProcessError |
| memewrap run_fimo | 0 hits, no error | raises FileNotFoundError |
| memewrap run_fimo(text=True) | 0 hits, no error | raises FileNotFoundError |
| memewrap run_fimo_parallel(4) | 0 hits, no error | raises FileNotFoundError |
| pymemesuite | 0 hits, no error | n/a (takes sequences, not a path) |
| memelite | 0 hits, no error | raises FastaNotFoundError |
| lightmotif | 0 hits, no error | n/a (takes sequences, not a path) |
| ToolUniverse MEMETool | 0 hits, no error | n/a (takes sequences, not a path) |

#### C4. TOMTOM: 31 JASPAR motifs with one column trimmed from each flank, against all 1,404 JASPAR 2018 motifs (known answer: the motif each was cut from)

| tool | top hit is the source motif | pairs reported | Spearman of log p vs tomtom | median abs log10(p ratio) |
|---|---|---|---|---|
| MEME tomtom CLI (reference) | 31/31 | 43524 | 1.0000 | 0 |
| memewrap run_tomtom | 31/31 | 43524 | 1.0000 | 0 |
| memelite | 31/31 | 43524 | 0.9997 | 0.005 |
| ToolUniverse MEMETool | 28/31 | 593 | 0.7410 | 0.849 |

#### C5. Discovery on the planted corpus, primary vs clean control (judge: TOMTOM q < 0.05 against PLANTED1)

| tool | motifs written | significant (own p <= 0.05; MEME: E) | rank of first true match | significant motifs matching no true motif |
|---|---|---|---|---|
| memewrap run_streme | 4 | 1 | 1 | 0 |
| pystreme, shared control | 1 | 1 | 1 | 0 |
| ToolUniverse MEMETool (MEME, takes no control) | 3 | 1 | 1 | 0 |

#### C6. Discovery on 904 Klf1 ChIP-seq peaks vs dinucleotide-shuffled peaks (judge: TOMTOM q < 0.05 against any JASPAR KLF or SP motif)

| tool | motifs written | significant (own p <= 0.05; MEME: E) | rank of first true match | significant motifs matching no true motif |
|---|---|---|---|---|
| memewrap run_streme | 13 | 10 | 1 | 7 |
| pystreme, shared control | 9 | 9 | 1 | 7 |
| pystreme, its default control | 4 | 4 | 1 | 3 |

#### C7. Enrichment on the planted corpus (raw p / the statistic the tool's docs filter on)

Expected: PLANTED1 significant against the clean control; DECOY1 never; PLANTED1 not against a control that carries it as often. Headline statistic: SEA QVALUE, AME adj_p-value, pystreme p-value (its only one).

| tool | PLANTED1 vs clean control | DECOY1 vs clean control | PLANTED1 vs control carrying PLANTED1 | DECOY1 vs control carrying PLANTED1 |
|---|---|---|---|---|
| memewrap run_sea | 1.1e-76 / 2.2e-76 | 0.99 / 0.99 | 0.14 / 0.28 | 0.98 / 0.98 |
| memewrap run_ame | 4.4e-97 / 8.1e-95 | 1.00 / 1.00 | 0.01 / 0.95 | 1.00 / 1.00 |
| pystreme enrichment, shared control | 3.0e-98 / 3.0e-98 | 0.31 / 0.31 | 0.01 / 0.01 | 0.02 / 0.02 |

#### C8. Enrichment: Klf1 peaks vs shuffled peaks, all 1,404 JASPAR 2018 motifs

| tool | motifs reported | headline < 0.05 | rank of first KLF/SP | KLF/SP in top 10 | top 3 |
|---|---|---|---|---|---|
| memewrap run_sea | 258 | 258 | 1 | 6 | MA0493.1 Klf1; MA0599.1 KLF5; MA1107.1 KLF9 |
| memewrap run_ame | 166 | 166 | 1 | 6 | MA0493.1 Klf1; MA1107.1 KLF9; MA0599.1 KLF5 |
| pystreme enrichment, shared control | 1404 | 1404 | 1 | 9 | MA0493.1 Klf1; MA0599.1 KLF5; MA1107.1 KLF9 |
| pystreme enrichment, its default control | 1404 | 980 | 1 | 7 | MA0493.1 Klf1; MA0599.1 KLF5; MA0742.1 Klf12 |

#### Speed (wall-clock seconds)

Cold = first call in the process, with an empty numba cache; warm = median of the later calls.

| task | tool | cold | warm |
|---|---|---:|---:|
| FIMO, 500 kb x 101 motifs | MEME fimo CLI (reference) | 10.57 | 10.59 |
| FIMO, 500 kb x 101 motifs | memewrap run_fimo | 14.57 | 14.71 |
| FIMO, 500 kb x 101 motifs | memewrap run_fimo(text=True) | 10.67 | 10.59 |
| FIMO, 500 kb x 101 motifs | memewrap run_fimo_parallel(4) | 2.74 | 2.78 |
| FIMO, 500 kb x 101 motifs | pymemesuite | 4.70 | 4.83 |
| FIMO, 500 kb x 101 motifs | memelite | 1.47 | 1.08 |
| FIMO, 500 kb x 101 motifs | lightmotif | 0.46 | 0.44 |
| TOMTOM, 31 x 1,404 motifs | MEME tomtom CLI (reference) | 21.26 | 21.06 |
| TOMTOM, 31 x 1,404 motifs | memewrap run_tomtom | 24.99 | 24.54 |
| TOMTOM, 31 x 1,404 motifs | memelite | 38.93 | 0.07 |
| discovery, planted 200 x 150 bp | memewrap run_streme | 2.60 | (1 run) |
| discovery, planted 200 x 150 bp | pystreme, shared control | 16.78 | (1 run) |
| discovery, Klf1 904 x 500 bp | memewrap run_streme | 66.49 | (1 run) |
| discovery, Klf1 904 x 500 bp | pystreme, shared control | 44.07 | (1 run) |
| discovery, Klf1 904 x 500 bp | pystreme, its default control | 16.03 | (1 run) |
| enrichment, Klf1 x 1,404 motifs | memewrap run_sea | 67.86 | 68.42 |
| enrichment, Klf1 x 1,404 motifs | memewrap run_ame | 23.81 | 23.67 |
| enrichment, Klf1 x 1,404 motifs | pystreme enrichment, shared control | 46.47 | 53.79 |
| enrichment, Klf1 x 1,404 motifs | pystreme enrichment, its default control | 46.41 | 43.17 |

ToolUniverse's TOMTOM request, as the fake server ran it: `tomtom -oc appTOMTOM_5.5.9000001 -dist pearson -evalue -thresh 0.5 query.meme JASPAR2018_CORE_non-redundant.meme`

Note: memewrap build_feature_matrix on the no-hit scan returns shape (1, 1), sum 0.0.

Note: pystreme's default max_n_frac=0.2 keeps 499 of the 904 Klf1 peaks (the rest are more than 20% N); every other tool scans all of them.
<!-- bench:results:end -->

## Summary

The numbers below are from the run recorded in Results.

**Correctness.** All three FIMO paths in memewrap return exactly what the
`fimo` CLI returns (Jaccard 1.0 on 11,004 hits), and `run_tomtom`, `run_sea`,
`run_ame` and `run_streme` agree with their binaries, because they are those
binaries. On the planted corpus every FIMO tool found all 186 true sites.

**Where competitors win**

- **Speed of scanning.** On 500 kb x 101 motifs, lightmotif took 0.44 s,
  memelite 1.1 s and pymemesuite 4.8 s. The FIMO paths in memewrap took 10.6 s
  (text mode), 14.7 s (`run_fimo`, which also writes the HTML, XML and GFF
  that it then discards) and 2.8 s (`run_fimo_parallel` on 4 processes).
  `run_fimo_parallel` is still about 6 times slower than lightmotif and 2.5
  times slower than memelite.
- **TOMTOM speed.** memelite found the same 31/31 source motifs, with p-values
  within a median factor of 1.01 of tomtom's. After its first call (39 s, mostly
  numba compilation) it took 0.07 s, against 25 s for `run_tomtom`.
- **Discovery speed on a larger input.** On the 904 Klf1 peaks, pystreme took
  44 s on CPU and STREME took 66 s. Both put a KLF/SP motif first. On the
  small planted corpus STREME was faster (2.6 s against 17 s).
- **Enrichment ranking on Klf1.** pystreme placed 9 KLF/SP motifs in its top
  10, while SEA and AME placed 6 each. All three ranked Klf1 first. AME was
  about 3 times faster than SEA (24 s against 68 s). Both are memewrap.
- **q-values without the slow path.** pymemesuite and ToolUniverse return FIMO
  q-values. In memewrap only the slower `run_fimo` (`--oc`) returns them.
- **No MEME install.** pymemesuite, memelite, lightmotif and pystreme install
  with pip and need no MEME binaries. ToolUniverse needs no local install, but
  it needs the network.
- **Control is optional.** pystreme and the STREME CLI build a shuffled control
  when none is given. `run_streme` requires a control file.

**Where competitors differ from MEME, or fall short**

- **memelite FIMO** returned 385,795 hits where fimo returned 11,004.
  376,041 of the extra hits are on windows of N (masked bases), which fimo
  never reports. On the unmasked planted corpus it was exact.
- **pymemesuite** p-values differ slightly from fimo 5.5.9's. It reported 6
  one-mismatch windows at p of 5.5e-5 to 9.9e-5, where fimo gives 1.1e-4 to
  1.7e-4, so it showed 6 sites over the 1e-4 cutoff that fimo does not. Its
  Jaccard against fimo on mm9 was 0.935.
- **lightmotif and ToolUniverse use a uniform background.** fimo's default
  background is the motif file's letter frequencies. This is why their
  Jaccard against default fimo is 0.64 and 0.67, and against
  `fimo --bfile --uniform--` it is 0.92 and 1.00. Neither result is wrong;
  they answer a different question unless the caller knows to compare them
  that way.
- **ToolUniverse TOMTOM** uses Pearson distance with E < 0.5, and only a
  database that the server already holds. In that setup it got 28 of 31 source
  motifs. It offers no STREME, SEA or AME, and its MEME job takes no control.
  Every call sends the sequences to meme-suite.org.
- **pystreme enrichment** reports only an uncorrected p-value. Against a
  control that carries PLANTED1 as often as the primary does, it gave PLANTED1
  p = 0.01 and the absent DECOY1 p = 0.02. SEA's q-values were 0.28 and 0.98.
  On Klf1 it put all 1,404 motifs below 0.05, against SEA's 258.
- **pystreme drops N-rich sequences.** By default it silently drops sequences
  that are more than 20% N: 405 of the 904 Klf1 peaks. An explicit control
  file is not filtered the same way.
- **pystreme discovery** wrote 9 significant motifs on Klf1 and STREME wrote
  10. In each case 7 of them matched no JASPAR KLF/SP motif. Many are probably
  other real factors, but this judge does not check that.

**Coverage** ("—" = not offered)

| | memewrap | pymemesuite | memelite | lightmotif | pystreme | ToolUniverse |
|---|---|---|---|---|---|---|
| FIMO-style scan | yes | yes | yes | yes (no MEME-format reader) | — | yes (web) |
| FIMO q-values | `run_fimo` only | yes | — | — | — | yes |
| TOMTOM | yes | — | yes | — | — | server databases only |
| STREME discovery | yes (control required) | — | — | — | yes | — |
| MEME discovery | — | — | — | — | — | yes (web) |
| SEA-style enrichment | SEA | — | — | — | yes (uncorrected p) | — |
| AME | yes | — | — | — | — | — |
| needs MEME binaries | yes | no | no | no | no | no |
| works offline | yes | yes | yes | yes | yes | no |

**Caveats.**

- One host was used: 4 CPUs, no GPU.
- Discovery was timed once and the other tasks 2 to 3 times.
- pystreme's GPU path was not measured.
- ToolUniverse was measured against a local stand-in for meme-suite.org, not
  the service itself.
- The KLF/SP judge for C6 and C8 uses JASPAR names. A motif it counts as
  "matching no true motif" is not necessarily a false one.
