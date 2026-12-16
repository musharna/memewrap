# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions: SemVer.

## [Unreleased]

### Fixed

- **`run_fimo` no longer returns an earlier run's hits when FIMO writes no table.**
  The default (`--oc`) mode copies `fimo.tsv` out of a work directory beside
  `out_tsv` (`.<stem>_fimo_oc`) that is kept between runs, and its "FIMO exited 0 but
  wrote no fimo.tsv" check only asked whether the file existed. A rerun whose FIMO
  exited 0 without writing one passed the check with the earlier run's `fimo.tsv` and
  returned those hits as this run's. That `fimo.tsv` is now removed before FIMO starts,
  so such a run raises `FimoError` as intended. Nothing else in the work directory is
  touched.
- **`run_fimo` refuses an `out_tsv` that is one of its inputs instead of deleting it.**
  `run_fimo` removes `out_tsv` before FIMO starts (so a failed run leaves no table),
  and takes its three paths positionally: with `out_tsv` and `motifs` swapped and a
  table from an earlier run in place, both input checks passed and the motif file was
  deleted. An `out_tsv` that names the FASTA's or the motif file's directory entry
  (directly, or through a symlinked directory) now raises `ValueError` before anything
  on disk changes. A symlink *to* an input is still accepted as `out_tsv`: it is
  replaced, and the input it pointed to is left whole.
- **`run_fimo(text=True)` no longer leaves `.<name>.part` behind when FIMO never
  finishes.** The partial-output file was removed only on a non-zero exit. When
  `subprocess.run` raised instead -- a `fimo` the system cannot execute (`OSError`,
  e.g. a truncated or wrong-architecture binary), or Ctrl-C during a scan -- it stayed
  beside `out_tsv`. It is now removed however the run ends; the exception reaches the
  caller unchanged.
- **A `run_fimo_parallel` scan that raises no longer leaves FIMO processes running.**
  Chunks are launched one after another and then waited for. If a launch raised --
  `OSError: [Errno 24] Too many open files` once `n_chunks` meets the open-file limit
  (each chunk holds two descriptors) -- or the wait was interrupted (Ctrl-C), every
  chunk already started kept scanning, unwaited, with its output file open. They are
  now killed, reaped and closed before the exception reaches the caller, unchanged.
- **`run_fimo_parallel` chunks no longer wait on each other's stderr.** Each chunk's
  stderr was a pipe, read only when the collection loop reached that chunk. FIMO
  writes about 70 bytes of stderr per motif while it scans, so with more than about
  900 motifs every chunk after the first filled its 64 KiB pipe and stopped mid-scan
  until the chunks before it had finished. On 400 sequences x 3,000 motifs with
  FIMO 5.5.9, 4 chunks took 73 s against 91 s for one process; they now take 24 s,
  with the same rows. Stderr now goes to an unnamed temporary file per chunk, and a
  failed chunk's message still ends with the last 400 characters of it.
- **`build_feature_matrix` fills every copy of a repeated gene or motif ID.** An ID
  listed twice in `gene_ids` (or `motif_ids`) kept its scores only in its last
  position; each earlier copy was all zeros, which reads as "no hit". The matrix is
  still shaped and ordered exactly as the lists are, and every copy now carries the
  same scores. Matrices for lists without repeats are unchanged.
- **`build_feature_matrix` keeps hits on sequences and motifs named `NA`, `None`,
  `null`, `nan`, `N/A`, ...** pandas reads those names as missing values by default,
  and a missing value matches no ID, so every hit on such a sequence or motif was
  dropped and its row or column read as "no hit". FIMO 5.5.9 prints these names back
  exactly as written. Fixed by reading FIMO's ID columns as text (the identifier entry
  below); regression tests cover each of pandas' 18 missing-value spellings, and a
  sequence named `NA` and a motif named `null` against real FIMO.
- **`run_sea` refuses `extra` given as one string instead of dropping it.**
  `extra="--noseqs"` was appended as `list(extra)`, eight one-character arguments, and
  SEA 5.5.9 ignores stray positional arguments and exits 0, so the flags were lost and
  the run looked fine. A non-empty `str` or `bytes` `extra` now raises `TypeError`
  before SEA starts. Behaviour change: code that passed a string there, and got a run
  without those flags, now gets `TypeError`. An empty string still adds nothing.

- **`run_sea(thresh=nan)` raises `ValueError` instead of running with no threshold.**
  NaN fails every comparison, so it passed both of `run_sea`'s range checks and was
  sent as `--thresh nan`, which SEA 5.5.9 takes as no threshold: it reports every
  motif, however poor, and exits 0. NaN is now refused as `thresh` out of range, as
  the docstring says, with the message `thresh must be positive, got nan`.

- **`run_sea` no longer raises `UnicodeDecodeError` when SEA's output is not UTF-8.**
  SEA copies motif names and file paths into its stdout and stderr byte for byte, and
  `run_sea` decoded both as the locale's text, strictly. One latin-1 byte in a motif's
  name or in a motif file's path (Linux paths are bytes) raised `UnicodeDecodeError`
  from a run SEA had completed, with no table written, and from a failed run in place
  of `SeaError`. `run_sea` now writes SEA's table back byte for byte, and `SeaError`
  quotes SEA's stderr with such a byte spelled out (`\xb5`). Seen on bioconda SEA
  5.5.9. `read_sea` still reads the table as text in the locale's encoding, so it
  raises on such a table.

- **Motif IDs, sequence names and motif-file paths are read back as MEME printed
  them.** `read_tomtom`, `read_sea`, `read_ame` and `build_feature_matrix` read MEME's
  unquoted tables with pandas' CSV defaults, which treat some legal names as syntax.
  On bioconda MEME 5.5.9 output: a `#` anywhere in a motif ID, or in the motif file's
  path (SEA's `DB`, AME's `motif_DB`), made `read_sea`/`read_ame` raise "Integer column
  has NA values" and cut `read_tomtom`'s row short, so `match_count` did not count that
  motif; an ID starting with `"` merged rows; `NA`, `null`, `None` and `nan` became
  missing values; and all-numeric sequence names or motif IDs became numbers, so
  `build_feature_matrix` returned all zeros for a scan of sequences named `4609`.
  Identifier columns are now read as text, quoting is off, and only lines that START
  with `#` (MEME's provenance trailer) are dropped. Behaviour changes: `read_tomtom`'s
  `Query_ID`/`Target_ID` are now always strings (`"1"`, not `1`); `build_feature_matrix`
  matches `str(id)` against FIMO's names, so numeric IDs still find all-numeric names
  and `"0012"` no longer equals `12`. A row whose first field begins with `#` is still
  read as provenance and dropped.
- **`run_ame` no longer leaves an `ame.tsv` behind when AME exits 0 without a
  table.** In text mode `run_ame` wrote AME's stdout to `<outdir>/ame.tsv` before
  checking that it was a table, so after raising `AmeError` ("exited 0 but produced no
  results table") it left AME's stdout there: `5.5.9` for `--version` in `extra`
  (bioconda MEME 5.5.9), or a table behind a blank line, which `read_ame` reads as a
  result. Stdout is now written only when it is a table, as `run_sea` has done since
  the same fix. The exception and its message are unchanged.
- **A TOMTOM run that raises no longer leaves an earlier run's `tomtom.tsv` in its
  output directory.** TOMTOM leaves `-oc` untouched when it fails, so after a good run
  into `outdir`, a failed rerun into the same directory (a permutation test reuses one)
  raised `TomtomError` but left the earlier `tomtom.tsv` there to be read as this run's
  matches. A rerun that exited 0 without writing a table was worse: it returned the
  earlier table's path instead of raising. `run_tomtom` (and so `match_count`) now
  removes `<outdir>/tomtom.tsv` before TOMTOM starts. The exceptions and their messages
  are unchanged; an earlier `tomtom.tsv` in `outdir` is removed even if the new run
  fails. TOMTOM's `tomtom.html` and `tomtom.xml` from an earlier run are still left in
  place. Seen with bioconda TOMTOM 5.5.9.

- **`build_feature_matrix` returns the zero matrix for a scan with no hits instead of
  raising.** FIMO writes nothing at all, not even its header, when it finds no hit: an
  empty stdout under `--text`, and a `fimo.tsv` of comments only under `--oc`, which
  `run_fimo` strips to an empty file. `run_fimo` (both modes) and `run_fimo_parallel`
  therefore returned an empty file, and `build_feature_matrix` raised pandas'
  `EmptyDataError` on it. It now returns the all-zero `(n_genes, n_motifs)` matrix its
  docstring promised. Seen on bioconda MEME 5.5.9. The returned files are unchanged.
- **A FIMO run that raises no longer leaves a table where its results would be.**
  `run_fimo(text=True)` opened `out_tsv` before starting FIMO, so a failed run left
  FIMO's partial stdout there (an empty file for a fatal error, which now reads as "no
  hits"). `run_fimo` in `--oc` mode and `run_fimo_parallel` left an earlier run's table
  at `out_tsv` / `<outdir>/fimo.tsv` when a rerun failed. Both functions now remove an
  earlier table before FIMO starts, and `--text` output is streamed to
  `.<name>.part` beside `out_tsv` and renamed into place only after a zero exit. The
  exceptions and their messages are unchanged; a failed run's partial stdout is no
  longer kept, and an earlier table at the output path is removed even if the new run
  fails.
- **`run_streme` no longer returns an earlier run's `streme.txt` as this run's.** When
  STREME exits 0 without writing to `--oc` (`--text` or `--o` in `extra`), a
  `streme.txt` left in `outdir` by an earlier run passed the wrapper's "STREME wrote
  its output" check and was returned, carrying the earlier run's motifs and command
  line. On a failed rerun, that earlier file (or the 0-byte one STREME leaves for a bad
  sequence) stayed at the output path. `run_streme` now removes `<outdir>/streme.txt`
  before STREME starts and again after a non-zero exit, so such a run raises
  `StremeError` ("exited 0 but wrote no streme.txt") and a failed run leaves no
  `streme.txt`. Seen on bioconda MEME 5.5.9. Behaviour change: an earlier run's
  `streme.txt` in `outdir` is deleted when a new run starts, even if the new run then
  fails; STREME's other files there are not touched. Messages are unchanged.

- **`run_sea` no longer leaves a `sea.tsv` behind when it raises.** In text mode, when
  SEA exited 0 without printing a table (`--version` in `extra` does this), `run_sea`
  raised `SeaError` but had already written SEA's stdout to `<outdir>/sea.tsv`, at the
  path the error says holds no table. Stdout is now written only once it is a table.
  The exception and its message are unchanged; SEA's stdout from such a run is no
  longer kept. `text=False` is unchanged: there SEA writes the file itself.

## [0.3.0] - 2026-09-18

### Added

- **`run_sea` / `read_sea`** (`memewrap.sea`): SEA enrichment of known motifs in primary
  vs control sequences. Returns the `sea.tsv` path; `read_sea` parses it with declared
  dtypes (`SEA_DTYPES`: PVALUE, EVALUE, QVALUE and their logs as float64, counts as
  int64, IDs as strings), drops the trailing `#` provenance block, and returns a typed
  empty frame for a header-only table. `thresh` + `threshold_on="evalue"|"qvalue"|"pvalue"`
  replace SEA's two combinable flags; a q/p threshold above 1 is refused before launch.
- **`run_ame` / `read_ame`** (`memewrap.ame`): the same for AME (`p-value`,
  `adj_p-value`, `E-value`; AME reports no q-value). `control` is a required keyword --
  a FASTA, `AME_SHUFFLE`, or an explicit `None` -- because `ame` without `--control`
  ranks by input order instead of shuffling and exits 0 (measured on 5.5.9: p = 0.07
  for a motif planted in 90% of sequences, against 4.4e-97 with a control file).
- Both default to `--text`, writing stdout to `<outdir>/sea.tsv` / `ame.tsv` only after
  a zero exit and removing any earlier table first. `text=False` runs `--oc`. Observed
  on bioconda MEME 5.5.9 build `pl5321he99cc7f_1`, locally and on a fresh CI install: `sea --oc` and `ame --oc`
  exit 1 with "Template does not contain data section" after writing a header-only TSV.
- `ENRICHMENT_TOOLS = ("sea", "ame")`. `DEFAULT_TOOLS` is unchanged, so `require_tools()`
  behaves as before on MEME installs older than 5.4.0, which have no `sea`.
- Real-execution tests against a two-motif database (planted + decoy): the planted motif
  is significant and the decoy is not; a control set carrying the motif makes `control`
  observable; thresholds, seed and method are each shown to reach the binary. Run against
  MEME 5.5.9 and 5.4.1. 23 mutants run, all killed after one test fix (see README).
- `packaging/bioconda/meta.yaml`: DRAFT recipe, not submitted, not linted, not built.

### Changed

- CI's tool-visibility step now also requires `sea` and `ame`.

## [0.2.0] - 2026-09-16

### Fixed

- **`run_fimo` now produces q-values.** Both FIMO paths hardcoded `--text`, which
  streams hits but skips FIMO's q-value computation; the `q-value` column was emitted
  with every cell empty, and `pd.read_csv` turned that into NaN with no signal. Verified
  against FIMO 5.5.9: `--text` → empty column; `--oc` → populated. Found by an
  independent review panel on 2026-09-15.

### Changed

- `run_fimo(...)` runs FIMO in normal `--oc` mode by default and copies its `fimo.tsv`
  (trailing `#` provenance comments stripped) to `out_tsv`. New keyword `text=True`
  restores the previous streaming behaviour; new keyword `max_stored_scores`
  (default 100 000, FIMO's own default) is passed through because normal mode drops the
  weakest hits beyond it.
- `run_fimo_parallel` still uses `--text` — that is what makes it parallel — and now
  emits a `UserWarning` (`NO_QVALUES_IN_TEXT_MODE`) on every call stating that its
  q-value column is empty by construction.

### Added

- Real-execution tests: default `run_fimo` yields non-empty q-values in [0, 1] and
  `text=True` yields none, in one test; `run_fimo_parallel` warns. Both were run against
  0.1.0 first and failed for the stated reason.

## [0.1.0] - 2026-09-02

Initial release: STREME, TOMTOM, FIMO wrappers; header-loss fix in the chunk merge.
