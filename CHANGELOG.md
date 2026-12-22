# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions: SemVer.

## [Unreleased]

### Fixed

- **The `command:` line in a failure message can be pasted back into a shell.** It
  joined the arguments with spaces, so a path like `my data/seqs.fa` read as two
  arguments. All five wrappers now quote it as a shell needs.
- **README: `expect_min` belongs to `.require()`, not `verify_meme_db`.** The call the
  README described raised `TypeError`. The stale count of tests is gone.
- **`run_fimo_parallel` gives the same file for every `n_chunks`.** Records are dealt
  to chunks round-robin, and the chunk outputs were concatenated chunk by chunk, so
  the merged `fimo.tsv`'s row order changed with `n_chunks`. Rows are now merged in
  the order one `fimo --text` over the whole FASTA prints them: motif by motif (in
  motif-file order), records in input order. Checked against FIMO 5.5.9 for
  `n_chunks` 1 to 40.
- **`run_fimo_parallel` scans a Latin-1 or "UTF-8 with BOM" FASTA.** The FASTA, the
  chunk outputs and FIMO's stderr were decoded as strict UTF-8, so a sequence name
  FIMO accepts (`s\xe91`) raised `UnicodeDecodeError`; non-UTF-8 bytes are now copied
  through unchanged. A leading byte-order mark made the first line `\ufeff>s1`, not a
  header, so the first record was never scanned; it is now dropped.
- **`run_fimo_parallel` refuses bad input before doing any work.** A `thresh` FIMO
  reads as 0 (`"le-4"`, `"abc"`, `0`, a negative, `nan`, a bool) made every chunk
  report no hits; it now raises `ValueError`. A missing motif file launched one FIMO
  per chunk, all failing; it now raises `FileNotFoundError`, as `run_fimo` does. A
  missing `fimo` is now reported before the FASTA is copied into chunk files.
- **A failed `run_fimo_parallel` chunk names its command.** Each failure in the
  `FimoError` message is followed by `command: ...`, which gives the chunk's input
  file and can be re-run, as `run_fimo` already reports.
- **A `run_fimo_parallel` interrupted while merging leaves no `fimo.tsv`.** The merge
  writes `fimo.tsv` in place, and an interrupt or a full disk part-way left a table
  with only its header, or with hits missing, although the call raised and is
  documented to leave none. The unfinished file is now removed. `merge_fimo_tsvs`
  does the same.
- **`merge_fimo_tsvs` streams.** It held every part's lines in memory at once; the
  merge now copies one line at a time (each part is held open until it ends).
- **`build_feature_matrix("g1", ...)` is the matrix for gene `g1`.** A bare string
  was iterated, giving genes `"g"` and `"1"` and an all-zero matrix; it is now one ID,
  as `verify_tools` reads a bare tool name. The same holds for `motif_ids`.
- **`run_ame` returns an empty table when no motif passes the report threshold.**
  AME 5.5.9 prints no header in that case, only a blank line and its provenance
  trailer, and exits 0; `run_ame` raised `AmeError` ("exited 0 but produced no results
  table"), although `read_ame`'s docstring promises an empty frame and `run_sea`
  returns one for the same configuration. `ame.tsv` is now the columns every method
  emits (`AME_DTYPES`) followed by AME's own output, and `read_ame` reads it as an empty
  frame. Output that only looks like it (no trailer, or a line that is not a `#`
  comment) still raises.
- **`run_ame` refuses `evalue_report_threshold` <= 0 or NaN, and a str `extra`,
  before launching AME.** AME 5.5.9 accepts a threshold of 0, -1 or `nan`, reports
  nothing and exits 0, which reads as "nothing enriched". A str `extra` was split into
  one argument per character (AME exits 1 with its usage). They now raise
  `ValueError` and `TypeError`, as `run_sea` does for the same mistakes. Behaviour
  change: `evalue_report_threshold=0` used to reach AME.
- **A failed `run_ame` leaves no `ame.tsv`, including the one AME wrote itself.**
  Under `--oc` (`text=False`), AME writes `<outdir>/ame.tsv` before it fails
  (bioconda 5.5.9 leaves 0 bytes and exits 1 on its HTML template; a header-only file
  reads as "nothing enriched"). It is now removed whenever `run_ame` does not return,
  including when AME is killed or the call is interrupted. Behaviour change: until now
  that file stayed in place, and this was documented as an open question. AME's other
  files in `outdir` are not touched.
- **`verify_meme_db` reports a path too long to stat as absent instead of raising.**
  It is documented "Does not raise", but on Python < 3.14 it checked the path with
  `Path.is_file()`, which re-raises every `OSError` except "no such file", so a name
  over the filesystem's limit leaked `OSError: [Errno 36] File name too long`. It now
  uses `os.path.isfile`, as `Path.is_file` itself does from 3.14 on: the record says
  `exists=False` and `require()` raises the usual `FileNotFoundError`.
- **README "Use" discovery example now imports `run_fimo`.** Its last statement
  calls `run_fimo(...)`, but the block's only import line did not bind it, so the
  example copied as written raised `NameError` after the whole scan had run. The
  q-value section now imports `run_fimo` itself.
- **An empty `meme_bin` argument is unset, like an empty `MEME_BIN`.** `meme_bin=""`
  was read as `Path("")`, which is the current directory, so `find_tool`,
  `verify_tools`, `require_tools` and every `run_*` wrapper used a `streme` (or
  `fimo`, ...) found in whatever directory the process ran in before trying
  `MEME_BIN` or PATH. A caller passing `cfg.get("meme_bin", "")` ran a binary planted
  in its data directory. `meme_bin=""` now falls back to `MEME_BIN`, then PATH. To
  search the current directory, pass `meme_bin="."`.
- **`find_tool` names a candidate it rejected instead of reporting the tool
  "not found".** A `streme` in `meme_bin` that exists but cannot be run (a failed
  download saved with mode 0644, or a directory of that name) was reported as
  "not found (searched: DIR, PATH)", which sends the reader to a directory that
  plainly holds the file. The message is now
  `MEME-suite tool 'streme' rejected: DIR/streme exists but is not executable (...)`,
  or `... is a directory, not an executable (...)`. It is still a
  `MemeToolNotFound`. The message for a tool that is truly absent is unchanged.
- **`read_sea` and `read_ame` read a table whose motif path or motif name is not
  UTF-8.** SEA and AME copy the motif file's path (`DB`, `motif_DB`) and motif
  names into their table byte for byte, and `run_sea`/`run_ame` write those bytes
  out exactly; the readers then opened the file with the locale's codec, strictly,
  so a successful run on a motif file under a latin-1 directory, or with a latin-1
  byte in a motif alt-ID, raised `UnicodeDecodeError`, and under a latin-1 locale a
  UTF-8 path came back garbled (`cafÃ©`). Tables are now read as UTF-8 with
  surrogateescape whatever the locale: a UTF-8 path reads as itself, and an
  undecodable byte survives as its stand-in, so the cell equals `str()` of the
  `Path` the caller passed.
- **`read_sea` and `read_ame` refuse a 0-byte table naming it.** They leaked
  pandas' `EmptyDataError: No columns to parse from file`, the one refusal that did
  not name the file; they now raise `ValueError("<path> is not a MEME results
  table: it has no header line")`. `EmptyDataError` is a `ValueError`, so an
  existing `except ValueError` still catches it.
- **MEME tables return the double nearest each printed value on pandas < 3.1.**
  pandas' default float parser before 3.1 is not correctly rounded: `read_ame`
  returned AME's `1.62e-94` as `1.6199999999999998e-94`, and `read_tomtom` and
  `build_feature_matrix` could be one ULP off the same way. Their shared options
  now ask for `float_precision="round_trip"` on pandas < 3.1; 3.1, whose default is
  correctly rounded and which deprecates that option, is left as is.
- **`run_sea(text=False)` no longer leaves a header-only `sea.tsv` behind when SEA
  fails.** Under `--oc` SEA writes `sea.tsv` itself; the bioconda 5.5.9 build writes
  the header, then exits 1 on its broken HTML template. `run_sea` raised `SeaError`
  but left that file, which `read_sea` reads as "no motif enriched". The table is now
  removed however the run ends (non-zero exit, a kill, Ctrl-C), so a run that raises
  leaves no `sea.tsv`.
- **`run_sea` accepts a control FASTA whose relative path starts with `-`.** SEA
  passes the control on to `fasta-get-markov`, which read `-c.fa` as an unknown
  option, so SEA exited 1. Such a path is now sent as `./-c.fa`; every other path is
  sent unchanged.
- **`run_fimo` keeps the hits of a motif whose ID starts with `#`.** The default
  (`--oc`) mode dropped every line of `fimo.tsv` starting with `#` as a comment, so
  every hit row of a motif named `#1` vanished and `build_feature_matrix` read "no
  hit". Only FIMO's provenance trailer (the blank line and `#` lines that end the
  file) is now dropped.
- **`run_fimo --oc` copies `fimo.tsv` byte for byte, and a copy that fails leaves
  nothing at `out_tsv`.** The copy decoded strictly in the locale's codec, so a
  Latin-1 sequence name -- or a non-UTF-8 directory quoted in FIMO's trailer --
  raised `UnicodeDecodeError` on a successful scan, and a copy that stopped part-way
  (that error, a full disk, Ctrl-C) left a truncated table that read as fewer hits.
- **FIMO's stderr is decoded without failing.** A Latin-1 byte FIMO quoted on stderr
  raised `UnicodeDecodeError` in place of a `--text` scan's result or FIMO's own
  error. A zero exit without `fimo.tsv` now also carries FIMO's stderr, when there is
  any.
- **A `run_fimo` that raises before launching FIMO leaves nothing at `out_tsv`.** A
  missing input or `fimo` binary raised before the earlier run's table was removed,
  against the docstring.
- **`run_fimo` refuses a `thresh` FIMO reads as 0 and a `max_stored_scores` below
  1.** FIMO reads `--thresh` with C's `atof`, so a typo (`le-4`), `0`, a negative or
  `nan` became "report nothing" and the scan returned an empty "no hits" table; it
  ignores `--max-stored-scores` below 1, so there was no cap at all. Both now raise
  `ValueError` before FIMO starts.
- **`run_fimo` scans an input whose relative path starts with `-`.** It reached FIMO
  as an option; it is now passed as `./-name`.
- **Concurrent `--oc` scans to `hits.tsv` and `hits.txt` in one directory no longer
  share a work directory** and read each other's hits. A `.tsv` output keeps its
  `.<stem>_fimo_oc`; any other name now uses `.<name>.fimo_oc`.
- **`run_fimo(text=True)` no longer writes through a symlink planted at
  `.<name>.part`.** The partial-output file is removed and created anew (`O_EXCL`),
  so FIMO's output cannot overwrite the link's target.
- **`match_count`'s default outdir is one per comparison.** It was named
  `tomtom_vs_<dir>` from the target's directory alone, so `nulls/null_1.meme` and
  `nulls/null_2.meme`, `shuffle_1/out/streme.txt` and `shuffle_2/out/streme.txt`, or
  two queries in one directory against one target ran in one directory: each
  comparison deleted the last one's `tomtom.tsv`, and concurrent calls could read each
  other's table and return the wrong count. The default is now
  `tomtom_<query>_vs_<dir>_<stem>_<code>` (no `<stem>` for STREME's generic
  `streme.txt`), where the 12-digit code comes from the query's file name and the
  target's path relative to the query. Behaviour change: every default outdir has a new
  name (`Q1.meme` against `db/planted.meme` gives `tomtom_Q1_vs_db_planted_<code>`, not
  `tomtom_vs_db`), so a rerun writes beside an older version's directory instead of
  replacing it; pass `outdir` to keep a fixed name.
- **`run_streme` interrupted mid-run no longer leaves a 0-byte `streme.txt`.** STREME
  truncates `streme.txt` before it reads a sequence, and the file was removed only
  after a non-zero exit. Ctrl-C (`KeyboardInterrupt`) or any other exception out of
  `subprocess.run` left it behind, where it reads as "no motifs found". It is now
  removed however a launched run fails; the exception reaches the caller unchanged.
- **`run_streme`'s "exited 0 but wrote no streme.txt" error carries the command and
  STREME's stderr**, as its non-zero-exit error already did. They were dropped, and
  stderr is the only place STREME says why it wrote nothing.
- **`run_streme` refuses `extra` given as one string** (`TypeError`, as `run_sea`
  does) instead of sending each character as its own argument. An empty string still
  adds nothing.
- **`run_streme` takes a primary or control FASTA whose relative name starts with
  `-`.** STREME hands the control to `fasta-get-markov`, which read `-c.fa` as an
  option, so the run failed. Such paths are now sent as `./-c.fa`; the returned path
  is unchanged.
- **`run_tomtom` keeps its promise that a run that raises leaves no `tomtom.tsv`.**
  An earlier run's table was removed only just before launch, so a run refused for
  a missing query or target file, or a missing `tomtom` binary, left it in place; and
  a table written by a TOMTOM that then failed, was killed or was interrupted stayed
  behind after the error. The earlier table is now removed first, and this run's is
  removed however the run fails. `tomtom.html` and `tomtom.xml` are untouched.
- **`run_tomtom` passes a relative query or target path starting with `-` as a
  file.** TOMTOM has no `--` and read such a path as an option (a target named
  `-evalue` turned `-thresh` into an E-value threshold and exited 0); it is now
  passed as `./-evalue`.
- **`run_tomtom` and `match_count` handle non-UTF-8 bytes in TOMTOM's output.** A
  failure message quoting a non-UTF-8 path raised `UnicodeDecodeError` instead of
  `TomtomError`, and `read_tomtom` (so `match_count`) raised it on a successful
  comparison under a non-UTF-8 directory, which TOMTOM's provenance trailer quotes.
  stderr is now decoded as UTF-8 with such bytes spelled out (`\xe9`), and
  `read_tomtom` reads UTF-8 whatever the locale, keeping undecodable bytes.
- **`run_tomtom`'s "exited 0 but wrote no tomtom.tsv" error carries the command and
  TOMTOM's stderr**, as its non-zero-exit error and SEA's and AME's already did.
- **`from memewrap.tomtom import *` provides `read_tomtom`**, which the package
  exports from that module.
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
  FIMO 5.5.9, 4 chunks took 73 s against 91 s for one process. Every chunk's stderr
  is now drained at once, each on its own thread; on a slower host the same scan
  took 254 s in 4 chunks against 828 s for one process, with the same rows. A
  failed chunk's message still ends with the last 400 characters of its stderr.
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
- **`read_tomtom` keeps a row whose motif ID starts with `#`.** TOMTOM accepts
  `MOTIF #1` and writes "#1" at the start of its rows, and the row was dropped as if it
  were TOMTOM's `#` provenance trailer, so `match_count` did not count that motif (0
  instead of 1 for a motif matching itself). `read_tomtom` now reads the lines that
  hold a tab (TOMTOM's header and rows; its blank separator and trailer hold none).
  Seen with bioconda TOMTOM 5.5.9. `read_sea`, `read_ame` and `build_feature_matrix`
  are unchanged.
- **`match_count` refuses a NaN `q_thresh` or `tomtom_thresh` with `ValueError`.** NaN
  passed the `tomtom_thresh >= q_thresh` check (every comparison with it is false): a
  NaN `q_thresh` returned 0 whatever TOMTOM found, and a NaN `tomtom_thresh` reached
  TOMTOM as `-thresh nan`.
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

- **`run_streme` raises `StremeError`, not `UnicodeDecodeError`, when STREME's output
  is not UTF-8.** STREME names a bad sequence letter by its first byte alone, so a
  primary or control FASTA with a non-ASCII character in a sequence (a stray `µ` or
  curly quote) makes it print `unknown letter '\xc2'`, which is not UTF-8. The strict
  decode inside `subprocess.run` raised `UnicodeDecodeError`, which dropped STREME's
  message and skipped the cleanup, so the 0-byte `streme.txt` STREME leaves stayed in
  `outdir` to be read as "no motifs found". STREME's output is now decoded as UTF-8
  with undecodable bytes shown as `\xNN`; the run raises `StremeError` carrying the
  message and leaves no `streme.txt`. Seen with bioconda STREME 5.5.9.
- **`run_streme` refuses an `nmotifs` that is not a whole number instead of silently
  running a significance-based search.** STREME reads `--nmotifs` as a C integer
  prefix, so `nmotifs=True`, `0.5`, `nan` or `inf` reached it as text it reads as 0,
  which means "no count, stop on `--thresh`": a count-based run came back as a
  significance-based one (4 motifs instead of 1 on the test corpus), and `2.5` ran as
  2. These now raise `ValueError` ("nmotifs must be a whole number, got ...") before
  STREME starts. A whole number of any numeric type (`1.0`, `numpy.int64(3)`) is sent
  as the decimal integer (`--nmotifs 1`, not `--nmotifs 1.0`); STREME's result for it
  is unchanged. Seen with bioconda STREME 5.5.9.
- **`run_streme` no longer creates `outdir` when STREME cannot be found.** The binary
  was looked up after the output directory (and its parents) had been made, so a
  `MemeToolNotFound` left a new, empty directory behind, against the docstring's
  promise that a run refused before launch leaves `outdir` as it was. The exception and
  its message are unchanged.

- **`find_tool` returns an absolute path, so the binary it checked is the one that
  runs.** A relative `meme_bin=`, `MEME_BIN` or `PATH` entry came back relative, and
  `meme_bin="."` (or `MEME_BIN=.`) came back as the bare name `streme`, which every
  wrapper passed to `subprocess.run` and exec looked up on `PATH`: the `./streme` that
  was verified was not the binary that ran, or nothing ran. The path is now made
  absolute against the working directory at lookup time (`..` and symlinks are kept as
  given, not resolved). Behaviour change: `find_tool`, `verify_tools` and
  `require_tools` return absolute paths where they returned relative ones; error
  messages are unchanged.
- **`meme_bin=` accepts any `os.PathLike` and bytes paths.** It was read with `str()`,
  which for an `os.PathLike` other than `pathlib.Path` is its repr and for bytes is
  `"b'...'"`; that directory never exists, so the lookup fell back to `PATH` and
  returned a different `streme` from the one the caller pointed at.
- **`verify_tools` no longer raises `OSError`.** A name longer than the filesystem's
  limit (`ENAMETOOLONG`) or a `meme_bin` the user cannot traverse (`EACCES`) made the
  directory probe raise out of `verify_tools`, `find_tool` and `require_tools`, so one
  bad name failed the whole batch. Such a path now counts as not executable there:
  `PATH` is tried next, `verify_tools` reports that name alone as `None`, and
  `find_tool` / `require_tools` raise `MemeToolNotFound` naming it. Behaviour change:
  an unreadable `meme_bin` no longer stops the lookup with `PermissionError`; a tool on
  `PATH` is used instead, as for a `meme_bin` without the tool.
- **`verify_tools("streme")` / `require_tools("streme")` look up one tool.** A bare
  string was iterated as its characters, so `require_tools("streme")` raised
  "missing MEME-suite tools: ['s', 't', 'r', 'e', 'm']" with `streme` installed.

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
  read as provenance and dropped (except by `read_tomtom`; see above).
- **`run_ame` no longer leaves an `ame.tsv` behind when AME exits 0 without a
  table.** In text mode `run_ame` wrote AME's stdout to `<outdir>/ame.tsv` before
  checking that it was a table, so after raising `AmeError` ("exited 0 but produced no
  results table") it left AME's stdout there: `5.5.9` for `--version` in `extra`
  (bioconda MEME 5.5.9), or a table behind a blank line, which `read_ame` reads as a
  result. Stdout is now written only when it is a table, as `run_sea` has done since
  the same fix. The exception and its message are unchanged.
- **`run_ame` accepts a relative sequence or motif path that starts with `-`.** AME
  reads its inputs positionally and has no `--` separator. A sequence file named
  `-p.fa` (or `./-p.fa`, which `Path` shortens to `-p.fa`) was parsed as options:
  AME 5.5.9 printed its usage and exited 1, and the wrapper raised `AmeError` for a
  file that exists. Such paths are now passed as `./-p.fa`. Other paths reach AME
  unchanged.
- **`run_ame` no longer raises `UnicodeDecodeError` when AME prints bytes that are not
  UTF-8.** AME copies motif IDs into its table byte for byte, and prints motif file
  names on stderr. So a Latin-1 motif file, or a file name that is not UTF-8, made
  `run_ame` raise `UnicodeDecodeError` even when AME succeeded, or in place of
  `AmeError` when it failed. AME's table is now copied to `ame.tsv` as bytes, without
  decoding, so text mode and `--oc` write the same bytes. Stderr is decoded as UTF-8
  with replacement characters, for the `AmeError` message only. A UTF-8 table is
  unchanged, except that `\r` is no longer translated to `\n` (AME 5.5.9 on Linux
  prints none). `read_ame` still reads `ame.tsv` as text in the locale's encoding, so
  under a UTF-8 locale it raises `UnicodeDecodeError` on such a table; the file itself
  is intact.
- **`verify_meme_db` no longer raises when the file disappears while it is checked.**
  It asked `is_file()` and then read the path, so a file removed, or replaced by a
  directory, in between (a concurrent cleanup or re-download) raised
  `FileNotFoundError`, `IsADirectoryError` or `NotADirectoryError` from a function
  documented not to raise. That case now returns the same `exists=False` record as a
  path that was never there. Any other read error, such as `PermissionError`, still
  propagates.
- **`verify_meme_db` reads its header and `MOTIF` lines one line at a time.** Both
  patterns joined the keyword to its value with `\s+`, which also matches a line
  break. A bare `MEME version` line therefore reported the next line's first word as
  the version (`meme_version='ALPHABET='`, so `ok` and `require()` passed a file with
  no version), and a bare `MOTIF` line, which has no identifier, was counted as a
  motif, so `n_motifs` and `require(expect_min=...)` overcounted. CRLF files behaved
  the same way. The separator is now whitespace other than a line break: spaces and
  tabs work as before, and well-formed databases give the same record.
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
