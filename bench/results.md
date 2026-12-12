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
