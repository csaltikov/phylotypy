# Command Line Interface (CLI) Reference

## Building and reusing a classifier database

You can save the classifier (a pickle file) and reuse it later by specifying `--save-db`:

```shell
phylotypy classify --input dna_moving_pictures.fasta \
                   --db rdp_16S_v19.dada2.fasta \
                   --save-db rdp_classifer.pickle \ # set the path
                   --out classied_seqs.tsv \
                   --verbose

# resuse on another run saves time since the db is already built
phylotypy classify --input my_sequences.fasta \
                   --db rdp_classifer.pickle \
                   --out classied_my_seqs.tsv \
                   --verbose
```

Or build the database up front with `phylotypy build` and pass it to `classify` later — see the `phylotypy build --help` output below.

## Reproducible results: `--seed`

The bootstrap confidence scores come from random sampling, so two runs on the same
data can differ by a point or two of confidence. A sequence sitting right at the
`--min-consensus` cutoff can even switch between a name and `_unclassified`. Pass
`--seed` to make a run repeatable:

```shell
phylotypy classify -i rep-seqs.qza -d rdp_classifer.pickle -o classified_seqs.tsv --seed 2112
```

Rerunning with the same seed, input, database and options (`--num-bootstrap`,
`--kmer-size`) gives identical results, confidences included. Report the seed in
your methods so others can reproduce your classifications. From Python, pass
`seed=` to `classifier.classify_sequences()`.

The samples are drawn for all sequences together, so a sequence classified alone,
or alongside a different set of sequences, gets different samples even with the
same seed.

## Terminal report

Add `--terminal-report` (or the shorter `--t-report`) to print a bar chart of the
classifications right after the results file is written. It summarizes at the
phylum level by default:

```shell
phylotypy classify --input dna_moving_pictures.fasta \
                   --db rdp_classifer.pickle \
                   --out classified_seqs.tsv \
                   --t-report
```

```text
Phylum-level summary  770 sequences · 20 taxa (19 named)
────────────────────────────────────────────────────────────────────────────────
Bacillota              ████████████████████████████████████████████  277  36.0%
Pseudomonadota         ███████████████████████▉                      150  19.5%
Bacteroidota           █████████████████████▊                        137  17.8%
Bacteria_unclassified  ██████████▋                                    67   8.7%
Actinomycetota         ██████████                                     63   8.2%
Fusobacteriota         ███▋                                           23   3.0%
Cyanobacteriota        █▍                                              9   1.2%
Campylobacterota       █▏                                              7   0.9%
Verrucomicrobiota      █                                               6   0.8%
Plantae                █                                               6   0.8%
Spirochaetota          █                                               6   0.8%
Mycoplasmatota         ▌                                               3   0.4%
Planctomycetota        ▌                                               3   0.4%
Acidobacteriota        ▌                                               3   0.4%
Synergistota           ▍                                               2   0.3%
Other (5 taxa)         █▎                                              8   1.0%
────────────────────────────────────────────────────────────────────────────────
resolved at phylum: 703/770 (91.3%) · mean confidence 98.4
```

Bars are scaled to the longest row drawn, the `Other` row included, so a folded
tail that outweighs every individual taxon is shown as the largest bar rather
than being clamped to the top row's length — this matters at genus level and
below, where the tail is usually dominant.

The counts are numbers of sequences (ASVs/OTUs), **not read abundances**: a
phylum with 277 ASVs is 36% of your distinct sequences, not necessarily 36% of
your community. `*_unclassified` rows are drawn dim, and are excluded from the
"named" count in the header and from "resolved at <rank>" in the footer.

Use `--report-rank` for a different rank and `--report-top` to change how many
taxa are charted before the tail is folded into an "Other" row
(`--report-top 0` charts everything):

```shell
phylotypy classify -i asvs.fasta -d rdp_classifer.pickle -o classified.tsv \
                   --t-report --report-rank genus --report-top 25
```

The same report is available from the API, for example when working in a REPL:

```python
from phylotypy import classifier, terminal_report

classified = classifier.classify_sequences(seqs, database)
terminal_report.print_report(classified, rank="phylum", top=20)

# or capture it as a string (e.g. to write into a log)
text = terminal_report.render_report(classified, rank="genus", color=False, width=100)

# just the numbers, no chart
summary = terminal_report.summarize_rank(classified, "phylum")
summary.counts.head()
```

Color is used only when stdout is a terminal, and is disabled when `NO_COLOR` is
set, so piping or redirecting the output stays clean.

## `phylotypy report`

If you already have a classified results file (from `phylotypy classify`, with or
without `--t-report`), `phylotypy report` prints the same bar-chart summary from
that file directly, without re-classifying:

```shell
phylotypy report --input classified_seqs.tsv
```

```text
Phylum-level summary  770 sequences · 20 taxa (19 named)
────────────────────────────────────────────────────────────────────────────────
Bacillota              ████████████████████████████████████████████  277  36.0%
Pseudomonadota         ███████████████████████▉                      150  19.5%
Bacteroidota           █████████████████████▊                        137  17.8%
Bacteria_unclassified  ██████████▋                                    67   8.7%
Actinomycetota         ██████████                                     63   8.2%
Fusobacteriota         ███▋                                           23   3.0%
Cyanobacteriota        █▍                                              9   1.2%
Campylobacterota       █▏                                              7   0.9%
Verrucomicrobiota      █                                               6   0.8%
Plantae                █                                               6   0.8%
Spirochaetota          █                                               6   0.8%
Mycoplasmatota         ▌                                               3   0.4%
Planctomycetota        ▌                                               3   0.4%
Acidobacteriota        ▌                                               3   0.4%
Synergistota           ▍                                               2   0.3%
Other (5 taxa)         █▎                                              8   1.0%
────────────────────────────────────────────────────────────────────────────────
resolved at phylum: 703/770 (91.3%) · mean confidence 98.4
```

It accepts the same `--report-rank` and `--report-top` options as `--t-report`:

```shell
phylotypy report -i classified_seqs.tsv --report-rank genus --report-top 25
```

```shell
phylotypy report --help

usage: phylotypy report [-h] -i INPUT [--report-rank REPORT_RANK]
                        [--report-top REPORT_TOP]

options:
  -h, --help            show this help message and exit
  -i, --input INPUT     csv/tsv of the classified results
  --report-rank REPORT_RANK
                        taxonomic rank to summarize: kingdom, phylum, class,
                        order, family, genus or species (default: phylum)
  --report-top REPORT_TOP
                        maximum number of taxa to chart; the rest are folded
                        into an 'Other' row, 0 for no limit (default: 15)
```

## QIIME 2 `.qza` files

`phylotypy classify` reads QIIME 2 representative sequences
(`FeatureData[Sequence]`, such as the `rep-seqs.qza` from DADA2 or Deblur)
directly. You don't need QIIME 2 installed:

```shell
phylotypy classify --input rep-seqs.qza \
                   --db rdp_classifer.pickle \
                   --out classified_seqs.tsv
```

The sequence ids in the results are the QIIME 2 feature ids (the hashes), so the
results line up with your feature table.

To get the data out of a `.qza` instead, use `phylotypy unqza`. It works on
representative sequences (writes `<name>.fasta`) and on feature tables,
`FeatureTable[Frequency]` (writes `<name>.biom`), next to the `.qza` or into the
folder given with `--out-dir`:

```shell
phylotypy unqza --input rep-seqs.qza --out-dir results
```

```shell
phylotypy unqza --help

usage: phylotypy unqza [-h] -i INPUT [-o OUT_DIR] [--no-overwrite]

options:
  -h, --help            show this help message and exit
  -i, --input INPUT     QIIME 2 .qza: FeatureData[Sequence] (e.g. DADA2/Deblur
                        rep-seqs) or FeatureTable[Frequency] (feature table)
  -o, --out-dir OUT_DIR
                        folder for the extracted <name>.fasta or <name>.biom
                        (default: the folder holding the .qza)
  --no-overwrite        stop with an error instead of replacing an existing
                        file
```

### Counts per sample: `phylotypy merge`

To join your classifications with the per-sample counts in a QIIME 2 feature
table (`FeatureTable[Frequency]`, usually `table.qza`), use `phylotypy merge`.
It also reads a `.biom` table exported from QIIME 2:

```shell
# one row per ASV: its taxonomy, then a column of counts per sample
phylotypy merge --classified classified_seqs.tsv --table table.qza --out asv_counts.tsv

# or combined by genus (or phylum, family, ...): one row per genus, most abundant first
phylotypy merge -c classified_seqs.tsv -t table.qza -o genus_counts.tsv --rank genus
```

By default the taxonomy comes in several formats, the same ones
`phylotypy classify` writes, so the file is ready for R/phyloseq, pandas or
QIIME 2-style tools:

| output | columns before the sample counts |
|---|---|
| per ASV | `id`, `classification` (with confidences), `Kingdom` … `Genus`, `observed` (plain lineage), `lineage` (`k__…;p__…`) |
| `--rank genus` | `Kingdom` … `Genus`, `lineage` down to genus |
| per ASV, `--simple` | `id`, `classification` |
| `--rank genus --simple` | `Genus` |

`--rank` works like phyloseq's `tax_glom()`: every ASV with the same lineage down
to that rank is combined into one row, and their counts are summed in each sample.
Grouping by the whole lineage keeps two same-named taxa with different parents apart.
ASVs that weren't classified down to that rank aren't dropped. They're pooled under
the deepest rank they did reach, e.g. `Bacteroidota_unclassified` in a genus table.
To see which ASVs went into a row, run `merge` without `--rank` and filter on the
`classification` column.

Use the rep-seqs and the table from the same DADA2/Deblur run. ASVs found in only
one of the two files are dropped, with a warning saying how many.

```shell
phylotypy merge --help

usage: phylotypy merge [-h] -c CLASSIFIED -t TABLE -o OUT [--rank RANK]
                       [--simple]

Join classification results with the per-sample ASV counts in a feature table.
By default, writes one row per ASV: its taxonomy, then its count in each
sample. With --rank, ASVs with the same taxon at that rank are combined into
one row and their counts summed. The taxonomy comes in several formats (one
column per rank, a plain lineage, and a k__/p__-prefixed lineage) unless
--simple is given.

options:
  -h, --help            show this help message and exit
  -c, --classified CLASSIFIED
                        classification results (.tsv/.csv) from `phylotypy
                        classify`
  -t, --table TABLE     feature table: a QIIME 2 FeatureTable[Frequency] .qza
                        or a BIOM 2.1 .biom file
  -o, --out OUT         output path (.tsv or .csv; default tab-separated)
  --rank RANK           combine ASVs by taxon at this rank (kingdom, phylum,
                        class, order, family, genus or species), like
                        phyloseq's tax_glom: ASVs assigned to the same taxon
                        become one row, and their counts are summed in each
                        sample. ASVs not classified to this rank are pooled
                        under '<parent>_unclassified' (e.g.
                        'Bacteroidota_unclassified'). Without --rank, the
                        output has one row per ASV with its own counts
  --simple              write only the minimal taxonomy: id and classification
                        per ASV, or just the rank's own column with --rank.
                        Without --simple, the output also has one column per
                        rank (Kingdom, Phylum, ...) and the lineage as text,
                        in plain and k__/p__-prefixed (QIIME 2-style) formats
```

The same is available from Python:

```python
from phylotypy.utilities import qza_tools

# one row per ASV: its taxonomy (several formats), then a column of counts per sample
merged = qza_tools.merge_counts("classified_seqs.tsv", "table.qza")

# or summed to one row per genus (or phylum, family, ...), most abundant first
by_genus = qza_tools.merge_counts("classified_seqs.tsv", "table.qza", rank="genus")

# minimal taxonomy columns only
simple = qza_tools.merge_counts("classified_seqs.tsv", "table.qza", simple=True)
```

A `.qza` can't be used as the `--db` reference,
because QIIME 2 keeps reference taxonomy in a separate artifact; use a reference
fasta with taxonomy in the headers. Aligned sequences
(`FeatureData[AlignedSequence]`) are rejected, since alignment gaps interfere
with k-mer classification.

## Help menu

```shell
phylotypy --help

usage: phylotypy [-h] [--version] {build,classify,report,unqza,merge} ...

Naive Bayes classifier for 16S rRNA sequences: classifies ASVs/OTUs from
DADA2, QIIME2, or raw FASTA files against a reference database (e.g. RDP,
Silva).

positional arguments:
  {build,classify,report,unqza,merge}
    build               build a classifier database from a reference fasta and save it to disk
    classify            classify sequences against a database
    report              create a taxon summary chart on the command line
    unqza               extract the fasta (rep-seqs) or .biom (feature table) from a QIIME 2 .qza
    merge               join classification results with per-sample counts from a feature table

options:
  -h, --help            show this help message and exit
  --version             show program's version number and exit

Run 'phylotypy <command> --help' for options specific to that command (e.g.
'phylotypy classify --help').
```
--
```shell
phylotypy classify --help
usage: phylotypy classify [-h] -i INPUT -d DB -o OUT [--save-db SAVE_DB] [--simple] [--terminal-report] [--report-rank REPORT_RANK]
                          [--report-top REPORT_TOP] [--kmer-size KMER_SIZE] [--num-bootstrap NUM_BOOTSTRAP] [--min-consensus MIN_CONSENSUS]
                          [--threads THREADS] [--seed SEED] [--force] [-v]

options:
  -h, --help            show this help message and exit
  -i, --input INPUT     representative/dereplicated sequences to classify (e.g. ASVs or OTU centroids -- not raw reads): a fasta, csv/tsv, or a
                        QIIME 2 FeatureData[Sequence] .qza (e.g. DADA2/Deblur rep-seqs)
  -d, --db DB           reference database: a prebuilt classifier (.pkl/.pickle, from `phylotypy build`) or a raw reference fasta, which will be
                        built on the fly, or a csv/tsv file with column names 'id' and 'sequence'
  -o, --out OUT         output path for classification results (.tsv or .csv; default tab-separated). Holds the taxonomy in several formats unless
                        --simple is given
  --save-db SAVE_DB     if --db is a raw fasta, add a file path to save the built classifier here for reuse (avoids rebuilding it on the next run)
  --simple              write only the minimal results: id and classification (with bootstrap confidences). Without --simple, the results also have
                        one column per rank (Kingdom, Phylum, ...) and the lineage as text, in plain and k__/p__-prefixed (QIIME 2-style) formats
  --terminal-report, --t-report
                        print a bar-chart summary of the classifications to the terminal after writing the results
  --report-rank REPORT_RANK
                        taxonomic rank to summarize: kingdom, phylum, class, order, family, genus or species (default: phylum)
  --report-top REPORT_TOP
                        maximum number of taxa to chart; the rest are folded into an 'Other' row, 0 for no limit (default: 15)
  --kmer-size KMER_SIZE
                        k-mer size; must match the database's k-mer size (default: 8)
  --num-bootstrap NUM_BOOTSTRAP
                        number of bootstrap replicates for the confidence estimate (default: 100)
  --min-consensus MIN_CONSENSUS
                        bootstrap confidence threshold 0-100; ranks below this are reported as '_unclassified' (default: 80)
  --threads THREADS     number of CPU threads to use for classification (default: all cores)
  --seed SEED           seed for the random bootstrap sampling, so a run can be repeated exactly: the same seed, input, database and options give
                        identical results and confidences (default: a different random sample each run)
  --force               skip the memory-safety check before bootstrap sampling
  -v, --verbose         print progress messages
```
--
```shell
phylotypy build --help
usage: phylotypy build [-h] -i INPUT -o OUT [--kmer-size KMER_SIZE] [--threads THREADS] [--filter-db] [--max-per-genus MAX_PER_GENUS] [--n-levels N_LEVELS] [-v]

options:
  -h, --help            show this help message and exit
  -i, --input INPUT     reference fasta with taxonomy strings in the sequence headers
  -o, --out OUT         output path for the pickled classifier database
  --kmer-size KMER_SIZE
                        k-mer size used to build the database (default: 8)
  --threads THREADS     number of CPU processes to use while building (default: 4)
  --filter-db           filter the reference database to a single consistent taxonomic depth and drop noisy entries before building
  --max-per-genus MAX_PER_GENUS
                        down-sample to at most this many sequences per genus (requires --filter-db)
  --n-levels N_LEVELS   taxonomic depth to keep when --filter-db is set (default: auto-detected)
  -v, --verbose         print progress messages
```
