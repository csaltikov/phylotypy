# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - Unreleased

### Upgrading from 0.9.x

Existing commands and scripts keep working, with these differences:

- `phylotypy classify` now writes the extended results table by default (see
  Changed). Add `--simple` to get the old two-column `id`/`classification`
  output.
- `from phylotypy import read_fasta` / `write_fasta` still work but issue a
  `DeprecationWarning`. Switch to `from phylotypy import fasta_tools`; the
  functions are the same.
- `classify --n-levels` and `classify_sequences(n_levels=...)` are ignored (a
  note or `DeprecationWarning` says so). They never changed the output depth.
- Functions that phylotypy didn't use were removed, including the deprecated
  single-sequence `classifier.classify_sequence()` (see Removed). Pass a
  one-sequence DataFrame or fasta to `classify_sequences()` instead.

### Added

- QIIME 2 support, without needing QIIME 2 installed (new
  `phylotypy.utilities.qza_tools` module):
  - `phylotypy classify --input` accepts a `FeatureData[Sequence]` `.qza`
    (e.g. DADA2/Deblur rep-seqs). From Python, `classify_sequences()` accepts
    a `.qza` path too.
  - New `phylotypy unqza` subcommand extracts the data from a `.qza`: a
    `.fasta` from rep-seqs or a `.biom` from a `FeatureTable[Frequency]`
    feature table.
  - New `phylotypy merge` subcommand joins classification results with the
    per-sample ASV counts in a feature table (`.qza` or BIOM 2.1 `.biom`).
    By default it writes one row per ASV. `--rank <rank>` combines ASVs with
    the same lineage down to that rank into one row and sums their counts
    (like phyloseq's `tax_glom()`); ASVs not classified to that rank are
    pooled under `<parent>_unclassified` rather than dropped. ASVs present in
    only one input are dropped with a warning.
  - Python functions: `unqza()`, `read_qza_sequences()`, `read_qza_table()`,
    `read_biom()`, `merge_counts()`, `artifact_type()`.
  - Clear errors for `.qza` files that aren't supported: aligned sequences
    (alignment gaps interfere with k-mer classification), taxonomy and other
    artifact types, and a `.qza` passed as the reference database (a rep-seqs
    artifact has no taxonomy).
- `--seed` option for `phylotypy classify` (and `seed=` for
  `classify_sequences()`) makes the bootstrap sampling repeatable: the same
  seed, input, database and options give identical results, confidences
  included. Without a seed, confidences can shift by a point or two between
  runs. Each bootstrap replicate within a run is still an independent random
  sample.
- `--simple` option for `phylotypy classify` and `phylotypy merge` writes the
  minimal taxonomy columns only.
- New `phylotypy.fasta_tools` module (see Changed), and top-level
  `from phylotypy import fasta_tools, qza_tools`.
- New dependency: `h5py`, to read BIOM 2.1 feature tables.

### Changed

- `phylotypy classify` writes the extended results by default: `id`,
  `classification` (with confidences), one column per rank (`Kingdom` …
  `Genus`), `observed` (plain lineage) and `lineage` (`k__…;p__…`).
  `--res-extended` is still accepted but hidden, since it now matches the
  default. `classify_sequences()` in Python still returns the simple table;
  pass it to `results.summarize_predictions()` for the extended one.
- `read_fasta.py` and `write_fasta.py` are merged into
  `utilities/fasta_tools.py` (`read_taxa_fasta`, `df_to_fasta`,
  `count_taxonomic_levels`, `is_gzip_file`, …). The old modules remain as
  deprecated wrappers and will be removed in 2.0.
- `path_helper()` moved to `utilities/paths.py`; `helpers.path_helper` still
  works.
- `is_gzip_file()` checks the file's first two bytes (the gzip signature)
  instead of trying to read it as gzip and catching every error. Gzipped
  files without a `.gz` name still load. A missing file now raises
  `FileNotFoundError` instead of returning `False`.
- `results.summarize_predictions()` issues a `UserWarning` (instead of a
  printed message) when the `n_levels` passed doesn't match the data, and
  builds the `observed`/`lineage` columns for the whole table at once instead
  of row by row. The output is unchanged.
- `build --filter-db -v` (and `training_data.filter_train_set(verbose=True)`)
  reports how many sequences each filtering step removed: noise terms,
  taxonomic depth, and for 7-level references, rare species. Before, the
  noise-term step dropped sequences silently, so the printed counts didn't
  add up.

### Deprecated

- `phylotypy.read_fasta` and `phylotypy.write_fasta` modules: use
  `phylotypy.fasta_tools`. To be removed in 2.0.
- `classify --n-levels` (now hidden) and `classify_sequences(n_levels=...)`:
  ignored, because the output always has as many taxonomic levels as the
  reference database. The output step could only ever pad with
  `_unclassified` ranks, never remove them, so the option couldn't change the
  depth in a useful way. `build --n-levels`, which picks the depth
  `--filter-db` keeps, is unchanged.

### Removed

- `classifier.classify_sequence()`, deprecated since 0.4.0 for removal in this
  release. It took a pre-computed k-mer array; `classify_sequences()` handles a
  single sequence directly (one sequence takes ~30 ms with a prebuilt
  database).
- The `classify_bootstraps` Cython extension (`classify_bootstraps_cython`),
  used only by `classify_sequence()`. phylotypy now compiles one C extension
  (`cond_prob_cython`) instead of two, so there is less to build per platform.
- Single-sequence bootstrap helpers in `bootstrap.py`: `bootstrap()`,
  `bootstrap_kmers()` (which used NumPy's global random state, outside
  `--seed`), `bootstrap_consensus()`, `split_taxa_arr()`,
  `bootstrap_consensus_helper()` and `sort_by_indices_helper()`. The batch
  path's `bootstrap_consensus_batch()` remains.
- Superseded k-mer code in `kmers.py`: `build_kmer_database()` and the
  pure-Python `calc_genus_conditional_prob()` (`make_classifier()` uses the
  Cython version), `calc_priors_dense()`, `fix_taxonomy()`,
  `print_taxonomy_unsplit()` and `get_ref_genera()`. The tests that checked
  conditional probabilities against hand-worked values now run against
  `make_classifier()`, including its memory-mapped path for large references.
- Unused training-set download helpers in `training_data.py`
  (`rdp_train_set_19()`, `silva_train_set()`, `open_training_set()`,
  `download_and_extract()`), `results.prevalence()`, and the k-mer decoders
  `kmers.base10_base4()` / `kmers.base4_to_nucleotide()`.
- `requests` is no longer a dependency (only the download helpers used it).
- Leftover `if __name__ == "__main__":` demo blocks in `bootstrap.py`,
  `classifier.py`, `kmers.py`, `results.py` and `training_data.py`.
- Unused functions in `utilities/helpers.py`: `dataframe_to_fasta` (a
  duplicate of `df_to_fasta`), `taxa_to_dataframe`, `fix_qiime_taxa`,
  `convert_dict_keys_to_int`, `pickle_and_compress`,
  `unpickle_and_decompress`, `load_pickle`, and the NCBI taxonomy lookup
  functions (`get_taxa_ids`, `get_eutils_results`, `parse_taxa_xml`,
  `summarize_taxa_ids`). `helpers.py` now holds only
  `load_and_validate_seqs()`.

### Fixed

- RNA sequences: `read_taxa_fasta()` converted `U` to `T` only in the last
  sequence of a file. Every sequence is now converted.
- `classify --n-levels` was never passed through to the output step, so it
  had no effect (now deprecated, see above).
- `results.summarize_predictions()` crashed with an `AttributeError` when
  given a dict instead of a DataFrame.
- Typo in the build progress message ("Mutiprocessing").
- `phylotypy classify` with a raw reference fasta as `--db` built the
  classifier in a single process unless `--threads` was given, even though
  `phylotypy build` defaults to 4 processes. It now uses 4 by default too,
  which cut a full RDP classify-from-fasta run from 18 s to 11 s with
  identical results. `--threads 1` still forces a single process.
- `phylotypy classify --threads N` stopped with "The number of threads must
  be between 1 and …" when N was more than the machine's cores. It now
  classifies with all available threads and prints a note. `--threads` (for
  `classify` and `build`) rejects 0, negative numbers and non-numbers with a
  clear message.

### Docs

- `docs/cli-reference.md`: new sections on reproducible results (`--seed`),
  QIIME 2 `.qza` files, and counts per sample (`phylotypy merge`), plus
  refreshed `--help` output.
- README: QIIME 2 workflow example (`classify` a `.qza`, then `merge` with the
  feature table), a note on `--simple`, and links to `fasta_tools.py` and
  `qza_tools.py`. Examples across the README, docs and `vignette.py` now use
  `fasta_tools`.

## [0.9.2] - 2026-10-04

### Added

- Added `path_helper()` to `utilities/helpers.py`: normalizes any path-like
  input (`str`, `bytes`, or `os.PathLike`) to an absolute `Path`, stripping
  whitespace and expanding `~` and environment variables. `df_to_fasta` now
  runs its output path through it, so path-like objects and untidy path
  strings are handled consistently.

### Fixed

- Restored installs on Intel (x86_64) macOS. Relaxing the numba pin in 0.9.1
  let uv/pip resolve numba 0.63+, which no longer ships macOS x86_64 wheels
  (numba 0.62.1 / llvmlite 0.45.1 are the last releases that do). On Intel
  Macs the install fell back to a from-source numba build that failed. A
  platform-specific marker (`numba<0.63; sys_platform == 'darwin' and
  platform_machine == 'x86_64'`) now keeps Intel Macs on the 0.62.x wheels
  while other platforms get current numba. Intel macOS is therefore limited
  to Python <= 3.13; the 3.14 and Intel-macOS markers conflict by design so
  that combination fails at resolution with a clear message instead of a
  compiler error.

## [0.9.1] - 2026-09-25

### Added

- Python 3.14 support. The `numba>=0.61.0,<0.63.0` cap, which only allowed
  numba versions supporting Python <3.14, is replaced by an open floor plus a
  `numba>=0.63; python_version >= '3.14'` marker so 3.14 interpreters always
  resolve to a numba release that supports them. Added the
  `Programming Language :: Python :: 3.14` classifier.

### Changed

- Added Python 3.14 to the test (`python-package.yml`) and publish
  (`python-publish.yml`) workflow matrices.
- README doc links now point to the full GitHub URLs so they resolve from the
  PyPI project page, and a `Documentation` URL was added to the project
  metadata.

## [0.9.0] - 2026-09-23

### Added

- Added a `phylotypy report` subcommand that prints the terminal bar-chart
  summary (the same one `classify --terminal-report` writes) from an
  already-classified results file, without re-classifying. Takes the same
  `--report-rank`/`--report-top` options.

### Changed

- Expanded the top-level `phylotypy --help` description to say what the tool
  actually classifies and against what, and added an epilog pointing to
  `phylotypy <command> --help` for per-subcommand options.

### Docs

- Split the README's reference-data prep walkthrough, full CLI reference, and
  API guide out into `docs/training-data.md`, `docs/cli-reference.md`, and
  `docs/api-guide.md`. The README now leads with a CLI-first quickstart (with
  a short API equivalent) and links out to the docs for detail.
- Added a brief AI-assistance note to the README.

## [0.8.0] - 2026-09-22

### Added

- Added `terminal_report.py`: a `--terminal-report`/`--t-report` flag for
  `phylotypy classify` that prints a Unicode bar-chart summary of the
  classification results to the terminal after writing the output file. Shows
  sequence counts per taxon at a selected rank (`--report-rank`, default
  phylum), mean bootstrap confidence per taxon, the fraction of sequences
  resolved at that rank, and collapses low-count taxa into an "Other (N taxa)"
  row (`--report-top`, default 15, 0 for no limit). Falls back to the
  deepest rank the classifications actually reach if the requested rank is
  too deep, and reports named vs. `_unclassified` taxa counts separately to
  avoid ambiguity in the header. Auto-detects terminal width and color
  support (honors `NO_COLOR`); bars are scaled to the largest row actually
  drawn (the folded "Other" row included) so it isn't misleadingly
  under-scaled relative to individual taxa.

### Tests

- Added `tests/test_terminal_report.py` and extended `tests/test_cli.py`
  covering the new flag: rank resolution/aliases, fallback to shallower
  ranks, bar scaling, taxa counting with `_unclassified` placeholders, and
  `ReportError` handling for bad `--report-rank` values.

## [0.7.5] - 2026-09-07

### Fixed

- Renamed `src/utilities/utilities.py` to `src/utilities/helper.py` to
  avoid cirrcular imports and give the module a more appropriate name

### Added

- Added `load_and_validate_seqs()` that checks the file types either fasta 
  formatted, csv/tsv, or dataframe. The classifier module can take a variatey
  of common file extensions for fasta sequences. If a csv/tsv file is used the
  descriptions should be under the `id` columns and the sequences under 
  `sequence` column.

### Tests

- Added `tests/test_helpers.py`, which tests the new `load_and_validate_seqs()`
  function. The test ensures that the incoming data files have the propoer 
  column names and data types.

## [0.7.0] - 2026-09-06

### Fixed

- `bootstrap.bootstrap_consensus_batch()` (used by the active `classify_sequences()`
  path via `batch_classifier.summarize()`) stored the raw bootstrap-replicate vote
  count into `confidence` instead of converting it to a percentage. This only
  coincidentally looked correct at the default `num_bs=100`; for any other
  `num_bs` (e.g. 10), a taxon with unanimous bootstrap support got
  `confidence=10` instead of `100`, which then failed to clear
  `min_confidence`'s default threshold of 80, causing every level past the
  first to incorrectly fall back to `_unclassified`. Fixed to match
  `kmers.get_consensus()`'s existing `int(100 * fraction)` convention. Applied
  the same fix to the deprecated `bootstrap_consensus()` for consistency.
- `cli.py`'s `classify` subcommand didn't write any output file when
  `--res-extended` was passed — `results.summarize_predictions()` was called to
  build the extended report, but the `.to_csv()` write only happened in the
  non-extended branch. Both paths now write to `--out`.

### Tests

- Added `tests/test_bootstrap.py` coverage for `bootstrap_consensus()` and
  `bootstrap_consensus_batch()` using a non-default `num_bs=10`, which the
  existing tests didn't exercise and is how the confidence-percentage bug
  above went unnoticed.

## [0.6.0] - 2026-08-30

### Performance

- `batch_classifier.classify_all()`'s bootstrap-classification step is at least
  2.2x faster (measured on real data). It previously built a one-hot
  `scipy.sparse` matrix per chunk and ran a general sparse-dense matmul to
  score each bootstrap replicate against the reference database — a lot of
  machinery for what's actually a "sum a handful of dense rows and argmax"
  operation. Replaced with a `numba` `@njit(parallel=True)` kernel that does
  exactly that, parallelized across bootstrap replicates. Verified
  byte-identical output against the previous implementation given the same
  bootstrap draw.

### Added

- `classify_sequences()` and `classify_all()` now estimate the memory the
  bootstrap-sampling step will need before allocating it, and raise a clear
  `MemoryError` (with a suggested `num_bs` that would fit) if it would exceed
  30% of the machine's total RAM — this is the scenario most likely to bite
  someone who points classify_sequences() at far more sequences than expected
  (e.g. raw sequencing reads instead of ASVs/OTUs; see the Docs note below).
  The check is dependency-free (reads OS-exposed total memory via
  `os.sysconf`, the same information `top`/Activity Monitor can see; degrades
  to a no-op on platforms where that isn't available, e.g. Windows) and can be
  bypassed with `classify_sequences(..., force=True)` for anyone who knows
  their machine can handle it.

### Fixed

- `classify_all()` never actually passed `kmer_size` down to `bootstrap_all()`,
  which defaults to 8 — so any non-default `kmer_size` silently produced the
  wrong number of bootstrap sub-samples per replicate instead of an error.
  Fixed by threading `kmer_size` through explicitly; found while wiring up the
  memory check above, which needed an accurate value to be meaningful.
- Fixed a latent circular import (`batch_classifier` → `bootstrap` →
  `classifier` → `batch_classifier`) that only surfaced if `batch_classifier`
  happened to be the first `phylotypy` submodule imported directly in a fresh
  process. `bootstrap.py` was importing `classifier` at module level for a
  manual timing comparison inside its own `if __name__ == "__main__":` block —
  the only place it was actually used. Moved to a local import there.

### Changed — breaking

- Removed the `chunk` parameter from `classify_all()`, `ClassifyAll.classify()`,
  and `classify_sequences()`. It existed to bound memory while chunking the
  now-removed `scipy.sparse` step; the numba kernel above has no equivalent
  memory concern, so the parameter no longer did anything.

### Docs

- Clarified in `classify_sequences()` and `read_taxa_fasta()`'s docstrings that
  the sequences being classified should be representative, dereplicated
  sequences (ASVs from DADA2, OTU centroids, or long-read consensus sequences
  for Oxford Nanopore data) — not raw sequencing reads, regardless of
  platform. Explains why: wasted redundant compute, uncorrected sequencing
  errors, and the memory-check scenario above.

### Chore

- Suppressed a known-benign `numba` internal warning ("FNV hashing is not
  implemented in Numba") from both normal library usage and the test suite's
  output — it's informational noise about numba's own hashing implementation,
  unrelated to anything in this package.

## [0.4.0] - 2026-08-30

### Fixed

- `training_data.filter_train_set(n_levels=7)` crashed (`ValueError: Columns must
  be same length as key`) on any reference database containing a taxonomy string
  with more than 7 semicolon-delimited levels — a realistic case for raw,
  uncleaned reference releases (verified against a real raw SILVA release, whose
  taxonomy depths actually span 1 to 7 levels before cleaning). The row filter
  before the fixed-width column split now restricts to 6-7 levels, so malformed
  deeper entries are excluded instead of crashing the whole filter.

### Changed — breaking

- `make_classifier()`, `classify_sequences()`, `conditional_prob.seq_to_kmers_database()`,
  `batch_classifier.ClassifyAll.calc_kmer_mat()`/`.classify()`, and
  `training_data.filter_train_set()` now take explicit, named parameters instead
  of an untyped `**kwargs` catch-all (e.g. `kmer_size`, `min_confidence`,
  `n_levels`, `terms`, `threshold`, and others — see each function's docstring
  for the full list). Two practical effects: a misspelled or unrecognized
  keyword argument now raises `TypeError` immediately instead of being silently
  ignored (this is what let a `kmers_size`/`kmer_size` typo go unnoticed for a
  while), and `make_classifier()`, `classify_sequences()`, and
  `filter_train_set()` are now keyword-only past their first one or two
  positional arguments — any code passing their options positionally will need
  to switch to keyword arguments.

### Removed

- Deleted unused, superseded code with no callers outside their own tests:
  `get_kmer_db.py` (the whole module — `GetKmerDB`, `load_db`),
  `conditional_prob.build_database()`, and `kmers.bootstrap()`/`bootstrap_kmers()`.
  None of these were used by the actual classification pipeline.

### Tests

- Added a regression test for the `filter_train_set` fix using real taxa strings
  pulled from a raw SILVA release, spanning the full 1-7 level range plus a
  constructed 8-level (malformed) case.
- Removed tests tied to the deleted dead code.

## [0.3.4] - 2026-08-29

### Performance

*All benchmarks below were measured on a 2020 MacBook Pro, 2.3 GHz 8-Core Intel Core i9,
16 GB RAM, running macOS 12.7.6.*

- **`make_classifier()` is dramatically faster on large reference databases.** Building a
  classifier from a full SILVA database (~330k reference sequences) dropped from **202s to
  68.5s (2.9x faster)**; a smaller RDP-scale build (~24.6k sequences) dropped from 8.7s to
  6.7s. The bottleneck was never the cython conditional-probability calculation — it was
  k-mer detection accumulating results as Python lists of boxed integers (9x memory overhead
  vs. a compact numpy array), which caused severe OS-level swap thrashing on large databases.
  - Fixed by:
    - Returning numpy arrays instead of Python lists from `detect_kmers`/`detect_kmer_indices`.
    - Streaming multiprocessing results directly into a preallocated output buffer
      (`pool.imap` + upfront size estimate) instead of collecting every per-sequence result
      into memory before compacting them.
    - Peak memory for k-mer detection on the SILVA-scale build fell from >12GB of swap usage
      to under 3GB resident, with no swapping.
- **`classify_sequences()` taxonomy summarization is 11-18x faster.** The per-sequence
  bootstrap-consensus step (`batch_classifier.summarize()`) used a `Counter`-based majority
  vote per taxonomic level per sequence; replaced with a single vectorized pass
  (`bootstrap.bootstrap_consensus_batch`, using `scipy.stats.mode`) across all sequences at
  once. Verified byte-identical output against the previous implementation on real data.
- Replaced `pandarallel` with a single shared, lazily-created `multiprocessing.Pool`
  (`_worker_pool.py`), reused for the life of the process instead of being torn down and
  recreated on every call. Removes a dependency that was being re-initialized redundantly on
  every import (and printing an unsuppressible startup banner) in favor of a pattern already
  used elsewhere in the codebase.

### Fixed

- `scipy` was used directly (`batch_classifier.py`) but was never declared as a project
  dependency — added to `pyproject.toml`.
- `make_classifier()` accepted a `kmers_size` keyword while `classify_sequences()` expected
  `kmer_size` for the same concept; both now consistently use `kmer_size`.

### Removed

- Dropped unused, superseded classification helpers (`kmers.classify`, `kmers.classify_bs`,
  `kmers.classify_bootstraps`) and the `pandarallel` dependency (along with its transitive
  dependencies `dill` and `psutil`).

### Changed

- Renamed `batched_classify.py` to `batch_classifier.py` and removed a leftover demo/debug
  `__main__` block that referenced a hardcoded local file path.

### Tests

- Added `tests/test_batch_classifier.py`, including a test that specifically exercises the
  chunked bootstrap-classification code path (forcing multiple chunk passes to confirm
  results are unaffected by chunk size).
- Removed dead tests tied to the deleted classification helpers; cleaned up stray debug
  `print()` statements and a no-op assertion in `tests/test_kmers.py`.
