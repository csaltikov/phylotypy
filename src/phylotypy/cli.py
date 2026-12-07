#!/usr/bin/env python3
"""Command-line interface for phylotypy.

Five subcommands:
  phylotypy build     -- build a classifier database from a reference fasta and save it (pickle)
  phylotypy classify  -- classify a fasta (or QIIME 2 .qza) of sequences against a database
  phylotypy report    -- create a taxon summary chart on the command line
  phylotypy unqza     -- extract the fasta or feature table (.biom) from a QIIME 2 .qza
  phylotypy merge     -- join classification results with per-sample counts from a feature table

`classify --db` accepts either a prebuilt classifier (.pkl/.pickle, from `build`)
or a raw reference fasta -- in the latter case the classifier is built on the fly
before classifying (slower; use --save-db to cache it for next time).
"""
import argparse
import sys
import time
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

try:
    __version__ = version("phylotypy")
except PackageNotFoundError:
    __version__ = "unknown"


def _existing_file(value: str) -> Path:
    path = Path(value)
    if not path.exists():
        raise argparse.ArgumentTypeError(f"file not found: {value}")
    return path


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {value!r}")
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, got {number}")
    return number


def _add_common_classify_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--kmer-size", type=int, default=8,
                        help="k-mer size; must match the database's k-mer size (default: 8)")
    parser.add_argument("--num-bootstrap", type=int, default=100,
                        help="number of bootstrap replicates for the confidence estimate (default: 100)")
    parser.add_argument("--min-consensus", type=float, default=80,
                        help="bootstrap confidence threshold 0-100; ranks below this are "
                             "reported as '_unclassified' (default: 80)")
    # retired: the output depth always matches the reference database. Still
    # accepted (and ignored, with a note) so phylotypy 0.9 commands keep working.
    parser.add_argument("--n-levels", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--threads", type=_positive_int, default=None,
                        help="number of CPU threads to use for classification (default: all cores; "
                             "more than the machine has is reduced to all cores). "
                             "When --db is a raw reference fasta, also the number of processes used "
                             "to build the classifier first (default: 4, as in `phylotypy build`)")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed for the random bootstrap sampling, so a run can be repeated "
                             "exactly: the same seed, input, database and options give identical "
                             "results and confidences (default: a different random sample each run)")
    parser.add_argument("--force", action="store_true",
                        help="skip the memory-safety check before bootstrap sampling")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="print progress messages")


def _add_report_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--report-rank", default="phylum",
                        help="taxonomic rank to summarize: kingdom, phylum, class, order, "
                             "family, genus or species (default: phylum)"
                        )
    parser.add_argument("--report-top", type=int, default=15,
                        help="maximum number of taxa to chart; the rest are folded"
                             " into an 'Other' row, 0 for no limit (default: 15)"
                        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="phylotypy",
        description="Naive Bayes classifier for 16S rRNA sequences: classifies ASVs/OTUs "
                     "from DADA2, QIIME2, or raw FASTA files against a reference database "
                     "(e.g. RDP, Silva).",
        epilog="Run 'phylotypy <command> --help' for options specific to that command "
               "(e.g. 'phylotypy classify --help').",
    )
    parser.add_argument("--version", action="version", version=f"phylotypy {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- build ---
    build_cmd = subparsers.add_parser(
        "build",
        help="build a classifier database from a reference fasta and save it to disk",
    )
    build_cmd.add_argument("-i", "--input", required=True, type=_existing_file,
                           help="reference fasta with taxonomy strings in the sequence headers "
                                "or a csv/tsv file with column names 'id' and 'sequence'"
                           )
    build_cmd.add_argument("-o", "--out", required=True, type=Path,
                           help="output path for the pickled classifier database"
                           )
    build_cmd.add_argument("--kmer-size", type=int, default=8,
                           help="k-mer size used to build the database (default: 8)"
                           )
    build_cmd.add_argument("--threads", type=_positive_int, default=4,
                           help="number of CPU processes to use while building (default: 4)"
                           )
    build_cmd.add_argument("--filter-db", action="store_true",
                           help="filter the reference database to a single consistent "
                                "taxonomic depth and drop noisy entries before building"
                           )
    build_cmd.add_argument("--max-per-genus", type=int, default=None,
                           help="down-sample to at most this many sequences per genus "
                                "(requires --filter-db)"
                           )
    build_cmd.add_argument("--n-levels", type=int, default=None,
                           help="taxonomic depth to keep when --filter-db is set "
                                "(default: auto-detected)"
                           )
    build_cmd.add_argument("-v", "--verbose", action="store_true",
                           help="print progress messages"
                           )
    build_cmd.set_defaults(func=run_build)

    # --- classify ---
    classify_cmd = subparsers.add_parser(
        "classify",
        help="classify sequences against a database",
    )
    classify_cmd.add_argument("-i", "--input", required=True, type=_existing_file,
                              help="representative/dereplicated sequences to classify "
                                   "(e.g. ASVs or OTU centroids -- not raw reads): a fasta, "
                                   "csv/tsv, or a QIIME 2 FeatureData[Sequence] .qza "
                                   "(e.g. DADA2/Deblur rep-seqs)"
                              )
    classify_cmd.add_argument("-d", "--db", required=True, type=_existing_file,
                              help="reference database: a prebuilt classifier (.pkl/.pickle, "
                                   "from `phylotypy build`) or a raw reference fasta, "
                                   "which will be built on the fly, "
                                   "or a csv/tsv file with column names 'id' and 'sequence'"
                              )
    classify_cmd.add_argument("-o", "--out", required=True, type=Path,
                              help="output path for classification results (.tsv or .csv; "
                                   "default tab-separated). Holds the taxonomy in several "
                                   "formats unless --simple is given"
                              )
    classify_cmd.add_argument("--save-db", type=Path, default=None,
                              help="if --db is a raw fasta, add a file path to save the built "
                                   " classifier here for reuse (avoids rebuilding it on the next run)"
                              )
    classify_cmd.add_argument("--simple", action="store_true",
                              help="write only the minimal results: id and classification (with "
                                   "bootstrap confidences). Without --simple, the results also "
                                   "have one column per rank (Kingdom, Phylum, ...) and the "
                                   "lineage as text, in plain and k__/p__-prefixed (QIIME "
                                   "2-style) formats"
                              )
    # extended results are now the default; --res-extended is still accepted
    # so commands written for phylotypy 0.9 keep working
    classify_cmd.add_argument("--res-extended", action="store_true", help=argparse.SUPPRESS)
    classify_cmd.add_argument("--terminal-report", "--t-report", dest="terminal_report",
                              action="store_true",
                              help="print a bar-chart summary of the classifications to the "
                                   "terminal after writing the results"
                              )
    _add_report_args(classify_cmd)
    _add_common_classify_args(classify_cmd)
    classify_cmd.set_defaults(func=run_classify)

    # --- report ---
    report_cmd = subparsers.add_parser(
        "report",
        help="create a taxon summary chart on the command line",
    )
    report_cmd.add_argument("-i", "--input", required=True, type=_existing_file,
                            help="csv/tsv of the classified results "
                            )
    _add_report_args(report_cmd)
    report_cmd.set_defaults(func=run_report)

    # --- unqza ---
    unqza_cmd = subparsers.add_parser(
        "unqza",
        help="extract the fasta (rep-seqs) or .biom (feature table) from a QIIME 2 .qza",
    )
    unqza_cmd.add_argument("-i", "--input", required=True, type=_existing_file,
                           help="QIIME 2 .qza: FeatureData[Sequence] (e.g. DADA2/Deblur "
                                "rep-seqs) or FeatureTable[Frequency] (feature table)"
                           )
    unqza_cmd.add_argument("-o", "--out-dir", type=Path, default=None,
                           help="folder for the extracted <name>.fasta or <name>.biom "
                                "(default: the folder holding the .qza)"
                           )
    unqza_cmd.add_argument("--no-overwrite", action="store_true",
                           help="stop with an error instead of replacing an existing file"
                           )
    unqza_cmd.set_defaults(func=run_unqza)

    # --- merge ---
    merge_cmd = subparsers.add_parser(
        "merge",
        help="join classification results with per-sample counts from a feature table",
        description="Join classification results with the per-sample ASV counts in a "
                    "feature table. By default, writes one row per ASV: its taxonomy, then "
                    "its count in each sample. With --rank, ASVs with the same taxon at "
                    "that rank are combined into one row and their counts summed. The "
                    "taxonomy comes in several formats (one column per rank, a plain "
                    "lineage, and a k__/p__-prefixed lineage) unless --simple is given.",
    )
    merge_cmd.add_argument("-c", "--classified", required=True, type=_existing_file,
                           help="classification results (.tsv/.csv) from `phylotypy classify`"
                           )
    merge_cmd.add_argument("-t", "--table", required=True, type=_existing_file,
                           help="feature table: a QIIME 2 FeatureTable[Frequency] .qza "
                                "or a BIOM 2.1 .biom file"
                           )
    merge_cmd.add_argument("-o", "--out", required=True, type=Path,
                           help="output path (.tsv or .csv; default tab-separated)"
                           )
    merge_cmd.add_argument("--rank", default=None,
                           help="combine ASVs by taxon at this rank (kingdom, phylum, class, "
                                "order, family, genus or species), like phyloseq's tax_glom: "
                                "ASVs assigned to the same taxon become one row, and their "
                                "counts are summed in each sample. ASVs not classified to "
                                "this rank are pooled under '<parent>_unclassified' (e.g. "
                                "'Bacteroidota_unclassified'). Without --rank, the output "
                                "has one row per ASV with its own counts"
                           )
    merge_cmd.add_argument("--simple", action="store_true",
                           help="write only the minimal taxonomy: id and classification per "
                                "ASV, or just the rank's own column with --rank. Without "
                                "--simple, the output also has one column per rank "
                                "(Kingdom, Phylum, ...) and the lineage as text, in plain "
                                "and k__/p__-prefixed (QIIME 2-style) formats"
                           )
    merge_cmd.set_defaults(func=run_merge)
    return parser


def _is_pickled_db(path: Path) -> bool:
    return path.suffix.lower() in {".pkl", ".pickle"}


def run_build(args: argparse.Namespace) -> None:
    from phylotypy import classifier

    t0 = time.time()
    database = classifier.make_classifier(
        ref_db=args.input,
        kmer_size=args.kmer_size,
        multiprocess=args.threads > 1,
        n_cpu=args.threads,
        verbose=args.verbose,
        filter_db=args.filter_db,
        max_per_genus=args.max_per_genus,
        n_levels=args.n_levels,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    import pickle
    with open(args.out, "wb") as f:
        pickle.dump(database, f)

    print(f"Saved classifier database to {args.out} ({time.time() - t0:.1f}s)")


def run_classify(args: argparse.Namespace) -> None:
    from phylotypy import classifier, results

    if args.n_levels is not None:
        print("Note: --n-levels is no longer used and is ignored; the output always has as "
              "many taxonomic levels as the reference database.", file=sys.stderr)

    if args.threads:
        import numba
        available = numba.config.NUMBA_NUM_THREADS
        if args.threads > available:
            print(f"Note: --threads {args.threads} is more than the {available} threads available; "
                  f"classifying with {available}.", file=sys.stderr)
        numba.set_num_threads(min(args.threads, available))

    if _is_pickled_db(args.db):
        database = classifier.load_classifier(args.db)
    else:
        if args.verbose:
            print(f"{args.db} doesn't look like a prebuilt database (.pkl/.pickle); "
                  "building a classifier from it first...")
        # same default as `phylotypy build`: 4 processes unless --threads says otherwise
        build_processes = args.threads or 4
        database = classifier.make_classifier(
            ref_db=args.db,
            kmer_size=args.kmer_size,
            multiprocess=build_processes > 1,
            n_cpu=build_processes,
            verbose=args.verbose,
        )
        if args.save_db:
            args.save_db.parent.mkdir(parents=True, exist_ok=True)
            import pickle
            with open(args.save_db, "wb") as f:
                pickle.dump(database, f)
            print(f"Saved built classifier database to {args.save_db}")

    t0 = time.time()
    classified_results = classifier.classify_sequences(
        args.input,
        database,
        verbose=args.verbose,
        min_confidence=args.min_consensus,
        kmer_size=args.kmer_size,
        num_bs=args.num_bootstrap,
        force=args.force,
        seed=args.seed,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sep = "," if args.out.suffix.lower() == ".csv" else "\t"
    if not args.simple:
        classified_results = results.summarize_predictions(classified_results)
    classified_results.to_csv(args.out, sep=sep, index=False)

    print(f"Classified {len(classified_results)} sequences in {time.time() - t0:.1f}s -> {args.out}")

    if args.terminal_report:
        from phylotypy import terminal_report
        print()
        try:
            terminal_report.print_report(classified_results,
                                         rank=args.report_rank,
                                         top=args.report_top)
        except terminal_report.ReportError as e:
            print(f"Could not build the terminal report: {e}", file=sys.stderr)


def run_report(args: argparse.Namespace) -> None:
    import pandas as pd
    from phylotypy import terminal_report

    sep = "," if args.input.suffix.lower() == ".csv" else "\t"
    classified_results = pd.read_csv(args.input, sep=sep)
    terminal_report.print_report(classified_results, rank=args.report_rank, top=args.report_top)


def run_unqza(args: argparse.Namespace) -> None:
    from phylotypy.utilities import qza_tools

    extracted = qza_tools.unqza(args.input, args.out_dir, overwrite=not args.no_overwrite)
    print(f"Extracted {extracted.suffix[1:]} to {extracted}")


def run_merge(args: argparse.Namespace) -> None:
    import warnings
    from phylotypy.utilities import qza_tools

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        merged = qza_tools.merge_counts(args.classified, args.table, rank=args.rank,
                                        simple=args.simple)
    for w in caught:
        print(f"Warning: {w.message}", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sep = "," if args.out.suffix.lower() == ".csv" else "\t"
    merged.to_csv(args.out, sep=sep, index=False)

    n_samples = merged.select_dtypes("number").shape[1]
    rows = f"{len(merged)} {args.rank.lower() if args.rank else 'ASV'} rows"
    print(f"Wrote {rows} x {n_samples} samples -> {args.out}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (FileNotFoundError, FileExistsError, ValueError, MemoryError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
