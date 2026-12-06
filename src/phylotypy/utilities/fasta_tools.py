"""Read and write fasta files.

    >>> from phylotypy import fasta_tools
    >>> seqs = fasta_tools.read_taxa_fasta("rep_seqs.fasta")
    >>> fasta_tools.df_to_fasta(seqs, "copy.fasta.gz")

This module replaces ``read_fasta`` and ``write_fasta``, which still work but
are deprecated and will be removed in phylotypy 2.0.
"""
import gzip
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .paths import path_helper

FASTA_EXTS = (
    ".fasta", ".fa", ".fna", ".faa", ".ffn", ".frn", ".fas", ".seq",
    ".fasta.gz", ".fa.gz", ".fna.gz", ".faa.gz", ".ffn.gz", ".frn.gz", ".fas.gz", ".seq.gz"
)


def read_taxa_fasta(fasta_file: str | Path, is_ref: bool = False) -> pd.DataFrame:
    """Read a fasta file and return a pandas dataframe:

    Note: for sequences you intend to classify (see classifier.classify_sequences),
    this file should hold representative, dereplicated sequences — ASVs, OTU
    centroids, or long-read consensus sequences — not raw sequencing reads,
    regardless of platform. See classify_sequences()'s docstring for why.

    Parameters:
        fasta_file (string or pathlib.Path()): path to fasta file, can be a .gz file as well
        is_ref (bool): set True when fasta_file is a reference database (not a set of
            sequences to classify). When True, every 'id' must have the same number of
            ';'-delimited taxonomic levels, or a ValueError is raised. Sequences being
            classified don't carry taxonomy strings of a fixed depth, so leave this False
            for that use case (default: False).

    Returns:
        pd.DataFrame: two column dataframe: id and sequence

    Raises:
        ValueError: if is_ref=True and the taxonomy strings in 'id' don't all have the
            same number of levels.

    Examples:
        >>> read_taxa_fasta("my_fasta.fa")
            id                 sequence
        0  seq1  TACGGAGGATCCGAGCGTTA...
        1  seq2  TACGTAGGGTGCGAGCGTTA...
        2  seq3  TACGTAGGTCCCGAGCGTTG...
        3  seq4  TACGGAGGATCCGAGCGTTA...
        4  seq5  TACGGAGGATCCGAGCGTTA...
    """
    fasta_data = defaultdict(list)

    gz_file = is_gzip_file(fasta_file)

    open_func = gzip.open if gz_file else open
    mode = 'rt' if gz_file else 'r'  # 'rt' for text mode in gzip

    with open_func(fasta_file, mode) as f:
        big_line = ""  # place holder for the DNA sequence

        # First sequence
        first_line = f.readline()

        if not first_line.startswith(">"):
            raise ValueError("The file does not start with '>'.")

        taxa_string = get_taxa_string(first_line)
        if taxa_string:
            fasta_data["id"].append(taxa_string)
        else:
            fasta_data["id"].append(clean_id(first_line))

        # the remaining sequences, some seq data might be on several lines
        for line in f:
            if line.startswith(">"):
                taxa_string = get_taxa_string(line)
                if taxa_string:
                    fasta_data["id"].append(taxa_string)
                else:
                    fasta_data["id"].append(clean_id(line))

                fasta_data["sequence"].append(big_line.replace("U", "T"))  # RNA -> DNA
                big_line = ""  # reset sequence place holder
            else:
                big_line += line.rstrip()  # appends the sequence
        fasta_data["sequence"].append(big_line.replace("U", "T"))

    ref_db = pd.DataFrame(fasta_data)

    if is_ref:
        counts_summary = count_taxonomic_levels(ref_db["id"])
        if len(counts_summary) > 1:
            raise ValueError(
                f"{fasta_file} contains taxonomy strings with inconsistent numbers of "
                f"taxonomic levels:\n{counts_summary.to_string()}\n"
                "All 'id' entries must have the same number of ';'-delimited levels for "
                "a reference database.\n"
                "Options:\n"
                "  - Fix/pad the taxonomy strings in the fasta file so every entry has the same depth.\n"
                "  - Use training_data.filter_train_set() (or classifier.make_classifier(filter_db=True)) "
                "to filter the parsed DataFrame down to a single consistent depth."
            )

    return ref_db


def count_taxonomic_levels(ids: pd.Series) -> pd.Series:
    """Count ';'-delimited taxonomic levels per id, tallied as value_counts (sorted by level)."""
    return (ids.str.count(";") + 1).value_counts().sort_index()


def is_gzip_file(file_path: str | Path) -> bool:
    """True if the file starts with the gzip signature (bytes 1f 8b), whatever its name."""
    with open(file_path, "rb") as f:
        return f.read(2) == b"\x1f\x8b"


def get_taxa_string(fasta_line: str):
    fasta_list = (fasta_line.rstrip()
                  .replace(">", "")
                  .rstrip(";"))
    fasta_list = re.split(r"\t|\s{2,}", fasta_list)
    # clean up the fasta description if it has a taxon string
    for item in fasta_list:
        if re.findall("Bacteria|Archaea|Eukar", item):
            return re.sub(r" suborder\w+;", "", item) # fasta id might have suborder


def clean_id(fasta_line: str):
    clean_line = fasta_line.rstrip().replace(">", "")
    return re.split(r"\t|\s{2,}", clean_line)[0]


def df_to_fasta(df: pd.DataFrame, fasta_file: str | Path, line_width: int = 60) -> None:
    """Write a pandas dataframe to a fasta file.

    Parameters:
        df (pd.DataFrame): must contain 'id' and 'sequence' columns.
        fasta_file (string or pathlib.Path()): output path. Written as gzip if the
            path ends in '.gz'.
        line_width (int): wrap sequence lines to this many characters (default: 60).
            Set to 0 to write each sequence on a single line.

    Examples:
        >>> df_to_fasta(ref_db, "my_fasta.fa")
    """
    if "id" not in df.columns or "sequence" not in df.columns:
        raise ValueError("df must contain 'id' and 'sequence' columns.")

    gz_file = str(fasta_file).endswith(".gz")
    open_func = gzip.open if gz_file else open
    mode = "wt" if gz_file else "w"

    fasta = path_helper(fasta_file)

    with open_func(fasta, mode) as f:
        for seq_id, sequence in zip(df["id"], df["sequence"]):
            f.write(f">{seq_id}\n")
            if line_width > 0:
                for i in range(0, len(sequence), line_width):
                    f.write(sequence[i:i + line_width] + "\n")
            else:
                f.write(sequence + "\n")
