"""Load and check the sequence inputs phylotypy works on."""
from pathlib import Path

import pandas as pd

from .fasta_tools import FASTA_EXTS, read_taxa_fasta
from .paths import path_helper  # noqa: F401  (re-exported: helpers.path_helper still works)
from .qza_tools import read_qza_sequences


def load_and_validate_seqs(seqs) -> pd.DataFrame:
    if isinstance(seqs, (str, Path)):
        file_path = path_helper(seqs, must_exist=True)
        seqs_str = str(seqs).lower()

        if seqs_str.endswith((".csv", ".tsv")):
            sep = "\t" if seqs_str.endswith(".tsv") else ","
            seqs = pd.read_csv(file_path, sep=sep)
        elif seqs_str.endswith(FASTA_EXTS):
            seqs = read_taxa_fasta(file_path)
        elif seqs_str.endswith(".qza"):
            seqs = read_qza_sequences(file_path)
        else:
            raise ValueError(
                f"Unsupported file extension for '{file_path}'. "
                "Expected fasta, csv, tsv, or a QIIME 2 .qza."
            )
    if not isinstance(seqs, pd.DataFrame):
        raise TypeError(
            f"Expected a file path or pandas DataFrame, but received {type(seqs).__name__}."
        )

    required_cols = {"id", "sequence"}
    missing_cols = required_cols - set(seqs.columns)
    if missing_cols:
        raise ValueError(
            f"Sequence data is missing required column(s): {sorted(missing_cols)}. "
            f"Found columns: {list(seqs.columns)}"
        )
    return seqs
