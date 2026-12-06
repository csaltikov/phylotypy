"""Deprecated: use phylotypy.fasta_tools, which has the same functions.

Kept so existing scripts that import ``read_fasta`` keep working. Remove in phylotypy 2.0.
"""
import warnings

from .fasta_tools import read_taxa_fasta, count_taxonomic_levels, is_gzip_file, get_taxa_string, clean_id  # noqa: F401

warnings.warn(
    "phylotypy's 'read_fasta' module is deprecated and will be removed in phylotypy 2.0. "
    "Use 'from phylotypy import fasta_tools' instead (same functions, e.g. "
    "fasta_tools.read_taxa_fasta).",
    DeprecationWarning,
    stacklevel=2,
)
