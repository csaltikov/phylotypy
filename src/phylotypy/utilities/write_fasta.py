"""Deprecated: use phylotypy.fasta_tools, which has the same functions.

Kept so existing scripts that import ``write_fasta`` keep working. Remove in phylotypy 2.0.
"""
import warnings

from .fasta_tools import df_to_fasta  # noqa: F401

warnings.warn(
    "phylotypy's 'write_fasta' module is deprecated and will be removed in phylotypy 2.0. "
    "Use 'from phylotypy import fasta_tools' instead (same functions, e.g. "
    "fasta_tools.df_to_fasta).",
    DeprecationWarning,
    stacklevel=2,
)
