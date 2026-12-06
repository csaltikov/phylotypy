import warnings

import pandas as pd
import numpy as np

TAXA_LEVELS = ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"]


def rank_code(level: str) -> str:
    """Greengenes-style prefix for a rank, e.g. 'Genus' -> 'g__'."""
    return f"{level[0].lower()}__"


def summarize_predictions(classified: dict | pd.DataFrame, n_levels: int | None = None):
    """Expand phylotypy classifications into per-rank columns and lineage strings.

    Takes the output of a phylotypy classification, where the ``classification``
    column holds semicolon-delimited taxa annotated with bootstrap confidence
    values in parentheses, e.g. 'Bacteria(100);Pseudomonadota(100);Gammaproteobacteria(100);Chromatiales(100)....'
    and splits it into one column per taxonomic rank.
    Two convenience columns are also built: ``observed`` (the cleaned taxa
    rejoined with ``;``) and ``lineage`` (the same taxa prefixed with
    greengenes-style rank codes such as ``k__``, ``p__``, ``c__``, ...).

    The number of ranks is detected from the data by default, using the most
    common number of semicolon separators across all rows. If ``n_levels`` is
    given and disagrees with the detected value, a UserWarning is issued and the
    detected value is used. Depth is assumed to be consistent, which holds when
    the input comes from ``classify_sequences``: ``print_taxonomy`` pads every
    consensus out to a fixed ``n_levels``, backfilling ranks dropped by
    ``filter_taxonomy`` as ``<last_taxon>_unclassified``.

    Confidence filtering has already been applied upstream by
    ``filter_taxonomy`` (via ``min_confidence``), so this function does no
    confidence-based rewriting. Any ``_sp`` or ``_unclassified`` suffix present
    in the classification is preserved as-is.

    Parameters
    ----------
    classified : dict or pandas.DataFrame
        Classification results containing a ``classification`` column. A dict
        is converted via ``pandas.DataFrame``.
    n_levels : int, optional
        Number of taxonomic ranks to expand, from Kingdom down to Species
        (max 7). If ``None`` (default), the value is auto-detected from the
        data.

    Returns
    -------
    pandas.DataFrame
        Copy of the input with one column per taxonomic rank plus ``observed``
        and ``lineage`` columns. Confidence annotations like ``(100)`` are
        stripped from the rank columns.
    """
    if isinstance(classified, dict):
        classified_df = pd.DataFrame(classified)
    else:
        classified_df = classified.copy()
    
    counts = classified_df["classification"].str.count(";")
    n_levels_majority = int(np.bincount(counts).argmax()) + 1

    if n_levels is None:
        n_levels = n_levels_majority
    elif n_levels != n_levels_majority:
        warnings.warn(
            f"n_levels={n_levels} does not match the {n_levels_majority} levels detected in "
            f"the classifications; using {n_levels_majority}.",
            stacklevel=2,
        )
        n_levels = n_levels_majority

    taxa_levels = TAXA_LEVELS[:n_levels]

    # strip bootstrap confidences like '(100)', then one column per rank
    observed = classified_df["classification"].str.replace(r"\(\d+\)", "", regex=True)
    classified_df[taxa_levels] = observed.str.split(";", expand=True)

    classified_df["observed"] = observed
    lineage = rank_code(taxa_levels[0]) + classified_df[taxa_levels[0]]
    for level in taxa_levels[1:]:
        lineage = lineage + ";" + rank_code(level) + classified_df[level]
    classified_df["lineage"] = lineage
    return classified_df
