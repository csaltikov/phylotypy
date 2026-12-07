import pandas as pd
import numpy as np


DEFAULT_NOISE_TERMS = "Incertae|Sedis|metagenome|Eukaryota|Metagenome|Candidatus|culture|endosymbiont"


def filter_train_set(df: pd.DataFrame, n_levels: int = 6, *,
                     terms: str = DEFAULT_NOISE_TERMS, threshold: int = 5,
                     verbose: bool = False) -> pd.DataFrame:
    """
    Filter a reference database by taxonomy level and remove noisy sequences.

    Removes sequences containing unwanted taxonomic terms (e.g. metagenomes,
    Eukaryota, Candidatus) and retains only sequences with a specific number
    of taxonomic levels. Useful for standardizing training data before
    building a classifier.

    Args:
        df: DataFrame with 'id' and 'sequence' columns where 'id' contains
            semicolon-delimited taxonomy strings e.g.
            'Bacteria;Firmicutes;Bacilli;Lactobacillales;Lactobacillaceae;Lactobacillus'
        n_levels (int): Number of taxonomic levels to retain. Default: 6
        terms (str): Pipe-delimited regex pattern of terms to exclude.
            Default: 'Incertae|Sedis|metagenome|Eukaryota|Metagenome|Candidatus|culture|endosymbiont'
        threshold (int): Minimum number of representative sequences a species
            needs (n_levels=7 only) before its epithet is collapsed to
            "{Genus}_sp". Default: 5
        verbose (bool): print how many sequences each filtering step dropped
            (noise terms, taxonomic depth, and for n_levels=7 rare species).
            Default: False

    Returns:
        pd.DataFrame: Filtered DataFrame with only sequences matching the
            specified taxonomy depth and free of noisy terms.

    Examples:
        >>> from phylotypy import fasta_tools, training_data
        >>> silva = fasta_tools.read_taxa_fasta("silva_138.fasta.gz")
        >>> silva.shape
        (231218, 2)

        >>> # Default filtering — 6 levels, standard noise terms
        >>> filtered = training_data.filter_train_set(silva)
        >>> filtered.shape
        (158970, 3)

        >>> # Custom taxonomy depth
        >>> filtered = training_data.filter_train_set(silva, n_levels=7)

        >>> # Add custom noise terms
        >>> filtered = training_data.filter_train_set(silva,
        ...                                           terms="Incertae|metagenome|Eukaryota|uncultured")
    """
    taxa_levels_full = ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"]
    
    df_ = (df[~df["id"].str.contains(terms, na=False)]
           .assign(levels=lambda x: x['id'].str.count(";") + 1)
           )
    if verbose:
        print(f"Removed {len(df) - len(df_):,} sequences whose taxonomy contains a noise term "
              f"({terms.replace('|', ', ')}) (kept {len(df_):,})")
    df_["id"] = df_["id"].str.replace(r"[\[\]]", "", regex=True)
    
    if n_levels == 7:
        # Restrict to 6-7 levels so the split below can never produce more than
        # len(taxa_levels_full) columns (a taxonomy string with >7 levels would
        # otherwise crash the fixed-width column assignment two lines down).
        n_before = len(df_)
        df_ = df_[df_["levels"].between(6, 7)].copy()
        if verbose:
            print(f"Removed {n_before - len(df_):,} sequences with taxonomic depth outside 6-7 levels "
                  f"(kept {len(df_):,})")
        df_[taxa_levels_full] = df_['id'].str.split(";", expand=True)
        df_["Species"] = df_["Species"].fillna("")
        
        # fill_species
        df_["Species"] = np.where(
            df_["Species"].str.strip() == "",
            df_["Genus"] + "_sp",
            df_["Genus"] + "_" + df_["Species"]
        )
        
        # collapse low-rep taxa
        species_counts = df_["Species"].value_counts()
        low_rep_taxa = set(species_counts[species_counts < threshold].index)  # set for O(1) lookup
        
        df_["Species"] = np.where(
            df_["Species"].isin(low_rep_taxa),
            df_["Genus"] + "_sp",
            df_["Species"]
        )
        
        df_["id"] = df_[taxa_levels_full].fillna("").apply(lambda x: ";".join(x), axis=1)
        
        post_collapse_counts = df_["id"].value_counts()
        still_singleton = set(post_collapse_counts[post_collapse_counts < 2].index)
        n_before = len(df_)
        df_ = df_[~df_["id"].isin(still_singleton)]
        if verbose:
            print(f"Removed {n_before - len(df_):,} sequences whose lineage appears only once "
                  f"after collapsing rare species (kept {len(df_):,})")
        
        return df_[["id", "sequence"]]
    else:
        n_before = len(df_)
        df_filtered = df_[df_["levels"] == n_levels]
        if verbose:
            print(f"Removed {n_before - len(df_filtered):,} sequences with taxonomic depth != {n_levels} "
                  f"(kept {len(df_filtered):,})")
        return df_filtered


def down_sample(df, col="id", n=200, random_state=None) -> pd.DataFrame:
    data = []
    for _, group in df.groupby(col):
        if len(group) > n:
            data.append(group.sample(n, random_state=random_state))
        else:
            data.append(group)
    return pd.concat(data, ignore_index=True)
