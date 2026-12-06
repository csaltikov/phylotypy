from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Dict, Any

import multiprocessing as mp
import platform

if platform.system() == "Darwin":
    mp.set_start_method('spawn', force=True)

import re

import numpy as np
import pandas as pd
from numpy.dtypes import StringDType

from phylotypy import _worker_pool

'''
Naive Bayes Classifier for DNA sequences. The project is inspired by the 
following paper. The approach is to convert a DNA sequence to kmers and 
determine the probability of each kmer in the sequence.

Wang Q, Garrity GM, Tiedje JM, Cole JR. 
Naive Bayesian classifier for rapid assignment of rRNA sequences into 
the new bacterial taxonomy. 
Appl Environ Microbiol. 2007 Aug;73(16):5261-7. 
doi: 10.1128/AEM.00062-07. Epub 2007 Jun 22.
PMID: 17586664; PMCID: PMC1950982.
https://pubmed.ncbi.nlm.nih.gov/17586664/
'''


@dataclass(slots=True)
class KmerDB:
    conditional_prob: np.ndarray
    genera_idx: list
    genera_names: np.ndarray

    data: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        self.data = {
            "conditional_prob": self.conditional_prob,
            "genera_idx": self.genera_idx,
            "genera_names": self.genera_names
        }



@dataclass
class KmerIndices:
    """CSR-style compressed kmer storage — replaces list of lists."""
    indices: np.ndarray   # flat int32 array of all kmer indices
    offsets: np.ndarray   # int32 array of length n_sequences+1

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        return self.indices[self.offsets[i]:self.offsets[i+1]]


def get_all_kmers(sequence: str, kmer_size: int = 8) -> list:
    return [sequence[i: i + kmer_size] for i in range(len(sequence) - kmer_size + 1)]


def seq_to_base4(sequence: str | list):
    def convert_dna(dna_seq):
        dna_seq = dna_seq.upper()
        dna_seq = re.sub(r"[^ACGT]", "N", dna_seq)
        dna = "ACGT"
        base4 = "0123"
        translation_mapping = dna_seq.maketrans(dna, base4)
        return dna_seq.translate(translation_mapping)

    # check if 'sequence' is list or string
    if isinstance(sequence, str):
        return convert_dna(sequence)
    elif isinstance(sequence, list):
        converted = []
        for seq in sequence:
            converted.append(convert_dna(seq))
        return converted
    else:
        raise ValueError("Input should be a list or string")


def base4_to_index(base4_str: list) -> list:
    """Converts base4 string to a numpy array of indices but ignores kmers with an N"""
    converted_list: list = [int(item, 4) for item in base4_str if "N" not in item]
    return converted_list


def detect_kmers(sequence: str, kmer_size: int = 8) -> np.ndarray:
    """Detects kmers in a DNA sequence"""
    # Converts ACGT sequence data to base4
    kmers_: list = get_all_kmers(seq_to_base4(sequence), kmer_size)
    # Detected kmer indices, base 10, which are positions in a matrix
    kmers_ = base4_to_index(kmers_)
    return np.unique(kmers_).astype(np.int32)


def detect_kmer_indices(sequence: str, k: int=8) -> np.ndarray:
    base4_map = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    arr = np.array([base4_map.get(nuc, -1) for nuc in sequence], dtype=np.int8)
    if arr.size < k:
        return np.array([], dtype=np.int32)  # Return empty array for short sequences

    # Create a sliding window view
    shape = (arr.size - k + 1, k)
    strides = (arr.strides[0], arr.strides[0])
    kmers = np.lib.stride_tricks.as_strided(arr, shape=shape, strides=strides)

    exclude = np.any(kmers == -1, axis=1)

    # Convert to base10 indices
    valid_kmers = kmers[~exclude]
    if valid_kmers.shape[0] == 0:
        return np.array([], dtype=np.int32)

    powers = 4 ** np.arange(k - 1, -1, -1)
    valid_kmers = np.dot(valid_kmers, powers)
    return np.unique(valid_kmers).astype(np.int32)


def detect_kmers_across_sequences(sequences: list, kmer_size: int = 8, verbose: bool = False) -> list:
    """Find all kmers for a list of nucleotide sequences"""
    if verbose:
        print("Detecting kmers across sequences (standard)")
    
    n_sequences = len(sequences)
    offsets = np.zeros(n_sequences + 1, dtype=np.int32)
    results: list = [None] * n_sequences
    
    for i, seq in enumerate(sequences):
        r = detect_kmer_indices(seq, k=kmer_size)
        results[i] = r
        offsets[i+1] = offsets[i] + len(r)
        
    indices = np.empty(offsets[-1], dtype=np.int32)
    for i, r in enumerate(results):
        indices[offsets[i]:offsets[i+1]] = r
    
    del results
    
    if verbose:
        print("Done detecting kmers")
    return KmerIndices(indices=indices, offsets=offsets)


def detect_kmers_across_sequences_mp(sequences: list,
                                     kmer_size: int = 8,
                                     num_processes: int = 4,
                                     verbose: bool = False) -> KmerIndices:
    if verbose:
        print("Detecting kmers across sequences mp")
        print(f"Kmer size is set to {kmer_size}")

    n_sequences = len(sequences)
    # Cheap upper bound on total kmer indices (no kmer detection needed to compute it),
    # so the output buffer can be preallocated instead of materializing every
    # per-sequence result in a list before compacting them.
    upper_bound = sum(max(0, len(seq) - kmer_size + 1) for seq in sequences)

    pool = _worker_pool.get_pool(num_processes)
    func = partial(detect_kmers, kmer_size=kmer_size)
    chunksize = max(1, n_sequences // (num_processes * 4))

    indices = np.empty(upper_bound, dtype=np.int32)
    offsets = np.zeros(n_sequences + 1, dtype=np.int32)

    cursor = 0
    for i, r in enumerate(pool.imap(func, sequences, chunksize=chunksize)):
        n = len(r)
        indices[cursor:cursor + n] = r
        cursor += n
        offsets[i + 1] = cursor

    # upper_bound over-counts kmers dropped by N-filtering/dedup (~2% in practice);
    # a view is enough to trim to the real total, no need to pay for a full copy.
    indices = indices[:cursor]

    if verbose:
        print("Done detecting kmers")
    return KmerIndices(indices=indices, offsets=offsets)


def fix_kmers_length(kmer_arr, seq_len: int = 1400):
    n_missing = seq_len - len(kmer_arr)
    return np.concatenate([kmer_arr, np.full(n_missing, -1, dtype=int)])


def seq_to_kmers_database(sequences_db, seq_col: str = 'sequence', id_col: str = 'id',
                          kmer_size: int = 8, verbose: bool = False):
    """Builds a dense, padded kmer-index matrix for a batch of query sequences.

    Unlike detect_kmers_across_sequences[_mp] (CSR-style, for building the
    reference database), this pads every sequence's kmer indices to a common
    length so the result is a rectangular array -- needed by batch_classifier's
    bootstrap resampling, which samples columns directly.
    """
    if verbose:
        print(f"kmer_size is set to {kmer_size}")

    db = sequences_db

    if isinstance(sequences_db, str):
        if ".csv" in Path(sequences_db).suffix:
            db = pd.read_csv(sequences_db)
        if ".tsv" in Path(sequences_db).suffix:
            db = pd.read_csv(sequences_db, sep="\t")
        else:
            db = pd.read_csv(sequences_db, sep=None, engine='python')

    pool = _worker_pool.get_pool()
    kmer_results = pool.starmap(detect_kmer_indices, [(s, kmer_size) for s in db[seq_col]])
    kmer_series = pd.Series(kmer_results, index=db.index)
    # Calculate max length
    max_seq_len = kmer_series.str.len().max().astype(int)

    # pad each sequence's kmer array to a common length (cheap; no pool needed)
    detected_kmers = kmer_series.apply(lambda x: fix_kmers_length(x, max_seq_len))
    genera_idx = genera_str_to_index(db[id_col])

    print("Done with detecting k-mers")
    # Create final array first column are the sequence indices
    all_kmers_arr = np.hstack((
        np.array(genera_idx).reshape(-1, 1),
        np.stack(detected_kmers.to_numpy())
    ), dtype=int)
    return [genera_idx, all_kmers_arr]


def calc_word_specific_priors(detected_kmers_list: list,
                              kmer_size: int = 8,
                              verbose: bool = False) -> np.ndarray:
    """
    Calculates the prior likelihoods for each kmer in the coprus of reference sequences

    Args:
        detected_kmers_list: a list of list where each sublist is a list of all kmers within a sequence
        kmer_size: size of the kmer, e.g. 8 nucleotides if kmer_size = 8
        verbose: do you want to see the progress

    Returns:
        a 1D array of prior probabilities of size 4^kmer_size
    """
    if verbose:
        print("Calculating word specific priors")
    # For the list of list to subset each list to just the unique kmers within each list
    # detected_kmers_list = [np.unique(kmer_indices) for kmer_indices in detected_kmers_list]

    n_seqs = len(detected_kmers_list)  # the corpus of N sequences
    priors = np.zeros(4 ** kmer_size)

    for i in range(n_seqs):
        idx_list = detected_kmers_list[i]
        priors[idx_list] +=1
    priors = (priors + 0.5) / (n_seqs + 1)
    return priors


def genera_str_to_index(genera: list) -> list:
    """Find unique genera, and convert the genera names to indices"""
    unique_genera = np.unique(genera)
    factor_map = {genus: idx for idx, genus in enumerate(unique_genera)}
    # Convert genera to factors using the mapping
    genera_factors = [factor_map[val] for val in genera]
    return genera_factors


def index_genus_mapper(genera_list: list):
    # Create a dictionary mapping unique values to integers
    unique_genera = np.unique(genera_list)
    # return factor_map
    return unique_genera


def consensus_bs_class(bs_class: np.array, genera_names) -> dict[str, list | Any]:
    """Convert the indices in the bootstrap array to taxonomy"""
    taxonomy: np.array = genera_names[bs_class]
    # sometimes taxonomy is empty or has "none" value
    mask = taxonomy != None
    taxonomy_filtered = taxonomy[mask]

    taxonomy_split = np.array([line.split(";") for line in taxonomy_filtered])

    def cumulative_join(col):
        join_taxa = [";".join(col[:i + 1]) for i in range(len(col))]
        return np.array(join_taxa, dtype=StringDType) #'<U300'

    taxa_cum_join_arr = np.apply_along_axis(cumulative_join, 1, taxonomy_split)

    taxa_string, confidence = np.apply_along_axis(get_consensus, axis=0, arr=taxa_cum_join_arr)

    return dict(taxonomy=np.array(taxa_string[-1].split(";")),
                confidence=confidence)


def get_consensus(taxa_cumm_join_arr: np.ndarray):
    """Helper for consensus_bs_class to find the best taxon and confidence level"""
    # get best ID and score for each column of the taxa array
    taxonomy, counts = np.unique(taxa_cumm_join_arr, return_counts=True)
    max_id = np.argmax(counts)

    id_fraction_arr = np.full(2, fill_value=["unclassified", 0], dtype=list)

    fraction = counts[max_id] / counts.sum()

    id_fraction_arr[0] = taxonomy[max_id]
    id_fraction_arr[1] = int(100 * fraction)

    return id_fraction_arr


def filter_taxonomy(classification: dict, min_confidence: float = 80) -> Dict:
    """Helper for create_con determines finds the best id"""

    high_confidence = np.where(classification["confidence"] >= min_confidence)[0]

    # in case all confidence scores are below min_confidence
    if high_confidence.size == 0:
        first_taxon = classification["taxonomy"][0]
        first_confidence = classification["confidence"][0]
        taxonomy = np.array([first_taxon], dtype=StringDType)
        confidence =  np.array([first_confidence])
    else:
        taxonomy = classification["taxonomy"][high_confidence]
        confidence = classification["confidence"][high_confidence]
    return dict(
        taxonomy=taxonomy,
        confidence=confidence
    )


def print_taxonomy(consensus: dict, n_levels=6) -> str:
    original_levels = len(consensus["taxonomy"])
    given_levels = original_levels
    extra_levels = n_levels - given_levels

    taxa_idx = np.arange(original_levels)

    last_taxa = consensus["taxonomy"][taxa_idx[-1]]
    last_confidence = consensus["confidence"][taxa_idx[-1]]
    unclassified = f"{last_taxa}_unclassified"

    taxonomy = np.concatenate((consensus["taxonomy"], [unclassified] * extra_levels), axis=0)
    confidence = np.concatenate((consensus["confidence"], [last_confidence] * extra_levels), axis=0)

    # Construct the classification string
    updated_classification = [f"{taxa}({conf})" for taxa, conf in zip(taxonomy, confidence.astype(int))]

    return ";".join(updated_classification)
