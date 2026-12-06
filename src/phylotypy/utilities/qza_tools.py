"""Read QIIME 2 artifacts (.qza) without needing QIIME 2 installed.

A .qza is a zip archive laid out as ``<uuid>/metadata.yaml`` (which names the
artifact's semantic type), ``<uuid>/provenance/...`` and ``<uuid>/data/...``
(the payload). Two artifact types are supported:

- ``FeatureData[Sequence]``: representative sequences, e.g. DADA2/Deblur
  rep-seqs, stored as ``data/dna-sequences.fasta``.
- ``FeatureTable[Frequency]``: per-sample feature counts, stored as
  ``data/feature-table.biom`` (BIOM 2.1, an HDF5 file).

Typical workflow:

    >>> from phylotypy import classifier
    >>> from phylotypy.utilities import qza_tools
    >>> seqs = qza_tools.read_qza_sequences("rep-seqs.qza")
    >>> classified = classifier.classify_sequences(seqs, database)
    >>> counts = qza_tools.read_qza_table("table.qza")
    >>> by_genus = qza_tools.merge_counts(classified, counts, rank="genus")
    >>> asv_simple = qza_tools.merge_counts(classified, counts, simple=True)
"""
import fnmatch
import re
import shutil
import tempfile
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .fasta_tools import read_taxa_fasta
from .paths import path_helper

SEQUENCE_TYPE = "FeatureData[Sequence]"
TABLE_TYPE = "FeatureTable[Frequency]"

# artifact type -> (pattern of its file under <uuid>/data/, extension to save it with)
_PAYLOADS = {
    SEQUENCE_TYPE: ("*.fasta", ".fasta"),
    TABLE_TYPE: ("*.biom", ".biom"),
}


def _artifact_type(zf: zipfile.ZipFile) -> str | None:
    """Return the semantic type (e.g. 'FeatureData[Sequence]') from the archive's
    top-level ``<uuid>/metadata.yaml``, or None if it can't be found."""
    for name in zf.namelist():
        # top-level metadata only, not provenance/.../metadata.yaml
        if name.count("/") == 1 and name.endswith("/metadata.yaml"):
            text = zf.read(name).decode("utf-8", errors="replace")
            match = re.search(r"^type:\s*(.+?)\s*$", text, re.MULTILINE)
            return match.group(1) if match else None
    return None


def artifact_type(qza_file: str | Path) -> str | None:
    """Return the QIIME 2 semantic type of a .qza, e.g. 'FeatureTable[Frequency]'."""
    with zipfile.ZipFile(_open_qza(qza_file)) as zf:
        return _artifact_type(zf)


def _open_qza(qza_file: str | Path) -> Path:
    qza_path = path_helper(qza_file, must_exist=True)
    if not zipfile.is_zipfile(qza_path):
        raise ValueError(f"{qza_path} is not a QIIME 2 .qza (zip) archive.")
    return qza_path


def unqza(qza_file: str | Path, dest_dir: str | Path | None = None,
          overwrite: bool = True, expected_type: str | None = None) -> Path:
    """Extract the data file from a QIIME 2 .qza.

    A ``FeatureData[Sequence]`` artifact gives ``<qza stem>.fasta``; a
    ``FeatureTable[Frequency]`` artifact gives ``<qza stem>.biom``.

    Parameters:
        qza_file: path to the .qza file.
        dest_dir: folder to write into. Defaults to the folder that holds the
            .qza. Created if it doesn't exist.
        overwrite: if False, raise FileExistsError instead of replacing an
            existing file (default: True).
        expected_type: if given, raise ValueError unless the artifact is this
            type (e.g. ``qza_tools.TABLE_TYPE``).

    Returns:
        Path: the extracted file.

    Raises:
        FileNotFoundError: qza_file does not exist.
        ValueError: not a .qza, an unsupported or unexpected artifact type, or
            the data file is missing.
        FileExistsError: overwrite=False and the output file already exists.
    """
    qza_path = _open_qza(qza_file)
    out_dir = qza_path.parent if dest_dir is None else path_helper(dest_dir)

    with zipfile.ZipFile(qza_path, "r") as zf:
        found_type = _artifact_type(zf)
        _check_type(qza_path, found_type, expected_type)

        pattern, ext = _PAYLOADS[found_type]
        # only <uuid>/data/<file>, never anything under provenance/
        members = [m for m in zf.namelist()
                   if m.count("/") == 2 and fnmatch.fnmatch(m, f"*/data/{pattern}")]
        if len(members) != 1:
            raise ValueError(
                f"Expected one {ext} data file in {qza_path.name} ({found_type}), "
                f"found {len(members) or 'none'}."
            )

        dest = out_dir / f"{qza_path.stem}{ext}"
        if dest.exists() and not overwrite:
            raise FileExistsError(f"{dest} already exists (pass overwrite=True to replace it).")

        out_dir.mkdir(parents=True, exist_ok=True)
        with zf.open(members[0]) as src, dest.open("wb") as dst:
            shutil.copyfileobj(src, dst)

    return dest


def _check_type(qza_path: Path, found: str | None, expected: str | None) -> None:
    if found and "AlignedSequence" in found:
        raise ValueError(
            f"{qza_path.name} is a {found} artifact. Gap characters in an alignment "
            "interfere with k-mer classification; use the unaligned representative "
            f"sequences ({SEQUENCE_TYPE}) instead."
        )
    if found not in _PAYLOADS:
        raise ValueError(
            f"{qza_path.name} is a {found or 'unknown'} artifact. Supported types are "
            f"{SEQUENCE_TYPE} (e.g. DADA2/Deblur rep-seqs) and {TABLE_TYPE} (feature table)."
        )
    if expected and found != expected:
        raise ValueError(f"{qza_path.name} is a {found} artifact; expected {expected}.")


def read_qza_sequences(qza_file: str | Path) -> pd.DataFrame:
    """Read a ``FeatureData[Sequence]`` .qza into the id/sequence DataFrame that
    read_taxa_fasta() returns, without leaving an extracted fasta on disk."""
    with tempfile.TemporaryDirectory() as tmp:
        return read_taxa_fasta(unqza(qza_file, tmp, expected_type=SEQUENCE_TYPE))


def read_qza_table(qza_file: str | Path) -> pd.DataFrame:
    """Read a ``FeatureTable[Frequency]`` .qza into a counts DataFrame: one row per
    feature (ASV) id, one column per sample. See read_biom()."""
    with tempfile.TemporaryDirectory() as tmp:
        return read_biom(unqza(qza_file, tmp, expected_type=TABLE_TYPE))


def read_biom(biom_file: str | Path) -> pd.DataFrame:
    """Read a BIOM 2.1 (HDF5) feature table, such as ``qiime tools export`` writes,
    into a counts DataFrame indexed by feature id with one column per sample.

    Counts are returned as integers when they are all whole numbers.
    """
    import h5py
    from scipy import sparse

    biom_path = path_helper(biom_file, must_exist=True)
    if not h5py.is_hdf5(biom_path):
        raise ValueError(
            f"{biom_path} is not a BIOM 2.1 (HDF5) table. Older JSON BIOM 1.0 tables "
            "can be converted with: biom convert -i table.json -o table.biom --to-hdf5"
        )

    with h5py.File(biom_path, "r") as f:
        feature_ids = [i.decode() if isinstance(i, bytes) else str(i) for i in f["observation/ids"][:]]
        sample_ids = [i.decode() if isinstance(i, bytes) else str(i) for i in f["sample/ids"][:]]
        matrix = sparse.csr_matrix(
            (f["observation/matrix/data"][:],
             f["observation/matrix/indices"][:],
             f["observation/matrix/indptr"][:]),
            shape=(len(feature_ids), len(sample_ids)),
        ).toarray()

    if np.all(np.mod(matrix, 1) == 0):
        matrix = matrix.astype(np.int64)

    counts = pd.DataFrame(matrix, index=feature_ids, columns=sample_ids)
    counts.index.name = "id"
    return counts


def merge_counts(classified: pd.DataFrame | str | Path, counts: pd.DataFrame | str | Path,
                 rank: str | None = None, simple: bool = False) -> pd.DataFrame:
    """Join classification results with per-sample feature counts.

    Parameters:
        classified: output of classify_sequences() (columns 'id' and
            'classification'), or a path to the .tsv/.csv the CLI writes.
            Extended results (from --res-extended / summarize_predictions())
            work too; the taxonomy columns are rebuilt from 'classification'.
        counts: counts DataFrame from read_qza_table()/read_biom() (features
            as rows, samples as columns), or a path to a table .qza or .biom.
        rank: if None (default), return one row per feature (ASV) with its
            count in each sample. If a rank name ('phylum', 'genus', ...),
            combine features by taxon at that rank, like phyloseq's
            tax_glom(): every feature with the same lineage down to that rank
            becomes one row, with its counts summed in each sample, most
            abundant first. Features not classified down to that rank are
            pooled under '<parent>_unclassified' rather than dropped.
        simple: if False (default), include the taxonomy in the formats
            summarize_predictions() gives. Per feature: id, classification,
            one column per rank (Kingdom, Phylum, ...), observed, lineage.
            By rank: one column per rank down to that rank, plus a lineage
            string ('k__...;p__...'). If True, keep only id and
            classification per feature, or only the rank's own column.

    Returns:
        pd.DataFrame: the taxonomy columns, then one column per sample.

    Raises:
        ValueError: no feature ids are shared between the two inputs, or an
            unknown rank, or a rank deeper than the classifications.

    Features found in only one input are dropped with a warning, which usually
    means the table and the sequences came from different runs or filtering.
    """
    from ..results import TAXA_LEVELS, rank_code, summarize_predictions

    classified = _load_classified(classified)
    counts = _load_counts(counts)
    sample_cols = list(counts.columns)

    shared = classified["id"].isin(counts.index)
    if not shared.any():
        raise ValueError(
            "No feature ids are shared between the classification results and the "
            "feature table. Were both made from the same DADA2/Deblur run?"
        )
    n_missing_counts = int((~shared).sum())
    n_missing_class = int((~counts.index.isin(classified["id"])).sum())
    if n_missing_counts or n_missing_class:
        warnings.warn(
            f"Dropped {n_missing_counts} classified feature(s) not in the feature table and "
            f"{n_missing_class} table feature(s) with no classification.",
            stacklevel=2,
        )

    level = None
    if rank is not None:
        level = rank.capitalize()
        if level not in TAXA_LEVELS:
            raise ValueError(
                f"Unknown rank '{rank}'. Choose one of: {', '.join(TAXA_LEVELS).lower()}."
            )

    taxonomy = summarize_predictions(classified.loc[shared, ["id", "classification"]])
    rank_cols = [c for c in TAXA_LEVELS if c in taxonomy.columns]

    if level is None:
        keep = ["id", "classification"]
        if not simple:
            keep += [*rank_cols, "observed", "lineage"]
        merged = taxonomy[keep].merge(counts, left_on="id", right_index=True, how="inner")
        return merged.reset_index(drop=True)

    if level not in rank_cols:
        raise ValueError(
            f"Rank '{rank}' is deeper than the classifications, which have {len(rank_cols)} "
            f"levels ({', '.join(rank_cols).lower()})."
        )

    # group by the whole lineage down to the rank, as tax_glom does, so two
    # taxa that share a name under different parents stay separate
    group_cols = rank_cols[:rank_cols.index(level) + 1]
    merged = taxonomy[["id", *group_cols]].merge(counts, left_on="id", right_index=True, how="inner")
    collapsed = merged.groupby(group_cols, sort=False)[sample_cols].sum()
    collapsed = collapsed.loc[collapsed.sum(axis=1).sort_values(ascending=False, kind="stable").index]
    collapsed = collapsed.reset_index()

    if simple:
        return collapsed[[level, *sample_cols]]

    lineage = rank_code(group_cols[0]) + collapsed[group_cols[0]]
    for col in group_cols[1:]:
        lineage = lineage + ";" + rank_code(col) + collapsed[col]
    collapsed.insert(len(group_cols), "lineage", lineage)
    return collapsed


def _load_classified(classified) -> pd.DataFrame:
    if isinstance(classified, (str, Path)):
        path = path_helper(classified, must_exist=True)
        sep = "," if path.suffix.lower() == ".csv" else "\t"
        classified = pd.read_csv(path, sep=sep)
    missing = {"id", "classification"} - set(classified.columns)
    if missing:
        raise ValueError(f"Classification results are missing column(s): {sorted(missing)}.")
    return classified


def _load_counts(counts) -> pd.DataFrame:
    if isinstance(counts, (str, Path)):
        if str(counts).lower().endswith(".qza"):
            return read_qza_table(counts)
        return read_biom(counts)
    return counts
