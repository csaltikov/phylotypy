"""Tests for utilities.qza_tools.

The mock .qza archives are built on the fly with the same layout a real
QIIME 2 artifact uses (``<uuid>/metadata.yaml``, ``<uuid>/VERSION``,
``<uuid>/provenance/...``, ``<uuid>/data/...``), and the mock feature table is
a minimal BIOM 2.1 HDF5 file, so no binary fixture is checked into the repo.
"""
import io
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from phylotypy.utilities import fasta_tools, qza_tools

UUID = "a538f1e2-3c0c-4385-9585-4b206fca726b"

MOCK_FASTA = (
    ">996b2ae28652c380b59a73fad0d3dc4a\n"
    "TGAGGAATTTTCCGCAATGGGCGAAAGCCTGACGGAGCAATGCCGCGTGGAGGAAGAAAGCC\n"
    ">641225d38788f8e9b0d34f449cd2329e\n"
    "TGGGGAATTTTCCGCAATGGGCGAAAGCCTGACGGAGCAACGCCGCGTGAGGGATGAAGGCC\n"
    ">0f3c1a2b4d5e6f708192a3b4c5d6e7f8\n"
    "TACGGAGGATCCGAGCGTTATCCGGATTTATTGGGTTTAAAGGGAGCGTAGGCGGACGCTTA\n"
)
FEATURE_IDS = ["996b2ae28652c380b59a73fad0d3dc4a",
               "641225d38788f8e9b0d34f449cd2329e",
               "0f3c1a2b4d5e6f708192a3b4c5d6e7f8"]

# features x samples
MOCK_COUNTS = pd.DataFrame(
    [[10, 0, 5],
     [0, 3, 0],
     [7, 2, 1]],
    index=pd.Index(FEATURE_IDS, name="id"),
    columns=["S1", "S2", "S3"],
)

MOCK_CLASSIFIED = pd.DataFrame({
    "id": FEATURE_IDS,
    "classification": [
        "Bacteria(100);Bacillota(100);Bacilli(100);Lactobacillales(100);Streptococcaceae(99);Streptococcus(97)",
        "Bacteria(100);Bacillota(100);Clostridia(100);Eubacteriales(100);Lachnospiraceae(100);Blautia(90)",
        "Bacteria(100);Bacteroidota(100);Bacteroidia(100);Bacteroidales(100);Bacteroidaceae(100);Bacteroides(100)",
    ],
})


def make_biom_bytes(counts: pd.DataFrame) -> bytes:
    """Write ``counts`` (features x samples) as a minimal BIOM 2.1 HDF5 file."""
    csr = sparse.csr_matrix(counts.to_numpy(dtype=float))
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        f.attrs["format-version"] = [2, 1]
        f.attrs["shape"] = counts.shape
        f["observation/ids"] = np.array(counts.index, dtype="S")
        f["sample/ids"] = np.array(counts.columns, dtype="S")
        f["observation/matrix/data"] = csr.data
        f["observation/matrix/indices"] = csr.indices
        f["observation/matrix/indptr"] = csr.indptr
    return buf.getvalue()


def make_qza(path: Path, artifact_type: str = "FeatureData[Sequence]",
             data_files: dict[str, str | bytes] | None = None) -> Path:
    """Write a minimal QIIME 2-style .qza to ``path``."""
    if data_files is None:
        data_files = {"dna-sequences.fasta": MOCK_FASTA}
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{UUID}/metadata.yaml",
                    f"uuid: {UUID}\ntype: {artifact_type}\nformat: SomeDirectoryFormat\n")
        zf.writestr(f"{UUID}/VERSION", "QIIME 2\narchive: 5\nframework: 2020.8.0\n")
        # provenance carries its own metadata.yaml; it must not be mistaken for the top-level one
        zf.writestr(f"{UUID}/provenance/metadata.yaml",
                    f"uuid: {UUID}\ntype: Something[Else]\n")
        for name, content in data_files.items():
            zf.writestr(f"{UUID}/data/{name}", content)
    return path


def make_table_qza(path: Path, counts: pd.DataFrame = MOCK_COUNTS) -> Path:
    return make_qza(path, qza_tools.TABLE_TYPE, {"feature-table.biom": make_biom_bytes(counts)})


@pytest.fixture
def mock_qza(tmp_path):
    return make_qza(tmp_path / "rep_seqs.qza")


@pytest.fixture
def table_qza(tmp_path):
    return make_table_qza(tmp_path / "table.qza")


# --- unqza / sequences ---------------------------------------------------------

def test_unqza_extracts_fasta_to_dest_dir(mock_qza, tmp_path):
    out_dir = tmp_path / "out" / "nested"
    fasta = qza_tools.unqza(mock_qza, out_dir)

    assert fasta == out_dir / "rep_seqs.fasta"
    assert fasta.read_text() == MOCK_FASTA


def test_unqza_defaults_to_qza_folder(mock_qza):
    fasta = qza_tools.unqza(str(mock_qza))
    assert fasta == mock_qza.with_suffix(".fasta")
    assert fasta.is_file()


def test_unqza_extracts_biom_from_a_table(table_qza, tmp_path):
    biom = qza_tools.unqza(table_qza, tmp_path / "out")
    assert biom == tmp_path / "out" / "table.biom"
    pd.testing.assert_frame_equal(qza_tools.read_biom(biom), MOCK_COUNTS)


def test_unqza_output_reads_with_read_taxa_fasta(mock_qza, tmp_path):
    df = fasta_tools.read_taxa_fasta(qza_tools.unqza(mock_qza, tmp_path))
    assert list(df.columns) == ["id", "sequence"]
    assert len(df) == 3
    assert df["id"].iloc[0] == FEATURE_IDS[0]


def test_read_qza_sequences_returns_dataframe_and_leaves_no_file(mock_qza):
    df = qza_tools.read_qza_sequences(mock_qza)
    assert len(df) == 3
    assert not mock_qza.with_suffix(".fasta").exists()


def test_read_qza_sequences_rejects_a_table(table_qza):
    with pytest.raises(ValueError, match="expected FeatureData"):
        qza_tools.read_qza_sequences(table_qza)


def test_artifact_type(mock_qza, table_qza):
    assert qza_tools.artifact_type(mock_qza) == qza_tools.SEQUENCE_TYPE
    assert qza_tools.artifact_type(table_qza) == qza_tools.TABLE_TYPE


def test_unqza_overwrite_false(mock_qza, tmp_path):
    qza_tools.unqza(mock_qza, tmp_path)
    with pytest.raises(FileExistsError):
        qza_tools.unqza(mock_qza, tmp_path, overwrite=False)


def test_unqza_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        qza_tools.unqza(tmp_path / "nope.qza", tmp_path)


def test_unqza_not_a_zip(tmp_path):
    bogus = tmp_path / "bogus.qza"
    bogus.write_text(MOCK_FASTA)
    with pytest.raises(ValueError, match="not a QIIME 2"):
        qza_tools.unqza(bogus, tmp_path)


def test_unqza_unsupported_artifact_type(tmp_path):
    taxonomy_qza = make_qza(tmp_path / "taxonomy.qza", "FeatureData[Taxonomy]",
                            {"taxonomy.tsv": "Feature ID\tTaxon\n"})
    with pytest.raises(ValueError, match=r"FeatureData\[Taxonomy\]"):
        qza_tools.unqza(taxonomy_qza, tmp_path)


def test_unqza_rejects_aligned_sequences(tmp_path):
    aligned = make_qza(tmp_path / "aligned.qza", "FeatureData[AlignedSequence]",
                       {"aligned-dna-sequences.fasta": ">a\nAC--GT\n"})
    with pytest.raises(ValueError, match="AlignedSequence"):
        qza_tools.unqza(aligned, tmp_path)


def test_unqza_missing_data_file(tmp_path):
    empty = make_qza(tmp_path / "empty.qza", data_files={})
    with pytest.raises(ValueError, match="found none"):
        qza_tools.unqza(empty, tmp_path)


def test_unqza_ignores_fasta_outside_data(tmp_path):
    qza = make_qza(tmp_path / "rep_seqs.qza")
    with zipfile.ZipFile(qza, "a") as zf:
        zf.writestr(f"{UUID}/provenance/artifacts/x/stray.fasta", ">x\nAAAA\n")
    assert qza_tools.unqza(qza, tmp_path / "out").read_text() == MOCK_FASTA


# --- feature tables ------------------------------------------------------------

def test_read_qza_table_returns_integer_counts(table_qza):
    counts = qza_tools.read_qza_table(table_qza)
    pd.testing.assert_frame_equal(counts, MOCK_COUNTS)
    assert all(dtype == np.int64 for dtype in counts.dtypes)


def test_read_biom_keeps_fractional_values(tmp_path):
    rel = MOCK_COUNTS / MOCK_COUNTS.sum()
    biom = tmp_path / "rel.biom"
    biom.write_bytes(make_biom_bytes(rel))
    pd.testing.assert_frame_equal(qza_tools.read_biom(biom), rel)


def test_read_biom_rejects_non_hdf5(tmp_path):
    json_biom = tmp_path / "table.biom"
    json_biom.write_text('{"format": "Biological Observation Matrix 1.0.0"}')
    with pytest.raises(ValueError, match="BIOM 2.1"):
        qza_tools.read_biom(json_biom)


def test_read_qza_table_rejects_sequences(mock_qza):
    with pytest.raises(ValueError, match=r"expected FeatureTable\[Frequency\]"):
        qza_tools.read_qza_table(mock_qza)


# --- merge_counts --------------------------------------------------------------

RANK_COLS = ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus"]


def test_merge_counts_per_feature_extended_by_default():
    merged = qza_tools.merge_counts(MOCK_CLASSIFIED, MOCK_COUNTS)
    assert list(merged.columns) == ["id", "classification", *RANK_COLS, "observed", "lineage",
                                    "S1", "S2", "S3"]
    first = merged.loc[merged["id"] == FEATURE_IDS[0]].iloc[0]
    assert first["S1"] == 10
    assert first["Genus"] == "Streptococcus"
    assert first["lineage"].startswith("k__Bacteria;p__Bacillota;")


def test_merge_counts_per_feature_simple():
    merged = qza_tools.merge_counts(MOCK_CLASSIFIED, MOCK_COUNTS, simple=True)
    assert list(merged.columns) == ["id", "classification", "S1", "S2", "S3"]


def test_merge_counts_collapses_to_a_rank_extended():
    by_phylum = qza_tools.merge_counts(MOCK_CLASSIFIED, MOCK_COUNTS, rank="phylum")
    assert list(by_phylum.columns) == ["Kingdom", "Phylum", "lineage", "S1", "S2", "S3"]
    # Bacillota = features 1 + 2, sorted first because it is most abundant (18 vs 10)
    assert by_phylum["Phylum"].tolist() == ["Bacillota", "Bacteroidota"]
    assert by_phylum["lineage"].tolist() == ["k__Bacteria;p__Bacillota", "k__Bacteria;p__Bacteroidota"]
    assert by_phylum.iloc[0][["S1", "S2", "S3"]].tolist() == [10, 3, 5]


def test_merge_counts_collapses_to_a_rank_simple():
    by_phylum = qza_tools.merge_counts(MOCK_CLASSIFIED, MOCK_COUNTS, rank="Phylum", simple=True)
    assert list(by_phylum.columns) == ["Phylum", "S1", "S2", "S3"]
    assert by_phylum["Phylum"].tolist() == ["Bacillota", "Bacteroidota"]


def test_merge_counts_keeps_same_named_taxa_under_different_parents_apart():
    # two different lineages that both end in a genus called "Homonym"
    classified = MOCK_CLASSIFIED.copy()
    classified.loc[0, "classification"] = classified.loc[0, "classification"].replace("Streptococcus", "Homonym")
    classified.loc[2, "classification"] = classified.loc[2, "classification"].replace("Bacteroides", "Homonym")
    by_genus = qza_tools.merge_counts(classified, MOCK_COUNTS, rank="genus")
    homonyms = by_genus[by_genus["Genus"] == "Homonym"]
    assert len(homonyms) == 2
    assert set(homonyms["Family"]) == {"Streptococcaceae", "Bacteroidaceae"}


def test_merge_counts_accepts_extended_results():
    from phylotypy import results
    extended = results.summarize_predictions(MOCK_CLASSIFIED)
    merged = qza_tools.merge_counts(extended, MOCK_COUNTS)
    assert merged.columns.tolist().count("Genus") == 1
    assert len(merged) == 3


def test_merge_counts_from_files(tmp_path, table_qza):
    results = tmp_path / "results.tsv"
    MOCK_CLASSIFIED.to_csv(results, sep="\t", index=False)
    by_genus = qza_tools.merge_counts(results, table_qza, rank="genus")
    assert set(by_genus["Genus"]) == {"Streptococcus", "Blautia", "Bacteroides"}


def test_merge_counts_warns_about_unmatched_features():
    partial = MOCK_COUNTS.iloc[:2]
    with pytest.warns(UserWarning, match="Dropped 1 classified feature"):
        merged = qza_tools.merge_counts(MOCK_CLASSIFIED, partial)
    assert len(merged) == 2


def test_merge_counts_no_overlap():
    other = MOCK_COUNTS.rename(index=lambda i: "x" + i)
    with pytest.raises(ValueError, match="No feature ids are shared"):
        qza_tools.merge_counts(MOCK_CLASSIFIED, other)


@pytest.mark.parametrize("rank, message", [("strain", "Unknown rank"), ("species", "deeper")])
def test_merge_counts_bad_rank(rank, message):
    with pytest.raises(ValueError, match=message):
        qza_tools.merge_counts(MOCK_CLASSIFIED, MOCK_COUNTS, rank=rank)


# --- the user's real QIIME 2 sample (skipped where it isn't present) -----------

REAL_QZA = Path(__file__).parents[1] / "local_items" / "representative_sequences.qza"


@pytest.mark.skipif(not REAL_QZA.is_file(), reason="local QIIME 2 sample not present")
def test_read_qza_sequences_real_artifact():
    df = qza_tools.read_qza_sequences(REAL_QZA)
    assert len(df) == 84
    assert df["sequence"].str.len().min() > 0
