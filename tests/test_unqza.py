"""Tests for read_fasta.unqza / read_qza.

The mock .qza archives are built on the fly with the same layout a real
QIIME 2 artifact uses (``<uuid>/metadata.yaml``, ``<uuid>/VERSION``,
``<uuid>/provenance/...``, ``<uuid>/data/...``), so no binary fixture is
checked into the repo.
"""
import zipfile
from pathlib import Path

import pytest

from phylotypy.utilities import read_fasta

UUID = "a538f1e2-3c0c-4385-9585-4b206fca726b"

MOCK_FASTA = (
    ">996b2ae28652c380b59a73fad0d3dc4a\n"
    "TGAGGAATTTTCCGCAATGGGCGAAAGCCTGACGGAGCAATGCCGCGTGGAGGAAGAAAGCC\n"
    ">641225d38788f8e9b0d34f449cd2329e\n"
    "TGGGGAATTTTCCGCAATGGGCGAAAGCCTGACGGAGCAACGCCGCGTGAGGGATGAAGGCC\n"
    ">0f3c1a2b4d5e6f708192a3b4c5d6e7f8\n"
    "TACGGAGGATCCGAGCGTTATCCGGATTTATTGGGTTTAAAGGGAGCGTAGGCGGACGCTTA\n"
)


def make_qza(path: Path, artifact_type: str = "FeatureData[Sequence]",
             data_files: dict[str, str] | None = None) -> Path:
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
        for name, text in data_files.items():
            zf.writestr(f"{UUID}/data/{name}", text)
    return path


@pytest.fixture
def mock_qza(tmp_path):
    return make_qza(tmp_path / "rep_seqs.qza")


def test_unqza_extracts_fasta_to_dest_dir(mock_qza, tmp_path):
    out_dir = tmp_path / "out" / "nested"
    fasta = read_fasta.unqza(mock_qza, out_dir)

    assert fasta == out_dir / "rep_seqs.fasta"
    assert fasta.read_text() == MOCK_FASTA


def test_unqza_defaults_to_qza_folder(mock_qza):
    fasta = read_fasta.unqza(str(mock_qza))
    assert fasta == mock_qza.with_suffix(".fasta")
    assert fasta.is_file()


def test_unqza_output_reads_with_read_taxa_fasta(mock_qza, tmp_path):
    df = read_fasta.read_taxa_fasta(read_fasta.unqza(mock_qza, tmp_path))
    assert list(df.columns) == ["id", "sequence"]
    assert len(df) == 3
    assert df["id"].iloc[0] == "996b2ae28652c380b59a73fad0d3dc4a"


def test_read_qza_returns_dataframe_and_leaves_no_file(mock_qza):
    df = read_fasta.read_qza(mock_qza)
    assert len(df) == 3
    assert not mock_qza.with_suffix(".fasta").exists()


def test_unqza_overwrite_false(mock_qza, tmp_path):
    read_fasta.unqza(mock_qza, tmp_path)
    with pytest.raises(FileExistsError):
        read_fasta.unqza(mock_qza, tmp_path, overwrite=False)


def test_unqza_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_fasta.unqza(tmp_path / "nope.qza", tmp_path)


def test_unqza_not_a_zip(tmp_path):
    bogus = tmp_path / "bogus.qza"
    bogus.write_text(MOCK_FASTA)
    with pytest.raises(ValueError, match="not a QIIME 2"):
        read_fasta.unqza(bogus, tmp_path)


def test_unqza_wrong_artifact_type(tmp_path):
    taxonomy_qza = make_qza(tmp_path / "taxonomy.qza", "FeatureData[Taxonomy]",
                            {"taxonomy.tsv": "Feature ID\tTaxon\n"})
    with pytest.raises(ValueError, match=r"FeatureData\[Taxonomy\]"):
        read_fasta.unqza(taxonomy_qza, tmp_path)


def test_unqza_rejects_aligned_sequences(tmp_path):
    aligned = make_qza(tmp_path / "aligned.qza", "FeatureData[AlignedSequence]",
                       {"aligned-dna-sequences.fasta": ">a\nAC--GT\n"})
    with pytest.raises(ValueError, match="AlignedSequence"):
        read_fasta.unqza(aligned, tmp_path)


def test_unqza_ignores_fasta_outside_data(tmp_path):
    qza = make_qza(tmp_path / "rep_seqs.qza")
    with zipfile.ZipFile(qza, "a") as zf:
        zf.writestr(f"{UUID}/provenance/artifacts/x/stray.fasta", ">x\nAAAA\n")
    assert read_fasta.unqza(qza, tmp_path / "out").read_text() == MOCK_FASTA


REAL_QZA = Path(__file__).parents[1] / "local_items" / "representative_sequences.qza"


@pytest.mark.skipif(not REAL_QZA.is_file(), reason="local QIIME 2 sample not present")
def test_read_qza_real_artifact():
    df = read_fasta.read_qza(REAL_QZA)
    assert len(df) == 84
    assert df["sequence"].str.len().min() > 0
