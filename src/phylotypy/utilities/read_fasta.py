import gzip
from pathlib import Path
import re
from collections import defaultdict
import zipfile
import fnmatch
import shutil
import pandas as pd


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


def is_gzip_file(file_path):
    try:
        with gzip.open(file_path, 'rb') as f:
            f.readlines(1)
        return True
    except:
        return False


def _qza_artifact_type(zf: zipfile.ZipFile) -> str | None:
    """Return the QIIME 2 semantic type (e.g. 'FeatureData[Sequence]') from the
    archive's top-level ``<uuid>/metadata.yaml``, or None if it can't be found."""
    for name in zf.namelist():
        # top-level metadata only, not provenance/.../metadata.yaml
        if name.count("/") == 1 and name.endswith("/metadata.yaml"):
            text = zf.read(name).decode("utf-8", errors="replace")
            match = re.search(r"^type:\s*(.+?)\s*$", text, re.MULTILINE)
            return match.group(1) if match else None
    return None


def unqza(qza_file: str | Path, dest_dir: str | Path | None = None,
          overwrite: bool = True) -> Path:
    """Extract the sequences fasta from a QIIME 2 ``.qza`` artifact.

    A .qza is a zip archive laid out as ``<uuid>/data/dna-sequences.fasta`` plus
    metadata and provenance. This pulls out the fasta so it can be passed to
    read_taxa_fasta() / classify_sequences(). Use it on a
    ``FeatureData[Sequence]`` artifact, such as the representative sequences
    from DADA2 or Deblur.

    Parameters:
        qza_file: path to the .qza file.
        dest_dir: folder to write the fasta into. Defaults to the folder that
            holds the .qza. Created if it doesn't exist.
        overwrite: if False, raise FileExistsError instead of replacing an
            existing fasta (default: True).

    Returns:
        Path: the extracted fasta, named ``<qza stem>.fasta``.

    Raises:
        FileNotFoundError: qza_file does not exist.
        ValueError: qza_file is not a zip/qza, is an aligned-sequence artifact,
            or holds no single sequences fasta (e.g. a FeatureData[Taxonomy]).
        FileExistsError: overwrite=False and the output fasta already exists.

    Examples:
        >>> fasta = unqza("rep-seqs.qza", "results")
        >>> seqs = read_taxa_fasta(fasta)
    """
    from .helpers import path_helper  # local import: helpers imports this module

    qza_path = path_helper(qza_file, must_exist=True)
    if not zipfile.is_zipfile(qza_path):
        raise ValueError(f"{qza_path} is not a QIIME 2 .qza (zip) archive.")

    out_dir = qza_path.parent if dest_dir is None else path_helper(dest_dir)

    with zipfile.ZipFile(qza_path, "r") as zf:
        artifact_type = _qza_artifact_type(zf)
        if artifact_type and "AlignedSequence" in artifact_type:
            raise ValueError(
                f"{qza_path.name} is a {artifact_type} artifact. Gap characters in an "
                "alignment interfere with k-mer classification; use the unaligned "
                "representative sequences (FeatureData[Sequence]) instead."
            )

        # only <uuid>/data/*.fasta, never anything under provenance/
        data_fasta = [m for m in zf.namelist()
                      if m.count("/") == 2 and fnmatch.fnmatch(m, "*/data/*.fasta")]
        if len(data_fasta) != 1:
            found = "no" if not data_fasta else f"{len(data_fasta)}"
            raise ValueError(
                f"Expected one sequences fasta in {qza_path.name}, found {found}. "
                f"Artifact type: {artifact_type or 'unknown'}. unqza() works on "
                "FeatureData[Sequence] artifacts (e.g. DADA2/Deblur rep-seqs)."
            )

        dest = out_dir / f"{qza_path.stem}.fasta"
        if dest.exists() and not overwrite:
            raise FileExistsError(f"{dest} already exists (pass overwrite=True to replace it).")

        out_dir.mkdir(parents=True, exist_ok=True)
        with zf.open(data_fasta[0]) as src, dest.open("wb") as dst:
            shutil.copyfileobj(src, dst)

    return dest


def read_qza(qza_file: str | Path) -> pd.DataFrame:
    """Read the sequences in a QIIME 2 ``FeatureData[Sequence]`` .qza straight
    into the same id/sequence DataFrame read_taxa_fasta() returns, without
    leaving an extracted fasta on disk. See unqza() for what is accepted."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        return read_taxa_fasta(unqza(qza_file, tmp))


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


if __name__ == "__main__":
    fasta_data_file = ["data/test_2_fasta.fa",
                       "data/test_3_fasta.fa",
                       "data/test_4_fasta.fa"] # sys.argv[1]
    for f in fasta_data_file:
        print(Path(f).is_file())

    try:
        for fasta in fasta_data_file:
            fasta_data_loaded = read_taxa_fasta(fasta)
            print(fasta_data_loaded["id"].head())
    except Exception as e:
        print(e)
