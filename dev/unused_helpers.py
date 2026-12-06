"""Functions moved out of phylotypy/utilities/helpers.py for review.

Nothing in phylotypy (package code, tests, CLI, docs) calls any of these, so
they were taken out of the installed package. This file lives outside src/,
so it is not shipped. Sift through and decide, for each one, whether to
delete it, keep it here as a personal script, or bring it back into the
package (with tests).

Notes from the move:

- dataframe_to_fasta: duplicate of fasta_tools.df_to_fasta, which also wraps
  lines and writes gzip. Probably delete.
- taxa_to_dataframe, fix_qiime_taxa: parse a QIIME 2-style taxonomy.tsv
  ("k__Bacteria; p__..."). Could be useful if phylotypy ever reads QIIME 2
  FeatureData[Taxonomy] reference artifacts (see qza_tools).
- convert_dict_keys_to_int: one-line dict comprehension. Probably delete.
- pickle_and_compress: needs the external `pigz` program installed; fails if
  it isn't. unpickle_and_decompress / load_pickle are plain gzip/pickle reads,
  and classifier.load_classifier already loads saved databases.
- NCBI taxonomy lookup (MAX_RETRIES, INITIAL_WAIT_TIME, get_eutils_results,
  summarize_taxa_ids, parse_taxa_xml, get_taxa_ids): queries NCBI E-utilities
  for taxonomy ids and lineages. In get_taxa_ids, `term` (with the
  "AND Bacteria[Subtree]" filter) is built and printed, but `terms` is what
  gets sent, so the filter is never applied. NCBI also asks clients to send a
  real tool name and contact email.
"""
import gzip
import io
import json
import pickle
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import pandas as pd
import requests

MAX_RETRIES = 5  # Limit the total number of attempts
INITIAL_WAIT_TIME = 2  # Start with a 2-second wait


def dataframe_to_fasta(df, fasta_file):
    with open(fasta_file, "w") as f:
        for index, row in df.iterrows():
            f.write(f">{row['id']}\n{row['sequence']}\n")


def taxa_to_dataframe(taxa_file):
    file_path = Path(taxa_file)
    if not file_path.is_file():
        print("Taxa file not found")
        return None
    taxa_table_df = pd.read_csv(file_path, sep="\t", names=["id", "taxonomy"])
    taxa_levels = ["Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "_"]
    taxa_table_df[taxa_levels] = taxa_table_df['taxonomy'].str.split(';', expand=True)
    taxa_table_df['taxonomy'] = taxa_table_df['taxonomy'].str.rstrip(';')
    taxa_table_df.drop(["_"], axis="columns", inplace=True)
    return taxa_table_df


def fix_qiime_taxa(taxa_string):
    taxonomy = re.sub(r"\s*\w+__", "", taxa_string)
    return taxonomy


def convert_dict_keys_to_int(d):
    """
    Convert the keys of a dictionary from strings to integers.

    Parameters:
    d (dict): The dictionary with string keys to be converted.

    Returns:
    dict: A new dictionary with integer keys.
    """
    return {int(key): value for key, value in d.items()}


def pickle_and_compress(obj, output_file: str | Path):
    """
    Pickles a Python object and compresses it into a .pkl.gz file using gzip or pigz.

    Parameters:
        obj (object): The Python object to pickle and compress.
        output_file (str): The path to the output compressed .pkl.gz file.
    """
    # Start the subprocess to compress the output with pigz (parallel gzip)
    with subprocess.Popen(['pigz', '-c'], stdin=subprocess.PIPE, stdout=open(output_file, 'wb')) as proc:
        # Create an in-memory buffer to pickle the object
        with io.BytesIO() as buffer:
            pickle.dump(obj, buffer)  # Pickle the object into the buffer
            buffer.seek(0)  # Go to the start of the buffer before writing
            proc.stdin.write(buffer.read())  # Write the pickled object to the subprocess for compression


def unpickle_and_decompress(input_file: str | Path):
    """
    Unpickles and decompresses a .pkl.gz file to retrieve the original Python object.

    Parameters:
        input_file (str): The path to the compressed .pkl.gz file.

    Returns:
        object: The Python object that was pickled and compressed.
    """
    # Open the gzipped file and unpickle the object
    with gzip.open(input_file, 'rb') as f:
        obj = pickle.load(f)  # Unpickle and load the object from the file
    return obj


def load_pickle(input_file: str | Path):
    with open(input_file, 'rb') as f:
        return pickle.load(f)


def summarize_taxa_ids(api_res):
    '''Formats the NCBI esummary "result" output'''
    recs = defaultdict(list)
    results = api_res.get("result", {})
    for kk, vv in results.items():
        if "uids" not in kk:
            for k, v in vv.items():
                recs[k].append(v)
    return recs


def get_eutils_results(url, payload):
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(url, params=payload)
            r.raise_for_status()

            fmt = payload.get("retmode", None)
            if fmt == "json":
                try:
                    return r.json()
                except json.JSONDecodeError:
                    print(f"Request failed to decode {url}")
                    return r.text
            return r.text

        except requests.exceptions.HTTPError as e:
            failed_response = e.response
            if failed_response.status_code == 429:
                wait_time = INITIAL_WAIT_TIME * (2 ** attempt)
                retry_after = r.headers.get("Retry-After")
                if retry_after:
                    wait_time = int(retry_after)
                if attempt +1 == MAX_RETRIES:
                    print(f"Max retries reached for {url}")
                    raise
                print(f"Rate limited, waiting {wait_time}s (attempt {attempt + 1}/{MAX_RETRIES})")
                time.sleep(wait_time)
            else:
                raise

        except requests.exceptions.Timeout:
            print("Request timed out")
            raise

        except requests.exceptions.RequestException as e:
            print(f"Request failed {e}")
            raise


def parse_taxa_xml(res):
    root = ET.fromstring(res)
    top_level = root.findall("Taxon")

    def parse_lineage(lineage):
        saved_lineage = {}
        for rec in lineage:
            level = rec.findtext("Rank")
            taxon = rec.findtext("ScientificName")
            saved_lineage[level] = taxon
        return saved_lineage

    all_results = []
    for taxon in top_level:
        taxid = taxon.findtext("TaxId")
        name = taxon.findtext("ScientificName")
        rank = taxon.findtext("Rank")
        lineage = taxon.find("LineageEx")

        extended_lineage = parse_lineage(lineage)
        extended_lineage["taxid"] = taxid
        extended_lineage[rank] = name
        all_results.append(extended_lineage)
    return all_results


def get_taxa_ids(taxa_names, email: str = None):
    if not isinstance(taxa_names, list):
        taxa_names = [taxa_names]
    #terms = " OR ".join(taxa_names)
    terms = " OR ".join(f'{name}[Scientific Name]' for name in taxa_names)
    term = f"({terms}) AND Bacteria[Subtree]"
    print(term)
    search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

    payload = dict(db="taxonomy", term=terms, retmode="json")
    payload.update(tool="my_script_name", email=email)
    response = get_eutils_results(url=search_url, payload=payload)

    exceed_limit = response.get("error", [])
    if exceed_limit:
        print(exceed_limit)
        return dict(error=exceed_limit)

    ids_list = response.get("esearchresult", {}).get("idlist", [])
    taxa_errors = response.get("esearchresult", {}).get("errorlist", [])
    if taxa_errors:
        print("Taxa not found: ", taxa_errors)

    taxa_id_payload = dict(db="taxonomy", id=",".join(ids_list), retmode="xml")
    found_ids = get_eutils_results(url=fetch_url, payload=taxa_id_payload)

    return found_ids


if __name__ == "__main__":
    print("Support tools for phylotypy package")
    taxa_list = [
        "Methanobrevibacter",
        "Halobacterium",
        "Nitrosopumilus",
        "Thermoproteus",
        "Sulfolobus",
        "Escherichia",
        "Staphylococcus",
        "Bacillus",
        "Test",
        "Pseudomonas",
        "Salmonella"
    ]
    res0 = get_taxa_ids(taxa_list, email="me@gmail.com")
    res0_dict = parse_taxa_xml(res0)
    # res0_dict = summarize_taxa_ids(res0)
    res0_df = pd.DataFrame(res0_dict)
    print(res0_df.head())
    # print(get_taxa_ids(["Methanobrevibacter"]))


# ============================================================================
# Moved out of the package in the 1.0.0 cleanup (not used by phylotypy).
# ============================================================================

# --- training_data.py: reference training-set downloads -----------------
# Download the RDP / SILVA DADA2-formatted training sets from Zenodo.
# Nothing calls these, and docs/training-data.md tells users to download
# the files themselves. Bug: download_and_extract() returns early, without
# downloading, whenever the output directory already exists. Could be the
# start of a `phylotypy download rdp|silva` command if you want one.
# Needs: requests, urllib.parse, phylotypy.fasta_tools.
from urllib.parse import urljoin, urlparse

from phylotypy import fasta_tools


def download_and_extract(url, output_dir: str | Path):
    """
    Downloads a tar.gz file from the given URL and extracts it to the specified output directory.

    Parameters:
    url (str): The URL of the tar.gz file to download.
    output_dir (str or Path): The directory where the contents should be extracted.
    """
    # Ensure output_dir is a Path object
    if isinstance(output_dir, str):
        print(f"Download directory is a string {output_dir}")
        output_dir = Path(output_dir).expanduser().resolve()

    # Ensure the output directory exists
    if not output_dir.exists():
        print(f"Creating output directory: {output_dir}...")
        output_dir.mkdir(parents=True, exist_ok=True)

    else:
        return print("there's a problem")

    # Path to the downloaded file
    download_path = output_dir / Path(url).name.rstrip("?download")

    print(f"The file was downloaded: {download_path.exists()}")

    if not download_path.exists():
        print("Downloading the file...")
        response = requests.get(url, stream=True)
        if response.status_code == 200:
            with open(download_path, 'wb') as file:
                for chunk in response.iter_content(chunk_size=1024):
                    file.write(chunk)
            print(f"Downloaded: {download_path}")
        else:
            print("Failed to download the file")
            response.raise_for_status()

    print(f"File downloaded to {output_dir}")
    return output_dir


def rdp_train_set_19(out_dir: str | Path, level: str = "genus"):
    """
    Download the RDP's latest 16S rRNA full length gene training data set.
    The trainset is trainset19_072023.  The function converts the files into
    a Pandas Dataframe for use in the Phylotypy.train() function
    """
    base_url = "https://zenodo.org/records/14168771/files/"

    print("Starting...")
    #link_address = "https://mothur.s3.us-east-2.amazonaws.com/wiki/trainset19_072023.rdp.tgz"
    if level == "species":
        link_address = urljoin(base_url, "rdp_19_toSpecies_trainset.fa.gz")
    else:
        link_address = urljoin(base_url, "rdp_19_toGenus_trainset.fa.gz")
    output_dir = download_and_extract(link_address, out_dir)
    file_name = urlparse(link_address).path.split("/")[-1]
    fasta_file = output_dir.joinpath(file_name)
    print(fasta_file)
    print(fasta_file.exists())
    return fasta_file


def open_training_set(out_dir: str | Path, fasta_file: str | Path, db_name: str):
    if "rdp" in fasta_file:
        db_name = "trainset19_072023_db.csv"
    refdb = fasta_tools.read_taxa_fasta(fasta_file)
    db_file_path = Path(out_dir) / db_name  # "trainset19_072023_db.csv"
    refdb.to_csv(db_file_path, index=False)
    print("Done processing fasta file")
    print(f"trainset file is located at {db_file_path}")
    return refdb


def silva_train_set(out_dir):
    print("Starting...file is big!")
    # https://zenodo.org/records/14169026/files/silva_nr99_v138.2_toGenus_trainset.fa.gz?download=1
    link_address = "https://zenodo.org/records/14169026/files/silva_nr99_v138.2_toGenus_trainset.fa.gz"
    output_dir = download_and_extract(link_address, out_dir)
    fasta_file = output_dir.joinpath("silva_nr99_v138.2_toGenus_trainset.fa.gz")
    ref_db = fasta_tools.read_taxa_fasta(fasta_file)
    print("Done processing fasta file")
    silva_out = (output_dir.joinpath("silva_nr99_v138.2_toGenus_trainset.parquet"))
    print(f"Converting {fasta_file.name} to parquet...")
    ref_db.to_parquet(silva_out, compression='snappy', engine='pyarrow', index=False)


# --- results.py ---------------------------------------------------------
# Percent of samples where a feature reaches a minimum count. Could pair
# with the per-sample counts from `phylotypy merge` (e.g. a prevalence
# filter), but nothing uses it yet.


def prevalence(data: pd.Series, min_count: int = 1) -> int:
    '''Percent of samples in which a feature meets the minimum count threshold.
    
    Args:
        data: pd.Series of the features and their counts across all samples
        min_count: the minimum counts required to establish a sample positive for a feature
    
    Returns:
        int: prevalence as a whole-number percentage (0–100)
    '''
    return int(100 * (data >= min_count).sum() / len(data))


# --- kmers.py: decode a k-mer index back to its nucleotides --------------
# base10_base4(index) -> '0123...' and base4_to_nucleotide('0123') -> 'ACGT'.
# Useful for inspecting which k-mers drive a classification; only the
# test suite used them. (Their test, test_base10_base4_nucleotide, was
# removed with them.)


def base10_base4(kmer: int, kmer_size: int = 8) -> str:
    base4: str = ""
    i = 1
    while i <= kmer_size:
        kmer, remainder = divmod(kmer, 4)
        base4 += str(remainder)
        i += 1
    return base4[::-1]


def base4_to_nucleotide(base4_seq: str | list):
    def convert_base4(base4_str: str):
        dna = "ACGT"
        base4 = "0123"
        translation_mapping = base4_str.maketrans(base4, dna)
        return base4_str.translate(translation_mapping)

    # check if 'sequence' is list or string
    if isinstance(base4_seq, str):
        return convert_base4(base4_seq)
    elif isinstance(base4_seq, list):
        converted = []
        for seq in base4_seq:
            converted.append(convert_base4(seq))
        return converted
    else:
        raise ValueError("Input should be a list or string")

