from pathlib import Path
import unittest

from phylotypy import fasta_tools


class TestTrainingData(unittest.TestCase):
    def setUp(self) -> None:
        self.current_dir = Path(__file__).parent
        self.fasta_dir = self.current_dir / 'test_fasta'
        self.fasta_file_suborder = self.fasta_dir / "test_fasta_suborder.fa"  # has suborder
        self.fasta_file_short = self.fasta_dir / "test_fasta_short_taxa.fa" # missing some taxa levels

    def test_is_gzip(self):
        gz_file = self.current_dir / "test_fasta" / "test_fasta_short_taxa.fa.gz"
        observed = fasta_tools.is_gzip_file(gz_file)
        self.assertTrue(observed)

        non_gz_file = self.current_dir / "test_fasta" / "test_fasta_short_taxa.fa"
        observed = fasta_tools.is_gzip_file(non_gz_file)
        self.assertFalse(observed)

    def test_fasta_id(self):
        # fasta string has suborder__
        ref = fasta_tools.read_taxa_fasta(self.fasta_file_suborder)
        fasta_string = ref["id"].iloc[0].split(";")
        self.assertTrue(len(fasta_string), 6)

        # fasta string taxonomy string missing taxa levels
        ref = fasta_tools.read_taxa_fasta(self.fasta_file_short)
        fasta_string = ref["id"].iloc[0].split(";")
        self.assertLess(len(fasta_string), 6)

        ref = fasta_tools.read_taxa_fasta(self.fasta_dir / "test_fasta_short_taxa.fa.gz")
        fasta_string = ref["id"].iloc[0].split(";")
        self.assertLess(len(fasta_string), 6)

    def test_rna_converted_to_dna_for_every_sequence(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            rna = Path(tmp) / "rna.fa"
            rna.write_text(">s1\nACGU\nUUAA\n>s2\nGGUC\n>s3\nUACG\n")
            ref = fasta_tools.read_taxa_fasta(rna)
        self.assertEqual(ref["sequence"].tolist(), ["ACGTTTAA", "GGTC", "TACG"])

    def test_is_gzip_checks_content_not_name(self):
        import gzip, tempfile
        with tempfile.TemporaryDirectory() as tmp:
            disguised = Path(tmp) / "looks_plain.fa"   # gzip content, no .gz suffix
            with gzip.open(disguised, "wt") as f:
                f.write(">s1\nACGT\n")
            self.assertTrue(fasta_tools.is_gzip_file(disguised))
            self.assertEqual(fasta_tools.read_taxa_fasta(disguised)["sequence"].tolist(), ["ACGT"])


class TestDeprecatedModules(unittest.TestCase):
    """read_fasta / write_fasta still work until 2.0, but warn."""

    def _fresh(self):
        import sys
        import phylotypy
        for name in ("read_fasta", "write_fasta"):
            sys.modules.pop(f"phylotypy.utilities.{name}", None)
            phylotypy.__dict__.pop(name, None)

    def test_from_phylotypy_import_read_fasta_warns_and_works(self):
        self._fresh()
        with self.assertWarns(DeprecationWarning) as ctx:
            from phylotypy import read_fasta
        self.assertIn("fasta_tools", str(ctx.warning))
        self.assertIs(read_fasta.read_taxa_fasta, fasta_tools.read_taxa_fasta)

    def test_import_write_fasta_from_utilities_warns_and_works(self):
        self._fresh()
        with self.assertWarns(DeprecationWarning):
            from phylotypy.utilities.write_fasta import df_to_fasta
        self.assertIs(df_to_fasta, fasta_tools.df_to_fasta)

    def test_plain_import_phylotypy_does_not_warn(self):
        import importlib, warnings
        import phylotypy
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            importlib.reload(phylotypy)


if __name__ == "__main__":
    unittest.main()
