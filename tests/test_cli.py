import contextlib
import io
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from phylotypy import cli, classifier, kmers, fasta_tools
from tests.test_qza_tools import (MOCK_CLASSIFIED, MOCK_COUNTS, make_biom_bytes, make_qza,
                                   make_table_qza)


class TestCliBase(unittest.TestCase):
    def setUp(self):
        self.current_dir = Path(__file__).parent
        self.fasta_dir = self.current_dir / "test_fasta"
        self.test_fasta = self.fasta_dir / "test_fasta.fa"
        self.test_ref = fasta_tools.read_taxa_fasta(self.test_fasta)
        self.expected_classification = (
            "Bacteria(100);Actinomycetota(100);Actinobacteria(100);"
            "Mycobacteriales(100);Mycobacteriaceae(100);Mycobacterium(100)"
        )

        self.tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_dir.cleanup)
        self.tmp_path = Path(self.tmp_dir.name)

        # Query fasta: same sequences as the reference, but with plain (non-taxonomy)
        # ids, standing in for representative sequences to classify.
        self.query_fasta = self.tmp_path / "query.fa"
        with open(self.query_fasta, "w") as f:
            for i, (seq_id, sequence) in enumerate(zip(self.test_ref["id"], self.test_ref["sequence"]), 1):
                f.write(f">query_seq{i}\n{sequence}\n")

    def run_cli(self, argv):
        """Run cli.main(argv), returning (exit_code, stdout)."""
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(argv)
        return code, buf.getvalue()


class TestBuildCommand(TestCliBase):
    def test_build_creates_a_loadable_pickled_database(self):
        out_pkl = self.tmp_path / "db.pkl"
        code, _ = self.run_cli([
            "build", "-i", str(self.test_fasta), "-o", str(out_pkl), "--threads", "1",
        ])

        self.assertEqual(code, 0)
        self.assertTrue(out_pkl.exists())

        with open(out_pkl, "rb") as f:
            database = pickle.load(f)

        self.assertIsInstance(database, kmers.KmerDB)
        self.assertEqual(len(set(database.genera_idx)), self.test_ref["id"].nunique())

    def test_build_creates_missing_output_directories(self):
        out_pkl = self.tmp_path / "nested" / "dir" / "db.pkl"
        code, _ = self.run_cli([
            "build", "-i", str(self.test_fasta), "-o", str(out_pkl), "--threads", "1",
        ])

        self.assertEqual(code, 0)
        self.assertTrue(out_pkl.exists())

    def test_build_rejects_a_missing_input_file(self):
        with self.assertRaises(SystemExit) as ctx:
            self.run_cli(["build", "-i", "does_not_exist.fa", "-o", str(self.tmp_path / "db.pkl")])
        self.assertEqual(ctx.exception.code, 2)


class TestClassifyCommand(TestCliBase):
    def setUp(self):
        super().setUp()
        self.db_pkl = self.tmp_path / "db.pkl"
        database = classifier.make_classifier(self.test_ref, multiprocess=False)
        with open(self.db_pkl, "wb") as f:
            pickle.dump(database, f)

    def test_classify_with_prebuilt_db_writes_tsv_results(self):
        out_tsv = self.tmp_path / "results.tsv"
        code, stdout = self.run_cli([
            "classify", "-i", str(self.query_fasta), "-d", str(self.db_pkl),
            "-o", str(out_tsv), "--min-consensus", "70",
        ])

        self.assertEqual(code, 0)
        self.assertIn("Classified 4 sequences", stdout)

        results = pd.read_csv(out_tsv, sep="\t")
        self.assertEqual(list(results.columns),
                         ["id", "classification", "Kingdom", "Phylum", "Class", "Order",
                          "Family", "Genus", "observed", "lineage"])
        self.assertEqual(len(results), 4)
        row = results.loc[results["id"] == "query_seq1"].iloc[0]
        self.assertEqual(row["classification"], self.expected_classification)
        self.assertEqual(row["Genus"], "Mycobacterium")
        self.assertTrue(row["lineage"].startswith("k__Bacteria;p__Actinomycetota;"))

    def test_classify_simple_writes_only_id_and_classification(self):
        out_tsv = self.tmp_path / "results.tsv"
        code, _ = self.run_cli([
            "classify", "-i", str(self.query_fasta), "-d", str(self.db_pkl),
            "-o", str(out_tsv), "--min-consensus", "70", "--simple",
        ])

        self.assertEqual(code, 0)
        results = pd.read_csv(out_tsv, sep="\t")
        self.assertEqual(list(results.columns), ["id", "classification"])
        observed = results.loc[results["id"] == "query_seq1", "classification"].iloc[0]
        self.assertEqual(observed, self.expected_classification)

    def test_classify_seed_repeats_results_exactly(self):
        outs = []
        for name in ("run1.tsv", "run2.tsv"):
            out = self.tmp_path / name
            code, _ = self.run_cli(["classify", "-i", str(self.query_fasta), "-d", str(self.db_pkl),
                                    "-o", str(out), "--seed", "2112", "--num-bootstrap", "20"])
            self.assertEqual(code, 0)
            outs.append(out.read_text())
        self.assertEqual(outs[0], outs[1])

    def test_classify_ignores_n_levels_with_a_note(self):
        out_tsv = self.tmp_path / "results.tsv"
        buf_err = io.StringIO()
        with contextlib.redirect_stderr(buf_err):
            code, _ = self.run_cli(["classify", "-i", str(self.query_fasta), "-d", str(self.db_pkl),
                                    "-o", str(out_tsv), "--n-levels", "3", "--simple"])
        self.assertEqual(code, 0)
        self.assertIn("--n-levels is no longer used", buf_err.getvalue())
        depths = pd.read_csv(out_tsv, sep="\t")["classification"].str.count(";") + 1
        self.assertEqual(set(depths), {6})  # the database's depth, not 3

    def test_n_levels_is_hidden_from_classify_help(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit):
            cli.main(["classify", "--help"])
        self.assertNotIn("--n-levels", buf.getvalue())

    def test_classify_still_accepts_res_extended(self):
        out_tsv = self.tmp_path / "results.tsv"
        code, _ = self.run_cli([
            "classify", "-i", str(self.query_fasta), "-d", str(self.db_pkl),
            "-o", str(out_tsv), "--res-extended",
        ])
        self.assertEqual(code, 0)
        self.assertIn("lineage", pd.read_csv(out_tsv, sep="\t").columns)

    def test_report_and_merge_read_the_extended_results(self):
        out_tsv = self.tmp_path / "results.tsv"
        self.run_cli(["classify", "-i", str(self.query_fasta), "-d", str(self.db_pkl),
                      "-o", str(out_tsv)])

        code, stdout = self.run_cli(["report", "-i", str(out_tsv), "--report-rank", "genus"])
        self.assertEqual(code, 0)
        self.assertIn("Mycobacterium", stdout)

        counts = pd.DataFrame({"S1": [5, 1, 0, 2]},
                              index=pd.Index([f"query_seq{i}" for i in range(1, 5)], name="id"))
        table = make_table_qza(self.tmp_path / "table.qza", counts)
        merged_out = self.tmp_path / "merged.tsv"
        code, _ = self.run_cli(["merge", "-c", str(out_tsv), "-t", str(table),
                                "-o", str(merged_out), "--rank", "genus"])
        self.assertEqual(code, 0)
        merged = pd.read_csv(merged_out, sep="\t")
        self.assertIn("Mycobacterium", merged["Genus"].tolist())
        self.assertEqual(merged["S1"].sum(), 8)  # every read accounted for
        self.assertEqual(merged["S1"].tolist(), sorted(merged["S1"], reverse=True))

    def test_classify_out_csv_extension_uses_comma_separator(self):
        out_csv = self.tmp_path / "results.csv"
        code, _ = self.run_cli([
            "classify", "-i", str(self.query_fasta), "-d", str(self.db_pkl),
            "-o", str(out_csv),
        ])

        self.assertEqual(code, 0)
        first_line = out_csv.read_text().splitlines()[0]
        self.assertTrue(first_line.startswith("id,classification,Kingdom,"))

    def test_classify_builds_on_the_fly_from_a_raw_reference_fasta(self):
        out_tsv = self.tmp_path / "results.tsv"
        save_db = self.tmp_path / "cached_db.pkl"
        code, stdout = self.run_cli([
            "classify", "-i", str(self.query_fasta), "-d", str(self.test_fasta),
            "-o", str(out_tsv), "--save-db", str(save_db), "-v",
        ])

        self.assertEqual(code, 0)
        self.assertIn("doesn't look like a prebuilt database", stdout)
        self.assertTrue(save_db.exists())

        results = pd.read_csv(out_tsv, sep="\t")
        self.assertEqual(len(results), 4)

    def _simulate_cores(self, n):
        """Make phylotypy see n available numba threads (it reads numba.config.NUMBA_NUM_THREADS),
        so --threads above n is reduced to n whatever this machine's real core count is."""
        import numba
        self.addCleanup(numba.set_num_threads, numba.config.NUMBA_NUM_THREADS)
        return patch.object(numba.config, "NUMBA_NUM_THREADS", n)

    def test_on_the_fly_build_uses_multiprocessing_by_default(self):
        """No --threads: the on-the-fly build uses 4 processes, like `phylotypy build`.
        --threads above the core count still sets the build's process count."""
        prebuilt = classifier.make_classifier(self.test_ref, multiprocess=False)
        cases = [([], True, 4), (["--threads", "1"], False, 1), (["--threads", "6"], True, 6)]
        for extra, expect_mp, expect_n in cases:
            with self.subTest(extra=extra), self._simulate_cores(4), \
                    patch.object(classifier, "make_classifier", return_value=prebuilt) as build:
                code, _ = self.run_cli(["classify", "-i", str(self.query_fasta), "-d", str(self.test_fasta),
                                        "-o", str(self.tmp_path / "out.tsv"), *extra])
                self.assertEqual(code, 0)
                self.assertEqual(build.call_args.kwargs["multiprocess"], expect_mp)
                self.assertEqual(build.call_args.kwargs["n_cpu"], expect_n)

    def test_threads_above_core_count_is_reduced_with_a_note(self):
        import numba
        out_tsv = self.tmp_path / "results.tsv"
        buf_err = io.StringIO()
        with self._simulate_cores(2), contextlib.redirect_stderr(buf_err):
            code, _ = self.run_cli(["classify", "-i", str(self.query_fasta), "-d", str(self.db_pkl),
                                    "-o", str(out_tsv), "--threads", "64"])
            self.assertEqual(numba.get_num_threads(), 2)
        self.assertEqual(code, 0)
        self.assertTrue(out_tsv.exists())
        self.assertIn("--threads 64 is more than the 2 threads available; classifying with 2",
                      buf_err.getvalue())

    def test_threads_must_be_positive(self):
        for bad in ("0", "-2", "four"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit) as ctx, \
                    contextlib.redirect_stderr(io.StringIO()):
                self.run_cli(["classify", "-i", str(self.query_fasta), "-d", str(self.db_pkl),
                              "-o", str(self.tmp_path / "o.tsv"), "--threads", bad])
            self.assertEqual(ctx.exception.code, 2)

    def test_classify_terminal_report_prints_a_bar_chart(self):
        out_tsv = self.tmp_path / "results.tsv"
        code, stdout = self.run_cli([
            "classify", "-i", str(self.query_fasta), "-d", str(self.db_pkl),
            "-o", str(out_tsv), "--terminal-report",
        ])

        self.assertEqual(code, 0)
        self.assertIn("Phylum-level summary", stdout)
        self.assertIn("Actinomycetota", stdout)
        self.assertIn("resolved at phylum", stdout)

    def test_classify_t_report_alias_and_rank_option(self):
        out_tsv = self.tmp_path / "results.tsv"
        code, stdout = self.run_cli([
            "classify", "-i", str(self.query_fasta), "-d", str(self.db_pkl),
            "-o", str(out_tsv), "--t-report", "--report-rank", "genus",
        ])

        self.assertEqual(code, 0)
        self.assertIn("Genus-level summary", stdout)
        self.assertIn("Mycobacterium", stdout)

    def test_classify_report_top_folds_the_tail_into_other(self):
        out_tsv = self.tmp_path / "results.tsv"
        code, stdout = self.run_cli([
            "classify", "-i", str(self.query_fasta), "-d", str(self.db_pkl),
            "-o", str(out_tsv), "--t-report", "--report-rank", "genus", "--report-top", "1",
        ])

        self.assertEqual(code, 0)
        self.assertIn("Other (", stdout)

    def test_classify_reports_a_bad_report_rank_without_a_traceback(self):
        out_tsv = self.tmp_path / "results.tsv"
        buf_err = io.StringIO()
        with contextlib.redirect_stderr(buf_err):
            code, stdout = self.run_cli([
                "classify", "-i", str(self.query_fasta), "-d", str(self.db_pkl),
                "-o", str(out_tsv), "--t-report", "--report-rank", "subphylum",
            ])

        self.assertEqual(code, 0)  # results were still written
        self.assertTrue(out_tsv.exists())
        self.assertIn("Could not build the terminal report", buf_err.getvalue())

    def test_classify_rejects_a_missing_db_file(self):
        with self.assertRaises(SystemExit) as ctx:
            self.run_cli([
                "classify", "-i", str(self.query_fasta), "-d", "does_not_exist.pkl",
                "-o", str(self.tmp_path / "out.tsv"),
            ])
        self.assertEqual(ctx.exception.code, 2)

    def test_classify_reports_errors_from_classification_without_a_traceback(self):
        out_tsv = self.tmp_path / "results.tsv"
        with patch.object(classifier, "classify_sequences", side_effect=ValueError("boom")):
            code, _ = self.run_cli([
                "classify", "-i", str(self.query_fasta), "-d", str(self.db_pkl), "-o", str(out_tsv),
            ])
        self.assertEqual(code, 1)
        self.assertFalse(out_tsv.exists())


class TestQzaInput(TestCliBase):
    def setUp(self):
        super().setUp()
        self.db_pkl = self.tmp_path / "db.pkl"
        database = classifier.make_classifier(self.test_ref, multiprocess=False)
        with open(self.db_pkl, "wb") as f:
            pickle.dump(database, f)
        # the query sequences packaged the way QIIME 2 stores rep-seqs
        self.query_qza = make_qza(self.tmp_path / "rep_seqs.qza",
                                  data_files={"dna-sequences.fasta": self.query_fasta.read_text()})

    def test_classify_accepts_a_qza_input(self):
        out_tsv = self.tmp_path / "results.tsv"
        code, stdout = self.run_cli([
            "classify", "-i", str(self.query_qza), "-d", str(self.db_pkl),
            "-o", str(out_tsv), "--min-consensus", "70",
        ])

        self.assertEqual(code, 0)
        self.assertIn("Classified 4 sequences", stdout)
        results = pd.read_csv(out_tsv, sep="\t")
        observed = results.loc[results["id"] == "query_seq1", "classification"].iloc[0]
        self.assertEqual(observed, self.expected_classification)
        # classifying a qza must not leave an extracted fasta behind
        self.assertFalse((self.tmp_path / "rep_seqs.fasta").exists())

    def test_classify_rejects_a_qza_as_the_reference_db(self):
        buf_err = io.StringIO()
        with contextlib.redirect_stderr(buf_err):
            code, _ = self.run_cli([
                "classify", "-i", str(self.query_fasta), "-d", str(self.query_qza),
                "-o", str(self.tmp_path / "out.tsv"),
            ])
        self.assertEqual(code, 1)
        self.assertIn("taxonomy", buf_err.getvalue())

    def test_unqza_writes_fasta_to_out_dir(self):
        out_dir = self.tmp_path / "extracted"
        code, stdout = self.run_cli(["unqza", "-i", str(self.query_qza), "-o", str(out_dir)])

        self.assertEqual(code, 0)
        fasta = out_dir / "rep_seqs.fasta"
        self.assertIn(str(fasta), stdout)
        self.assertEqual(fasta.read_text(), self.query_fasta.read_text())

    def test_unqza_defaults_to_the_qza_folder(self):
        code, _ = self.run_cli(["unqza", "-i", str(self.query_qza)])
        self.assertEqual(code, 0)
        self.assertTrue((self.tmp_path / "rep_seqs.fasta").exists())

    def test_unqza_no_overwrite_reports_an_error(self):
        self.run_cli(["unqza", "-i", str(self.query_qza)])
        buf_err = io.StringIO()
        with contextlib.redirect_stderr(buf_err):
            code, _ = self.run_cli(["unqza", "-i", str(self.query_qza), "--no-overwrite"])
        self.assertEqual(code, 1)
        self.assertIn("already exists", buf_err.getvalue())

    def test_unqza_reports_a_non_qza_without_a_traceback(self):
        buf_err = io.StringIO()
        with contextlib.redirect_stderr(buf_err):
            code, _ = self.run_cli(["unqza", "-i", str(self.query_fasta)])
        self.assertEqual(code, 1)
        self.assertIn("not a QIIME 2", buf_err.getvalue())


class TestMergeCommand(TestCliBase):
    def setUp(self):
        super().setUp()
        self.classified = self.tmp_path / "classified.tsv"
        MOCK_CLASSIFIED.to_csv(self.classified, sep="\t", index=False)
        self.table_qza = make_table_qza(self.tmp_path / "table.qza")

    def run_merge(self, *extra):
        buf_err = io.StringIO()
        with contextlib.redirect_stderr(buf_err):
            code, stdout = self.run_cli(["merge", "-c", str(self.classified), *extra])
        return code, stdout, buf_err.getvalue()

    def test_merge_per_asv(self):
        out = self.tmp_path / "merged.tsv"
        code, stdout, _ = self.run_merge("-t", str(self.table_qza), "-o", str(out))

        self.assertEqual(code, 0)
        self.assertIn("Wrote 3 ASV rows x 3 samples", stdout)
        merged = pd.read_csv(out, sep="\t")
        self.assertEqual(list(merged.columns)[:3], ["id", "classification", "Kingdom"])
        self.assertIn("lineage", merged.columns)
        self.assertEqual(list(merged.columns)[-3:], ["S1", "S2", "S3"])

    def test_merge_simple(self):
        out = self.tmp_path / "merged.tsv"
        code, stdout, _ = self.run_merge("-t", str(self.table_qza), "-o", str(out), "--simple")

        self.assertEqual(code, 0)
        self.assertIn("Wrote 3 ASV rows x 3 samples", stdout)
        merged = pd.read_csv(out, sep="\t")
        self.assertEqual(list(merged.columns), ["id", "classification", "S1", "S2", "S3"])

    def test_merge_simple_with_rank(self):
        out = self.tmp_path / "by_genus.tsv"
        code, _, _ = self.run_merge("-t", str(self.table_qza), "-o", str(out), "--rank", "genus", "--simple")
        self.assertEqual(code, 0)
        self.assertEqual(list(pd.read_csv(out, sep="\t").columns), ["Genus", "S1", "S2", "S3"])

    def test_merge_collapses_to_a_rank_and_writes_csv(self):
        out = self.tmp_path / "nested" / "by_phylum.csv"
        code, stdout, _ = self.run_merge("-t", str(self.table_qza), "-o", str(out), "--rank", "Phylum")

        self.assertEqual(code, 0)
        self.assertIn("Wrote 2 phylum rows x 3 samples", stdout)
        merged = pd.read_csv(out)
        self.assertEqual(merged["Phylum"].tolist(), ["Bacillota", "Bacteroidota"])
        self.assertEqual(list(merged.columns), ["Kingdom", "Phylum", "lineage", "S1", "S2", "S3"])
        self.assertEqual(merged.iloc[0][["S1", "S2", "S3"]].tolist(), [10, 3, 5])

    def test_merge_accepts_a_biom_table(self):
        biom = self.tmp_path / "table.biom"
        biom.write_bytes(make_biom_bytes(MOCK_COUNTS))
        out = self.tmp_path / "merged.tsv"
        code, _, _ = self.run_merge("-t", str(biom), "-o", str(out), "--rank", "genus")
        self.assertEqual(code, 0)
        self.assertEqual(len(pd.read_csv(out, sep="\t")), 3)

    def test_merge_prints_unmatched_warning_to_stderr(self):
        partial = make_table_qza(self.tmp_path / "partial.qza", MOCK_COUNTS.iloc[:2])
        code, _, stderr = self.run_merge("-t", str(partial), "-o", str(self.tmp_path / "m.tsv"))
        self.assertEqual(code, 0)
        self.assertIn("Warning: Dropped 1 classified feature", stderr)

    def test_merge_reports_no_overlap_without_a_traceback(self):
        other = make_table_qza(self.tmp_path / "other.qza", MOCK_COUNTS.rename(index=lambda i: "x" + i))
        out = self.tmp_path / "m.tsv"
        code, _, stderr = self.run_merge("-t", str(other), "-o", str(out))
        self.assertEqual(code, 1)
        self.assertIn("No feature ids are shared", stderr)
        self.assertFalse(out.exists())

    def test_merge_reports_a_bad_rank(self):
        code, _, stderr = self.run_merge("-t", str(self.table_qza), "-o", str(self.tmp_path / "m.tsv"),
                                         "--rank", "strain")
        self.assertEqual(code, 1)
        self.assertIn("Unknown rank", stderr)

    def test_merge_reports_a_sequences_qza_given_as_the_table(self):
        seqs_qza = make_qza(self.tmp_path / "rep_seqs.qza")
        code, _, stderr = self.run_merge("-t", str(seqs_qza), "-o", str(self.tmp_path / "m.tsv"))
        self.assertEqual(code, 1)
        self.assertIn("expected FeatureTable[Frequency]", stderr)


class TestIsPickledDb(unittest.TestCase):
    def test_recognizes_pkl_and_pickle_extensions(self):
        self.assertTrue(cli._is_pickled_db(Path("db.pkl")))
        self.assertTrue(cli._is_pickled_db(Path("db.pickle")))
        self.assertTrue(cli._is_pickled_db(Path("db.PKL")))

    def test_rejects_fasta_extensions(self):
        self.assertFalse(cli._is_pickled_db(Path("ref.fa")))
        self.assertFalse(cli._is_pickled_db(Path("ref.fasta")))
        self.assertFalse(cli._is_pickled_db(Path("ref.fa.gz")))


class TestVersionAndHelp(unittest.TestCase):
    def test_version_flag_exits_cleanly(self):
        with self.assertRaises(SystemExit) as ctx:
            cli.main(["--version"])
        self.assertEqual(ctx.exception.code, 0)

    def test_no_subcommand_is_an_error(self):
        with self.assertRaises(SystemExit) as ctx:
            cli.main([])
        self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
