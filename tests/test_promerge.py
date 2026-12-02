import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from cellmaps_coembedding import cellmaps_coembeddingcmd
from cellmaps_coembedding.promerge import fit_predict
from cellmaps_coembedding.runner import ProMERGECoEmbeddingGenerator


class TestProMERGE(unittest.TestCase):

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.folder = Path(temp_dir.name)
        self.base = "base-cell"
        self.query = "query-cell"
        self.contexts = [self.base, self.query]
        self.modalities = ["PPI-source", "image"]
        self.proteins = [f"{i:04d}" for i in range(12)]
        self.options = {
            "n_epochs": 1,
            "batch_size": 12,
            "hidden_size_1": 8,
            "hidden_size_2": 4,
            "seed": 1,
            "log_every": 1,
        }
        self.data = []
        self.names = []
        self.paths = []
        rng = np.random.default_rng(0)
        for context in self.contexts:
            for modality, width in zip(self.modalities, (3, 5)):
                name = f"{modality}-{context}"
                rows = [
                    [protein, *rng.normal(size=width)]
                    for protein in self.proteins
                ]
                path = self.folder / f"{name}.tsv"
                with path.open("w", newline="") as handle:
                    writer = csv.writer(handle, delimiter="\t")
                    writer.writerow(["id", *range(width)])
                    writer.writerows(rows)
                self.data.append(rows)
                self.names.append(name)
                self.paths.append(str(path))

    def test_generator_trains_and_yields_combined_query(self):
        for method in ("CLUB", "MINE", "subtract"):
            with self.subTest(method=method):
                outdir = self.folder / method
                gen = ProMERGECoEmbeddingGenerator(
                    dimensions=4,
                    outdir=outdir,
                    embeddings=self.paths,
                    contexts=self.contexts,
                    modalities=self.modalities,
                    disentangle_method=method,
                    club_warmup_epochs=0,
                    mine_warmup_epochs=0,
                    **self.options
                )
                rows = list(gen.get_next_embedding())
                self.assertEqual(
                    self.proteins, [row[0] for row in rows]
                )
                values = np.asarray([row[1:] for row in rows])
                self.assertEqual((12, 4), values.shape)
                np.testing.assert_allclose(
                    np.linalg.norm(values, axis=1), 1.0, atol=1e-6
                )
                query_dir = outdir / self.query
                saved = pd.read_csv(
                    query_dir / f"{self.query}_latent.tsv",
                    sep="\t",
                    index_col=0,
                )
                np.testing.assert_allclose(values, saved.to_numpy())
                self.assertTrue(
                    (query_dir / f"{self.query}_specific.tsv").is_file()
                )
                tree = outdir / self.base
                checkpoint = tree / f"{self.base}_model.pth"
                self.assertTrue(checkpoint.is_file())

    def test_load_base_and_impute_missing_query_modality(self):
        anchor = self.folder / "anchor"
        rows = fit_predict(
            resultsdir=anchor,
            modality_data=self.data[:2],
            modality_names=self.names[:2],
            contexts=[self.base],
            latent_dim=4,
            base_only=True,
            **self.options
        )
        self.assertEqual([], list(rows))

        outdir = self.folder / "imputed"
        rows = fit_predict(
            resultsdir=outdir,
            modality_data=self.data[:3],
            modality_names=self.names[:3],
            contexts=self.contexts,
            latent_dim=4,
            load_base=anchor,
            **self.options
        )
        self.assertEqual(self.proteins, [row[0] for row in rows])
        self.assertTrue(
            (outdir / self.query / f"{self.query}_image_latent.tsv")
            .is_file()
        )
        self.assertFalse((outdir / self.base).exists())

    def test_duplicate_context_modality_is_rejected(self):
        names = [*self.names[:3], f"PPI-source_{self.query}"]
        rows = fit_predict(
            resultsdir=self.folder,
            modality_data=self.data,
            modality_names=names,
            contexts=self.contexts,
            **self.options
        )
        with self.assertRaisesRegex(ValueError, "Duplicate ProMERGE"):
            list(rows)

    def test_legacy_input_names_and_weight(self):
        rows = fit_predict(
            resultsdir=self.folder / "legacy",
            modality_data=self.data,
            modality_names=["ppi_base", "image_base", "ppi_query",
                            "image_query"],
            cond_str_list=["base", "query"],
            mod_str_list=["ppi", "image"],
            lambda_disentangle=0.0,
            latent_dim=4,
            **self.options
        )
        self.assertEqual(self.proteins, [row[0] for row in rows])


class TestProMERGECmd(unittest.TestCase):

    def test_promerge_options_and_other_algorithm_defaults(self):
        parse = cellmaps_coembeddingcmd._parse_arguments
        parsed = parse("desc", ["outdir"])
        self.assertFalse(parsed.l2_norm)
        self.assertEqual(16, parsed.batch_size)
        self.assertEqual(100, parsed.n_epochs)

        parsed = parse("desc", ["outdir", "--algorithm", "promerge"])
        self.assertEqual("CLUB", parsed.disentangle_method)
        self.assertEqual(0.1, parsed.lambda_mi)
        self.assertEqual(1.0, parsed.lambda_var)
        self.assertIsNone(parsed.l2_norm)
        self.assertIsNone(parsed.n_epochs)

    @patch(
        "cellmaps_coembedding.cellmaps_coembeddingcmd."
        "CellmapsCoEmbedder"
    )
    @patch(
        "cellmaps_coembedding.cellmaps_coembeddingcmd."
        "ProMERGECoEmbeddingGenerator"
    )
    def test_cli_passes_model_options(self, mock_gen, embedder):
        embedder.return_value.run.return_value = 0
        rc = cellmaps_coembeddingcmd.main([
            "prog", "outdir", "--algorithm", "promerge",
            "--embeddings", "ppi-HEK293T.tsv", "ppi-HCT116.tsv",
            "--contexts", "HEK293T", "HCT116",
            "--latent_dimension", "77",
            "--lambda_disentangle", "0.25",
            "--lambda_replay", "3.0",
            "--disentangle_method", "MINE",
            "--no_l2_norm", "--n_epochs", "7",
        ])
        self.assertEqual(0, rc)
        mock_gen.assert_called_once()
        options = mock_gen.call_args.kwargs
        self.assertEqual(["HEK293T", "HCT116"], options["contexts"])
        self.assertEqual(77, options["dimensions"])
        self.assertEqual(0.25, options["lambda_mi"])
        self.assertEqual(3.0, options["lambda_replay"])
        self.assertEqual("MINE", options["disentangle_method"])
        self.assertFalse(options["l2_norm"])
        self.assertEqual(7, options["n_epochs"])
        self.assertNotIn("batch_size", options)
