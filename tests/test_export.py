import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from a2genrec.quantizer import ResidualPolicyQuantizer
from main import main


class ExportTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.checkpoint = root / "quantizer.pt"
        self.encoded_items = root / "encoded_items.pt"
        self.catalog = root / "Beauty.index.json"
        quantizer = ResidualPolicyQuantizer(code_dim=2, codebook_size=2, num_layers=1, hidden_dim=2)
        with torch.no_grad():
            actor = quantizer.actors[0]
            for linear in (actor[0], actor[3]):
                linear.weight.copy_(torch.eye(2))
                linear.bias.zero_()
        torch.save(quantizer.state_dict(), self.checkpoint)

    def export(self, embeddings):
        torch.save({"item_ids": [7, 4], "embeddings": torch.tensor(embeddings)}, self.encoded_items)
        main([
            "--checkpoint", str(self.checkpoint),
            "--encoded-items", str(self.encoded_items),
            "--output", str(self.catalog),
            "--batch-size", "1",
        ])

    def test_exports_letter_item_index(self):
        with redirect_stdout(io.StringIO()):
            self.export([[1.0, -1.0], [-1.0, 1.0]])
        catalog = json.loads(self.catalog.read_text(encoding="utf-8"))
        self.assertEqual(catalog, {"7": ["<a_0>"], "4": ["<a_1>"]})

    def test_rejects_sid_collisions_without_creating_a_catalog(self):
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as error:
            self.export([[1.0, -1.0], [1.0, -1.0]])
        self.assertEqual(error.exception.code, 1)
        self.assertIn("Only 1 distinct SIDs for 2 items", stderr.getvalue())
        self.assertFalse(self.catalog.exists())
