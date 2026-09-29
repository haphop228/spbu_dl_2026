import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from hw1.songs import load_data, main, scores, transform


class SongTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        # У годов изменён порядок строк, у тестовых признаков — порядок столбцов.
        (self.data / "train_x.csv").write_text(
            ",0,1\n41,1,7\n19,2,7\n32,3,7\n14,4,7\n26,5,7\n48,6,7\n"
        )
        (self.data / "train_y.csv").write_text(
            ",year\n19,1992\n32,1993\n14,1994\n26,1995\n48,1996\n41,1991\n"
        )
        (self.data / "test_x.csv").write_text("1,0,id\n7,3,9\n7,4,2\n")

    def test_alignment_and_no_id_features(self):
        x, y, test, ids = load_data(self.data)
        self.assertEqual(x.shape, (6, 2))
        self.assertEqual(y.tolist(), list(range(1991, 1997)))
        self.assertEqual(test.tolist(), [[3, 7], [4, 7]])
        self.assertEqual(ids.tolist(), [9, 2])

    def test_rejects_misaligned_labels(self):
        (self.data / "train_y.csv").write_text(",year\n27,1995\n")
        with self.assertRaisesRegex(ValueError, "train_x"):
            load_data(self.data)

    def test_preprocessing_uses_only_training_rows(self):
        x = torch.tensor([[2.0, 7.0], [4.0, 7.0]])
        train, valid = transform(x, torch.tensor([[103.0, 7.0]]))
        expected = torch.tensor([[-1.0, 0.0], [1.0, 0.0]]).asinh()
        torch.testing.assert_close(train, expected)
        torch.testing.assert_close(valid, torch.tensor([[100.0, 0.0]]).asinh())

    def test_scores_after_rounding(self):
        metrics = scores(torch.tensor([1993.8, 2000.1]), torch.tensor([1991, 2004]))
        self.assertEqual(metrics["mse"], 12.5)
        self.assertEqual(metrics["mae"], 3.5)
        self.assertAlmostEqual(metrics["rmse"], 12.5**0.5, places=5)

    def test_training_and_submission(self):
        out = self.data / "output"
        main(["--data", str(self.data), "--out", str(out), "--epochs", "2"])
        report = json.loads((out / "metrics.json").read_text())
        self.assertEqual(report["n_train"], 5)
        self.assertEqual(report["metric"], "mse")
        self.assertIsInstance(report["baseline_year"], int)
        for name in ("torch", "custom"):
            history = report[name]["history"]
            self.assertEqual(len(history), 2)
            best = min(history, key=lambda x: x["mse"])
            self.assertEqual(report[name]["best"], best)
        result = pd.read_csv(out / "submission.csv")
        self.assertEqual(result.columns.tolist(), ["index", "year"])
        self.assertEqual(result["index"].tolist(), [9, 2])
        self.assertTrue(pd.api.types.is_integer_dtype(result["year"]))
        self.assertTrue(result.year.between(1991, 1996).all())


if __name__ == "__main__":
    unittest.main()
