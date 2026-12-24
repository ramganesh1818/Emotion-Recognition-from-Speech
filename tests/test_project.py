"""Run with python -m unittest discover -s tests from the project directory."""
import csv
import json
import unittest
from pathlib import Path

import numpy as np

from predict import predict
from speech import features, read_audio, LABELS

ROOT = Path(__file__).resolve().parents[1]


class TestProject(unittest.TestCase):
    def test_invalid_audio(self):
        for audio in [np.zeros(16000), np.ones(60), np.full(32000, np.nan)]:
            with self.assertRaises(ValueError):
                features(audio)

    def test_actor_groups(self):
        report = json.loads((ROOT/'results/metrics.json').read_text())
        actors = report['train_actors']+report['validation_actors']+report['test_actors']
        self.assertEqual(sorted(actors), list(range(1, 25)))
        self.assertEqual(len(list((ROOT/'data').glob('Actor_*/*.wav'))), 576)

    def test_exported_predictions(self):
        model = json.loads((ROOT/'results/model.json').read_text())
        report = json.loads((ROOT/'results/metrics.json').read_text())
        cm = np.zeros((3, 3), dtype=int)
        with (ROOT/'results/predictions.csv').open() as file:
            for row in csv.DictReader(file):
                self.assertIn(int(row['actor']), report['test_actors'])
                path = ROOT/'data'/('Actor_'+row['actor'])/row['file']
                x = features(read_audio(path))
                self.assertEqual(x.shape, (25, 128))
                p = predict(x, model)
                np.testing.assert_allclose(p, [float(row[k]) for k in LABELS], atol=2e-5)
                self.assertEqual(LABELS[np.argmax(p)], row['prediction'])
                cm[LABELS.index(row['actual']), np.argmax(p)] += 1
        self.assertEqual(cm.tolist(), report['test']['confusion'])
        self.assertAlmostEqual(cm.trace()/cm.sum(), report['test']['accuracy'])


if __name__ == '__main__':
    unittest.main()
