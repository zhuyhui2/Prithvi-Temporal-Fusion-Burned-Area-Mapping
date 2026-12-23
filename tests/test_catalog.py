"""Offline checks for the GitHub source distribution. Run from the project root."""
import csv
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import models


class CatalogTests(unittest.TestCase):
    def test_architectures_and_paths(self):
        self.assertEqual(len(models.MODELS), 29)
        self.assertEqual(sum(k.startswith('utae_') for k in models.MODELS), 6)
        self.assertEqual(sum(m['resolved'] is None for m in models.MODELS.values()), 1)
        self.assertEqual({m['number'] for m in models.MODELS.values()}, set(range(1, 30)))
        entries = {m[f] for m in models.MODELS.values() for f in ('template', 'resolved') if m[f]}
        self.assertEqual(len(entries), 57)
        self.assertEqual(entries, {f.relative_to(ROOT).as_posix() for f in (ROOT / 'configs').rglob('*.yaml')})

    def test_release_manifest(self):
        with (ROOT / 'models/MODEL_RELEASE_MANIFEST.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 28)
        for r in rows:
            model = models.MODELS[r['model']]
            self.assertEqual(model['seed'], int(r['seed']))
            self.assertEqual(model['resolved'], r['release_resolved_config'])
            self.assertEqual(model['checkpoint'], r['release_checkpoint'])
            self.assertEqual(models.CATALOG['weights'][model['checkpoint']]['sha256'], r['checkpoint_sha256'])

    def test_figure6(self):
        with (ROOT / 'models/figure6_models.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 10)
        for n, row in enumerate(rows, 1):
            model = models.MODELS[row['model_id']]
            self.assertEqual(model['figure6_row'], n)
            self.assertEqual(model['figure6_label'], row['figure_name'])
            self.assertEqual(model['resolved'] or model['template'], row['config_path'])
            self.assertEqual(hashlib.sha256((ROOT / row['config_path']).read_bytes()).hexdigest(), row['config_sha256'])
            self.assertEqual(row['weight_path'], model['checkpoint'] or '')

    def test_initializers(self):
        chain = models.plan(models.MODELS['prithvi_3t_dual_full_last4'], True)
        self.assertEqual([Path(p).parent.name for p in chain], [
            'prithvi_chronological_3t', 'prithvi_3t_dual_full_freeze', 'prithvi_3t_dual_full_last4'])
        self.assertIn('training_initializers/', models.plan(models.MODELS['prithvi_post2_postchange_e2e'], True)[0])
        self.assertEqual(models.plan(models.MODELS['published_official_burnscars'], True), [])

    def test_offline_fetch_and_corrupt_file(self):
        # Simulate the client with a tiny local file. This test never uses the network.
        import types
        calls = []
        def fake_download(**args):
            calls.append(args)
            target = Path(args["local_dir"]) / args["filename"]
            target.parent.mkdir(parents=True)
            target.write_bytes(b"abc")
        name = 'utae_single_t'
        key = models.MODELS[name]['checkpoint']
        example = {'bytes': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()}
        fake = types.SimpleNamespace(hf_hub_download=fake_download)
        with tempfile.TemporaryDirectory() as temp, patch.object(models, "ROOT", Path(temp)), \
                patch.dict(models.CATALOG['weights'], {key: example}), \
                patch.dict(sys.modules, {"huggingface_hub": fake}), \
                patch.object(sys, "argv", ['models.py', 'fetch', name]):
            models.main()
            self.assertEqual(calls, [dict(repo_id=models.CATALOG['repository'], revision=models.CATALOG['revision'],
                                          filename=key, local_dir=temp)])
            (Path(temp) / key).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                models.main()
            self.assertEqual(len(calls), 1)

    def test_escape(self):
        with self.assertRaises(ValueError):
            models.destination('../outside')


if __name__ == '__main__':
    unittest.main()
