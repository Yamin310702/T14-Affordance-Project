"""Engineering checks; synthetic labels and frozen features are not E22 evidence."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import run_e22 as runner
from adapter import class_weights
from metrics import sha


class TestE22(unittest.TestCase):
    def test_pick_only_joint_gains_and_preserve_tie_breaks(self):
        metrics = lambda m, f: {'miou_18': m, 'background_point_fpr': f}
        table = {'baseline': metrics(.4, .2), 'epoch_2': metrics(.8, .2),
                 'epoch_5': metrics(.5, .19), 'epoch_10': metrics(.5, .18)}
        self.assertEqual(runner.choose(table), 10)
        table['epoch_5'] = table['epoch_10']
        self.assertEqual(runner.choose(table), 5)
        table['epoch_5'] = table['epoch_10'] = metrics(.4, .1)
        self.assertIsNone(runner.choose(table))

    def test_reject_mismatched_locks_or_no_qualifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'development').mkdir()
            path = root/'development/run.json'
            m = {'miou_18': .4, 'background_point_fpr': .2}
            improved = {'miou_18': .5, 'background_point_fpr': .1}
            dev = {'stage': 'development', 'status': 'complete', 'identity': {'device': 'T4'},
                   'results': {'baseline': m, 'epoch_2': improved, 'epoch_5': m, 'epoch_10': m},
                   'selected_epoch': 2, 'training_record_sha256': 'train',
                   'selected_weights_sha256': 'weights'}
            path.write_text(json.dumps(dev))
            train = {'checkpoints': {'2': {'sha256': 'weights'}}}
            _, locked = runner.read_stage(root, 'development', {'device': 'T4'})
            self.assertEqual(runner.confirmed_epoch(locked, train, 'train'), 2)
            with self.assertRaises(ValueError):
                runner.read_stage(root, 'development', {'device': 'CPU'})
            with self.assertRaises(ValueError):
                runner.confirmed_epoch(locked, train, 'other-record')
            for altered in (dict(locked, selected_epoch=None), dict(locked, selected_weights_sha256='wrong')):
                with self.assertRaises(ValueError):
                    runner.confirmed_epoch(altered, train, 'train')

    def test_training_cache_checkpoints_and_matched_evaluation(self):
        torch.set_num_threads(2)
        device = torch.device('cpu')
        generator = torch.Generator().manual_seed(42)
        shape = (4, 24, 512)
        rows = [{'shape_id': f'toy{i}'} for i in range(2)]
        features = torch.randn((2, *shape), generator=generator)
        text = torch.randn((512, 19), generator=generator)
        targets = np.arange(96, dtype=np.uint8).reshape(4, 24)%19
        model = SimpleNamespace(logit_scale=torch.tensor(10.))
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, 'SHAPE', shape), \
                patch.object(runner, 'extract', side_effect=lambda row, *_: features[int(row['shape_id'][-1])]), \
                patch.object(runner, 'labels', return_value=targets):
            out = Path(tmp)
            with self.assertRaises(ValueError):
                class_weights([1]*18+[0], device)
            trained = runner.train(rows, model, text, None, device, out)
            self.assertFalse((out/'train_features.npy').exists())
            self.assertEqual(set(trained['checkpoints']), {'2', '5', '10'})
            self.assertEqual(len(trained['epochs']), 10)
            adapters = {}
            for epoch in runner.EPOCHS:
                entry = trained['checkpoints'][str(epoch)]
                path = out/entry['name']
                self.assertEqual(entry['sha256'], sha(path))
                adapter = runner.fresh_adapter(device)
                adapter.load_state_dict(torch.load(path, weights_only=True))
                adapters[epoch] = adapter.eval()
            report, counts, digest = runner.evaluate(rows, np.zeros((2,18), dtype=bool),
                                                       adapters, model, text, None, device, out)
            self.assertEqual(report['baseline']['defined_actions'], 18)
            self.assertEqual(counts['epoch_10'].shape, (2, 19, 3))
            self.assertEqual(digest, sha(out/'predictions.npz'))


if __name__ == '__main__':
    unittest.main()
