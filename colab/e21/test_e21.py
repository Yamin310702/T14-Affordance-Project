import json
import contextlib
import io
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
from decision import predict, evaluate, fit_candidates, choose_candidate
from run_e21 import verify_record
import run_e21
from metrics import sha


def toy_cache(n=25):
    # Global rejection damages action 1; only action 0 has low-margin false positives.
    return {'gt': np.tile([0, 0, 18, 18, 1, 1], n).astype(np.uint8),
            'foreground': np.tile([0, 0, 0, 0, 1, 1], n).astype(np.uint8),
            'margin': np.tile([1., 1., .1, .1, .1, .1], n),
            'offsets': np.arange(n+1)*6,
            'negative': np.tile([False, False]+[True]*16, (n, 1)),
            'shape_ids': np.array([str(i) for i in range(n)])}


class DecisionTests(unittest.TestCase):
    def test_zero_threshold_ties_and_invalid_vectors(self):
        np.testing.assert_array_equal(predict(np.array([0., -.1]), np.array([3, 4]), [0]*18), [3, 18])
        for vector in [[0]*17, [-1]+[0]*17, [float('nan')]*18]:
            with self.assertRaises(ValueError):
                predict(np.array([1.]), np.array([0]), vector)

    def test_gates_never_add_or_switch_actions(self):
        rng = np.random.default_rng(6)
        margin = rng.normal(size=5000)
        fg = rng.integers(0, 18, 5000)
        base = predict(margin, fg, [0]*18)
        adjusted = predict(margin, fg, rng.uniform(0, 2, 18))
        self.assertTrue(np.all((adjusted == 18) | (adjusted == base)))

    def test_action_gate_can_preserve_low_margin_true_positives(self):
        cache = toy_cache()
        candidates, support = fit_candidates(cache)
        vector = next(c['thresholds'] for c in candidates if c['name'] == 'action_lambda_0.01')
        self.assertGreater(vector[0], .1)
        self.assertEqual(vector[1], 0)
        _, baseline, _, _, _ = evaluate(cache, [0]*18)
        _, adjusted, _, _, _ = evaluate(cache, vector)
        self.assertGreater(adjusted['miou_18'], baseline['miou_18'])
        self.assertLess(adjusted['background_point_fpr'], baseline['background_point_fpr'])
        self.assertEqual(adjusted['any_foreground_recall'], 1)
        self.assertEqual(support['positive_objects'][:2], [25, 25])

    def test_rare_actions_stay_zero(self):
        candidates, support = fit_candidates(toy_cache(19))
        self.assertFalse(any(support['eligible_actions']))
        for row in candidates[2:]:
            self.assertEqual(row['thresholds'], [0]*18)

    def test_each_class_counts_equal_its_scalar_gate_counts(self):
        cache = toy_cache()
        vector = [0.2, 0.05]+[0]*16
        ct, _, _, _, _ = evaluate(cache, vector)
        for ci, b in enumerate(vector):
            scalar, _, _, _, _ = evaluate(cache, [b]*18)
            np.testing.assert_array_equal(ct[:, ci], scalar[:, ci])

    def test_selection_requires_both_gains_and_deterministic_ties(self):
        rows = [dict(name='baseline', thresholds=[0]*18, miou_18=.4, background_point_fpr=.3),
                dict(name='high_alarm', thresholds=[.1]*18, miou_18=.6, background_point_fpr=.3),
                dict(name='candidate_b', thresholds=[.2]*18, miou_18=.45, background_point_fpr=.2),
                dict(name='candidate_a', thresholds=[.1]*18, miou_18=.45, background_point_fpr=.2)]
        self.assertEqual(choose_candidate(rows)['name'], 'candidate_a')
        self.assertEqual(choose_candidate(rows[:2])['name'], 'baseline')

    def test_lock_rejects_incomplete_changed_or_wrong_phase_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'run.json'
            identity = {'code': 'abc', 'data': 'def'}
            record = dict(status='complete', phase='fit', identity=identity)
            path.write_text(json.dumps(record))
            self.assertEqual(verify_record(path, 'fit', identity), record)
            for changed in [dict(record, status='failed'), dict(record, phase='selection'), dict(record, identity={'code': 'changed'})]:
                path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    verify_record(path, 'fit', identity)

    def test_three_phase_handoff_with_synthetic_inference(self):
        # Exercise the orchestration without a GPU/model; never a scientific result.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets, tools, results = root/'assets', root/'tools', root/'results'
            assets.mkdir()
            tools.mkdir()
            (tools/'assets_expected.json').write_text('{}')
            (assets/'checkpoints').mkdir()
            (assets/'checkpoints/best_model_openad_pn2_partial.t7').write_bytes(b'synthetic test only')
            manifest = {'excluded_e20_ids': ['old_'+str(i) for i in range(400)],
                        'train_validation_overlap': 0, 'e20_overlap': 0, 'splits': {}}
            for phase, n in [('fit',600), ('selection',200), ('confirmation',300)]:
                manifest['splits'][phase] = {'shape_ids': [phase+'_'+str(i) for i in range(n)]}
            (assets/'subset_manifest.json').write_text(json.dumps(manifest))

            def synthetic_cache(command, check):
                phase = command[command.index('--phase')+1]
                dest = Path(command[command.index('--output')+1])
                dest.mkdir(parents=True)
                ids = manifest['splits'][phase]['shape_ids']
                cache = toy_cache(len(ids))
                cache['shape_ids'] = np.array(ids)
                np.savez_compressed(dest/'cached_margins.npz', **cache)
                (dest/'run.json').write_text(json.dumps(dict(status='complete', smoke_only=False,
                    cache_sha256=sha(dest/'cached_margins.npz'), views=len(ids))))

            fake_torch = types.SimpleNamespace(__version__='synthetic', cuda=types.SimpleNamespace(
                is_available=lambda: True, get_device_name=lambda i: 'synthetic T4'))
            with patch.object(run_e21, 'HERE', tools), patch.dict('sys.modules', {'torch': fake_torch}), \
                 patch.object(run_e21.subprocess, 'run', side_effect=synthetic_cache), \
                 patch.object(run_e21.subprocess, 'check_output', return_value='synthetic package stack'), \
                 contextlib.redirect_stdout(io.StringIO()):
                for phase in ['fit', 'selection', 'confirmation']:
                    args = ['run_e21.py', '--phase', phase, '--assets', str(assets),
                            '--repo', str(root/'model'), '--results', str(results)]
                    with patch('sys.argv', args):
                        run_e21.main()
            record = json.loads((results/'confirmation/run.json').read_text())
            self.assertEqual(record['status'], 'complete')
            self.assertTrue(record['winner']['name'].startswith('action_lambda_'))
            self.assertTrue(record['joint_interval_criterion_met'])
            self.assertEqual(record['selection_record_sha256'], sha(results/'selection/run.json'))


if __name__ == '__main__':
    unittest.main()
