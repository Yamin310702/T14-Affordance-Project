"""Small safety checks for the fixed validation choice and smoke requirement."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from copy import deepcopy

import run_official as run


class OfficialTests(unittest.TestCase):
    def test_choice_cannot_change_epoch_offset_or_confirmation(self):
        row = lambda m, f, r: {'miou_18':m, 'background_point_fpr':f, 'any_foreground_recall':r}
        table = {'baseline':row(.4,.3,.9)}
        from run_recall import EPOCHS, OFFSETS, key
        for e in EPOCHS:
            for b in OFFSETS:
                table[key((e,b))] = table['baseline']
        table[key((10,.5))] = row(.42,.29,.89)
        dev = {'status':'complete', 'stage':'development', 'identity':{'test':'only'},
               'results':table, 'selected_candidate':[10,.5]}
        conf = {'status':'complete', 'stage':'confirmation', 'identity':dev['identity'],
                'selected_candidate':[10,.5], 'development_record_sha256':'dev',
                'all_three_targets_met':True, 'recall_interval_above_minus_2pp':True}
        self.assertEqual(run.inspect_choice(dev,conf,'dev'),(10,.5))
        for k,v in [('selected_candidate',[10,1.]), ('all_three_targets_met',False),
                    ('development_record_sha256','other')]:
            altered = deepcopy(conf)
            altered[k] = v
            with self.assertRaises(ValueError):
                run.inspect_choice(dev,altered,'dev')

    def test_full_run_requires_same_split_real_t4_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'smoke_partial').mkdir()
            record = {'status':'complete','smoke_only':True,'split':'partial','device':'cuda',
                      'objects':2,'lock':{'x':'y'},'runner_sha256':'fixed','protocol_sha256':'fixed'}
            with patch.object(run,'sha',return_value='fixed'):
                run.ref.save_json(root/'smoke_partial/run.json',record)
                self.assertEqual(run.require_smoke(root/'partial','partial',{'x':'y'}),'fixed')
                for change in ({'device':'cpu'}, {'split':'full'}, {'smoke_only':False}, {'lock':{'x':'changed'}}):
                    run.ref.save_json(root/'smoke_partial/run.json',dict(record,**change))
                    with self.assertRaises(ValueError):
                        run.require_smoke(root/'partial','partial',{'x':'y'})


if __name__ == '__main__':
    unittest.main()
