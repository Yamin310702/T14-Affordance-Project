"""Synthetic checks of the selection/ensemble plumbing; no performance evidence."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import run_comparison as runner
from metrics import sha


class ComparisonTests(unittest.TestCase):
    def test_selection_requires_both_and_resolves_ties(self):
        base = {'miou_18': .4, 'background_point_fpr': .25}
        table = {'baseline':base}
        for m in runner.METHODS:
            for e in runner.ref.EPOCHS:
                table[f'{m}_e{e}'] = dict(base)
        table['context_e2'] = {'miou_18':.44,'background_point_fpr':.26}
        self.assertIsNone(runner.selection(table)[1])
        table['contrastive_e2'] = table['contrastive_e5'] = {'miou_18':.42,'background_point_fpr':.22}
        table['context_e5'] = {'miou_18':.42,'background_point_fpr':.21}
        choices,winner = runner.selection(table)
        self.assertEqual(winner,'context')
        self.assertEqual(choices['contrastive'],2)
        self.assertEqual(choices['context'],5)
        self.assertIsNone(choices['e22_style'])

    def test_cache_all_fits_held_out_prompt_evaluation_hash_guard(self):
        torch.set_num_threads(2)
        device = torch.device('cpu')
        g = torch.Generator().manual_seed(9)
        shape=(4,24,512)
        x=torch.randn(2,*shape,generator=g)
        text=[torch.randn(512,19,generator=g) for _ in runner.queries()]
        y=np.arange(96,dtype=np.uint8).reshape(4,24)%19
        rows=[{'shape_id':str(i)} for i in range(2)]
        model=SimpleNamespace(logit_scale=torch.tensor(10.))
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner.ref,'SHAPE',shape), \
                patch.object(runner.ref,'extract',side_effect=lambda row,*_:x[int(row['shape_id'])]), \
                patch.object(runner.ref,'labels',return_value=y), patch('builtins.print'):
            root=Path(tmp)
            a=SimpleNamespace(assets=root,run=root,stage='development')
            train=root/'train'
            train.mkdir()
            teacher=runner.fresh(device,1)
            torch.save(teacher.state_dict(),root/'teacher_epoch_5.pt')
            record=runner.train(a,train,rows,model,text,None,device)
            self.assertEqual(len(record['checkpoints']),54)
            self.assertFalse((train/'train_features.npy').exists())
            negatives=np.zeros((2,18),dtype=bool)
            table,ct=runner.evaluate(a,root,rows,negatives,model,text,None,device,record,
                                     {m:runner.ref.EPOCHS for m in runner.METHODS})
            self.assertEqual(len(table),19)
            self.assertEqual(ct['context_e2'].shape,(2,19,3))
            self.assertEqual(table['baseline']['defined_actions'],18)
            runner.selection(table)
            a.stage='confirmation'
            table,_=runner.evaluate(a,root,rows,negatives,model,text,None,device,record,{'language':(2,)})
            self.assertEqual(len(table),9)
            self.assertNotIn('baseline_prompt1',table)
            self.assertIn('language_e2_prompt4',table)
            file=train/f'language_{runner.SEEDS[0]}_2.pt'
            entry=record['checkpoints'][file.stem]
            self.assertEqual(sha(file),entry['sha256'])
            file.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Checkpoint identity changed'):
                runner.evaluate(a,root,rows,negatives,model,text,None,device,record,{'language':(2,)})


if __name__=='__main__':
    unittest.main()
