"""Checks for incomplete evidence and invalid cost comparisons; no GPU needed."""
import copy
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import run_benchmark as run

class BenchmarkTests(unittest.TestCase):
    def fixture(self,root):
        schedule=[]
        for rep in range(3):
            for method in run.METHODS:
                name=f'{method}_repeat{rep}';schedule.append({'folder':name})
                folder=root/name;folder.mkdir()
                rec={'status':'complete','engineering_only':False,'objects':100,
                     'gpu':'Tesla T4','exact_official_prediction_match':True,
                     'shape_ids':['fixed'],'lock':{'fixed':True},'runner_sha256':'runner',
                     'protocol_sha256':'protocol','reference_sha256':'reference',
                     'python':'3.10','torch':'fixed','numpy':'fixed','cuda':'12.1',
                     'method':method,'repetition':rep,'peak_allocated_bytes':2**20,
                     'peak_reserved_bytes':2**21,
                     'timing':{'wall_mean_ms_per_object':100 if method=='canonical' else 120,
                               'cuda_event_mean_ms_per_object':90 if method=='canonical' else 110}}
                (folder/'run.json').write_text(json.dumps(rec))
        (root/'benchmark_manifest.json').write_text(json.dumps({'status':'complete','schedule':schedule}))
    def test_matched_six_workers_produce_expected_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            with contextlib.redirect_stdout(io.StringIO()):result=run.summarize(root)
            self.assertAlmostEqual(result['latency_ratio_e24_over_canonical'],1.2)
            self.assertEqual(result['table'][0]['views_per_second'],40)
            self.assertEqual(result['table'][0]['peak_allocated_MiB'],1)
    def test_cpu_parity_failure_identity_or_repeat_change_is_rejected(self):
        for change in [{'engineering_only':True},{'exact_official_prediction_match':False},
                       {'shape_ids':['changed']},{'lock':{'changed':True}},
                       {'gpu':'CPU'},{'status':'failed'},{'repetition':0}]:
            with self.subTest(change=change),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);self.fixture(root)
                path=root/'e24_repeat2/run.json';rec=json.loads(path.read_text());rec.update(change);path.write_text(json.dumps(rec))
                with self.assertRaises(ValueError):run.summarize(root)
    def test_incomplete_schedule_cannot_produce_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            path=root/'benchmark_manifest.json';manifest=json.loads(path.read_text())
            manifest['schedule']=manifest['schedule'][:-1];path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):run.summarize(root)
            self.assertFalse((root/'benchmark_summary.json').exists())
    def test_latency_units(self):
        result=run.summarize_latencies([{'wall_ms':100,'cuda_event_ms':90},{'wall_ms':300,'cuda_event_ms':290}])
        self.assertEqual(result['wall_mean_ms_per_object'],200)
        self.assertEqual(result['views_per_second'],20)

if __name__=='__main__':unittest.main()
