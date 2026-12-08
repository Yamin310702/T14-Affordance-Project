"""Lock-integrity checks for the E20 validation continuation."""
from pathlib import Path
import json,shutil,tempfile,unittest
from run_e20_validation import load_lock

HERE=Path(__file__).resolve().parent
class ValidationLockTests(unittest.TestCase):
 def test_verified_lock_is_positive_and_shared(self):
  a,b=load_lock(HERE)
  self.assertEqual(a['selected_b'],.75)
  self.assertEqual(a['selected_b'],b['selected_b'])
  self.assertEqual(a['device'],'cuda')
 def test_modified_calibration_is_rejected(self):
  with tempfile.TemporaryDirectory() as name:
   folder=Path(name)
   for f in ['locked_calibration_t4.json','locked_confirmation_t4.json']:shutil.copy2(HERE/f,folder/f)
   record=json.loads((folder/'locked_calibration_t4.json').read_text());record['selected_b']=.5
   (folder/'locked_calibration_t4.json').write_text(json.dumps(record))
   with self.assertRaisesRegex(ValueError,'exact calibration'):load_lock(folder)
 def test_modified_development_helper_is_rejected(self):
  with tempfile.TemporaryDirectory() as name:
   folder=Path(name)
   for f in ['locked_calibration_t4.json','locked_confirmation_t4.json','run_e20.py','e19_geometry.py','audit_labels.py','PROTOCOL.md']:shutil.copy2(HERE/f,folder/f)
   with (folder/'PROTOCOL.md').open('a') as f:f.write('\nChanged after locking\n')
   with self.assertRaisesRegex(ValueError,'helper changed'):load_lock(folder)
if __name__=='__main__':unittest.main()
