"""Compare E19's canonical score path with the native OpenAD forward on one object."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument('--repo', type=Path, required=True)
p.add_argument('--checkpoint', type=Path, required=True)
p.add_argument('--prompts', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
a = p.parse_args()
if a.device == 'cuda' and (not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0)):
    raise RuntimeError('A real T4 is required for the CUDA check.')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.set_num_threads(4)
sys.path.insert(0, str(a.repo))
from dataset import AffordNetDataset
from models.openad_pn2 import OpenAD_PN2, cls_encoder
from e19_geometry import point_features
from run_e19_cuda import load_prompts

_, vocabs = load_prompts(a.prompts)
device = torch.device(a.device)
cls_encoder.clip_model.to(device).float()
cls_encoder.device = device
cls_encoder.eval()
model = OpenAD_PN2({}, 19).to(device).eval()
model.load_state_dict(torch.load(a.checkpoint, map_location=device, weights_only=True), strict=True)
data = AffordNetDataset(str(a.repo/'data'), 'val', partial=True)
sid = sorted({str(row['shape_id']) for row in data.all_data})[0]
indices = [i for i, row in enumerate(data.all_data) if str(row['shape_id']) == sid]
xyz = np.stack([data[i][0] for i in indices]).astype(np.float32)
xyz = torch.from_numpy(xyz).permute(0, 2, 1).to(device)
seed = (1 + int(hashlib.sha256(sid.encode()).hexdigest()[:8], 16)) % (2**31)
def reset_sampling():
    torch.manual_seed(seed)
    if a.device == 'cuda':
        torch.cuda.manual_seed_all(seed)
with torch.inference_mode():
    text = cls_encoder(vocabs[0])
    reset_sampling()
    feat = point_features(model, xyz)
    denominator = torch.norm(feat, dim=2, keepdim=True) @ torch.norm(text, dim=0, keepdim=True)
    adapted = torch.softmax(model.logit_scale * (feat @ text) / denominator, dim=-1)
    reset_sampling()
    native = model(xyz, vocabs[0]).exp().permute(0, 2, 1)
    error = float((adapted-native).abs().max().cpu())
    labels_equal = bool(torch.equal(adapted.argmax(-1), native.argmax(-1)))
    torch.testing.assert_close(adapted, native, rtol=1e-5, atol=1e-6)
    if not labels_equal:
        raise AssertionError('Canonical argmax labels differ from the native forward.')
a.output.write_text(json.dumps({
    'status': 'complete', 'device': a.device, 'shape_id': sid,
    'views': len(indices), 'max_absolute_probability_difference': error,
    'argmax_identical': labels_equal,
    'scope': 'single-object implementation check, not a dataset accuracy result'
}, indent=2)+'\n')
print(a.output.read_text())
