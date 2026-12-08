"""Validate the deliverables, including exact notebook source and archived assets."""
import ast
import hashlib
import json
import zipfile
from pathlib import Path
import nbformat

from metrics import sha

src = Path(__file__).resolve().parent
out = src.parents[1]/'output/e22'
nb = out/'T14_E22_Residual_Adapter_T4.ipynb'
record = out/'verified_local/smoke/run.json'
smoke = json.loads(record.read_text())
assert smoke['status'] == 'complete' and smoke['identity']['gpu'] is None
assert smoke['objects'] == 2 and smoke['views'] == 8
checks = ('objects', 'views', 'identity_logits_and_labels_exact',
          'adapter_updated', 'backbone_and_text_unchanged')
assert all(smoke[k] is True for k in checks[2:])
for name, digest in smoke['identity']['helpers'].items():
    assert sha(src/name) == digest, name
data = nbformat.read(nb, as_version=4)
nbformat.validate(data)
helpers = []
for cell in data.cells:
    if cell.cell_type != 'code':
        continue
    if cell.source.startswith('%%writefile '):
        line, body = cell.source.split('\n', 1)
        name = Path(line.split(' ', 1)[1]).name
        assert body == (src/name).read_text(), name
        helpers.append(name)
        if name.endswith('.py'):
            ast.parse(body)
    else:
        ast.parse(cell.source)
assert set(helpers) == set(smoke['identity']['helpers'])
zfile = out/'T14-E22-assets.zip'
zip_id = json.loads((src/'asset_zip_identity.json').read_text())
assert sha(zfile) == zip_id['sha256'] and zfile.stat().st_size == zip_id['bytes']
assets = json.loads((src/'assets_expected.json').read_text())
with zipfile.ZipFile(zfile) as z:
    assert set(z.namelist()) == {'T14-E22-assets/'+name for name in assets}
    for name, ident in assets.items():
        with z.open('T14-E22-assets/'+name) as inp:
            digest = hashlib.sha256()
            size = 0
            for block in iter(lambda: inp.read(8 << 20), b''):
                digest.update(block)
                size += len(block)
            assert size == ident['bytes'] and digest.hexdigest() == ident['sha256'], name
verification = {'status': 'ready_for_colab_t4_smoke_not_run_on_t4',
    'notebook_sha256': sha(nb), 'notebook_cells': len(data.cells),
    'schema_and_python_syntax_valid': True, 'embedded_helpers_exact': True,
    'assets': zip_id, 'every_archived_asset_verified': True,
    'split_manifest_sha256': smoke['identity']['manifest'],
    'local_real_model_smoke': {k: smoke[k] for k in checks},
    'local_cpu_smoke_record_sha256': sha(record), 'full_E22_training_performed': False,
    'E22_development_or_confirmation_scored': False}
(out/'E22_BUILD_VERIFICATION.json').write_text(json.dumps(verification, indent=2)+'\n')
print(json.dumps(verification, indent=2))
