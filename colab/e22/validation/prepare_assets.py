"""Package the verified E19 validation inputs and the existing E22 epoch-5 lock."""
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/'output/e22'
sys.path.insert(0, str(HERE.parent))
from metrics import sha

EVIDENCE = ROOT/'research_archive/2026-11-15/E22_colab_T4/evidence'
FILES = ('smoke/run.json', 'train/run.json', 'development/run.json',
         'confirmation/run.json', 'train/epoch_5.pt', 'pip-freeze.txt')
FOLDER = 'T14-E22-validation-assets'


def main():
    report = json.loads((OUT/'E22_T4_Verification.json').read_text())
    assert report['status'] == 'verified_saved_t4_evidence'
    source_zip = ROOT/'research_archive/2026-11-15/E22_colab_T4/source_zips'/report['exports'][-1]['name']
    assert sha(source_zip) == report['exports'][-1]['sha256']
    expected = json.loads((ROOT/'colab/e20/validation_assets_expected.json').read_text())
    generated = OUT/FOLDER
    generated.mkdir(exist_ok=False)
    with zipfile.ZipFile(source_zip) as verified:
        for rel in FILES:
            data = (EVIDENCE/rel).read_bytes()
            assert data == verified.read(rel), rel
            expected['lock/'+rel] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
            dst = generated/'lock'/rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
    old_path = ROOT/'output/colab/T14-E19-assets.zip'
    with zipfile.ZipFile(old_path) as old:
        for rel,info in expected.items():
            if rel.startswith('lock/'):
                continue
            member, = [name for name in old.namelist() if name.endswith('/'+rel)]
            dst = generated/rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            with old.open(member) as source, dst.open('wb') as target:
                shutil.copyfileobj(source,target,8<<20)
            assert dst.stat().st_size == info['bytes'] and sha(dst) == info['sha256']
    archive = generated.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for rel in sorted(expected):
            z.write(generated/rel, FOLDER+'/'+rel)
    (HERE/'validation_assets_expected.json').write_text(json.dumps(expected, indent=2)+'\n')
    identity = {'bytes': archive.stat().st_size, 'sha256': sha(archive)}
    (HERE/'validation_asset_zip_identity.json').write_text(json.dumps(identity, indent=2)+'\n')
    print(archive,identity)


if __name__=='__main__':
    main()
