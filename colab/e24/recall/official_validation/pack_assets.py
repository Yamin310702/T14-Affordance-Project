"""Package previously verified validation inputs and the exact confirmed E24 lock."""
import json
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = ROOT/'output/e24'
sys.path.insert(0, str(ROOT/'colab/e22'))
from metrics import sha

FOLDER = 'T14-E24-official-validation-assets'
EVIDENCE = ROOT/'research_archive/2026-11-21/E24_recall_T4/evidence'


def main():
    verified = json.loads((OUT/'E24_Recall_Verification.json').read_text())
    assert verified['status'] == 'verified_saved_T4_evidence'
    record = verified['exports'][-1]
    archive = EVIDENCE.parent/'source_zips'/record['archive']
    assert sha(archive) == record['sha256']
    dst = OUT/FOLDER
    dst.mkdir(exist_ok=False)
    records = ['smoke/run.json', 'development/run.json', 'confirmation/run.json',
               'lock/train/run.json', 'lock/development/run.json',
               'lock/confirmation/run.json', 'lock/pip-freeze.txt', 'pip-freeze.txt',
               *[f'lock/train/e22_style_{seed}_10.pt' for seed in (20261115,20261116,20261117)]]
    with zipfile.ZipFile(archive) as z:
        for rel in records:
            data = z.read(rel)
            assert data == (EVIDENCE/rel).read_bytes()
            target = dst/'e24_lock'/rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    expected = json.loads((ROOT/'colab/e20/validation_assets_expected.json').read_text())
    for rel, ident in expected.items():
        source = ROOT/'output/e22/T14-E22-validation-assets'/rel
        assert source.stat().st_size == ident['bytes'] and sha(source) == ident['sha256']
        target = dst/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    paths = sorted(p for p in dst.rglob('*') if p.is_file())
    expected = {p.relative_to(dst).as_posix(): {'bytes':p.stat().st_size, 'sha256':sha(p)} for p in paths}
    package = dst.with_suffix('.zip')
    with zipfile.ZipFile(package, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in paths:
            z.write(p, FOLDER+'/'+p.relative_to(dst).as_posix())
    identity = {'filename':package.name, 'bytes':package.stat().st_size, 'sha256':sha(package)}
    (HERE/'official_assets.json').write_text(json.dumps(expected, indent=2)+'\n')
    (HERE/'official_zip.json').write_text(json.dumps(identity, indent=2)+'\n')
    print(identity, flush=True)


if __name__ == '__main__':
    main()
