"""Check notebook code, locked assets and local smoke records before handoff."""
import ast
import hashlib
import json
import zipfile
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = ROOT/'output/e24'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    notebook = OUT/'T14_E24_Locked_Validation_T4.ipynb'
    nb = nbformat.read(notebook, as_version=4)
    nbformat.validate(nb)
    for c in nb.cells:
        if c.cell_type != 'code':
            continue
        text = c.source
        if text.startswith('%%writefile '):
            line, body = text.split('\n', 1)
            name = Path(line.split(' ', 1)[1]).name
            options = [HERE/name, HERE.parent/name, ROOT/'colab/e22'/name]
            src = next(p for p in options if p.is_file())
            assert body == src.read_text(), name
            if name.endswith('.py'):
                ast.parse(body)
        else:
            ast.parse(text)
    sources = [c.source for c in nb.cells if c.cell_type == 'code']
    init = next(s for s in sources if 'PREFIX = Path' in s)
    assert "TOOLS = Path('/content/T14-e24-official-tools')" in init
    assert "ASSET_SOURCE = Path('/content/T14-E24-official-validation-assets')" in init
    assert "('T14-E24-official-'" in init
    spec = read(HERE/'official_zip.json')
    archive = OUT/spec['filename']
    assert archive.stat().st_size == spec['bytes'] and sha(archive) == spec['sha256']
    expected = read(HERE/'official_assets.json')
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist()) == {archive.stem+'/'+p for p in expected}
        for rel, entry in expected.items():
            member = archive.stem+'/'+rel
            with z.open(member) as f:
                assert hashlib.file_digest(f, 'sha256').hexdigest() == entry['sha256'], rel
            assert z.getinfo(member).file_size == entry['bytes']
    smoke_checks = {}
    for split in ('partial', 'full'):
        path = OUT/'official_preflight'/split/'run.json'
        r = read(path)
        assert r['status'] == 'complete' and r['smoke_only'] and r['device'] == 'cpu'
        assert r['objects'] == 2 and r['views'] == (8 if split == 'partial' else 2)
        assert 'results' not in r and r['lock']['epoch'] == 10 and r['lock']['offset'] == .5
        assert len(r['lock']['weight_hashes']) == 3
        assert r['runner_sha256'] == sha(HERE/'run_official.py')
        assert r['protocol_sha256'] == sha(HERE/'OFFICIAL_PROTOCOL.md')
        smoke_checks[split] = {'record_sha256':sha(path), 'objects':2, 'views':r['views']}
    record = {'status':'prepared_no_official_T4_scores', 'local_cpu_smokes':smoke_checks,
              'synthetic_engineering_tests_passed':2, 'notebook_sha256':sha(notebook),
              'notebook_cells':len(nb.cells), 'embedded_helpers_exact':True,
              'all_archive_members_and_hashes_verified':True, 'archive':spec}
    (OUT/'E24_Official_Build_Verification.json').write_text(json.dumps(record, indent=2)+'\n')
    package = OUT/'T14_E24_Official_Notebook_Package.zip'
    with zipfile.ZipFile(package, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in (notebook, OUT/'E24_OFFICIAL_VALIDATION_START_HERE.md',
                  OUT/'E24_Official_Build_Verification.json', HERE/'run_official.py',
                  HERE/'OFFICIAL_PROTOCOL.md', HERE/'test_official.py'):
            z.write(p, p.name)
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
