"""Execute the actual notebook cells offline, including train/export/eval/resume."""
import ast
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import ModuleType
import urllib.request

import pytest
import torch


REPO = Path(__file__).resolve().parents[3]
NOTEBOOK = REPO / 'tools/tssm-train/train_colab.ipynb'


def archive(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as tar:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def test_colab_epoch_defaults():
    notebook = json.loads(NOTEBOOK.read_text())
    setup = ''.join(next(cell['source'] for cell in notebook['cells'] if cell['cell_type'] == 'code'))
    defaults = {node.targets[0].id: ast.literal_eval(node.value.args[1])
                for node in ast.parse(setup).body if isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                and isinstance(node.value.func.value, ast.Name) and node.value.func.value.id == 'options'
                and node.targets[0].id in ('RUN_NAME', 'TOTAL_STEPS', 'EVAL_EVERY', 'SEQ_LEN', 'BATCH_SIZE')}
    assert defaults == dict(RUN_NAME='t4-fp32-b8', TOTAL_STEPS=11507, EVAL_EVERY=500,
                            SEQ_LEN=1024, BATCH_SIZE=8)
    epochs = defaults['TOTAL_STEPS'] * defaults['BATCH_SIZE'] * defaults['SEQ_LEN'] / 47130208
    assert 2 <= epochs < 2.001


def test_colab_cpu_flow(tmp_path, monkeypatch):
    notebook = json.loads(NOTEBOOK.read_text())
    cells = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
    assert notebook['nbformat'] == 4
    for cell in cells:
        compile(cell, str(NOTEBOOK), 'exec')
    mounted = []
    google, colab = ModuleType('google'), ModuleType('google.colab')
    colab.drive = ModuleType('google.colab.drive')
    colab.drive.mount = lambda path: mounted.append(path)
    google.colab = colab
    monkeypatch.setitem(sys.modules, 'google', google)
    monkeypatch.setitem(sys.modules, 'google.colab', colab)
    downloads = {
        'code.tgz': ('code', archive({'Python/pkg/module.py': b'x = "sample code"\n' * 300})),
        'book.txt': ('prose', b'*** START OF BOOK ***\n' + b'A quiet evening in the village.\n' * 200 + b'*** END OF BOOK ***\n'),
        'manual.html': ('html', b'<p>A tiny documentation page.</p>\n' * 200),
        'guard.tgz': ('guard', archive({'alice29.txt': bytes(range(128))})),
    }
    manifest = [dict(name=name, kind=kind, size=len(content),
                     sha256=hashlib.sha256(content).hexdigest(), url='https://offline.invalid/'+name)
                for name, (kind, content) in downloads.items()]
    monkeypatch.setattr(urllib.request, 'urlopen',
                        lambda request, timeout: io.BytesIO(downloads[request.full_url.rsplit('/', 1)[-1]][1]))
    actual_run = subprocess.run
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        assert '--bf16' not in command
        return actual_run(command, **kwargs)

    monkeypatch.setattr(subprocess, 'run', run)
    pinned_revision = '4ec3f7f5604ee10968d6dfbabcfa32a1d31e2f16'

    def git_revision(command, **kwargs):
        assert command == ['git', '-C', str(REPO), 'rev-parse', 'HEAD']
        return pinned_revision + '\n'

    monkeypatch.setattr(subprocess, 'check_output', git_revision)
    options = dict(root=str(tmp_path), repo=str(REPO), run_name='t4-fp32-v1', total_steps=1,
                   eval_every=1, seq_len=16, batch_size=1, eval_bytes=16, device='cpu', tiny_data=True)
    namespace = {'TSSM_OPTIONS': options, 'TSSM_SOURCES': manifest}
    for cell in cells:
        exec(compile(cell, str(NOTEBOOK), 'exec'), namespace)
    run_dir = namespace['RUN_DIR']
    assert json.loads((run_dir/'settings.json').read_text())['repo_revision'] == pinned_revision
    first = torch.load(run_dir/'checkpoint-00000001.pt', weights_only=True)
    assert first['config']['d_model'] == 64 and first['config']['layers'] == 2
    options['total_steps'] = 2
    for cell in cells:
        exec(compile(cell, str(NOTEBOOK), 'exec'), namespace)
    assert torch.load(run_dir/'checkpoint-00000002.pt', weights_only=True)['step'] == 2
    assert any('--resume' in command for command in commands)
    assert len(mounted) == 2
    metrics = [json.loads(line) for line in (run_dir/'metrics.jsonl').read_text().splitlines()]
    assert [m['step'] for m in metrics] == [1, 2]
    assert [m['train_bytes_seen'] for m in metrics] == [16, 32]
    assert [m['epochs_covered'] for m in metrics] == [16/namespace['cut'], 32/namespace['cut']]
    assert all(0 < m['exact_integer_bpb'] < 100 for m in metrics)
    weights = (run_dir/'final.tssm').read_bytes()
    assert len(weights) == 77268
    assert (run_dir/'final.tssm.sha256').read_text() == hashlib.sha256(weights).hexdigest()+'  final.tssm\n'
    guard = namespace['contamination_guard']
    with pytest.raises(ValueError, match='CONTAMINATION'):
        guard(b'prefix'+bytes(range(64))+b'suffix', {hashlib.sha256(bytes(range(64))).digest()})
    with pytest.raises(ValueError, match='Missing'):
        guard(b'clean', set())
    bad_source = dict(manifest[0], sha256='0'*64)
    with pytest.raises(ValueError, match='verification failed'):
        namespace['download'](bad_source)
    accepted_manifest = (run_dir/'sources.json').read_bytes()
    changed_html = downloads['manual.html'][1] + b'changed source'
    downloads['changed.html'] = ('html', changed_html)
    namespace['TSSM_SOURCES'] = [source if source['kind'] != 'html' else dict(
        name='changed.html', kind='html', size=len(changed_html),
        sha256=hashlib.sha256(changed_html).hexdigest(), url='https://offline.invalid/changed.html')
        for source in manifest]
    exec(compile(cells[1], str(NOTEBOOK), 'exec'), namespace)
    with pytest.raises(ValueError, match='Run settings changed'):
        exec(compile(cells[2], str(NOTEBOOK), 'exec'), namespace)
    assert (run_dir/'sources.json').read_bytes() == accepted_manifest
    namespace['TSSM_SOURCES'] = manifest
    options['seq_len'] = 32
    for cell in cells[:2]:
        exec(compile(cell, str(NOTEBOOK), 'exec'), namespace)
    with pytest.raises(ValueError, match='Run settings changed'):
        exec(compile(cells[2], str(NOTEBOOK), 'exec'), namespace)
    monkeypatch.setattr(subprocess, 'check_output', lambda *args, **kwargs: '0'*40 + '\n')
    with pytest.raises(ValueError, match='Repository revision mismatch'):
        exec(compile(cells[0], str(NOTEBOOK), 'exec'), namespace)
