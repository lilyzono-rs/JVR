"""Verified adapter snapshots for Colab. No optimizer state or ML dependencies."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import uuid

WEIGHTS = 'adapter_model.safetensors'
ADAPTER_FILES = ('adapter_config.json', WEIGHTS)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verified_copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256_file(source)
    with source.open('rb') as src, destination.open('xb') as dst:
        shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
    if sha256_file(destination) != digest:
        raise OSError(f'Backup verification failed: {destination}')
    return digest


def require_mount(path):
    if not os.path.ismount(path) or not (Path(path) / 'MyDrive').is_dir():
        raise RuntimeError(f'Google Drive is not mounted at {path}')


def snapshot(root, key, source, names):
    """Immutable generation. Publish the manifest last so partial copies are ignored."""
    folder = root / f'{time.time_ns()}-{uuid.uuid4().hex[:8]}'
    folder.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in names:
        if not (source / name).stat().st_size:
            raise ValueError(f'Empty checkpoint file: {name}')
        hashes[name] = verified_copy(source / name, folder / name)
    payload = json.dumps({'key': key, 'files': hashes}, sort_keys=True)
    marker = folder / 'complete.json'
    marker.write_text(payload, encoding='utf-8')
    if marker.read_text(encoding='utf-8') != payload:
        raise OSError(f'Incomplete manifest: {folder}')
    print(f'Verified snapshot: {folder}', flush=True)
    return folder


def restore(root, key, destination, names):
    """Only copy the caller's allowlist into a new directory, never untrusted paths."""
    if destination.exists():
        raise FileExistsError(destination)
    for marker in sorted(root.glob('*/complete.json'), reverse=True):
        try:
            manifest = json.loads(marker.read_text(encoding='utf-8'))
            if not isinstance(manifest, dict) or manifest.get('key') != key:
                continue
            hashes = manifest.get('files')
            if not isinstance(hashes, dict) or set(hashes) != set(names):
                continue
            if any(sha256_file(marker.parent / n) != hashes[n] for n in names):
                continue
        except (ValueError, FileNotFoundError, IsADirectoryError):
            continue
        for name in names:
            if verified_copy(marker.parent / name, destination / name) != hashes[name]:
                raise OSError(f'Checkpoint changed during restore: {name}')
        print(f'Restored verified snapshot: {marker.parent}', flush=True)
        return True
    return False


def select_sft(folder):
    training = json.loads((folder / 'training.json').read_text(encoding='utf-8'))
    best = min(training['eval_loss_history'], key=lambda row: row['eval_loss'], default=None)
    adapter = folder / ('adapter-best' if best else 'adapter')
    return adapter, {
        'adapter': adapter.name,
        'step': best['step'] if best else training['steps'],
        'eval_loss': best['eval_loss'] if best else None,
        'sha256': sha256_file(adapter / WEIGHTS),
    }
