"""Production policy: the same approved GGUF for Quality and Fast."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

MIN_GRADE = 7.0
MODEL_SHA = 'f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f'
MODEL_BYTES = 16947541728
MANIFEST = Path(__file__).resolve().parent / 'release' / 'PROVENANCE.json'
PROFILES = {
    'g4_think768': ('Quality', 'total160_think768', 'g4_en2vi'),
    'g4_fast': ('Fast', 'total160_fast', 'g4_en2vi_fast'),
}


def approved_profiles(spec):
    if spec.get('sha256') != MODEL_SHA or spec.get('bytes') != MODEL_BYTES:
        raise ValueError('Cần đúng trọng số JVR 7 26B đã kiểm định.')
    grades = spec.get('benchmark_ai_blind', {})
    approved = {}
    for mode, (label, key, english) in PROFILES.items():
        grade = grades.get(key)
        if type(grade) in (float, int) and MIN_GRADE <= grade <= 10:
            approved[mode] = {'variant': mode, 'english': english, 'score': grade,
                              'label': f'JVR 7 · {label} · 26B'}
    if not approved:
        raise ValueError('Không có chế độ đạt 7/10 trên 160 bóng Nhật–Việt.')
    return approved


def profiles():
    release = json.loads(MANIFEST.read_text(encoding='utf-8'))
    return approved_profiles(release['variants']['jvr_7'])


def allowed_modes():
    return tuple(mode for p in profiles().values() for mode in (p['variant'], p['english']))


def check_size(path):
    path = Path(path).expanduser().resolve(strict=True)
    if path.stat().st_size != MODEL_BYTES:
        raise ValueError('Model không thuộc bản đạt chuẩn. Chỉ hỗ trợ JVR 7 26B Q4_K_M.')
    return path


@lru_cache(maxsize=2)
def _verified(path, identity):
    # Avoid re-reading 16 GiB on every translation in the same process.
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != MODEL_SHA:
        raise ValueError('SHA-256 không khớp trọng số JVR 7 đã kiểm định.')
    return path


def verify_model(path, mode):
    if mode not in allowed_modes():
        raise ValueError(f'Chế độ không được phát hành: {mode}')
    path = check_size(path)
    stat = path.stat()
    return _verified(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
