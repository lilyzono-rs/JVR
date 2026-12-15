"""One-command, resumable, SHA-256-verified downloader for the JVR-7 GGUF weights."""
import argparse, hashlib, json, os, shutil, sys, time
import urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROVENANCE_PATH = ROOT / 'release' / 'PROVENANCE.json'
CONFIG_PATH = ROOT / 'release' / 'default.json'
DEFAULT_LABEL = 'JVR‑7 · Một GGUF ngoại tuyến'
CHUNK_SIZE = 4 * 1024 * 1024
RESERVE_FREE_BYTES = 256 * 1024 * 1024


def load_spec(provenance_path: Path = PROVENANCE_PATH, *, lite: bool = False) -> dict:
    """Load pinned GGUF repository, revision, filename, byte size, and SHA-256."""
    data = json.loads(Path(provenance_path).read_text(encoding='utf-8'))
    variants = data.get('variants') or {}
    if lite:
        q = variants.get('jvr_7_lite')
        if not isinstance(q, dict):
            raise KeyError("PROVENANCE.json không có cấu hình variants['jvr_7_lite']")
        default_variant = 'g4_fast'
        default_label = 'JVR‑7 Lite · Một GGUF ngoại tuyến'
    else:
        q = variants.get('jvr_7') or data['quantization']
        default_variant = data.get('variant', 'g4_think768')
        default_label = DEFAULT_LABEL
    repo = q['repo']
    revision = q['revision']
    filename = q['filename']
    return {
        'repo': repo,
        'revision': revision,
        'filename': filename,
        'sha256': q['sha256'].lower(),
        'bytes': int(q['bytes']),
        'variant': q.get('variant', default_variant),
        'label': q.get('label', default_label),
        'url': f'https://huggingface.co/{repo}/resolve/{revision}/{filename}',
    }


def sha256_file(path: Path, *, progress_cb=None) -> str:
    """Compute lowercase SHA-256 hex digest using bounded 4 MiB streaming chunks."""
    total = path.stat().st_size
    done = 0
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
            done += len(chunk)
            if progress_cb is not None:
                progress_cb(done, total)
    return digest.hexdigest()


def write_default_config(
    model_path: Path,
    *,
    variant: str,
    label: str = DEFAULT_LABEL,
    config_path: Path = CONFIG_PATH,
    root: Path = ROOT,
) -> Path:
    """Write jvr7/release/default.json pointing to the downloaded GGUF."""
    resolved_model = Path(model_path).resolve()
    resolved_root = Path(root).resolve()
    try:
        model_ref = resolved_model.relative_to(resolved_root).as_posix()
    except ValueError:
        model_ref = str(resolved_model)
    payload = {
        'model': model_ref,
        'variant': variant,
        'label': label,
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return config_path


def _format_gib(num_bytes: int) -> str:
    return f'{num_bytes / (1024 ** 3):.2f} GiB'


def download_file(
    url: str,
    dest: Path,
    *,
    expected_bytes: int,
    expected_sha256: str,
    token: str | None = None,
    verify: bool = True,
    max_retries: int = 5,
    timeout: int = 60,
    stream=None,
) -> Path:
    """Download a large GGUF file with HTTP Range resume and atomic SHA-256 promotion."""
    out = sys.stdout if stream is None else stream
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected_hex = expected_sha256.lower()

    if dest.is_file() and dest.stat().st_size == expected_bytes:
        if not verify:
            print(f'Đã có sẵn tệp đúng kích thước: {dest}', file=out)
            return dest
        print(f'Đang kiểm tra SHA-256 tệp hiện có: {dest}', file=out)
        actual = sha256_file(dest)
        if actual == expected_hex:
            print(f'Đã cài sẵn và khớp SHA-256: {dest}', file=out)
            return dest
        raise ValueError(
            f'Tệp hiện có không khớp SHA-256 (nhận {actual}, kỳ vọng {expected_hex}). '
            f'Hãy xóa {dest} và chạy lại để tải bản sạch.'
        )

    part = dest.with_name(dest.name + '.part')
    existing = part.stat().st_size if part.is_file() else 0
    if existing > expected_bytes:
        part.unlink()
        existing = 0

    remaining = max(0, expected_bytes - existing)
    free_bytes = shutil.disk_usage(dest.parent).free
    if free_bytes < remaining + RESERVE_FREE_BYTES:
        raise RuntimeError(
            f'Không đủ dung lượng trống tại {dest.parent}: cần thêm {_format_gib(remaining + RESERVE_FREE_BYTES)}, '
            f'hiện chỉ còn {_format_gib(free_bytes)}.'
        )

    last_error = None
    for attempt in range(max_retries):
        existing = part.stat().st_size if part.is_file() else 0
        if existing > expected_bytes:
            part.unlink()
            existing = 0
        if existing == expected_bytes and expected_bytes > 0:
            break

        headers = {'User-Agent': 'jvr7-downloader/1.0'}
        if token:
            headers['Authorization'] = f'Bearer {token}'
        if existing > 0:
            headers['Range'] = f'bytes={existing}-'

        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, 'status', None) or resp.getcode()
                if existing > 0 and status == 206:
                    mode = 'ab'
                    downloaded = existing
                    print(f'Tiếp tục tải từ {_format_gib(existing)} / {_format_gib(expected_bytes)}...', file=out)
                else:
                    mode = 'wb'
                    downloaded = 0
                started = time.monotonic()
                session_start = downloaded
                last_print = 0.0
                with part.open(mode) as handle:
                    while True:
                        chunk = resp.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        handle.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if now - last_print >= 0.5 or downloaded >= expected_bytes:
                            elapsed = max(now - started, 1e-3)
                            speed_mb = ((downloaded - session_start) / (1024 * 1024)) / elapsed
                            pct = (downloaded / expected_bytes * 100.0) if expected_bytes else 100.0
                            print(
                                f'\rĐang tải: {_format_gib(downloaded)} / {_format_gib(expected_bytes)} '
                                f'({pct:5.1f}%) · {speed_mb:5.1f} MB/s',
                                end='',
                                flush=True,
                                file=out,
                            )
                            last_print = now
                print(file=out)
                if downloaded >= expected_bytes:
                    last_error = None
                    break
                raise OSError(f'Kết nối ngắt sớm ở {downloaded}/{expected_bytes} byte.')
        except urllib.error.HTTPError as exc:
            if exc.code in (416,) and part.is_file():
                part.unlink()
            if exc.code not in (429, 500, 502, 503, 504):
                raise
            last_error = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc

        if attempt + 1 < max_retries:
            wait_sec = min(2 ** attempt, 15)
            print(f'Tải gián đoạn ({last_error}); thử tải tiếp sau {wait_sec}s...', file=out)
            time.sleep(wait_sec)
    else:
        if last_error is not None:
            raise last_error

    actual_bytes = part.stat().st_size if part.is_file() else 0
    if actual_bytes != expected_bytes:
        raise ValueError(
            f'Kích thước tải về không khớp ({actual_bytes} byte, kỳ vọng {expected_bytes} byte).'
        )

    if verify:
        print('Đang kiểm tra SHA-256 toàn bộ tệp GGUF...', file=out)
        actual_hex = sha256_file(part)
        if actual_hex != expected_hex:
            raise ValueError(
                f'SHA-256 không khớp (nhận {actual_hex}, kỳ vọng {expected_hex}). '
                f'Không ghi đè {dest}.'
            )

    os.replace(part, dest)
    print(f'Tải hoàn tất: {dest}', file=out)
    return dest


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Tải tự động tệp GGUF JVR-7 từ Hugging Face với hỗ trợ tải tiếp và kiểm tra SHA-256.'
    )
    parser.add_argument('--lite', action='store_true', help='Tải bản JVR 7 Lite (~4.2 GB, E4B QAT) thay vì JVR 7 (~15.8 GB, 26B).')
    parser.add_argument('--dir', type=Path, default=ROOT / 'models', help='Thư mục lưu GGUF (mặc định: jvr7/models).')
    parser.add_argument('--out', type=Path, default=None, help='Đường dẫn tệp GGUF đầu ra (ghi đè --dir).')
    parser.add_argument('--check', action='store_true', help='Chỉ in thông tin nguồn, SHA-256 và đường dẫn đích (không tải).')
    parser.add_argument('--verify-only', action='store_true', help='Chỉ kiểm tra kích thước và SHA-256 của tệp đã tải.')
    parser.add_argument('--skip-verify', action='store_true', help='Bỏ qua kiểm tra SHA-256 (vẫn kiểm tra kích thước byte).')
    parser.add_argument('--no-config', action='store_true', help='Không tự ghi jvr7/release/default.json.')
    parser.add_argument('--token', default=None, help='Hugging Face token tùy chọn (hoặc dùng biến môi trường HF_TOKEN).')
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    spec = load_spec(lite=args.lite)
    dest = Path(args.out).expanduser() if args.out else Path(args.dir).expanduser() / spec['filename']

    if args.check:
        exists = dest.is_file()
        size_ok = exists and dest.stat().st_size == spec['bytes']
        print(f"Model   : {spec['filename']}")
        print(f"Repo    : {spec['repo']} @ {spec['revision']}")
        print(f"URL     : {spec['url']}")
        print(f"Size    : {spec['bytes']} byte ({_format_gib(spec['bytes'])})")
        print(f"SHA-256 : {spec['sha256']}")
        print(f"Dest    : {dest}")
        print(f"Status  : {'Đã có tệp đúng kích thước' if size_ok else 'Chưa tải hoặc chưa đủ kích thước'}")
        return 0

    if args.verify_only:
        if not dest.is_file():
            print(f'Chưa thấy tệp để kiểm tra: {dest}', file=sys.stderr)
            return 1
        actual_size = dest.stat().st_size
        if actual_size != spec['bytes']:
            print(
                f'Sai kích thước: nhận {actual_size} byte, kỳ vọng {spec["bytes"]} byte ({dest})',
                file=sys.stderr,
            )
            return 1
        actual_hex = sha256_file(dest)
        if actual_hex != spec['sha256']:
            print(
                f'SHA-256 không khớp: nhận {actual_hex}, kỳ vọng {spec["sha256"]}',
                file=sys.stderr,
            )
            return 1
        print(f'Hợp lệ (khớp kích thước và SHA-256): {dest}')
        if not args.no_config:
            cfg = write_default_config(dest, variant=spec['variant'], label=spec['label'])
            print(f'Đã cập nhật cấu hình: {cfg}')
        return 0

    token = args.token or os.getenv('HF_TOKEN')
    saved = download_file(
        spec['url'],
        dest,
        expected_bytes=spec['bytes'],
        expected_sha256=spec['sha256'],
        token=token,
        verify=not args.skip_verify,
    )
    if not args.no_config:
        cfg = write_default_config(saved, variant=spec['variant'], label=spec['label'])
        print(f'Đã tạo cấu hình mặc định: {cfg}')
    print('Xong! Có thể mở jvr7/Mo-JVR-7.cmd (Windows) hoặc chạy: python jvr7/runner.py --lang ja')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
