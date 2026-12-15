import hashlib, io, json, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import download_model


class _MockRangeServer:
    def __init__(self, payload: bytes, *, support_range: bool = True):
        self.payload = payload
        self.support_range = support_range
        self.requests = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                rng = self.headers.get('Range')
                parent.requests.append({'path': self.path, 'range': rng})
                if parent.support_range and rng and rng.startswith('bytes='):
                    start = int(rng.split('=')[1].split('-')[0])
                    if start >= len(parent.payload):
                        self.send_response(416)
                        self.end_headers()
                        return
                    chunk = parent.payload[start:]
                    self.send_response(206)
                    self.send_header('Content-Length', str(len(chunk)))
                    self.send_header('Content-Range', f'bytes {start}-{len(parent.payload) - 1}/{len(parent.payload)}')
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(200)
                self.send_header('Content-Length', str(len(parent.payload)))
                self.end_headers()
                self.wfile.write(parent.payload)

            def log_message(self, format, *args):
                pass

        self._server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self._server.server_port}/model.gguf'
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._server.shutdown()
        self._server.server_close()


class DownloadTests(unittest.TestCase):
    def test_load_spec(self):
        spec = download_model.load_spec()
        self.assertEqual(spec['repo'], 'surinatheworld/JVR')
        self.assertEqual(spec['revision'], 'e5167e5aec341e13883a89b2c84c8891be22680c')
        self.assertEqual(spec['filename'], 'gemma-4-26B-A4B-it-UD-Q4_K_M.gguf')
        self.assertEqual(spec['bytes'], 16947541728)
        sums = (download_model.ROOT / 'release' / 'SHA256SUMS.txt').read_text(encoding='utf-8')
        self.assertIn(f"{spec['sha256']}  {spec['filename']}", sums)

    def test_load_spec_lite(self):
        spec = download_model.load_spec(lite=True)
        self.assertEqual(spec['repo'], 'surinatheworld/JVR')
        self.assertEqual(spec['revision'], '92f7a49bcf7a7faa40a236ff6437900aad655590')
        self.assertEqual(spec['filename'], 'gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf')
        self.assertEqual(spec['bytes'], 4215695776)
        self.assertEqual(spec['variant'], 'g4_fast')
        sums = (download_model.ROOT / 'release' / 'SHA256SUMS.txt').read_text(encoding='utf-8')
        self.assertIn(f"{spec['sha256']}  {spec['filename']}", sums)

    def test_full_download_and_idempotent_skip(self):
        payload = b'GGUF-test-payload-' * 1200
        digest = hashlib.sha256(payload).hexdigest()
        with _MockRangeServer(payload) as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'models' / 'test.gguf'
            out = io.StringIO()
            saved = download_model.download_file(
                srv.url, dest, expected_bytes=len(payload), expected_sha256=digest, stream=out
            )
            self.assertEqual(saved, dest)
            self.assertEqual(dest.read_bytes(), payload)
            self.assertFalse(dest.with_name('test.gguf.part').exists())
            self.assertEqual(len(srv.requests), 1)

            again = download_model.download_file(
                srv.url, dest, expected_bytes=len(payload), expected_sha256=digest, stream=out
            )
            self.assertEqual(again, dest)
            self.assertEqual(len(srv.requests), 1)

    def test_resume_from_partial_file(self):
        payload = b'0123456789ABCDEF' * 1500
        digest = hashlib.sha256(payload).hexdigest()
        split = len(payload) // 2
        with _MockRangeServer(payload, support_range=True) as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'resume.gguf'
            dest.with_name('resume.gguf.part').write_bytes(payload[:split])
            saved = download_model.download_file(
                srv.url, dest, expected_bytes=len(payload), expected_sha256=digest, stream=io.StringIO()
            )
            self.assertEqual(saved.read_bytes(), payload)
            self.assertEqual(srv.requests[0]['range'], f'bytes={split}-')

    def test_resume_fallback_when_server_returns_200(self):
        payload = b'fallback-no-range-' * 1000
        digest = hashlib.sha256(payload).hexdigest()
        with _MockRangeServer(payload, support_range=False) as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'fallback.gguf'
            dest.with_name('fallback.gguf.part').write_bytes(payload[:500])
            saved = download_model.download_file(
                srv.url, dest, expected_bytes=len(payload), expected_sha256=digest, stream=io.StringIO()
            )
            self.assertEqual(saved.read_bytes(), payload)

    def test_sha256_mismatch_does_not_overwrite_dest(self):
        payload = b'bad-hash-payload' * 200
        with _MockRangeServer(payload) as srv, tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'bad.gguf'
            with self.assertRaises(ValueError):
                download_model.download_file(
                    srv.url, dest, expected_bytes=len(payload), expected_sha256='0' * 64, stream=io.StringIO()
                )
            self.assertFalse(dest.exists())

    def test_write_default_config_relative_and_absolute(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'jvr7'
            root.mkdir()
            cfg = root / 'release' / 'default.json'
            inner_model = root / 'models' / 'a.gguf'
            download_model.write_default_config(inner_model, variant='g4_think768', config_path=cfg, root=root)
            inner_data = json.loads(cfg.read_text(encoding='utf-8'))
            self.assertEqual(inner_data['model'], 'models/a.gguf')
            self.assertEqual(inner_data['variant'], 'g4_think768')

            outer_model = Path(tmp) / 'shared' / 'b.gguf'
            download_model.write_default_config(outer_model, variant='g4_think768', config_path=cfg, root=root)
            outer_data = json.loads(cfg.read_text(encoding='utf-8'))
            self.assertEqual(Path(outer_data['model']), outer_model.resolve())

    def test_cli_check_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = download_model.main(['--check', '--dir', tmp])
            self.assertEqual(code, 0)
            lite_code = download_model.main(['--lite', '--check', '--dir', tmp])
            self.assertEqual(lite_code, 0)


if __name__ == '__main__':
    unittest.main()
