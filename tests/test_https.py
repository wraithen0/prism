"""Exercise the actual io.http listener, including an extracted release with --root."""

import argparse
from contextlib import closing
from http.client import HTTPSConnection
import json
import os
from pathlib import Path
import re
import select
import socket
import ssl
import subprocess
import tempfile
import time


SOURCE = Path(__file__).resolve().parents[1]


def listening_port(proc):
    deadline = time.monotonic() + 10
    log = bytearray()
    while select.select([proc.stderr], [], [], max(0, deadline - time.monotonic()))[0]:
        chunk = os.read(proc.stderr.fileno(), 4096)
        if not chunk:
            break
        log.extend(chunk)
        match = re.search(rb"serving on https://127\.0\.0\.1:(\d+) ", log)
        if match:
            return int(match[1])
    raise RuntimeError(f"no HTTPS listener: {log.decode(errors='replace')}")


def exercise(port, cert):
    context = ssl.create_default_context(cafile=str(cert))

    def connect():
        return closing(HTTPSConnection('127.0.0.1', port, context=context, timeout=5))

    # A failed handshake must not yield a plaintext HTTP response or stop the listener.
    with socket.create_connection(('127.0.0.1', port), timeout=5) as plain:
        plain.sendall(b'GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n')
        try:
            assert not plain.recv(128).startswith(b'HTTP/')
        except ConnectionResetError:
            pass

    with connect() as client:
        client.request('GET', '/health')
        response = client.getresponse()
        assert response.status == 200 and json.load(response) == {'status': 'ok'}
        session = client.sock
        assert session.version() in ('TLSv1.2', 'TLSv1.3')

        # Keep this connection open while another worker uses the same server config.
        with connect() as second:
            second.request('POST', '/v1/completions', headers={'Content-Length': '9999999'})
            response = second.getresponse()
            assert response.status == 413 and json.load(response)['error']['type'] == 'size_error'

        client.request('GET', '/v1/models')
        response = client.getresponse()
        assert response.status == 200 and json.load(response)['object'] == 'list'
        assert client.sock is session

    context.maximum_version = ssl.TLSVersion.TLSv1_2
    with connect() as stream:
        stream.request('POST', '/v1/completions', json.dumps({
            'prompt': 'test', 'max_tokens': 3, 'stream': True,
        }), {'Connection': 'close'})
        response = stream.getresponse()
        assert response.status == 200 and response.getheader('Content-Type') == 'text/event-stream'
        body = response.read()
        assert b'"object":"text_completion"' in body and body.endswith(b'data: [DONE]\n\n')


def run(args, tmp):
    model, cert, key = tmp / 'model.bin', tmp / 'cert.pem', tmp / 'key.pem'
    subprocess.run([SOURCE / 'build/test_e2e', '--gen.model', model], check=True)
    cmd = [args.root / 'build/prism', '--config', os.devnull, '--io.active', 'io.http',
           '--boot.plugins', 'kernel.ref,model.llama2c,tok.byte,sampler.basic,loop.generate,io.http',
           '--tokenizer.active', 'tok.byte', '--model.path', model, '--sampler.temperature', '0',
           '--http.host', '127.0.0.1', '--http.port', '0', '--http.max_requests', '4',
           '--http.max_threads', '2']
    env = dict(os.environ, OMP_NUM_THREADS='1')
    env.pop('PRISM_HTTP_API_KEYS', None)

    def reject(message, *flags):
        result = subprocess.run([*cmd, *flags], env=env, cwd=args.root, capture_output=True,
                                timeout=10, text=True)
        assert result.returncode == 1 and message in result.stderr, result.stderr
        assert 'serving on ' not in result.stderr

    pair = ['--http.tls.cert', cert, '--http.tls.key', key]
    reject('requires both', '--http.tls.cert', cert)
    reject('requires both', '--http.tls.key', key)
    if args.without_tls:
        reject('built without mbedTLS', *pair)
        print('test_https OK (non-TLS build rejects TLS configuration)')
        return

    def fixture(path):
        subprocess.run(['openssl', 'req', '-x509', '-newkey', 'ec', '-pkeyopt',
                        'ec_paramgen_curve:prime256v1', '-nodes', '-days', '1',
                        '-subj', '/CN=localhost', '-addext', 'subjectAltName=IP:127.0.0.1',
                        '-keyout', path, '-out', cert], check=True, stderr=subprocess.PIPE)

    reject('load certificate', *pair)
    fixture(tmp / 'other.pem')
    reject('load private key', *pair)
    fixture(key)
    reject('do not match', '--http.tls.cert', cert, '--http.tls.key', tmp / 'other.pem')
    with subprocess.Popen([*cmd, *pair], cwd=args.root, env=env, stderr=subprocess.PIPE) as proc:
        try:
            exercise(listening_port(proc), cert)
            assert proc.wait(timeout=10) == 0, proc.stderr.read()
        finally:
            if proc.poll() is None:
                proc.kill()
    print('test_https OK (verified localhost, keep-alive, concurrent 413, TLS 1.2 SSE, invalid config)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=SOURCE)
    parser.add_argument('--without-tls', action='store_true')
    args = parser.parse_args()
    args.root = args.root.resolve()
    with tempfile.TemporaryDirectory() as directory:
        run(args, Path(directory))
