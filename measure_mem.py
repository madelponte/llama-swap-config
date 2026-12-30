#!/usr/bin/env python3
"""Measure llama-swap capacity on the Linux host running the Strix Halo GPU."""

import argparse
import base64
import io
import json
import math
import os
from pathlib import Path
import secrets
import struct
import sys
import threading
import time
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen
import wave
import zlib


class Server:
    def __init__(self, url, key, timeout):
        self.url = url.rstrip('/').removesuffix('/v1')
        self.key = key
        self.timeout = timeout

    def request(self, path, body=None, content_type='application/json'):
        req = Request(self.url + path, data=body)
        req.add_unredirected_header('Authorization', 'Bearer ' + self.key)
        if body is not None:
            req.add_header('Content-Type', content_type)
        try:
            with urlopen(req, timeout=self.timeout) as response:
                return response.read()
        except HTTPError as e:
            detail = e.read(400).decode(errors='replace')
            raise RuntimeError(f'{path}: HTTP {e.code} {e.reason} {detail}') from e

    def models(self):
        rows = json.loads(self.request('/v1/models'))['data']
        return {row['id']: row.get('architecture', {}) for row in rows
                if row.get('meta', {}).get('llamaswap', {}).get('type') == 'model'}

    def running(self):
        return {row['model'] for row in json.loads(self.request('/running'))['running']}

    def unload(self, model):
        self.request('/api/models/unload/' + quote(model, safe=''), b'')
        deadline = time.monotonic() + 60
        while model in self.running():
            if time.monotonic() >= deadline:
                raise RuntimeError(f'{model} did not unload; stopping measurements')
            time.sleep(0.5)


def memory(counters):
    # On an APU, the GTT is backed by system RAM. Don't add it to RAM usage.
    gpu = sum(int(path.read_text()) for path in counters)
    available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    return gpu / 2**20, available / 1024


def measure(counters, probe):
    baseline_gpu, baseline_ram = memory(counters)
    peak_gpu = peak_ram = 0
    done = threading.Event()
    errors = []

    def sample():
        nonlocal peak_gpu, peak_ram
        try:
            while True:
                gpu, ram = memory(counters)
                peak_gpu = max(peak_gpu, gpu - baseline_gpu)
                peak_ram = max(peak_ram, baseline_ram - ram)
                if done.wait(0.2):
                    break
        except Exception as e:
            errors.append(e)

    sampler = threading.Thread(target=sample)
    sampler.start()
    try:
        probe()
        time.sleep(0.3)  # Include resident weights even for fast requests.
    finally:
        done.set()
        sampler.join()
    if errors:
        raise errors[0]
    peak = max(peak_gpu, peak_ram)
    if not peak:
        raise RuntimeError('No memory increase measured')
    return peak_gpu, peak_ram, math.ceil(peak * 1.07 / 500) * 500


def sample_image():
    """A 1024x1024 PNG with a red square, without requiring Pillow."""
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data))

    white = b'\xff\xff\xff' * 256
    edge = (b'\0' + white * 4) * 256
    middle = (b'\0' + white + b'\xff\0\0' * 512 + white) * 512
    header = struct.pack('>IIBBBBB', 1024, 1024, 8, 2, 0, 0, 0)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
            + chunk(b'IDAT', zlib.compress(edge + middle + edge)) + chunk(b'IEND', b''))


def silence():
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wav:
        wav.setparams((1, 2, 16000, 0, 'NONE', ''))
        wav.writeframes(b'\0\0' * 16000 * 5)
    return buf.getvalue()


def multipart(fields, name, mime, data):
    boundary = secrets.token_hex(16)
    parts = []
    for key, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
    parts.append((f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
                  f'filename="sample.{mime.split("/")[1]}"\r\nContent-Type: {mime}\r\n\r\n').encode())
    parts.extend([data, f'\r\n--{boundary}--\r\n'.encode()])
    return b''.join(parts), 'multipart/form-data; boundary=' + boundary


def workload(model, arch, args, image, audio, prompt):
    inputs = arch.get('input_modalities', [])
    outputs = arch.get('output_modalities', [])
    if 'image' in outputs and 'image' in inputs:
        fields = {'model': model, 'prompt': 'Change the main subject to blue. Preserve the background.'}
        return '/v1/images/edits', multipart(fields, 'image', *image), 'data'
    if 'audio' in inputs and 'text' not in inputs:
        return '/v1/audio/transcriptions', multipart({'model': model}, 'file', 'audio/wav', audio), 'text'
    if 'text' in inputs and 'text' in outputs:
        content = prompt
        if 'image' in inputs and args.image:
            mime, data = image
            url = f'data:{mime};base64,' + base64.b64encode(data).decode()
            content = [{'type': 'image_url', 'image_url': {'url': url}}, {'type': 'text', 'text': content}]
        body = {'model': model, 'messages': [{'role': 'user', 'content': content}],
                'max_tokens': args.max_tokens, 'stream': False}
        return '/v1/chat/completions', (json.dumps(body).encode(),), 'choices'
    raise ValueError(f'Unsupported modalities: {inputs} -> {outputs}')


def probe(server, path, request, expected):
    result = json.loads(server.request(path, *request))
    if not isinstance(result, dict):
        raise RuntimeError('Expected a JSON object')
    if expected not in result or (expected != 'text' and not result[expected]):
        detail = result.get('error', 'missing ' + expected)
        raise RuntimeError(f'Unexpected response: {str(detail)[:300]}')


def run(args):
    server = Server(args.url, os.environ['LLAMA_SWAP_API_KEY'], args.timeout)
    models = server.models()
    if not models:
        raise RuntimeError('No local models found in /v1/models; check the URL and permissions')
    if args.list:
        print('\n'.join(sorted(models)))
        return 0
    if args.model and args.model not in models:
        raise ValueError(f'Unknown model {args.model!r}; use --list for exact IDs')
    gtt = list(Path('/sys/class/drm').glob('card[0-9]*/device/mem_info_gtt_used'))
    if not gtt:
        raise RuntimeError('No AMD GTT counters found. Run this on the Strix Halo host.')
    counters = gtt + [path.with_name('mem_info_vram_used') for path in gtt]
    memory(counters)  # Verify access before unloading anything.

    if args.image:
        mime = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png'}.get(args.image.suffix.lower())
        if not mime:
            raise ValueError('--image requires a PNG or JPEG')
        image = mime, args.image.read_bytes()
    else:
        image = 'image/png', sample_image()
    audio = args.audio.read_bytes() if args.audio else silence()
    prompt = args.prompt_file.read_text() if args.prompt_file else 'Explain how rainbows form in detail.'

    existing = server.running()
    if existing and not args.unload_existing:
        raise RuntimeError(f'Already running: {sorted(existing)}. Unload first or pass --unload-existing.')
    for model in existing:
        server.unload(model)

    failed = False
    targets = [args.model] if args.model else sorted(models)
    for index, model in enumerate(targets, 1):
        print(f'[{index}/{len(targets)}] {model}:', flush=True)
        time.sleep(3)
        if server.running():
            raise RuntimeError('Another model started; stop other clients before profiling')
        try:
            path, request, expected = workload(model, models[model], args, image, audio, prompt)
            print(f'  {path} ...', flush=True)
            gpu, ram, capacity = measure(counters, lambda: probe(server, path, request, expected))
            if server.running() != {model}:
                raise RuntimeError('Expected only the target model to be running; discarding sample')
            print(f'  Peak GPU delta: {gpu:,.0f} MiB | Peak RAM delta: {ram:,.0f} MiB', flush=True)
            print(f'  capacities:\n    mem: {capacity}', flush=True)
        except (RuntimeError, OSError, HTTPException, ValueError) as e:
            print(f'  FAILED: {model}: {e}', file=sys.stderr)
            failed = True
        finally:
            server.unload(model)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--list', action='store_true', help='list local models without loading or unloading')
    target.add_argument('--model', help='profile one exact model ID')
    target.add_argument('--all', action='store_true', help='profile each local model in isolation')
    parser.add_argument('--url', default=os.getenv('LLAMA_SWAP_URL', 'http://127.0.0.1:8080'))
    parser.add_argument('--unload-existing', action='store_true', help='stop existing models first (not restored)')
    parser.add_argument('--image', type=Path, help='PNG/JPEG for edits and vision-capable chat models')
    parser.add_argument('--audio', type=Path, help='WAV for transcription')
    parser.add_argument('--prompt-file', type=Path, help='custom chat prompt, e.g. for longer contexts')
    parser.add_argument('--max-tokens', type=int, default=128, help='chat output limit (default: 128)')
    parser.add_argument('--timeout', type=int, default=1800, help='HTTP timeout in seconds (default: 1800)')
    args = parser.parse_args()
    if not os.getenv('LLAMA_SWAP_API_KEY'):
        parser.error('Set LLAMA_SWAP_API_KEY to a key with inference and operator access')
    if args.max_tokens <= 0 or args.timeout <= 0:
        parser.error('--max-tokens and --timeout must be positive')
    try:
        return run(args)
    except (RuntimeError, OSError, HTTPException, ValueError) as e:
        parser.exit(1, f'Error: {e}\n')
    except KeyboardInterrupt:
        parser.exit(130, 'Interrupted.\n')


if __name__ == '__main__':
    sys.exit(main())
