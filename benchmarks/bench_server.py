"""Reproduce the M5 Ultra shared-prefix JSON measurements in the README."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import threading
import time
import urllib.request
from contextlib import closing

# Slots, concurrency, KV type, draft length, Metal W8A8.
Q, F = 'q8_0', 'f16'
CASES = [
    (1, 1, Q, 0, False), (1, 1, F, 0, False),
    (1, 1, F, 3, False), (1, 1, F, 5, False),
    (16, 8, Q, 0, False), (16, 16, Q, 0, False),
    (16, 16, F, 0, False), (16, 16, Q, 0, True),
    (16, 16, Q, 2, False), (16, 16, Q, 3, False),
    (16, 16, F, 3, False), (16, 16, Q, 5, False),
    (24, 24, Q, 0, False), (24, 24, Q, 3, False), (24, 24, Q, 5, False),
    (1, 1, Q, 3, False), (1, 1, Q, 5, False),
]
MAX_TOKENS = 768
PROMPT = """Convert the warehouse rows below to a single JSON object with keys "batch" (integer)
and "items" (array). For each row, preserve order and include exactly these fields:
"sku" (string), "site" (string), "stock" (integer), "minimum" (integer),
"order" (boolean, true only when stock is below minimum). No explanation.
The input columns are sku,site,stock,minimum.
"""


def request(url, idx, limit):
    products = ['paper', 'tape', 'pencil', 'binder', 'ruler', 'clip']
    rows = [f"{sku},site{j%3},{(idx*3+j*7)%23},{10+j}" for j,sku in enumerate(products)]
    content = PROMPT + f"Batch {idx}\n" + "\n".join(rows)
    data = dict(model="ftq", messages=[dict(role="user", content=content)],
                temperature=0, seed=42, max_tokens=limit, cache_prompt=True,
                chat_template_kwargs=dict(enable_thinking=False),
                response_format=dict(type="json_object"))
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(data).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=240) as response:
        result = json.load(response)
    choice = result['choices'][0]
    try:
        valid = isinstance(json.loads(choice['message']['content']), dict)
    except (TypeError, ValueError):
        valid = False
    timing = result['timings']
    return dict(index=idx, tokens=result['usage']['completion_tokens'],
                finish=choice['finish_reason'], valid=valid, timings=timing)


def measure(url, n, pid):
    request(url, 99, 16)
    start = threading.Event()
    def client(i):
        start.wait()
        return request(url, i, MAX_TOKENS)
    with ThreadPoolExecutor(max_workers=n) as pool:
        futures = [pool.submit(client, i) for i in range(n)]
        begin = time.monotonic()
        start.set()
        results = [f.result() for f in futures]
        elapsed = time.monotonic() - begin
    rss = int(subprocess.check_output(['ps', '-o', 'rss=', '-p', str(pid)]))
    return dict(seconds=elapsed, rss_kib=rss, requests=results)


def run(args, case, log):
    slots, n, kv, draft, w8 = case
    ctx = 98304 if slots == 24 else 65536
    with closing(socket.socket()) as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    flags = ['-m', args.models/'Qwen4-35B-A3B-FTQ-10GiB-MTP.gguf',
             '--ple', args.models/'ngram-Qwen4-35B-A3B-IQ4_NL.gguf',
             '-ngl', '99', '-c', str(ctx), '-np', str(slots), '-kvu', '-cb',
             '-b', '4096', '-ub', '1024', '-fa', 'on', '-ctk', kv, '-ctv', kv,
             '-t', '12', '-tb', '16', '-cram', '32768', '--host', '127.0.0.1',
             '--port', str(port), '--alias', 'ftq']
    if draft:
        flags += ['--spec-type', 'draft-mtp', '--spec-draft-n-max', str(draft)]
    env = os.environ.copy()
    env.pop('GGML_METAL_FTQ_W8A8', None)
    if w8:
        env['GGML_METAL_FTQ_W8A8'] = '1'
    with log.open('x') as stream:
        p = subprocess.Popen([args.server, *flags], env=env, stdout=stream, stderr=stream)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline and p.poll() is None:
                try:
                    with urllib.request.urlopen(url + '/health', timeout=3) as resp:
                        if json.load(resp)['status'] == 'ok':
                            return dict(case=case, context=ctx, max_tokens=MAX_TOKENS,
                                        **measure(url, n, p.pid))
                except OSError:
                    time.sleep(0.2)
            raise RuntimeError(f'Server failed to start, see {log}')
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def summary(row):
    r = row['requests']
    return (statistics.median(x['timings']['predicted_per_second'] for x in r),
            sum(x['tokens'] for x in r) / row['seconds'],
            sum(x['valid'] for x in r), row['rss_kib']/1048576)


# The original sweep is followed by two single-slot checks and a reverse-order repeat.
REPEAT = [14, 13, 12]
ARCHIVE = Path(__file__).resolve().parent / 'results' / 'server_m5ultra.jsonl'


def load_results(path=ARCHIVE):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    indices = list(range(len(CASES))) + REPEAT
    if len(rows) != len(indices):
        raise ValueError('Incomplete server sweep')
    for row, idx in zip(rows, indices):
        slots, n, _, draft, _ = CASES[idx]
        if (tuple(row['case']) != CASES[idx] or row['max_tokens'] != MAX_TOKENS
                or row['context'] != (98304 if slots == 24 else 65536)):
            raise ValueError(f'Mismatched workload for case {idx}')
        if not (row['seconds'] > 0 and row['rss_kib'] > 0):
            raise ValueError('Missing wall time or resident memory')
        if [r['index'] for r in row['requests']] != list(range(n)):
            raise ValueError(f'Incomplete request batch for case {idx}')
        for r in row['requests']:
            t = r['timings']
            if (not 0 < r['tokens'] <= MAX_TOKENS or r['tokens'] != t['predicted_n']
                    or not t['predicted_per_second'] > 0
                    or bool(t.get('draft_n', 0)) != bool(draft)):
                raise ValueError(f'Inconsistent token counters for case {idx}')
    return rows


def table(rows):
    lines = [
        '| Slots | Concurrent | Context | KV | Draft | W8A8 | Slot tok/s | Aggregate tok/s | Valid JSON | RSS (GiB) |',
        '| ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |',
    ]
    def sort_key(idx):
        slots, _, kv, _, _ = CASES[idx]
        return slots, slots == 1 and kv == F

    order = sorted(range(len(CASES)), key=sort_key)
    for idx in order:
        row = rows[idx]
        slots, n, kv, draft, w8 = row['case']
        slot, agg, valid, rss = summary(row)
        lines.append(f"| {slots} | {n} | {row['context']:,} | `{kv}` | {draft or 'off'} | "
                     f"{'on' if w8 else 'off'} | {slot:.1f} | {agg:.1f} | {valid}/{n} | {rss:.1f} |")
    lines += ['', 'Repeat at 24 slots in reverse order (aggregate tok/s)', '']
    for idx, row in zip(REPEAT, rows[len(CASES):]):
        draft = CASES[idx][3]
        label = f'MTP {draft}' if draft else 'MTP off'
        _, agg, valid, rss = summary(row)
        lines.append(f'- {label} · {agg:.1f} tok/s · {valid}/24 valid JSON · {rss:.1f} GiB RSS')
    return '\n'.join(lines)


def archive(directory, target):
    paths = [directory / f'case-{i:02}.json' for i in range(len(CASES))]
    paths += [directory / 'repeat' / f'case-{i:02}.json' for i in REPEAT]
    lines = [json.dumps(json.loads(p.read_text()), separators=(',', ':')) for p in paths]
    with target.open('x') as f:
        f.write('\n'.join(lines) + '\n')
    print(table(load_results(target)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('server', type=Path)
    parser.add_argument('models', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--cases', type=int, nargs='+', choices=range(len(CASES)))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, args.out) for i in args.cases or range(len(CASES))]
    if not args.cases:
        (args.out / 'repeat').mkdir()
        jobs.extend((i, args.out / 'repeat') for i in REPEAT)
    for i, directory in jobs:
        name = directory / f'case-{i:02}'
        print(time.ctime(), i, CASES[i], flush=True)
        row = run(args, CASES[i], name.with_suffix('.log'))
        with name.with_suffix('.json').open('x') as f:
            json.dump(row, f)
        print('slot %.2f aggregate %.2f valid %d RSS %.2f' % summary(row), flush=True)
    if not args.cases:
        archive(args.out, args.out / ARCHIVE.name)
