"""P4c framework-free protocol checks; optional real HTTP replay on --url."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(SRC), str(SRC.parent)]


def main(url=None):
    from bistro_local.lean import server as H
    from bistro_local.train import data as D, facts as F
    fake = SimpleNamespace(kind=lambda fid: 'light' if fid == 1 else 'worker',
        functions={1: {'inputs': [10, 11], 'outputs': [10, 11]}},
        components={10: {'type': 'state', 'props': {'value': {'initial': True}}}, 11: {'type': 'textbox'}})
    assert H._light_inputs(fake, 1, ['untrusted', 'text'], 'one') == [{'initial': True}, 'text']
    for value in [0, False, None, {'nested': [1, 2]}, 'fingerprint']:
        assert H._light_outputs(fake, 1, [value, 'text'], 'one') == [{'__type__': 'update'}, 'text']
        assert H._light_inputs(fake, 1, [None, 'text'], 'one')[0] == value
    H._light_outputs(fake, 1, [{'__type__': 'update'}, 'text'], 'one')
    assert H._light_inputs(fake, 1, [None, 'text'], 'one')[0] == 'fingerprint'
    assert H._light_inputs(fake, 1, [None, 'text'], 'two')[0] == {'initial': True}
    assert H._light_inputs(fake, 2, [None], 'one') == [None]
    print('PASS P4c host State: defaults, persistence, skip, session isolation and worker passthrough')
    for code in (401, 403, 404, 429, 503):
        with patch.object(D.urllib.request, 'urlopen', side_effect=urllib.error.HTTPError('https://example.test', code, 'error', {}, None)):
            try:
                D._get('https://example.test')
                raise AssertionError('failure did not raise')
            except D.FactsUnavailable as exc:
                assert exc.payload()['action'] and 'Traceback' not in str(exc)
    with patch.object(D.urllib.request, 'urlopen', side_effect=urllib.error.URLError('offline')):
        try:
            D._get('https://example.test')
            raise AssertionError('failure did not raise')
        except D.FactsUnavailable as exc:
            assert 'connection' in exc.action
    print('PASS P4c facts errors: 401/403/404/429/503 and offline have plain recovery actions')
    base = {'model': 'HuggingFaceTB/SmolLM2-135M', 'data': 'org/data', 'method': 'sft', 'fw': 'torch',
            'chat_template': 'auto', 'data_info': {'kind': 'text', 'roles': {'text': 'text'}}}
    assert F.length_key(base) == F.length_key({'spec': base, 'dataset': base['data'], 'fw': 'torch'})
    try:
        F.worker('not-an-operation', {})
        raise AssertionError('worker did not fail')
    except D.FactsUnavailable as exc:
        assert 'Unknown facts operation' == str(exc) and 'Re-read' in exc.action
    print('PASS P4c child protocol: structured failure without traceback; nested reader cache keys match training')
    from bistro_local.train import api as A, remote
    with (patch.dict(A._PROBE, busy=True), patch.object(A.B, 'CACHE', Path('/tmp/p4c-no-probe-file')),
          patch.object(A.B, 'quick', return_value={}), patch.object(remote, 'targets', return_value=[])):
        assert A._targets()['local'][0]['id'] == 'torch:cpu'
    print('PASS P4c cold catalog: a concurrent unfinished probe returns a CPU fallback')
    result = []
    with patch.object(A.J, 'listing', return_value=[]):
        v = A.draft({}, {})['v']
        thread = threading.Thread(target=lambda: result.append(A.draft({'v': [str(v)], 'wait': ['2']}, {})))
        thread.start()
        time.sleep(.03)
        assert thread.is_alive()
        A.draft({}, {'set': {'method': 'sft'}, 'by': 'p4c-check'})
        thread.join(timeout=1)
        assert not thread.is_alive() and result[0]['v'] == v + 1 and result[0]['spec'] == {'method': 'sft'}
    print('PASS P4c draft long poll: unchanged version waits; agent edit wakes the reader')
    if not url:
        return
    def post(path, data):
        req = urllib.request.Request(url + path, data=json.dumps(data).encode(), headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read().decode()
    with urllib.request.urlopen(url + '/api/schema') as r:
        schema = json.load(r)
    dep = next(d for d in schema['deps'] if d['n'] == 'poll' and d['mod'].endswith('workspace_ui'))
    body = {'fn': dep['id'], 'values': [None], 'session': 'p4c-state-' + secrets.token_hex(8)}
    first = [json.loads(x) for x in post('/api/run', body).splitlines()]
    second = [json.loads(x) for x in post('/api/run', body).splitlines()]
    assert first[0]['data'][0].get('choices')
    assert all(x == {'__type__': 'update'} for x in second[0]['data']), second
    print('PASS P4c HTTP /api/run: first library poll populates; identical second poll skips every output')
    payload = {'dataset': 'bistro-p4c/missing-dataset', 'fw': 'torch', 'spec': {
        'model': base['model'], 'data': 'bistro-p4c/missing-dataset', 'method': 'sft', 'target': 'torch:cpu'}}
    for endpoint in ('splits', 'row', 'lengths'):
        try:
            post('/api/train/' + endpoint, payload)
            raise AssertionError(endpoint + ' did not fail')
        except urllib.error.HTTPError as exc:
            error = json.load(exc)
            assert exc.code == 400 and '404' in error['error'] and 'Re-read' in error['error']
            assert error['action'] and 'Traceback' not in error['error']
    print('PASS P4c HTTP facts: splits/row/lengths return 400 with real Hub 404 and recovery, no traceback')
    with urllib.request.urlopen(url + '/api/state?topics=workspace&since=0') as r:
        assert json.load(r)['topics']['workspace']['id']
    print('PASS P4c HTTP startup: saved workspace is present on the first topic read')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--url')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='bistro-p4c-checks-') as tmp:
        os.environ.update(BISTRO_SETTINGS_DIR=tmp + '/settings', BISTRO_LOCAL_ROOT=tmp + '/root',
                          BISTRO_FAST_DIR=tmp + '/fast', PYTHONDONTWRITEBYTECODE='1')
        main(args.url)
