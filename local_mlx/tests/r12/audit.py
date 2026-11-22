"""Replay header accounting against retained evidence; never changes owner logs."""
from pathlib import Path
import hashlib
import json
import re
import tarfile
import types

from bistro_local.train import facts

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
HOST = {'total':16<<30, 'reserve':2<<30, 'other':0}


def main():
    # Exact pre-round-2 source, without installing or modifying an old runtime.
    with tarfile.open(REPO/'local_mlx/.snapshots/2026-11-13-pre-round2.tgz') as archive:
        source = archive.extractfile('local_mlx/bistro_local/train/facts.py').read()
    old = types.ModuleType('bistro_local.train._r12_before')
    old.__file__ = facts.__file__
    exec(compile(source, old.__file__, 'exec'), old.__dict__)
    headers = json.loads((HERE/'headers.json').read_text())
    rows = []

    def add(name, spec, f, measured, basis, *, comparable=False, rss=None):
        before = old.budget(spec, facts=f, host=HOST)
        after = facts.budget(spec, facts=f, host=HOST)
        row = {'run':name, 'before_gb':before['peak_gb'], 'after_gb':after['peak_gb'],
               'measured_gb':measured, 'measurement_basis':basis,
               'comparable_physical_charge':comparable, 'rss_envelope_gb':rss,
               'model_footprint_gb':after['model_footprint_gb'],
               'logits_workspace_gb':after['logits_workspace_gb']}
        if measured and comparable:
            row['error_pct'] = 100*(after['peak_gb']/measured-1)
        rows.append(row)
        print(name, *(round(row[k], 4) if row.get(k) is not None else None
                        for k in ('before_gb','after_gb','measured_gb','error_pct')))

    for r in json.loads((HERE/'past_before.json').read_text()):
        p = Path('/Users/SOON/.bistro_local/jobs')/r['job']/'events.jsonl'
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        events = [json.loads(line) for line in p.read_text().splitlines()]
        peaks = [float(m[1])*1e9/(1<<30) for e in events
                 for m in re.finditer(r'peak_mem ([\d.]+)GB', e.get('text',''))]
        add(r['job'], r['spec'], headers['Qwen--Qwen3.5-2B'], max(peaks) if peaks else None,
            'Legacy MLX allocator peak in decimal GB; actual longest batch is unrecorded.' if peaks else
            'No measured training event: historical MPS job failed before a training update.')
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest

    archived = json.loads((REPO/'local_mlx/tests/facts/real_results.json').read_text())
    for r in archived['results']:
        add('P2 '+r['run'], {**r['spec'], 'max_length':r['preflight']['longest_tokens']},
            archived['model_facts'], r['observed_envelope_bytes']/(1<<30),
            'Archived measured preflight; max(RSS, allocator peak + cache).')
    if (HERE/'real.json').exists():
        for r in json.loads((HERE/'real.json').read_text())['results']:
            add('R12 '+r['framework']+' '+r['adapter'], r['spec'], headers['HuggingFaceTB--SmolLM2-135M'],
                r['observed_gb'], 'Fresh page-run max(RSS, allocator peak + cache), all preflight/step events.')
    for filename, label in [('charge_calibration.json','Charge fit'),('charge_validation.json','Charge validation')]:
        if not (HERE/filename).exists(): continue
        for r in json.loads((HERE/filename).read_text())['results']:
            observed = max(r['charged_gb'], max(e['memory']['peak_bytes']+e['memory']['cache_bytes'] for e in r['memory'])/(1<<30))
            add(label+' '+r['framework']+' '+r['adapter'], r['spec'], headers['HuggingFaceTB--SmolLM2-135M'],
                observed, 'max(macOS proc_pid_rusage physical footprint, allocator peak + cache); RSS separate.',
                comparable=True, rss=r['observed_gb'])
    if (HERE/'interrupted.json').exists():
        for r in json.loads((HERE/'interrupted.json').read_text())['results']:
            add('Interrupted replay '+r['framework']+' '+r['adapter'], r['spec'], headers['HuggingFaceTB--SmolLM2-135M'],
                r['observed_gb'], 'Earlier completed three-update run before harness interruption; retained to show RSS variability.')
    (HERE/'comparison.json').write_text(json.dumps(rows, indent=2)+'\n')
    print('PASS R12 evidence replay; owner log hashes unchanged')


if __name__ == '__main__': main()
