"""Fit runtime allowances on SFT/DPO, report a held-out ORPO error per backend.

Replays real_results.json, never runs a model. Header reads fetch no weights.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import statistics

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
SCRATCH=Path('/Volumes/soonRICO/bistro_local/_test/p2-calibration')
os.environ.update(BISTRO_LOCAL_ROOT=str(SCRATCH),BISTRO_SETTINGS_DIR=str(SCRATCH/'settings'))
from bistro_local.train.facts import budget,GiB
from bistro_local import model_facts as MF


def main():
    receipt=json.loads((HERE/'real_results.json').read_text())
    facts=receipt.get('model_facts') or MF.components('HuggingFaceTB/SmolLM2-135M')
    result={}
    for fw in ('mlx','torch'):
        rows=[r for r in receipt['results'] if r['framework']==fw]
        predictions=[]
        for r in rows:
            s={**r['spec'],'max_length':r['preflight']['longest_tokens']}
            b=budget(s,facts=facts,host={'total':16*GiB,'reserve':2*GiB,'other':0})
            runtime=next(p['gb'] for p in b['parts'] if p['key']=='runtime')
            predictions.append((r,b['peak_gb']-runtime))
        anchor=[r['observed_envelope_bytes']/GiB-base for r,base in predictions if '-orpo-' not in r['run']]
        runtime=max(0,statistics.median(anchor))
        errors=[]
        for r,base in predictions:
            observed=r['observed_envelope_bytes']/GiB
            predicted=base+runtime
            errors.append({'run':r['run'],'partition':'held-out' if '-orpo-' in r['run'] else 'calibration',
                           'observed_gb':observed,'predicted_gb':predicted,'error_pct':abs(predicted-observed)/observed*100})
        result[fw]={'runtime_gb':runtime,'max_error_pct':max(x['error_pct'] for x in errors),
                    'held_out_error_pct':max(x['error_pct'] for x in errors if x['partition']=='held-out'),
                    'n':len(errors),'calibration_n':len(anchor),'observations':errors,
                    'scope':'SmolLM2-135M; LoRA rank 4; q/v projections in layers 28–29; batch 1; processed length 21–64; three updates',
                    'observation_basis':'max(process RSS at preflight, allocator peak + cache at preflight); overlapping counters are not added to RSS',
                    'limits':'MPS peak is a 5 ms sampled lower bound. Runtime allowance includes interpreter/allocator overhead. Error outside this small probe set is unmeasured.'}
        print('PASS calibration',fw,'n',len(errors),'max_error_pct',round(result[fw]['max_error_pct'],3),
              'held_out_error_pct',round(result[fw]['held_out_error_pct'],3),flush=True)
    output=REPO/'local_mlx/bistro_local/train/budget_calibration.json'
    output.write_text(json.dumps(result,indent=2)+'\n')
    receipt['model_facts']=facts
    receipt['calibration_sha256']=hashlib.sha256(output.read_bytes()).hexdigest()
    (HERE/'real_results.json').write_text(json.dumps(receipt,indent=2)+'\n')
    shutil.rmtree(SCRATCH,ignore_errors=True)

if __name__=='__main__':main()
