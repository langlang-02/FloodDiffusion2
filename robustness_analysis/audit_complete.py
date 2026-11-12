"""Completion checks against actual artifacts, not just DONE markers."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from robustness.audit import audit
ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def audit_noise_initializer(root):
    import torch
    manifest=json.loads((root/'noise/main/manifest.json').read_text())
    provenance=manifest['initialization']
    original=ROOT/provenance['initialization_checkpoint']
    assert sha(original)==provenance['initialization_sha256']
    baseline=Path(provenance['baseline_artifact'])
    assert sha(baseline)==provenance['baseline_verification']['sha256']
    source=torch.load(original,map_location='cpu',weights_only=False,mmap=True)
    derived=torch.load(baseline,map_location='cpu',weights_only=False,mmap=True)
    assert source['epoch']==derived['epoch']==386
    expected={k.removeprefix('model.'):v for k,v in source['model'].items() if k.startswith('model.')}
    assert expected.keys()==derived['ema'].keys()
    assert all(torch.equal(v,derived['ema'][k]) for k,v in expected.items())
    assert torch.count_nonzero(source['model']['mean'])==0
    assert torch.equal(source['model']['std'],torch.ones_like(source['model']['std']))
    return dict(passed=True,epoch=386,weight_source='model',tensors=len(expected),artifact_sha256=sha(baseline))


def audit_suite(suite,epochs,tracker_sha,reference_events,reference_initial):
    suite=Path(suite);manifest=json.loads((suite/'manifest.json').read_text())
    assert (suite/'DONE').exists()
    jobs=manifest['jobs'];assert len(jobs)==len(epochs)*24
    assert {j['epoch'] for j in jobs}==set(epochs)
    for name,digest in manifest['source_sha256'].items():assert sha(ROOT/name)==digest,name
    cohort=json.loads((suite.parent/'cohort.json').read_text());ids={r['id'] for r in cohort};assert len(ids)==64
    assert len({r['source_group'] for r in cohort})==64
    checkpoint_hashes={path:sha(path) for path in {j['checkpoint'] for j in jobs}}
    count=0;seen=set()
    for job in jobs:
        name=f"epoch{job['epoch']:03d}_seed{job['seed']}_batch{job['start']:03d}";directory=suite/name
        result=json.loads((directory/'result.json').read_text());assert result['tracker_sha256']==tracker_sha
        assert result['checkpoint_sha256']==checkpoint_hashes[job['checkpoint']]
        assert result['cohort_sha256']==manifest['cohort_sha256'] and result['tracker_iteration']==120000
        assert result['protocol']['control_hz']==50 and result['protocol']['physics_hz']==200
        assert result['protocol']['force_N']==100 and result['protocol']['force_duration_s']==.1
        assert result['protocol']['horizon_s']==32
        assert audit(directory)['passed']
        physical=json.loads((directory/'physical_metrics.json').read_text())
        assert physical['parent_result_sha256']==sha(directory/'result.json')
        assert len(physical['records'])==32
        for row in result['records']:
            key=(job['epoch'],row['seed'],row['mode'],row['id']);assert key not in seen;seen.add(key)
            assert row['id'] in ids
            pair=(row['seed'],row['id'])
            if row['mode'].endswith('push'):
                if pair in reference_events:assert reference_events[pair]==row['events']
                else:reference_events[pair]=row['events']
            with np.load(directory/row['trajectory']) as d:
                initial=d['native50'][0]
                if row['id'] in reference_initial:np.testing.assert_allclose(initial,reference_initial[row['id']],atol=1e-6,rtol=0)
                else:reference_initial[row['id']]=initial
            count+=1
    assert count==len(epochs)*768
    for encoder in ['tmr','omg']:
        out=suite.parent/f'semantic_{encoder}';assert (out/'DONE').exists()
        scores=json.loads((out/'scores.json').read_text());rows=scores['records'];assert len(rows)==count*3
        keys={(r['epoch'],r['seed'],r['mode'],r['id'],r['window']) for r in rows};assert len(keys)==len(rows)
        assert {(e,s,m,i,w) for e,s,m,i in seen for w in range(3)}==keys
        for r in rows:
            assert all(np.isfinite(r[k]) for k in ['top1','top3','matching_distance','cosine'])
            assert 0<=r['top1']<=1.000001 and r['top1']<=r['top3']+1e-8
    summary=json.loads((suite.parent/'summary.json').read_text());assert summary['complete'] and summary['episodes']==count
    assert len(summary['summary'])==len(epochs)*4
    assert all(r['trials']==192 for r in summary['summary'])
    return dict(passed=True,jobs=len(jobs),episodes=count,epochs=epochs,tracker_sha256=tracker_sha,source_verified=True,
        paired_interventions_verified=True,initial_states_shared=True,physical_metrics_verified=True,executed_semantics_verified=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--parent',required=True);a=p.parse_args()
    from robustness.runtime import POLICY
    root=Path(a.parent);tracker_sha=sha(POLICY);events={};initial={}
    main_report=audit_suite(root/'main',[0,20,40,60,80,100],tracker_sha,events,initial)
    noise_report=audit_suite(root/'noise/main',[0,25,50,69],tracker_sha,events,initial)
    result=dict(complete=True,total_episodes=main_report['episodes']+noise_report['episodes'],self_rollout=main_report,gaussian_history=noise_report,noise_initializer=audit_noise_initializer(root),
        interpretation='Two distinct branches with different initializers; no combined Gaussian+self-rollout training exists in these evaluated artifacts.')
    (root/'completion_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
