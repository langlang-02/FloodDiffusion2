"""Separate pre-intervention failures from additional risk under actual kicks."""
import argparse,json
from pathlib import Path
import numpy as np
from .summarize import estimate


def summarize(suite):
    suite=Path(suite);assert (suite/'DONE').exists()
    all_rows=[]
    for path in sorted(suite.glob('epoch*/result.json')):
        epoch=int(path.parent.name.split('_')[0][5:])
        all_rows.extend(dict(**r,epoch=epoch) for r in json.loads(path.read_text())['records'])
    lookup={(r['epoch'],r['seed'],r['id'],r['mode']):r for r in all_rows}
    epochs=sorted({r['epoch'] for r in all_rows});pairs=sorted({(r['seed'],r['id']) for r in all_rows})
    common=[];excluded=[]
    for seed,id in pairs:
        failures=[]
        for epoch in epochs:
            for mode in ['open','closed']:
                row=lookup[epoch,seed,id,mode+'_push'];kick=row['events'][0]['step']*.02
                if row['fell'] and row['survival_s']<=kick:
                    failures.append(dict(epoch=epoch,mode=mode,fall_s=row['survival_s'],first_kick_s=kick))
        if failures:excluded.append(dict(seed=seed,id=id,pre_intervention_failures=failures))
        else:common.append((seed,id))
    common_set=set(common);records=[];result=[];contrast_arrays={}
    for epoch in epochs:
        for mode in ['open','closed']:
            all_push=[lookup[epoch,s,i,mode+'_push'] for s,i in pairs]
            pre=sum(r['fell'] and r['survival_s']<=r['events'][0]['step']*.02 for r in all_push)
            rows=[]
            for seed,id in common:
                push=lookup[epoch,seed,id,mode+'_push'];clean=lookup[epoch,seed,id,mode+'_clean']
                rows.append(dict(epoch=epoch,seed=seed,id=id,mode=mode,push_fall=float(push['fell']),clean_fall=float(clean['fell']),
                    induced_fall=float(push['fell'] and not clean['fell']),prevented_fall=float(clean['fell'] and not push['fell']),
                    net_fall_risk=float(push['fell'])-float(clean['fell']),survival_change_s=push['survival_s']-clean['survival_s']))
            record=dict(epoch=epoch,mode=mode,all_trials=len(pairs),pre_kick_failures=pre,common_at_risk_trials=len(common),metrics={})
            ids=sorted({r['id'] for r in rows})
            for metric in ['push_fall','clean_fall','induced_fall','prevented_fall','net_fall_risk','survival_change_s']:
                values=np.array([np.mean([r[metric] for r in rows if r['id']==id]) for id in ids])
                record['metrics'][metric]=estimate(values);contrast_arrays[epoch,mode,metric]=values
            for encoder in ['tmr','omg']:
                scores=json.loads((suite.parent/f'semantic_{encoder}/scores.json').read_text())['records']
                for force in ['clean','push']:
                    chosen=[r for r in scores if r['epoch']==epoch and r['mode']==mode+'_'+force and (r['seed'],r['id']) in common_set]
                    for metric in ['top1','matching_distance']:
                        values=np.array([np.mean([r[metric] for r in chosen if r['id']==id]) for id in ids])
                        record['metrics'][f'{encoder}/{force}/{metric}']=estimate(values)
            records.extend(rows);result.append(record)
    contrasts=[]
    for epoch in epochs:
        for metric in ['push_fall','net_fall_risk','survival_change_s']:
            contrasts.append(dict(epoch=epoch,metric=metric,contrast='closed minus open on identical common-at-risk trials',
                **estimate(contrast_arrays[epoch,'closed',metric]-contrast_arrays[epoch,'open',metric])))
    output=dict(common_at_risk_trials=len(common),all_trials=len(pairs),epochs=epochs,excluded=excluded,summary=result,records=records,paired_contrasts=contrasts,
        protocol='Same (prompt,seed) survives until first kick across EVERY model and both feedback modes in this branch. Descriptive common-executability subset, not replacement for full-cohort results. Bootstrap prompts after averaging eligible seeds. Semantic retrieval candidates remain the original matched pool.')
    (suite.parent/'conditional_summary.json').write_text(json.dumps(output,indent=2,allow_nan=False))
    print(suite,'common at risk',len(common),'/',len(pairs))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite',required=True);summarize(p.parse_args().suite)
