"""Parameterized branch summary; frozen v1 main scorer remains unchanged."""
import csv,json,argparse
from pathlib import Path
import numpy as np


def estimate(values):
    """Input is one seed-averaged value per prompt, not pseudo-replicate frames."""
    values=np.asarray(values,dtype=float);values=values[np.isfinite(values)]
    if not len(values):return dict(mean=None,ci95=[None,None],prompts=0)
    rng=np.random.default_rng(20261113)
    sampled=values[rng.integers(len(values),size=(5000,len(values)))].mean(1)
    return dict(mean=float(values.mean()),ci95=np.quantile(sampled,[.025,.975]).tolist(),prompts=len(values))


def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',required=True);p.add_argument('--partial',action='store_true');p.add_argument('--epochs',type=int,nargs='+',required=True);p.add_argument('--branch',choices=['self_rollout','gaussian_history'],required=True);a=p.parse_args()
    suite=Path(a.suite);cohort=json.loads((suite.parent/'cohort.json').read_text());ids=[r['id'] for r in cohort]
    physical=[]
    for f in sorted(suite.glob('epoch*/physical_metrics.json')):
        epoch=int(f.parent.name.split('_')[0][5:])
        physical.extend(dict(**r,epoch=epoch) for r in json.loads(f.read_text())['records'])
    if not a.partial:
        assert (suite/'DONE').exists() and len(physical)==len(a.epochs)*768
    semantics={}
    for name in ['tmr','omg']:
        path=suite.parent/f'semantic_{name}/scores.json'
        if path.exists():semantics[name]=json.loads(path.read_text())['records']
        elif not a.partial:raise RuntimeError(f'Missing{name} semantics')
    metrics=['fell','survival_s','mean_root_speed_m_s','joint_activity_std_rad','joint_acceleration_rms_rad_s2','paired_body_deviation_m','paired_xy_deviation_m','recovery_fraction']
    summary=[];arrays={}
    for epoch in a.epochs:
        for mode in ['open_clean','open_push','closed_clean','closed_push']:
            rows=[r for r in physical if r['epoch']==epoch and r['mode']==mode]
            if not rows:continue
            record=dict(epoch=epoch,mode=mode,trials=len(rows),metrics={})
            def add(metric,source,field):
                values=[]
                for id in ids:
                    items=[r[field] for r in source if r['id']==id and r.get(field) is not None]
                    values.append(np.mean(items) if items else np.nan)
                arrays[epoch,mode,metric]=np.array(values);record['metrics'][metric]=estimate(values)
            for metric in metrics:
                if any(metric in r for r in rows):add(metric,rows,metric)
            events=[e for r in rows for e in r.get('recovery_events',[])]
            if events:record['recovery_event_counts']=dict(scheduled=len(events),at_risk=sum(e['at_risk'] for e in events),recovered=sum(e['recovered'] for e in events))
            for name,allrows in semantics.items():
                chosen=[r for r in allrows if r['epoch']==epoch and r['mode']==mode]
                for metric in ['top1','top3','matching_distance','cosine']:add(name+'/'+metric,chosen,metric)
            summary.append(record)
    contrasts=[]
    for epoch in a.epochs:
        for metric in ['fell','survival_s','recovery_fraction','paired_body_deviation_m','tmr/top1','omg/top1','tmr/matching_distance','omg/matching_distance']:
            keys=[(epoch,'closed_push',metric),(epoch,'open_push',metric),(0,'closed_push',metric)]
            if not all(k in arrays for k in keys):continue
            closed,opened,base=[arrays[k] for k in keys]
            contrasts.extend([dict(epoch=epoch,metric=metric,contrast='closed_push minus open_push',**estimate(closed-opened)),dict(epoch=epoch,metric=metric,contrast='closed_push minus baseline_closed_push',**estimate(closed-base))])
    report=dict(branch=a.branch,complete=not a.partial,episodes=len(physical),summary=summary,paired_contrasts=contrasts,
        uncertainty='95% percentile bootstrap5000 resamples of64 independent source-group prompts; seed/window averaged within prompt before bootstrap',
        limitations=[('Gaussian history noise_std0.1 without multistep self-rollout; initializerFD2epoch386 rawmodel.' if a.branch=='gaussian_history' else 'Self-rollout history_noise_std0; initializerFD2epoch100 EMA.'),
            'Epoch comparison includes continued training; no equal-budget teacher-forcing continuation control.',
            'Synchronous paused-simulation inference; does not measure real-time deployment latency robustness.',
            '100N/0.1s from ReactiveBFM; horizontal direction, random single body and inter-kick timing are explicitly chosen here.',
            'Reference-free survival is not semantic task success; actual-execution semantic scores reported separately.',
            'Evaluator training-set overlap with BONES-SEED is unknown.',
            'Feedback has0.2s latent prefix lag and retains partially denoised future window.'])
    output=suite.parent/('partial_summary.json' if a.partial else 'summary.json');output.write_text(json.dumps(report,indent=2,allow_nan=False))
    csvpath=output.with_suffix('.csv')
    with csvpath.open('w') as f:
        writer=csv.writer(f);writer.writerow(['epoch','mode','trials','metric','mean','ci_low','ci_high','prompts'])
        for row in summary:
            for name,value in row['metrics'].items():writer.writerow([row['epoch'],row['mode'],row['trials'],name,value['mean'],*value['ci95'],value['prompts']])
    print(output)

if __name__=='__main__':main()
