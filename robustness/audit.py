"""Independently audit intervention timing and feedback from saved trajectories."""
import json
from pathlib import Path
import numpy as np


def audit(directory):
    directory=Path(directory);result=json.loads((directory/'result.json').read_text())
    rows=result['records'];lookup={(r['id'],r['mode']):r for r in rows};reports=[]
    for row in rows:
        d=np.load(directory/row['trajectory'])
        for key in d.files:assert np.isfinite(d[key]).all(),(row['id'],key)
        assert len(d['native50'])==round(result['protocol']['horizon_s']*50)+1
        if row['mode'].startswith('open'):assert np.max(d['history_delta'])==0
        expected=len(row['events'])*result['protocol']['force_N']*.1
        assert abs(row['force_impulse_Ns']-expected)<1e-4
        if not row['mode'].endswith('push'):continue
        clean=lookup[row['id'],row['mode'].replace('push','clean')]
        c=np.load(directory/clean['trajectory']);first=row['events'][0]['step'] if row['events'] else len(d['native50'])-1
        assert np.array_equal(c['native50'][:first+1],d['native50'][:first+1]),'pre-intervention states differ'
        assert np.array_equal(c['latent'][:first//10],d['latent'][:first//10]),'pre-intervention plans differ'
        delta=float(abs(c['latent']-d['latent']).max())
        if row['mode'].startswith('open'):assert delta==0,'open-loop plan depends on push'
        reports.append(dict(id=row['id'],mode=row['mode'],post_push_plan_max_difference=delta))
    report=dict(passed=True,episodes=len(rows),paired_checks=reports)
    (directory/'audit.json').write_text(json.dumps(report,indent=2));return report

if __name__=='__main__':
    import sys
    print(json.dumps(audit(sys.argv[1]),indent=2))
