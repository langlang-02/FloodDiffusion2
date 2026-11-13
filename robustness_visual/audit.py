"""Verify matched visual trials and continuous control after first low height."""
import argparse,json
from pathlib import Path
import numpy as np
from robustness.audit import audit as paired_audit


def audit(root):
    root=Path(root);reports=[];failures=[];matched={};episodes=0
    for directory in sorted(root.glob('*batch*')):
        if not directory.is_dir():continue
        reports.append(dict(directory=str(directory),**paired_audit(directory)))
        result=json.loads((directory/'result.json').read_text())
        assert 'ALWAYS active' in result['protocol']['termination']
        for row in result['records']:
            with np.load(directory/row['trajectory']) as data:
                assert data['actions'].shape==(1600,29)
                assert data['generated20'].shape==(641,38)
                key=(row['id'],row['mode']);initial=data['native50'][0]
                if key in matched:
                    np.testing.assert_array_equal(matched[key][0],initial)
                    assert matched[key][1]==row['events']
                else:matched[key]=(initial.copy(),row['events'])
                if row['fell']:
                    step=round(row['survival_s']*50);after=data['actions'][step:]
                    assert len(after)>0 and np.all(np.linalg.norm(after,axis=1)>1e-6),'tracker stopped after failure'
                    failures.append(dict(model=directory.name,text=row['text'],mode=row['mode'],first_low_height_s=row['survival_s'],post_failure_steps=len(after),post_failure_action_rms=float(np.sqrt(np.mean(after**2)))))
                episodes+=1
    assert episodes==32 and len(reports)==4 and len(matched)==16
    report=dict(passed=True,episodes=episodes,paired=reports,failures=failures,continuous_control_verified=True,matched_initial_states_and_forces=True)
    (root/'audit.json').write_text(json.dumps(report,indent=2));print('Verified',episodes,'episodes;',len(failures),'post-failure control sequences')
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);audit(parser.parse_args().root)
