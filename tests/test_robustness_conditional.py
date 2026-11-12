import json,tempfile,unittest
from pathlib import Path
from robustness_analysis.conditional import summarize

class ConditionalTests(unittest.TestCase):
    def test_cold_failure_excluded_but_push_induced_fall_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);suite=root/'main';suite.mkdir();(suite/'DONE').touch();scores=[]
            for epoch in [0,20]:
                rows=[]
                for id in ['cold_failure','stable']:
                    for mode in ['open_clean','open_push','closed_clean','closed_push']:
                        cold=id=='cold_failure' and epoch==20 and mode.startswith('closed')
                        induced=id=='stable' and epoch==20 and mode=='open_push'
                        rows.append(dict(id=id,seed=1,mode=mode,fell=cold or induced,survival_s=.02 if cold else 3 if induced else 32,events=[dict(step=100)] if mode.endswith('push') else []))
                        for window in range(3):scores.append(dict(id=id,epoch=epoch,seed=1,mode=mode,window=window,top1=1.,matching_distance=0.))
                directory=suite/f'epoch{epoch:03d}_seed1_batch000';directory.mkdir();(directory/'result.json').write_text(json.dumps(dict(records=rows)))
            for encoder in ['tmr','omg']:
                p=root/f'semantic_{encoder}';p.mkdir();(p/'scores.json').write_text(json.dumps(dict(records=scores)))
            summarize(suite);r=json.loads((root/'conditional_summary.json').read_text())
            self.assertEqual(r['common_at_risk_trials'],1)
            self.assertEqual(r['excluded'][0]['id'],'cold_failure')
            selected=next(x for x in r['summary'] if x['epoch']==20 and x['mode']=='open')
            self.assertEqual(selected['metrics']['induced_fall']['mean'],1)
            contrast=next(x for x in r['paired_contrasts'] if x['epoch']==20 and x['metric']=='net_fall_risk')
            self.assertEqual(contrast['mean'],-1)

if __name__=='__main__':unittest.main()
