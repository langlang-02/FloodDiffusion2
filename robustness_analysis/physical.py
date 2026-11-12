"""Executed-motion recovery metrics; no ground-truth pose injection."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from robustness.runtime import ROOT
sys.path.append(str(ROOT.parent/'FloodDiffusion'))
from g1.kinematics import TorchG1FK


@torch.inference_mode()
def job_metrics(directory,fk):
    directory=Path(directory);r=json.loads((directory/'result.json').read_text())
    lookup={(x['id'],x['mode']):x for x in r['records']}
    trajectories={key:np.load(directory/x['trajectory'])['native20'] for key,x in lookup.items()}
    keys=list(trajectories);native=np.stack([trajectories[k] for k in keys])
    body=fk(torch.from_numpy(native))['body_pos'].numpy()
    relative=body-native[:,:,:3,None].transpose(0,1,3,2)
    by_body={k:v for k,v in zip(keys,relative)};records=[]
    for key,row in lookup.items():
        x=trajectories[key];speed=np.linalg.norm(np.diff(x[:,:2],axis=0),axis=-1)*20
        record=dict(**row,root_path_m=float(speed.sum()/20),mean_root_speed_m_s=float(speed.mean()),
            joint_activity_std_rad=float(x[:,9:].std(0).mean()),
            joint_acceleration_rms_rad_s2=float(np.sqrt(np.square(np.diff(x[:,9:],n=2,axis=0)*400).mean())))
        if row['mode'].endswith('push'):
            ck=(key[0],key[1].replace('push','clean'));clean=lookup[ck];y=trajectories[ck]
            relative_error=np.linalg.norm(by_body[key]-by_body[ck],axis=-1).mean(-1)
            velocity_error=np.linalg.norm(np.gradient(x[:,:2],.05,axis=0)-np.gradient(y[:,:2],.05,axis=0),axis=-1)
            record.update(paired_body_deviation_m=float(relative_error.mean()),paired_xy_deviation_m=float(np.linalg.norm(x[:,:2]-y[:,:2],axis=-1).mean()))
            recoveries=[]
            for event in row['events']:
                start=event['step']*.02;release=start+.1
                at_risk=row['survival_s']>start and clean['survival_s']>start
                # Recovery is return to matching no-force pose/velocity for0.5s
                # within2s after release. Falls never count as recovery.
                idx0=int(np.ceil(release*20-1e-6));idx1=min(len(x)-10,int((release+2)*20))
                recovery=None
                if at_risk:
                    for idx in range(idx0,idx1+1):
                        until=(idx+9)/20
                        if until>min(row['survival_s'],clean['survival_s']):break
                        if np.all(relative_error[idx:idx+10]<.1) and np.all(velocity_error[idx:idx+10]<.2):
                            recovery=idx/20-release;break
                recoveries.append(dict(time_s=start,at_risk=at_risk,recovered=recovery is not None,recovery_s=recovery))
            record['recovery_events']=recoveries
            eligible=[e for e in recoveries if e['at_risk']]
            record['recovery_fraction']=float(np.mean([e['recovered'] for e in eligible])) if eligible else None
        records.append(record)
    result=dict(parent_result_sha256=__import__('hashlib').sha256((directory/'result.json').read_bytes()).hexdigest(),records=records,
        protocol=dict(recovery='root-relative body MPJPE<0.10m and horizontal root velocity difference<0.20m/s against paired no-force execution for0.5s within2s after kick release',
          eligibility='both executions alive at kick; later fall prevents recovery',conditioning='same prompt/checkpoint/seed',
          deviation='world-axis root-relative, no heading alignment; actual push vs actual clean',kinematic_xml=str(ROOT.parent/'FloodDiffusion/outputs/bones_g1_native38/kinematic.xml')))
    (directory/'physical_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result


def main():
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--suite',action='store_true');a=p.parse_args()
    torch.set_num_threads(2)
    fk=TorchG1FK(ROOT.parent/'FloodDiffusion/outputs/bones_g1_native38/kinematic.xml').eval()
    paths=sorted(Path(a.directory).glob('epoch*/DONE')) if a.suite else [Path(a.directory)/'DONE']
    for done in paths:
        if (done.parent/'physical_metrics.json').exists():continue
        job_metrics(done.parent,fk);print(done.parent.name,flush=True)

if __name__=='__main__':main()
