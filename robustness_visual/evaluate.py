"""Matched frozen checkpoint x real feedback x physical kick experiments."""
import argparse,json,time,hashlib
from pathlib import Path
from robustness.runtime import ROOT,POLICY,VAE_SHA
import numpy as np
import torch
from scipy.spatial.transform import Rotation,Slerp
from supermimic.motion_lib import MotionLibrary
from supermimic.sim_env import TrackingSimEnv,EnvCfg
from supermimic.task import TaskCfg
from supermimic.networks import Policy
from robustness.planner import Planner
from robustness.protocol import force_events
from g1_fd2.vae import decode_motion,decode_native


def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def native_state(s):
    return torch.cat((s['pos'],s['rot'][...,0],s['rot'][...,1],s['q']),-1)


def resample(native):
    """B,T,38 recorded50Hz ->20Hz; all samples <=latest available time."""
    source=np.arange(native.shape[1])*.02
    target=np.minimum(np.arange((native.shape[1]-1)*20//50+1)*.05,source[-1])
    result=[]
    for x in native:
        first=x[:,3:6];second=x[:,6:9]
        matrix=np.stack((first,second,np.cross(first,second)),axis=-1)
        if len(x)==1:y=x.copy()
        else:
            rot=Slerp(source,Rotation.from_matrix(matrix))(target).as_matrix()
            xyq=np.stack([np.interp(target,source,x[:,j]) for j in list(range(3))+list(range(9,38))],-1)
            y=np.concatenate((xyq[:,:3],rot[...,0],rot[...,1],xyq[:,3:]),-1)
        result.append(y.astype('f4'))
    return np.stack(result)


def make_cohort(path,count=64):
    rows=json.loads((ROOT/'outputs/tmr_fd1_fd2_20261110/cohort.json').read_text())
    rng=np.random.default_rng(20261113);order=rng.permutation(len(rows));seen=set();chosen=[]
    for i in order:
        x=rows[i]
        if x['row']['frames']<65 or not x['segments']:continue
        group=x['row']['source_group']
        if group in seen:continue
        seen.add(group);segment=max(x['segments'],key=lambda s:s['stop']-s['start'])
        chosen.append(dict(id=x['row']['id'],source_group=group,text=segment['text'],row=x['row']))
        if len(chosen)==count:break
    assert len(chosen)==count
    path.write_text(json.dumps(chosen,indent=2));return chosen


@torch.inference_mode()
def evaluate(a):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'DONE').exists():raise RuntimeError('Preserve completed experiment')
    rows=json.loads(Path(a.cohort).read_text())[a.start:a.start+a.batch]
    b=len(rows);n=b*4;seconds=a.seconds;steps=round(seconds*50)
    assert steps%10==0
    planner=Planner(a.checkpoint)
    model_sha=sha(a.checkpoint);policy_sha=sha(POLICY)
    # Library supplies initialization scaffolding only. No reference goal enters actor.
    lib=MotionLibrary('/data/langlang/dataset/supermimic_latent/rot69_filter129491_v1/reference/val','cuda',clip_ids=[0])
    env=TrackingSimEnv(lib,EnvCfg(num_envs=n,domain_rand=False,obs_noise=False,reset_noise=False,nconmax=256,njmax=2048,compile=False),TaskCfg(),'cuda')
    env.eval_mode=True;env.reset()
    ck=torch.load(POLICY,map_location='cpu',weights_only=False,mmap=True)
    assert ck['it']==120000 and ck['latent_identity']['checkpoint_sha256']==VAE_SHA
    policy=Policy(930,33).cuda().eval();policy.load_state_dict(ck['policy']);policy.requires_grad_(False);del ck
    initial=np.stack([np.load(Path(planner.config['data_root'])/'motions'/f"{r['id']}.npy")[0] for r in rows])
    initial=np.tile(initial,(4,1));texts=[r['text'] for r in rows]*4
    rotation=np.stack((initial[:,3:6],initial[:,6:9],np.cross(initial[:,3:6],initial[:,6:9])),axis=-1)
    quaternion=Rotation.from_matrix(rotation).as_quat()[:,[3,0,1,2]]
    ids=torch.arange(n,device='cuda');tensor=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.float32)
    env.write_state(ids,tensor(initial[:,:3]),tensor(quaternion),tensor(initial[:,9:]),torch.zeros(n,3,device='cuda'),torch.zeros(n,3,device='cuda'),torch.zeros(n,29,device='cuda'))
    env.sim.forward();state=env.read_state();env.prev_action.zero_()
    obs=env.task.obs_clean(state,env.prev_action,env.enc_bias)
    env.obs_hist=obs[:,None].expand(-1,env.tcfg.history,-1).clone()
    closed=torch.arange(n,device='cuda')>=2*b
    planner.start(texts,initial,a.seed*100000+a.start,groups=4,tokens=steps//10+1)
    events=[force_events(a.seed*100000+a.start+i,seconds,a.force) for i in range(b)]
    force_schedule=torch.zeros(steps,n,env.sim.mj_model.nbody,3,device='cuda')
    for i,schedule in enumerate(events):
        for event in schedule:
            body=env._find_body(event['body']);t=event['step']
            for group in (1,3):force_schedule[t:t+event['steps'],group*b+i,body]=tensor(event['force'])
    first_push=[ev[0]['step'] if ev else steps for ev in events]
    positions=[];commands=[];actions=[];fall_step=torch.full((n,),steps+1,device='cuda',dtype=torch.long)
    torso=env.task.kin.body_index(['torso_link'])[0]
    began=time.time();positions.append(native_state(state).cpu().numpy())
    force_integrals=torch.zeros(n,device='cuda')
    for token in range(steps//10):
        z=planner.next();commands.append(z)
        for local in range(10):
            t=token*10+local
            phase=(local*20//50%4)/4
            condition=torch.cat((z,torch.full((n,1),phase,device='cuda')),1)
            action=policy(env.obs_hist.flatten(1),condition)
            # Keep the learned tracker active after every failure; never reset.
            # Low height is recorded for display only and never gates control.
            assert torch.isfinite(action).all()
            env.sim.data.ctrl[:]=(env.action_scale*action+env.q0)[:,env.act_to_joint]
            force=env.sim.data.xfrc_applied;force.zero_();force[:,:,:3]=force_schedule[t]
            force_integrals+=force_schedule[t].norm(dim=-1).sum(-1)*.02
            for _ in range(env.decimation):env.sim.step()
            force.zero_()
            # Fork matched clean/push trajectories only at the intervention.
            # MuJoCo parallel contact reduction otherwise produces tiny twin
            # differences that a feedback planner amplifies before any push.
            for i,first in enumerate(first_push):
                if t < first:
                    for group in (0,2):
                        src=group*b+i;dst=(group+1)*b+i
                        for field in ('qpos','qvel','qacc_warmstart'):
                            if hasattr(env.sim.data,field):
                                value=getattr(env.sim.data,field);value[dst]=value[src]
            state=env.read_state()
            assert all(torch.isfinite(v).all() for v in state.values()),f'nonfinite physics at{t}'
            body=env.task.body_kin(state)[0]
            fallen=(state['pos'][:,2]<=.30)|(body[:,torso,2]<=.30)
            fall_step=torch.where(fallen & (fall_step==steps+1),t+1,fall_step)
            obs=env.task.obs_clean(state,action,env.enc_bias)
            env.obs_hist=torch.cat((env.obs_hist[:,1:],obs[:,None]),1);env.prev_action=action
            positions.append(native_state(state).cpu().numpy());actions.append(action.cpu().numpy())
        past=resample(np.stack(positions,1))
        planner.feedback(past,torch.stack(commands,1),closed)
        if token%10==0 or token==steps//10-1:
            status=dict(token=token+1,tokens=steps//10,seconds=time.time()-began,fallen=int((fall_step<=steps).sum()),batch=b)
            (out/'status.json').write_text(json.dumps(status));print(json.dumps(status),flush=True)
    # One extra command supplies the last decoder frames; it is never executed.
    decode_latents=torch.stack(commands+[planner.next()],1)
    generated=decode_native(decode_motion(planner.vae,decode_latents),tensor(initial[:,:3])).cpu().numpy()
    native50=np.stack(positions,1);native20=resample(native50)
    latent=torch.stack(commands,1).cpu().numpy()
    history=np.array(planner.history_updates)
    assert np.max(history[:,:2*b])==0
    assert (env.sim.data.xfrc_applied==0).all()
    records=[]
    names=['open_clean','open_push','closed_clean','closed_push']
    for group,name in enumerate(names):
        for i,row in enumerate(rows):
            j=group*b+i;file=f'{name}_{i:03d}.npz'
            np.savez_compressed(out/file,generated20=generated[j],native50=native50[j],native20=native20[j],latent=latent[j],actions=np.stack(actions,1)[j],history_delta=history[:,j])
            records.append(dict(id=row['id'],text=row['text'],seed=a.seed,mode=name,trajectory=file,
                fell=bool(fall_step[j]<=steps),survival_s=min(float(fall_step[j]),steps)*.02,
                force_impulse_Ns=float(force_integrals[j]),events=events[i] if group%2 else [],
                feedback_rms_mean=float(history[:,j].mean())))
    result=dict(checkpoint=str(Path(a.checkpoint).resolve()),checkpoint_sha256=model_sha,epoch=planner.epoch,
        tracker=str(POLICY),tracker_sha256=policy_sha,tracker_iteration=120000,vae_sha256=VAE_SHA,
        training_history_noise_std=planner.config.get('history_noise_std',0),rollout_depth=planner.config.get('rollout_depth',1),
        cohort_sha256=sha(a.cohort),arguments=vars(a),records=records,wall_seconds=time.time()-began,
        protocol=dict(horizon_s=seconds,control_hz=50,physics_hz=200,native_hz=20,latent_hz=5,
            force_N=a.force,force_duration_s=.1,force_direction='uniform horizontal',force_body='randomly one of pelvis/torso',
            initial_state='same heldout initial pose, zero velocity; single encoded startup token',
            feedback='causal actual native20 ->rot69 ->VAE, replace strictly completed prefix; latest token delay0.2s',
            future='native triangular sampler retains partial future window; no oracle future',
            termination='none; first pelvis/torso height<=0.30m recorded only; learned tracker ALWAYS active; no resets',
            timing='synchronous paused simulation during planning; not wallclock realtime',
            paired_fork='push-world state synchronized to clean until first scheduled kick; independent thereafter',
            history_context_tokens=40,precision='bf16 planner; fp32 VAE and policy'))
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));(out/'DONE').write_text('complete\n')
    print('DONE',out,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--cohort',required=True)
    p.add_argument('--output',required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--batch',type=int,default=8)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--seconds',type=float,default=32.);p.add_argument('--force',type=float,default=100.)
    evaluate(p.parse_args())

if __name__=='__main__':main()
