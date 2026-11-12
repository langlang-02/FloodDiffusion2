"""Check the exact tracker runtime and real force channel before full evaluation."""
import json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
TRACKER=ROOT.parent/'supermimic-cvae-rot69-filter129491/code'
sys.path.insert(0,str(TRACKER))
sys.path.append('/data/langlang/envs/gentrack-momask/lib/python3.11/site-packages')
from supermimic.motion_lib import MotionLibrary
from supermimic.sim_env import TrackingSimEnv,EnvCfg
from supermimic.task import TaskCfg
from supermimic.networks import Policy


def main():
    torch.set_num_threads(2)
    out=ROOT/'outputs/tracker_robustness_20261113/smoke';out.mkdir(parents=True,exist_ok=True)
    data=Path('/data/langlang/dataset/supermimic_latent/rot69_filter129491_v1/reference/val')
    lib=MotionLibrary(str(data),'cuda',clip_ids=[0])
    env=TrackingSimEnv(lib,EnvCfg(num_envs=2,domain_rand=False,obs_noise=False,reset_noise=False,nconmax=256,njmax=2048,compile=False),TaskCfg(),'cuda')
    env.eval_mode=True;env.reset();ids=torch.arange(2,device='cuda');env.reset_envs(ids,frames=lib.starts[0].expand(2));env._finish_resets(ids,force=True)
    path='/data/langlang/runs/supermimic-rot69-filter129491-cold-20261102/rot69_filter129491_full_cold160k_env4096_seed0/ckpt_0120000.pt'
    ck=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    pol=Policy(930,33).cuda().eval();pol.load_state_dict(ck['policy'],strict=True)
    assert ck['latent_identity']['checkpoint_sha256']=='b7e8c893b0c9d1000fffc921a9b3d77a6bcfb72fdf350c753532a2977689cd49'
    assert hasattr(env.sim.data,'xfrc_applied')
    before=env.read_state();force=env.sim.data.xfrc_applied
    print('FORCE_SHAPE',tuple(force.shape),flush=True)
    # Identical PD target in twin worlds; only world1 receives100N for0.1s.
    env.sim.data.ctrl[:]=before['q'][:,env.act_to_joint]
    for t in range(20):
        force.zero_();force[1,env.torso_body,0]=100.
        env.sim.step()
    force.zero_();after=env.read_state()
    delta=(after['v'][1]-after['v'][0]).cpu().numpy()
    assert np.isfinite(delta).all() and np.linalg.norm(delta)>.01,delta
    result=dict(checkpoint=path,iteration=ck.get('it'),force_N=100,duration_s=.1,
                delta_velocity_m_s=delta.tolist(),force_cleared=bool((force==0).all()),
                simulator_dt=.005,physical_device=0,policy_loaded=True,
                note='force-channel smoke only; not a policy robustness result')
    (out/'physics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
