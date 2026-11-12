"""Use the original tracker runtime, with generator dependencies appended."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TRACKER=ROOT.parent/'supermimic-cvae-rot69-filter129491/code'
POLICY=Path('/data/langlang/runs/supermimic-rot69-filter129491-cold-20261102/rot69_filter129491_full_cold160k_env4096_seed0/ckpt_0120000.pt')
VAE_SHA='b7e8c893b0c9d1000fffc921a9b3d77a6bcfb72fdf350c753532a2977689cd49'
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(TRACKER))
sys.path.insert(0,str(ROOT.parent/'momask-codes/dataset/bones-seed_prepare'))
sys.path.extend(['/data/langlang/envs/gentrack-momask/lib/python3.11/site-packages','/data/cgy/envs/clot_cai_vla/lib/python3.11/site-packages'])
