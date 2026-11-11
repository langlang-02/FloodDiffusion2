"""Pinned Motius evaluator for matched FD1/FD2 segmented generation on G1."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ.setdefault('OMP_NUM_THREADS', '2')
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/tmr_fd1_fd2_20261110'
sys.path[:0] = [str(OUT/'deps'), str(OUT/'Motius'), str(ROOT.parent/'momask-codes/dataset/bones-seed_prepare')]
torch.set_num_threads(2)
from g1_io import rotation_6d_to_matrix, G1_FEATURE_COLUMNS
from motius.motion.representation.g1 import encode_g1_qpos, decode_g1_to_qpos
from motius.motion.representation.gentrack_sonic import _resample_qpos, TARGET_G1_DOF_NAMES
from motius.evaluation import TMRG1Evaluator
from motius.evaluation.metrics import aggregate_t2m_metrics


def convert(native):
    """Restore matrices, interpolate rotations with SLERP, then use upstream encoding."""
    assert [n.removesuffix('_dof') for n in G1_FEATURE_COLUMNS[6:]] == TARGET_G1_DOF_NAMES
    native = np.asarray(native)
    assert native.ndim == 2 and native.shape[1] == 38 and np.isfinite(native).all()
    matrix = rotation_6d_to_matrix(native[:, 3:9])
    quat = Rotation.from_matrix(matrix).as_quat()[:, [3, 0, 1, 2]]
    qpos = np.concatenate((native[:, :3], quat, native[:, 9:]), axis=-1)
    resampled = _resample_qpos(qpos, 20., 30.)
    encoded = encode_g1_qpos(resampled)
    assert np.isfinite(encoded).all()
    return encoded


def validate_adapter():
    # Known 1m/s trajectory: encoder uses displacement per frame, not m/s.
    n = np.zeros((41, 38));n[:, 0] = np.arange(41)/20;n[:, 2] = .75
    n[:, 3:9] = [1,0,0,0,1,0]
    x = convert(n)
    np.testing.assert_allclose(x[1:,0], 1/30, atol=1e-6)
    np.testing.assert_allclose(x[:,3:9], np.tile([1,0,0,1,0,0], (len(x),1)), atol=1e-6)
    recovered = decode_g1_to_qpos(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(recovered[-1,:3], [2,0,.75], atol=1e-5)
    # Rigid placement/heading must not change evaluation features.
    r = Rotation.from_euler('z', 73, degrees=True).as_matrix()
    moved = n.copy();moved[:,:3] = n[:,:3] @ r.T + [7,-4,0]
    moved[:,3:9] = np.concatenate((r[:,0],r[:,1]))
    np.testing.assert_allclose(convert(moved),x,atol=2e-6)
    return dict(joint_order='29 joint names matched exactly', fps='20 to 30 via upstream resampler',
                checks=['known 1m/s yields 1/30m displacement','rotation-column ordering','2m displacement roundtrip','translation/yaw invariance'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['calibrate','score'],required=True);a=p.parse_args()
    print('Imports completed; adapter checks',validate_adapter(),flush=True)
    (OUT/'adapter_verification.json').write_text(json.dumps(validate_adapter(),indent=2))
    cohort=json.loads((OUT/'cohort.json').read_text())
    captions=[s['text'] for ex in cohort for s in ex['segments']]
    groups=[' '.join(t.lower().split()) for t in captions]
    evaluator=TMRG1Evaluator.from_pretrained(OUT/'evaluator',device='cuda:0',batch_size=64,local_files_only=True)
    assert evaluator.device.type=='cuda'
    print('Loaded pinned evaluator on physical GPU0',flush=True)
    def embeddings(kind):
        dest=OUT/f'{kind}_embeddings.npy'
        if dest.exists():return np.load(dest)
        motions=[]
        for ex in cohort:
            path=(ROOT.parent/'FloodDiffusion/outputs/bones_g1_native38/motions' if kind=='gt' else OUT/kind)/(ex['row']['id']+'.npy')
            native=np.load(path)
            assert len(native)==ex['row']['frames']
            for seg in ex['segments']:motions.append(convert(native[seg['start']:seg['stop']]))
        emb=evaluator.encode_motions(motions)
        assert emb.shape==(len(captions),256) and np.isfinite(emb).all()
        np.save(dest,emb);print('Encoded',kind,len(emb),flush=True);return emb
    textpath=OUT/'text_embeddings.npy'
    if textpath.exists():texts=np.load(textpath)
    else:
        texts=evaluator.encode_texts(captions);np.save(textpath,texts)
    gt=embeddings('gt')
    def metrics(pred,groups_arg=None):
        return aggregate_t2m_metrics(texts,gt,pred,n_repeats=5,chunk=32,seed=20261110,positive_group_ids=groups_arg)
    if a.phase=='calibrate':
        real=metrics(gt)
        shuffled=metrics(gt[np.random.default_rng(971).permutation(len(gt))])
        result=dict(real_motion=real,shuffled_motion=shuffled,segments=len(captions),unique_captions=len(set(groups)))
        (OUT/'calibration.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
        if real['r_precision'][0] <= shuffled['r_precision'][0]+.05:
            raise RuntimeError('GT retrieval does not pass mismatched-text calibration')
        return
    result=dict(protocol=dict(windows=len(cohort),segments=len(captions),sample_selection_seed=20261110,
        generator_seeds=1,retrieval_shuffles=5,candidate_group_size=32,min_segment_seconds=1,
        segment_boundaries='decoder mapping token0 frame0, token j frames4j-3..4j; gaps excluded',
        source_fps=20,evaluator_fps=30,fid='per-sample L2-normalized embeddings',
        source_overlap_with_evaluator_training='not established; evaluator HYMotion-G1, evaluation BONES-SEED; provenance audit still needed'),
        gt=metrics(gt))
    for kind in ['fd1','fd2']:
        emb=embeddings(kind)
        result[kind]=dict(paired=metrics(emb),same_caption_multi_positive=metrics(emb,groups),
                          checkpoint=json.loads((OUT/f'{kind}_manifest.json').read_text()))
    (OUT/'results.json').write_text(json.dumps(result,indent=2))
    for k in ['gt','fd1','fd2']:print(k,json.dumps(result[k] if k=='gt' else result[k]['paired']),flush=True)


if __name__=='__main__':main()
