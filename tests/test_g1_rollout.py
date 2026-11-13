"""Verify true contiguous feedback, detach, true targets and flow sign."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
import numpy as np
from g1_fd2.rollout import rollout_training
from models.diffusion_forcing_wan import DiffForcingWanModel
from test_g1_fd2 import text_module


class RolloutTests(unittest.TestCase):
    def test_gaussian_corrupts_history_but_not_future_input_or_target(self):
        model=DiffForcingWanModel(input_dim=4,hidden_dim=64,ffn_dim=128,freq_dim=16,num_heads=4,num_layers=2,
            attn_type='partial',prediction_type='vel',text_module=text_module(),
            schedule_config=dict(noise_type='linear',chunk_size=5,steps=10,random_epsilon=0.,sigma_type='zero',train_n_windows=8))
        target=torch.randn(1,20,4);original=target.clone();inputs=[];losses=[]
        def capture(xs,*args,**kwargs):
            inputs.append(xs[0].detach().clone())
            return [torch.zeros_like(xs[0],requires_grad=True)]
        for std in [0.,.1]:
            torch.manual_seed(91)
            np.random.seed(91)
            with patch.object(model.model,'forward',side_effect=capture):
                result=model(dict(feature=target,feature_length=torch.tensor([20]),text=[['walk']],text_end=[[20]],
                    rollout_starts=[4],rollout_history=torch.full_like(target,2.),history_probability=1.,history_noise_std=std))
                losses.append(result['total'].detach())
        self.assertFalse(torch.equal(inputs[0][:,:4],inputs[1][:,:4]))
        torch.testing.assert_close(inputs[0][:,4:],inputs[1][:,4:])
        torch.testing.assert_close(losses[0],losses[1])
        torch.testing.assert_close(target,original)

    def test_combined_noise_is_delegated_without_accumulating_in_prefix(self):
        target=torch.zeros(1,15,4);calls=[]
        marker=torch.tensor(2.,requires_grad=True)
        def forward(data):
            k=len(calls);calls.append(data)
            self.assertEqual(data['history_probability'],1.)
            self.assertEqual(data['history_noise_std'],.1)
            torch.testing.assert_close(data['feature'],target)
            self.assertFalse(data['rollout_history'].requires_grad)
            return dict(sample_losses=marker[None]**2,predictions=[marker.expand(5,4)*(k+1)],history_selected_fraction=torch.tensor(1.))
        result=rollout_training(SimpleNamespace(time_scheduler=SimpleNamespace(chunk_size=5)),
            dict(feature=target,feature_length=torch.tensor([15]),rollout_depth=3,history_probability=1.,history_noise_std=.1),forward)
        torch.testing.assert_close(calls[2]['rollout_history'][0,:5],torch.full((5,4),2.))
        torch.testing.assert_close(calls[2]['rollout_history'][0,5:10],torch.full((5,4),4.))
        self.assertEqual(float(result['history_noise_selected_fraction']),1.)
        self.assertTrue((target==0).all())
        result['total'].backward();self.assertAlmostEqual(float(marker.grad),4.)

    def test_contiguous_sticky_detached_feedback_and_unchanged_targets(self):
        target=torch.zeros(1,15,4)
        calls=[]
        marker=torch.tensor(2.,requires_grad=True)
        def forward(data):
            k=len(calls);calls.append(data)
            self.assertTrue(torch.equal(data['feature'],target))
            self.assertFalse(data['rollout_history'].requires_grad)
            self.assertEqual(data['rollout_starts'],[k*5])
            return dict(sample_losses=marker[None]**2,predictions=[marker.expand(5,4)*(k+1)])
        batch=dict(feature=target,feature_length=torch.tensor([15]),rollout_depth=3,history_probability=.5)
        # Enter on first boundary, fail next draw; must remain on generated history.
        with patch('torch.rand',side_effect=[torch.tensor([0.]),torch.tensor([.2]),torch.tensor([.9])]):
            result=rollout_training(SimpleNamespace(time_scheduler=SimpleNamespace(chunk_size=5)),batch,forward)
        torch.testing.assert_close(calls[1]['rollout_history'][0,:5],torch.full((5,4),2.))
        torch.testing.assert_close(calls[2]['rollout_history'][0,:5],torch.full((5,4),2.))
        torch.testing.assert_close(calls[2]['rollout_history'][0,5:10],torch.full((5,4),4.))
        self.assertTrue((target==0).all())
        self.assertEqual(float(result['history_selected_fraction']),1.)
        result['total'].backward();self.assertAlmostEqual(float(marker.grad),4.)

    def test_teacher_forcing_and_short_tail(self):
        target=torch.zeros(1,11,4);calls=[]
        def forward(data):
            self.assertTrue(torch.equal(data['rollout_history'],target))
            start=data['rollout_starts'][0];calls.append(start)
            return dict(sample_losses=torch.ones(1),predictions=[torch.ones(min(5,11-start),4)])
        result=rollout_training(SimpleNamespace(time_scheduler=SimpleNamespace(chunk_size=5)),
            dict(feature=target,feature_length=torch.tensor([11]),rollout_depth=3,history_probability=0.),forward)
        self.assertEqual(calls,[0,5,10]);self.assertEqual(float(result['total']),1.)
        self.assertEqual(float(result['history_selected_fraction']),0.)

    def test_linear_flow_reconstruction_and_history_does_not_change_target(self):
        model=DiffForcingWanModel(input_dim=4,hidden_dim=64,ffn_dim=128,freq_dim=16,num_heads=4,num_layers=2,
            attn_type='partial',prediction_type='vel',text_module=text_module(),
            schedule_config=dict(noise_type='linear',chunk_size=5,steps=10,random_epsilon=0.,sigma_type='zero',train_n_windows=8))
        model.mean.fill_(2.);model.std.fill_(3.)
        target=torch.randn(1,20,4);normalized=(target-2)/3
        def exact_velocity(xs,ts,*args,**kwargs):
            x=xs[0];tau=ts[0]/model.time_embedding_scale
            gt=normalized[0,:9].T[:,:,None,None]
            velocity=torch.zeros_like(x)
            velocity[:,4:9]=(gt[:,4:9]-x[:,4:9])/(1-tau[4:9])[None,:,None,None]
            return [velocity.requires_grad_()]
        with patch.object(model.model,'forward',side_effect=exact_velocity):
            terms=model(dict(feature=target,feature_length=torch.tensor([20]),text=[['walk']],text_end=[[20]],
                rollout_starts=[4],rollout_history=torch.full_like(target,99),return_predictions=True,
                history_probability=1.,history_noise_std=.1))
        torch.testing.assert_close(terms['predictions'][0],target[0,4:9],atol=1e-6,rtol=1e-6)
        self.assertFalse(terms['predictions'][0].requires_grad)
        self.assertLess(float(terms['total']),1e-10)


if __name__=='__main__':unittest.main()
