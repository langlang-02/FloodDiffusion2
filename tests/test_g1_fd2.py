"""FD2 segment alignment, masking and frozen-VAE migration regression checks."""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g1_fd2.data import align_events, validate_events
from g1_fd2.model import ClipTextModule
from models.diffusion_forcing_wan import DiffForcingWanModel
from models.tools.wan_model import WanModel


class DummyEncoder:
    def __init__(self):
        self.model = torch.nn.Identity()

    def __call__(self, texts, device):
        return [torch.full((2 + len(t) % 3, 16), float(len(t)), device=device) for t in texts]


def text_module():
    module = ClipTextModule.__new__(ClipTextModule)
    torch.nn.Module.__init__(module)
    module.len, module.dim, module.cross_rope = 77, 16, False
    module.cross_attn_norm = True
    module.drop_out, module.cache_encoded = 0., True
    module.input_keys = {'text': 'text', 'text_end': 'text_end'}
    module.text_cache, module.text_encoder = {}, DummyEncoder()
    return module


class G1FD2Tests(unittest.TestCase):
    def test_history_noise_changes_only_condition_and_preserves_targets(self):
        from g1_fd2.history import replacement_probability
        self.assertEqual(replacement_probability(5,5,75,.8),0)
        self.assertAlmostEqual(replacement_probability(42.5,5,75,.8),.4)
        self.assertAlmostEqual(replacement_probability(100,5,75,.8),.8)
        adapter = DiffForcingWanModel(input_dim=4, hidden_dim=64, ffn_dim=128,
            freq_dim=16, num_heads=4, num_layers=2, attn_type='partial',
            prediction_type='vel', text_module=text_module(),
            schedule_config=dict(noise_type='linear',chunk_size=5,steps=10,
                                 random_epsilon=0.,sigma_type='zero',train_n_windows=3))
        # Zero velocity predictions make loss depend only on true targets.
        captured=[]
        def zero_forward(xs, *args, **kwargs):
            captured.append([v.detach().clone() for v in xs])
            return [torch.zeros_like(v,requires_grad=True) for v in xs]
        from unittest.mock import patch
        feature=torch.randn(1,30,4)
        original=feature.clone()
        batch=dict(feature=feature,feature_length=torch.tensor([30]),text=[['walk']],text_end=[[30]],history_noise_std=.1)
        with patch.object(adapter.model,'forward',side_effect=zero_forward):
            torch.manual_seed(7);np.random.seed(7)
            baseline=adapter(dict(batch,history_probability=0.))
            torch.manual_seed(7);np.random.seed(7)
            corrupted=adapter(dict(batch,history_probability=1.))
        torch.testing.assert_close(feature,original)
        torch.testing.assert_close(baseline['total'],corrupted['total'],rtol=0,atol=0)
        self.assertEqual(float(corrupted['history_selected_fraction']),1.)
        self.assertGreater(float((captured[0][0]-captured[1][0]).abs().max()),0.)
        # All changed tokens precede the first noisy window in the packed stream.
        changed=(captured[0][0]-captured[1][0]).abs().sum((0,2,3))>0
        last=int(changed.nonzero()[-1])
        self.assertTrue(changed[:last+1].all())
        self.assertFalse(changed[last+1:].any())

    def test_alignment_offsets_gaps_mirror_and_tail(self):
        events = validate_events([
            dict(start_time=2.2, end_time=2.6, description='walk'),
            dict(start_time=2.6, end_time=3., description='wave left'),
        ])
        actual = align_events(dict(frames=17, start_frame=40), events)
        self.assertEqual(actual['text'], ['', 'walk', 'wave left'])
        self.assertEqual(actual['token_text_end'], [1, 3, 5])
        tail = align_events(dict(frames=6, start_frame=0), [(.25, .3, 'last')])
        self.assertEqual(tail['token_text_end'], [2, 3])
        self.assertEqual(tail['text'], ['', 'last'])
        with self.assertRaises(ValueError):
            validate_events([dict(start_time=0, end_time=2, description='a'),
                             dict(start_time=1, end_time=3, description='b')])

    def test_segment_mask_uses_exact_tokens_and_no_padding(self):
        module = text_module()
        batch = dict(text=[['walk', 'wave'], ['']], text_end=[[3, 6], [4]])
        context, metadata = module.get_context(batch, [6, 4], torch.device('cpu'), torch.float32)
        mask = metadata['cross_attn_mask'][0]
        first = 2 + len('walk') % 3
        self.assertTrue(mask[:3, :first].all())
        self.assertFalse(mask[:3, first:].any())
        self.assertFalse(mask[3:, :first].any())
        self.assertTrue(mask[3:, first:].all())
        self.assertTrue(metadata['cross_attn_mask'][1].all())
        module.drop_out = 1.
        _, null = module.get_context(batch, [6, 4], torch.device('cpu'), torch.float32, training=True)
        self.assertTrue(all(m.all() for m in null['cross_attn_mask']))
        self.assertTrue(all('walk' not in t and 'wave' not in t for t in null['full_text']))

    def test_history_and_other_windows_are_independent(self):
        torch.manual_seed(4)
        adapter = DiffForcingWanModel(input_dim=4, hidden_dim=64, ffn_dim=128,
                                     freq_dim=16, num_heads=4, num_layers=2,
                                     attn_type='partial', text_module=text_module())
        net = adapter.model.eval()
        with torch.no_grad():
            net.head.head.weight.normal_(std=.02)
        # Shared clean0:4, duplicated windows corresponding to frames2:4 and4:6.
        windows = [(2, 4), (4, 6)]
        mask = adapter._build_multi_window_attn_mask(4, windows, 0, 'cpu')
        rope = adapter._build_multi_window_rope_ids(4, windows, 0, 'cpu')
        x = torch.randn(4, 8, 1, 1)
        times = [torch.tensor([1., 1., 1., 1., .3, .2, .4, .2])]
        ctx = [torch.randn(3, 16)]
        def run(value):
            with torch.no_grad():
                return net([value], times, ctx, 8, attn_mask=[mask], rope_ids=[rope])[0]
        before = run(x)
        changed = x.clone()
        changed[:, 4:6] += 7
        after = run(changed)
        torch.testing.assert_close(before[:, :4], after[:, :4], rtol=0, atol=0)
        torch.testing.assert_close(before[:, 6:], after[:, 6:], rtol=0, atol=0)
        self.assertGreater(float((before[:, 4:6] - after[:, 4:6]).abs().max()), 1e-4)
        # Checkpointed and ordinary training must produce the same gradients.
        net.train()
        other = copy.deepcopy(net)
        other.gradient_checkpointing = True
        for model in (net, other):
            model([x], times, ctx, 8, attn_mask=[mask], rope_ids=[rope])[0].square().sum().backward()
        for p, q in zip(net.parameters(), other.parameters()):
            torch.testing.assert_close(p.grad, q.grad)


if __name__ == '__main__':
    unittest.main()
