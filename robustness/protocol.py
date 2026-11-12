"""Explicit protocol choices; no hidden perturbations or future-state feedback."""
import numpy as np

PAPER = 'https://arxiv.org/html/2606.30362v2'


def force_events(seed, seconds=32., magnitude=100.):
    """Paper magnitude/duration; our declared uniform horizontal directions/timing.

    Independently alternate random body choice per event. Magnitude is TOTAL force
    on ONE selected body, not 100N on both. First kick occurs after 2s warmup.
    """
    rng = np.random.default_rng(seed)
    events = []
    time = rng.uniform(2., 3.)
    while time + .1 < seconds:
        angle = rng.uniform(0., 2 * np.pi)
        events.append(dict(step=int(round(time * 50)), steps=5,
                           body=['pelvis', 'torso_link'][int(rng.integers(2))],
                           force=[float(magnitude*np.cos(angle)), float(magnitude*np.sin(angle)), 0.]))
        time += rng.uniform(3., 5.)
    return events


def native_to_rot69(native):
    """Exact existing feature-bank conversion, using only supplied past frames."""
    from g1_io import model_features_to_feature_bank, G1_BANK_LAYOUT
    fields = ['joint_angles','joint_vel','root_roll_pitch_rot6d',
              'root_yaw_vel','root_xy_vel_body','root_height']
    indices = [i for name in fields for i in range(*G1_BANK_LAYOUT[name])]
    bank, anchor = model_features_to_feature_bank(native)
    return np.concatenate((bank[:, indices], anchor[:, 3:4]), -1).astype('f4')


def sampled_past_indices(control_step):
    """20Hz samples available at current 50Hz time; no future state allowed.

    Returns fractional 50Hz indices. Interpolate between recorded past states,
    rather than alternately pretending 40ms and60ms samples are50ms apart.
    """
    last = control_step * 20 // 50
    return np.arange(last + 1) * 2.5
