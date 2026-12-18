"""Regression tests against the recorded field inputs. No ROS or hardware required."""
import json
from pathlib import Path

import numpy as np
import pytest

from robot.adapter import Arm, read_yaml
from robot.runner import single_lag_target
from robot.single_runtime import SinglePolicy
from scripts.p5_compare import sessions

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('relative', ['runs/field_1218/P5/policy.zip',
                                     'runs/five_v2/P3/policy.zip',
                                     'runs/five_v2/P2/policy.zip'])
def test_field_first_steps_and_failed_grip_observations(relative):
    import torch
    torch.set_num_threads(1)
    path = ROOT / relative
    cases = dict(sessions(ROOT / 'records'))
    if not path.is_file() or 'single_real_P5_20261218_001507' not in cases:
        pytest.skip('requires field model and 12/18 trial archive')
    arm = Arm(read_yaml(ROOT / 'config.yaml'))
    candidate = SinglePolicy(arm, path)
    report = 'comparison.json' if relative.startswith('runs/field_1218/') else 'alternatives.json'
    digest = json.loads((ROOT / 'runs/field_1218' / report).read_text(encoding='utf-8'))[relative]['sha256']
    assert digest == candidate.metadata['model_sha256']
    for name in ('single_real_P5_20261217_235408', 'single_real_P5_20261217_235612',
                 'single_real_P5_20261218_000000', 'single_real_P5_20261218_001507'):
        rows = cases[name]
        row = rows[0]
        q, fk = np.array(row['q']), np.array(row['fk'])
        cube = dict(x_m=row['cube_xy'][0], y_m=row['cube_xy'][1], yaw_rad=row['cube_yaw_rad'],
                    bottom_z_m=arm.surface)
        candidate.reset(q, fk, cube)
        sample = {}
        request, action = candidate.command(q, fk, cube, True, row['cube_age_s'], sample)
        actual, lag = single_lag_target(arm, request, fk, q, None, np.zeros(3))
        assert actual == request and not lag.any() and action[4] > 0
        assert np.max(abs(np.array(sample['ik_solution']) - q[:5])) <= candidate.max_joint_step
        close = next((r for r in rows if r['action'][4] < 0), None)
        if close:
            # One frozen observation, not a claim about a new rollout.
            predicted, _ = candidate.model.predict(np.asarray(close['observation'], np.float32), deterministic=True)
            assert predicted[4] > 0
