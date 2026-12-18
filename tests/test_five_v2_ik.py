"""Offline comparisons use the deployed command/IK code, with no hardware imports."""
import csv
from io import StringIO
from types import SimpleNamespace

import numpy as np
import pytest

from robot import single_runtime
from scripts import five_v2_ik as batch
from scripts.lab_five import PRESETS


def test_locations_are_balanced_around_lab_d():
    assert list(batch.PLACEMENTS) == ['A', 'B', 'C', 'D', 'D1', 'D2', 'D3', 'D4']
    assert all(batch.PLACEMENTS[k] == PRESETS[k] for k in 'ABCD')
    offsets = np.array(list(batch.PLACEMENTS.values())[4:]) - PRESETS['D']
    assert np.all(np.abs(offsets) == 3)
    assert len(set(map(tuple, offsets[:, :2]))) == 4
    np.testing.assert_array_equal(offsets.sum(axis=0), [0, 0, 0])


@pytest.fixture
def fake_checkpoints(monkeypatch):
    loads = []

    def load(path, config, metadata):
        name = path.parent.name
        assert path.name == 'policy.zip'
        loads.append(name)
        metadata.update(model_sha256=name[1] * 64)

        def predict(obs, deterministic):
            assert deterministic and obs.shape == (27,)
            # No action history may leak from a previous pose or placement.
            np.testing.assert_array_equal(obs[-5:], np.zeros(5))
            # P5's archived initial action exceeds the measured-pose joint limit.
            a = [.459, .039, -.910, -.970, 1.] if name == 'P5' else [0., 0., 0., 0., 1.]
            return np.array(a), None

        return SimpleNamespace(predict=predict)

    monkeypatch.setattr(single_runtime, 'load_single_model', load)
    return loads


def test_full_grid_separates_requested_and_applied_joint_steps(fake_checkpoints, tmp_path, capsys):
    output = tmp_path / 'results' / 'checks.csv'
    assert batch.main(['--models', str(tmp_path), '--out', str(output)]) == 0
    assert fake_checkpoints == list(batch.POLICIES)
    with output.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({(r['policy'], r['pose'], r['placement']) for r in rows}) == 80
    assert all(r['model_sha256'] == r['policy'][1] * 64 for r in rows)
    assert all(len([k for k in batch.ACTION_FIELDS if r[k]]) == 5 for r in rows)
    assert all(r['ok'] == '1' and not r['error'] for r in rows)
    assert all(float(r['max_joint_delta_rad']) <= float(r['max_joint_limit_rad']) == .22 for r in rows)
    shortened = [r for r in rows if float(r['step_fraction']) < 1]
    assert len(shortened) == 8
    for r in shortened:
        assert r['policy'] == 'P5' and r['pose'] == 'measured'
        assert float(r['raw_max_joint_delta_rad']) == pytest.approx(.274739, abs=1e-5)
        assert float(r['step_fraction']) == .5
        assert float(r['max_joint_delta_rad']) == pytest.approx(.162303, abs=1e-5)
    for r in rows:
        if float(r['step_fraction']) == 1:
            assert r['max_joint_delta_rad'] == r['raw_max_joint_delta_rad']
    assert '80/80' in capsys.readouterr().out
    original = output.read_bytes()
    with pytest.raises(SystemExit):
        batch.main(['--out', str(output)])
    assert output.read_bytes() == original


def test_pitch_correction_alone_can_reject_a_command(fake_checkpoints, tmp_path):
    # Synthetic near-limit pose. Even a zero XYZ step exceeds 0.22 rad.
    arm = batch.Arm(batch.read_yaml(batch.ROOT / 'config.yaml'))
    policy = batch.SinglePolicy(arm, tmp_path / 'P5' / 'policy.zip')
    q = arm.feedback([.15, -1.6, 1.4, .839, 1.5, .62])
    result = batch.first_command(policy, q, batch.forward_matrix(q[:5])[:3, 3], PRESETS['D'])
    assert not result['ok'] and 'exceeds maximum joint step' in result['error']
    assert result['raw_max_joint_delta_rad'] == pytest.approx(.230569, abs=1e-5)
    assert result['step_fraction'] is None and result['max_joint_delta_rad'] is None


def test_missing_models_do_not_produce_fabricated_values(tmp_path, capsys):
    assert batch.main(['--models', str(tmp_path), '--out', '-']) == 1
    captured = capsys.readouterr()
    rows = list(csv.DictReader(StringIO(captured.out)))
    assert len(rows) == 80 and '0/80' in captured.err
    assert all(row['ok'] == '0' and row['error'].startswith('model:') for row in rows)
    assert all(not row['max_joint_delta_rad'] and not row['model_sha256'] for row in rows)
    assert all(not row['raw_max_joint_delta_rad'] and not row['step_fraction'] for row in rows)
