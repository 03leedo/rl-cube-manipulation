"""V2 SAC, evaluation and release checks. Offline only."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from learning.env import load_config
from learning.five_v2_data import PROFILES, ALIGNED, lab_config
from learning.five_v2_eval import DEV, TEST, rank
from learning.five_v2_train import transform, fold, unfold, dataset
from learning.single_env import SinglePolicyEnv
from scripts import five_v2_report as report


def test_pitch_feature_does_not_change_actor_input_or_first_layer():
    torch.manual_seed(100)
    x = torch.rand(16,27)*2-1
    mean,matrix = transform(x)
    scaled = (x-mean) @ matrix.T
    torch.testing.assert_close(scaled[:,3], (x-mean)[:,1:4].sum(1)*8)
    first = torch.nn.Linear(27,256)
    original = first(x).detach()
    unfold(first,mean,matrix)
    torch.testing.assert_close(first(scaled),original)
    fold(first,mean,matrix)
    torch.testing.assert_close(first(x),original)


def test_lab_pitch_and_sensor_settings_do_not_leak():
    base = load_config()
    p4,p5 = lab_config('P4'),lab_config('P5')
    assert p4['training']['observation_noise']['cube_xy_std_m'] == .0005
    assert p5['training']['friction_scale_range'] == [.5,1.1]
    env = SinglePolicyEnv(config=p4)
    try:
        obs,_ = env.reset(seed=901)
        np.testing.assert_allclose(env.initial_qpos[:5],ALIGNED)
        assert obs[13] == pytest.approx(1)
        assert env.robot.ik_config.fixed_joint_pitch_rad == base['real']['tool_pitch_rad']
        assert env.robot.ik_config.fixed_joint_pitch_rad != base['model']['ik']['fixed_joint_pitch_rad']
    finally:
        env.close()
    assert load_config()['model'] == base['model']


def test_training_data_validation(tmp_path):
    note = dict(name='P1',pitch=load_config()['real']['tool_pitch_rad'],profile=PROFILES['P1'],
                samples=2,seeds=[12345])
    (tmp_path/'collection.json').write_text(json.dumps(note))
    np.savez(tmp_path/'lab.npz',obs=np.zeros((2,27)),act=np.zeros((2,5)),lengths=[2],seeds=[12345])
    assert dataset(tmp_path,'P1','lab')[0].shape == (2,27)
    with pytest.raises(ValueError):
        dataset(tmp_path,'P4','lab')
    np.savez(tmp_path/'lab.npz',obs=np.zeros((2,27)),act=np.zeros((2,5)),lengths=[2],seeds=[12346])
    with pytest.raises(ValueError):
        dataset(tmp_path,'P1','lab')


def test_selection_and_holdout_are_separate():
    dev = {k for group in DEV.values() for k in group}
    test = {k for group in TEST.values() for k in group}
    assert dev.isdisjoint(test)
    template = dict(scores=dict(start_d=1,pitch=7,pitch_block=4),success=19,placed=20,carried=20,
                    lifted=21,ik_rejects=0,change=.25,D_peak_rad=.15)
    assert rank(template) > rank(dict(template,D_peak_rad=99.,success=25))


def test_release_pairing_and_selected_models():
    base = Path(__file__).resolve().parents[1] / 'runs'
    root = base/'five_v2'
    if not (root/'comparison.csv').exists():
        pytest.skip('requires the complete G15 five-policy v2 release')
    saved = report.rows(root/'comparison.csv')
    hashes = set()
    for name in report.POLICIES:
        folder = root/name
        pairs,stats = report.compare(base/'five'/name,folder)
        assert len(pairs) == 85
        for s in stats:
            r = next(v for v in saved if (v['candidate'],v['scenario']) == (name,s['scenario']))
            assert {k:str(v) for k,v in s.items()} == r
            assert s['v2_success'] - s['v1_success'] == s['gained'] - s['lost']
        hashes.add(report.model(folder)['sha256'])
        rows = report.rows(folder/'after'/'trials.csv')
        with pytest.raises(ValueError):
            report.index(rows + rows,rows[0]['sha256'])
    assert len(hashes)==5
    steps = report.rows(root/'ik_after.csv')
    assert len(steps)==80 and {r['model_sha256'] for r in steps}==hashes
    assert all(r['ok']=='1' for r in steps if r['placement']=='D')
