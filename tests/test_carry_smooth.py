"""Offline regressions for the carry experiment. No ROS or hardware."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from stable_baselines3 import SAC

from experiments.carry_smooth.audit import change
from experiments.carry_smooth.compare import compare, rank, read_run, summarize
from experiments.carry_smooth.rollout import (
    BASE_HASH, CALIBRATIONS, PARENT, cases, check_calibration, excess, sha, transport,
)
from experiments.carry_smooth.train import smooth_labels
from robot.adapter import load_policy, policy_config, read_yaml


RESULTS = Path('experiments/carry_smooth/results')
BUNDLE = Path('policies/carry_smooth')


def test_excess_and_transport():
    assert excess([2, 3, 3, 4]) == 0
    assert excess([2, 5, 3, 7]) == 4
    xyz = np.zeros((11, 3))
    xyz[:, 0] = np.arange(11) / 10
    closed = np.ones(11, bool)
    held = closed.copy()
    assert transport(xyz, closed, held, [1, 0]) == slice(2, 9)
    assert transport(xyz, closed, ~held, [1, 0]) is None
    assert transport(xyz, closed, held, [.01, 0]) is None
    closed[6] = False
    assert transport(xyz, closed, held, [1, 0]) is None


def test_training_labels_only_change_z_inside_window():
    inputs = np.zeros((20, 5), dtype=np.float32)
    inputs[9, 2] = 1.
    labels, mask = smooth_labels(inputs, [5, 12])
    assert 0 < labels[9, 2] < inputs[9, 2]
    np.testing.assert_array_equal(mask.nonzero()[0], np.arange(5, 12))
    np.testing.assert_array_equal(labels[mask == 0], inputs[mask == 0])
    np.testing.assert_array_equal(np.delete(labels, 2, 1), np.delete(inputs, 2, 1))
    blank, empty = smooth_labels(inputs, None)
    np.testing.assert_array_equal(blank, inputs)
    assert not np.any(empty)
    with pytest.raises(ValueError):
        smooth_labels(inputs, [-1, 5])


def test_unpaired_or_missing_data(tmp_path):
    (tmp_path / 'model.json').write_text(json.dumps(dict(split='dev', seeds=1)))
    (tmp_path / 'results.jsonl').write_text(json.dumps(next(cases('dev', 1))))
    with pytest.raises(ValueError, match='incomplete'):
        read_run(tmp_path)
    good = dict(success=True, window=[5, 12], grasp=True, closes=1)
    other = dict(good, success=False)
    summary = summarize([(good, other)])
    assert summary['lost'] == 1 and summary['paired'] == 0 and summary['z_mm'] is None


def test_published_comparisons_match_logs_and_bundle():
    dev, test = [compare(RESULTS / split) for split in ('dev', 'test')]
    selected = min(dev['results'], key=lambda k: rank(dev['results'][k]))
    assert selected == 'full' and list(test['results']) == [selected]
    dev['selected'] = selected
    for report in (dev, test):
        assert report == json.loads((RESULTS / (report['split'] + '_summary.json')).read_text())
        assert report['results'][selected]['sha256'] == sha(BUNDLE / 'fine9/policy_final.zip')
    assert sum(test['results'][selected][k]['n'] for k in ('normal', 'delay')) == 80


def test_saved_height_traces_match_measured_pairs():
    path = RESULTS / 'audit/windows.jsonl'
    traces = [json.loads(line) for line in path.read_text().splitlines()]
    parent, candidate = [read_run(RESULTS / 'test' / name)[1]
                         for name in (PARENT.parent.name, 'full')]
    pairs = [(a, b) for a, b in zip(parent, candidate, strict=True)
             if a['success'] and b['success'] and a['window'] and b['window']]
    assert len(traces) == len(pairs) == 38
    for r, (a, b) in zip(traces, pairs, strict=True):
        assert (r['profile'], r['seed']) == (a['profile'], a['seed'])
        assert excess(r['parent_mm']) == pytest.approx(a['z_mm'])
        assert excess(r['candidate_mm']) == pytest.approx(b['z_mm'])
        assert change(r) < 0
    assert sum(not (r['parent_missing'] or r['candidate_missing']) for r in traces) == 37


def test_packaged_model_and_four_existing_calibrations():
    meta = json.loads((BUNDLE / 'training.json').read_text())
    assert meta['parent'] == sha(PARENT) == BASE_HASH
    assert meta['offline_sac_updates'] == 0 and not meta['physical_validation']
    assert meta['calibrations'] == list(CALIBRATIONS[1:])
    check_calibration(PARENT.with_name('config_resolved.yaml'))
    for name in meta['calibrations']:
        folder = BUNDLE / name
        for file in ('config.yaml', 'config_resolved.yaml'):
            base = Path('policies/final') / name / file
            check_calibration(base)
            assert base.read_text(encoding='utf-8') == (folder / file).read_text(encoding='utf-8')
        path = folder / 'policy_final.zip'
        assert sha(path) == meta['sha256']
        cfg = folder / 'config.yaml'
        assert callable(load_policy(path, cfg, policy_config(read_yaml(cfg), cfg, path)))


def test_only_z_output_row_changed():
    def actor(path):
        model = SAC.load(path, device='cpu', buffer_size=1, n_envs=1)
        assert model.observation_space.shape == (34,) and model.action_space.shape == (5,)
        return model.actor.state_dict()

    old, new = actor(PARENT), actor(BUNDLE / 'fine9/policy_final.zip')
    assert old.keys() == new.keys()
    for key in old:
        if key in {'mu.weight', 'mu.bias'}:
            assert not torch.equal(old[key][2], new[key][2])
            rows = [0, 1, 3, 4]
            assert torch.equal(old[key][rows], new[key][rows])
        else:
            assert torch.equal(old[key], new[key])
