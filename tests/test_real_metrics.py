"""Regression checks against the delivered logs. No ROS, policy weights or robot needed."""
import importlib
import json
from pathlib import Path

import pytest

from experiments.sac56 import real_metrics as metrics


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'records' / 'final'
CLI = ['--records', str(ARCHIVE), '--config', str(ROOT / 'config.yaml')]


def test_no_files_on_import_or_default_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    importlib.reload(metrics)
    metrics.main(CLI)
    assert capsys.readouterr().out == (ARCHIVE / 'grip-roll.txt').read_text(encoding='utf-8')
    assert not list(tmp_path.iterdir())


def test_reproduces_all_six_trials_and_refuses_overwrite(tmp_path, capsys):
    out = tmp_path / 'comparison'
    metrics.main([*CLI, '--out', str(out), '--transport'])
    assert (out / 'trial-comparison.csv').read_bytes() == (ARCHIVE / 'trial-comparison.csv').read_bytes()
    assert (out / 'grip-roll.txt').read_text(encoding='utf-8') == (ARCHIVE / 'grip-roll.txt').read_text(encoding='utf-8')
    transport = (out / 'transport.json').read_text(encoding='utf-8')
    assert capsys.readouterr().out == transport
    data = json.loads(transport)
    assert list(data['trials']) == ['aim10', 'left5', 'left7', 'fine9']
    assert (data['closed_repeats'], data['closed_publications']) == (92, 457)
    assert data['median_z_period_s'] == pytest.approx(.52, abs=.005)
    assert data['median_z_change_mm'] == pytest.approx(12.2, abs=.05)
    trials = list(data['trials'].values())
    assert [len(row['z_turns_s_mm']) for row in trials] == [6, 5, 5, 6]
    assert [row['fk_samples'] for row in trials] == [2, 1, 2, 2]
    for row in trials:
        assert row['median_repeat_interval_s'] == pytest.approx(.2, abs=.001)
        assert row['step_interval_s'] == pytest.approx(.05, abs=.01)
        assert row['publish_interval_s'] == pytest.approx(.04, abs=.01)
    (out / 'grip-roll.txt').write_text('do not overwrite', encoding='utf-8')
    with pytest.raises(SystemExit):
        metrics.main([*CLI, '--out', str(out)])
    assert (out / 'grip-roll.txt').read_text(encoding='utf-8') == 'do not overwrite'


def publication(t, x, z, opened=False):
    return dict(event='published', monotonic_s=t, frame_xyz=[x, 0, z], pitch=.56, roll=0,
                opened=opened, gripper_rad=.63 if opened else .2)


def test_transport_deduplicates_plateaus_and_excludes_return_path():
    points = [(.319, .085), (.32, .05), (.34, .06), (.34, .06),
              (.36, .05), (.38, .06), (.39, .05), (.391, .07), (.38, .06)]
    closed = [publication(1 + .05*i, x, z) for i, (x, z) in enumerate(points)]
    data = metrics.transport_metrics(closed, [], 1.)
    assert data['closed_repeats'] == 1
    assert data['window_s'] == pytest.approx([.05, .3])
    assert data['z_turns_s_mm'][0] == pytest.approx([.10, 60])
    assert data['z_changes_mm'] == pytest.approx([10, 10])
    assert data['z_periods_s'] == pytest.approx([.15])
    assert data['fk_samples'] == 0 and data['step_interval_s'] is None


def test_idle_incomplete_regrip_and_multiple_starts():
    assert metrics.analyze_trial('idle', [{'event': 'monitor'}], {}) == ([], [], None)
    assert metrics.transport_report({})['median_z_period_s'] is None
    events = [dict(event='started', monotonic_s=1), dict(event='policy_started', monotonic_s=2),
              publication(2, .3, .05, True), publication(3, .32, .05)]
    assert metrics.analyze_trial('incomplete', events, {})[2] is None
    events += [publication(4, .39, .05, True), publication(5, .34, .05),
               publication(6, .39, .05, True), dict(event='finished', monotonic_s=7, success=True)]
    _, lines, transport = metrics.analyze_trial('regrip', events, {})
    assert transport is None and len(lines) == 4
    with pytest.raises(ValueError, match='single start'):
        metrics.analyze_trial('ambiguous', events * 2, {})
