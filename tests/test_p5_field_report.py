"""Synthetic logs for the offline P5 report. No ROS or model files needed."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from scripts.p5_field_report import intervals, main, trial_report


def sample(i, x, grip):
    return dict(event='policy_sample', step_index=i, sample_monotonic_s=10 + .05 * i,
                elapsed_s=2 + .05 * i, centre=[x, .004, .04], cube_xy=[.303, 0],
                action=[0, 0, .7, 0, grip], cube_visible=i != 2, q=[0] * 5 + [.57],
                target={'gripper_rad': .25})


class FieldReportTests(unittest.TestCase):
    def test_detects_plan_layout_without_dry_runs(self):
        from scripts.p5_field_report import field_report
        with tempfile.TemporaryDirectory() as folder:
            for name in ('D-P5-r01', 'dry/D-P5-r01', 'D-P1-r01'):
                path = Path(folder) / name / 'control.jsonl'
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(dict(sample(0, .30, 1), run_id='a')), encoding='utf-8')
            result = field_report(Path(folder))
            self.assertEqual(result['files'], 1)
            self.assertEqual(result['trials'][0]['record'], 'D-P5-r01')

    def test_publish_cadence_excludes_preparation_and_repeated_steps(self):
        rows = [dict(event='published', monotonic_s=1)]
        rows += [dict(event='step', monotonic_s=t) for t in (2, 2.05, 2.10)]
        rows += [dict(event='published', step_index=i, monotonic_s=t)
                 for i, t in [(0, 2.01), (0, 2.05), (1, 2.09), (2, 2.13)]]
        r = trial_report('trial', 'a', rows)
        self.assertEqual((r['policy_publishes'], r['published_steps'], r['duplicate_publishes']), (4, 3, 1))
        self.assertEqual(r['step_finish_intervals']['p95_ms'], 50)
        self.assertEqual(r['first_publish_intervals']['p95_ms'], 78)
        self.assertEqual(intervals([1, 1.04])['p95_ms'], 40)
        with self.assertRaises(ValueError):
            intervals([2, 1])

    def test_first_negative_is_not_zero_or_measured_gripper_angle(self):
        rows = [sample(0, .3, 0), sample(1, .3, -.2), sample(2, .304, -1)]
        r = trial_report('trial', 'a', rows)
        self.assertEqual(r['visible_samples'], 2)
        self.assertEqual(r['unpublished_samples'], 3)
        self.assertEqual(r['centre_motion'], dict(intervals=2, zero_displacements=1, median_mm=2))
        self.assertEqual(r['motion_to_first_negative']['median_mm'], 0)
        self.assertEqual(r['motion_after_first_negative']['median_mm'], 4)
        grip = r['first_negative_grip']
        self.assertEqual(grip['step_index'], 1)
        self.assertEqual(grip['from_first_sample_s'], .05)
        self.assertEqual(grip['xy_gap_mm'], 5)
        self.assertEqual(grip['centre_mm'][2], 40)
        self.assertEqual((grip['measured_gripper_rad'], grip['commanded_gripper_rad']), (.57, .25))

    def test_cli_keeps_rejections_and_separates_restarts(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, rows in [('single_real_P5_1', [dict(event='monitor')]),
                               ('single_real_P5_2', [dict(event='finished', run_id='a', reason='IK'),
                                                     dict(sample(0, .3, 1), run_id='b'),
                                                     dict(sample(0, .31, -1), run_id='c')]),
                               ('single_dry_3', [dict(event='monitor')])]:
                path = Path(folder) / name / 'control.jsonl'
                path.parent.mkdir()
                path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
            with redirect_stdout(io.StringIO()) as out:
                main(['--records', folder])
        report = json.loads(out.getvalue())
        self.assertEqual((report['files'], report['policy_runs']), (2, 2))
        rejected, stopped, first, second = report['trials']
        self.assertIsNone(rejected['run_id'])
        self.assertEqual(stopped['finish_reason'], 'IK')
        self.assertIsNone(first['first_negative_grip'])
        self.assertIsNone(first['step_finish_intervals']['p95_ms'])
        self.assertEqual(second['first_negative_grip']['step_index'], 0)
        self.assertIsNone(second['centre_motion']['median_mm'])
