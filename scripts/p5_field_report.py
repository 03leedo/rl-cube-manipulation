"""Offline P5 diagnostics. Run python -m scripts.p5_field_report from the project root.

Lengths are mm in base_link. Timing uses monotonic log timestamps in seconds,
with inter-event gaps in ms. A negative fifth action is a policy output only.
The logs cannot establish physical contact, lift or successful placement.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median, quantiles


def intervals(times):
    """Inclusive percentiles, linearly interpolated between consecutive ranks."""
    gaps = [(b - a) * 1000 for a, b in zip(times, times[1:])]
    if not gaps:
        return dict(count=0, median_ms=None, p95_ms=None)
    if min(gaps) < 0:
        raise ValueError('non-monotonic event times')
    p95 = quantiles(gaps, n=20, method='inclusive')[-1] if len(gaps) > 1 else gaps[0]
    return dict(count=len(gaps), median_ms=round(median(gaps), 3), p95_ms=round(p95, 3))


def motion(samples):
    """Measured centre displacement between consecutive logged policy samples."""
    moves = [1000 * math.dist(a['centre'], b['centre']) for a, b in zip(samples, samples[1:])]
    return dict(intervals=len(moves), zero_displacements=moves.count(0),
                median_mm=round(median(moves), 4) if moves else None)


def grip_event(samples, i):
    row = samples[i]
    xyz, cube = row['centre'], row['cube_xy']
    return dict(step_index=row['step_index'], elapsed_s=round(row['elapsed_s'], 3),
                from_first_sample_s=round(row['sample_monotonic_s'] - samples[0]['sample_monotonic_s'], 3),
                centre_mm=[round(x * 1000, 3) for x in xyz],
                cube_xy_mm=[round(x * 1000, 3) for x in cube], cube_visible=row['cube_visible'],
                xy_gap_mm=round(1000 * math.dist(xyz[:2], cube), 3),
                action_z=round(row['action'][2], 5), grip_action=round(row['action'][4], 5),
                measured_gripper_rad=round(row['q'][5], 5),
                commanded_gripper_rad=round(row['target']['gripper_rad'], 5))


def trial_report(name, run_id, events):
    samples = [r for r in events if r['event'] == 'policy_sample']
    steps = [r['monotonic_s'] for r in events if r['event'] == 'step']
    finish = next((r for r in events if r['event'] == 'finished'), {})
    # Preparation publishes have no step index. Re-sends share an index even
    # when a subsequent policy step happens to emit identical coordinates.
    published = [r for r in events if r['event'] == 'published' and r.get('step_index') is not None]
    first, repeats = {}, []
    for row in published:
        if row['step_index'] in first:
            repeats.append(row['monotonic_s'])
        else:
            first[row['step_index']] = row['monotonic_s']
    i = next((j for j, row in enumerate(samples) if row['action'][4] < 0), None)
    return dict(record=name, run_id=run_id, finish_reason=finish.get('reason'),
                policy_samples=len(samples), visible_samples=sum(r['cube_visible'] for r in samples),
                policy_publishes=len(published), published_steps=len(first),
                duplicate_publishes=len(published) - len(first),
                duplicate_intervals=intervals(repeats),
                unpublished_samples=sum(r['step_index'] not in first for r in samples),
                step_finish_intervals=intervals(steps),
                first_publish_intervals=intervals(list(first.values())),
                centre_motion=motion(samples),
                first_negative_grip=grip_event(samples, i) if i is not None else None,
                motion_to_first_negative=motion(samples[:i+1]) if i is not None else None,
                motion_after_first_negative=motion(samples[i:]) if i is not None else None)


def field_report(records):
    files = sorted(set(records.glob('single_real_P5*/control.jsonl'))
                   | set(records.glob('*-P5-r*/control.jsonl')))
    trials = []
    for path in files:
        runs = {}
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if row.get('run_id') is not None:
                    runs.setdefault(row['run_id'], []).append(row)
        # A rejected start may leave only monitor events without a run ID.
        for run_id, events in (runs or {None: []}).items():
            trials.append(trial_report(path.parent.name, run_id, events))
    return dict(files=len(files), policy_runs=sum(t['policy_samples'] > 0 for t in trials), trials=trials)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, default=Path('records'))
    report = field_report(parser.parse_args(argv).records)
    if not report['files']:
        parser.error('no P5 control.jsonl files under --records')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
