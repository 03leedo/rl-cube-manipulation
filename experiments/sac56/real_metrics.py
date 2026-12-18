"""Offline SAC56 real-trial reports. Run python -m experiments.sac56.real_metrics --help."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from robot.adapter import bottom_inside, forward_matrix, read_yaml


TRIALS = {
    'initial': 'free56_real_20261218_080648',
    'mix': 'codex_mix_01a28953_rotated',
    'aim10': 'codex_mix_01a28953_aim10',
    'left5': 'codex_mix_01a28953_left5_side',
    'left7': 'codex_mix_01a28953_left7',
    'fine9': 'codex_mix_01a28953_fine9',
}
COLUMNS = ('trial', 't_s', 'roll_deg', 'gripper_rad', 'grasp_x_mm', 'grasp_y_mm', 'grasp_z_mm',
           'occluded', 'last_cam_x_mm', 'last_cam_y_mm', 'last_cam_yaw_deg', 'inside_if_resting')


def monitor_row(trial, event, start, config):
    """Reconstruct the calibrated grasp point from a sparse measured joint sample."""
    samples = event['samples']
    cube = samples['cube']['value']
    q = samples['joints']['value']
    frame = forward_matrix(q[:5])
    tip = frame[:3, 3] + frame[:3, :3] @ np.asarray(config['real']['gripper_frame_to_grasp_center'])
    xy = (cube['x_m'], cube['y_m'])
    return [trial, round(event['monotonic_s'] - start, 2), round(math.degrees(q[4]), 1), round(q[5], 3),
            *np.round(1000 * tip, 1), int(event['cube_occluded']), *np.round(np.asarray(xy) * 1000, 1),
            round(math.degrees(cube['yaw_rad']), 1), int(bottom_inside(xy, cube['yaw_rad'], config['task']))]


def roll_summary(published, start, stop):
    angles = np.degrees([p['roll'] for p in published if start <= p['monotonic_s'] < stop])
    if not angles.size:
        return 'n/a n/a'
    return f'{round(np.ptp(angles), 2)} {round(np.sum(abs(np.diff(angles))), 2)}'


def median_interval(times):
    return median(b - a for a, b in zip(times, times[1:])) if len(times) > 1 else None


def transport_metrics(closed, events, start):
    """Keep separate clocks for repeats over the full grasp and vertical turns in transit."""
    keys = ('frame_xyz', 'pitch', 'roll', 'opened', 'gripper_rad')
    repeats = [b['monotonic_s'] for a, b in zip(closed, closed[1:])
               if all(a[key] == b[key] for key in keys)]
    # On the first forward pass, ignore the later return from beyond 390 mm.
    window = []
    for p in closed:
        x = p['frame_xyz'][0]
        if x > .390:
            break
        if x >= .320:
            window.append(p)
    if not window:
        return None

    lo, hi = window[0]['monotonic_s'], window[-1]['monotonic_s']
    samples = [e for e in events if lo <= e['monotonic_s'] <= hi]
    fk = [e['monotonic_s'] for e in samples if e['event'] == 'monitor' and 'fk' in e['samples']]
    # A plateau counts once, at its first publication. Endpoints are not extrema.
    heights = []
    for p in window:
        z = p['frame_xyz'][2] * 1000
        if not heights or heights[-1][1] != z:
            heights.append((p['monotonic_s'] - start, z))
    turns = [b for a, b, c in zip(heights, heights[1:], heights[2:])
             if (b[1] - a[1]) * (c[1] - b[1]) < 0]
    return dict(closed_publications=len(closed), closed_repeats=len(repeats),
                median_repeat_interval_s=median_interval(repeats),
                window_s=[lo - start, hi - start], fk_samples=len(fk),
                step_interval_s=median_interval([s['monotonic_s'] for s in samples if s['event'] == 'step']),
                publish_interval_s=median_interval([p['monotonic_s'] for p in window]),
                z_turns_s_mm=turns,
                z_changes_mm=[abs(b[1] - a[1]) for a, b in zip(turns, turns[1:])],
                z_periods_s=[b[0] - a[0] for a, b in zip(turns, turns[2:])])


def analyze_trial(name, events, config):
    """One capture per trial. Ignore idle logs, keep regrips only in the legacy report."""
    starts = [e['monotonic_s'] for e in events if e['event'] == 'started']
    if not starts:
        return [], [], None
    if len(starts) != 1:
        raise ValueError(f'{name}: expected a single start per control log')
    start = starts[0]
    rows = [monitor_row(name, e, start, config) for e in events
            if e['event'] == 'monitor' and e['monotonic_s'] >= start]
    policy = next((e['monotonic_s'] for e in events if e['event'] == 'policy_started'), None)
    if policy is None:
        return rows, [], None
    published = [e for e in events if e['event'] == 'published' and e['monotonic_s'] >= policy]
    changes = [b for a, b in zip(published, published[1:]) if b['opened'] != a['opened']]
    swaps = [(round(e['monotonic_s'] - start, 2), e['opened']) for e in changes]
    lines = [f'{name} {swaps}']
    if len(changes) >= 2:
        # Keep the original three reporting windows even when the trial regrips.
        bounds = [policy, changes[0]['monotonic_s'], changes[1]['monotonic_s'], start + 30]
        lines.extend(roll_summary(published, a, b) for a, b in zip(bounds, bounds[1:]))
    if name == 'left5':
        lines.extend(' '.join(map(str, row)) for row in rows)
    success = any(e['event'] == 'finished' and e.get('success') is True for e in events)
    carry = None
    if success and [e['opened'] for e in changes] == [False, True]:
        carry = transport_metrics([p for p in published if not p['opened']], events, start)
    return rows, lines, carry


def transport_report(trials):
    """Pool original intervals, so medians are not medians of trial medians."""
    changes = [v for row in trials.values() for v in row['z_changes_mm']]
    periods = [v for row in trials.values() for v in row['z_periods_s']]
    return dict(signal='published.frame_xyz[2]', wrist_x_mm=[320, 390],
                closed_publications=sum(r['closed_publications'] for r in trials.values()),
                closed_repeats=sum(r['closed_repeats'] for r in trials.values()),
                median_z_change_mm=median(changes) if changes else None,
                median_z_period_s=median(periods) if periods else None, trials=trials)


def load_reports(records, config):
    rows, lines, trials = [], [], {}
    for name, folder in TRIALS.items():
        with (records / folder / 'control.jsonl').open(encoding='utf-8-sig') as stream:
            events = [json.loads(line) for line in stream if line.strip()]
        samples, summary, carry = analyze_trial(name, events, config)
        rows.extend(samples)
        lines.extend(summary)
        if carry:
            trials[name] = carry
    return rows, '\n'.join(lines) + '\n', transport_report(trials)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('config.yaml'))
    parser.add_argument('--records', type=Path, default=Path('records/final'))
    parser.add_argument('--transport', action='store_true', help='print transport JSON instead of grip and roll')
    parser.add_argument('--out', type=Path, help='create a new directory for all three reports')
    args = parser.parse_args(argv)
    try:
        rows, text, metrics = load_reports(args.records, read_yaml(args.config))
        transport = json.dumps(metrics, indent=2, allow_nan=False) + '\n'
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=False)
            with (args.out / 'trial-comparison.csv').open('x', encoding='utf-8-sig', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(COLUMNS)
                writer.writerows(rows)
            for file, contents in [('grip-roll.txt', text), ('transport.json', transport)]:
                with (args.out / file).open('x', encoding='utf-8', newline='\n') as stream:
                    stream.write(contents)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(transport if args.transport else text, end='')


if __name__ == '__main__':
    main()

