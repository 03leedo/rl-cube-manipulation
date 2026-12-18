"""Offline distillation of reviewed G15 command spans into one SAC actor.

The input is a human-edited selection, never an inferred success signal. No ROS
connection, trajectory splicing or actor parameter averaging is involved.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from learning import single
from learning.env import load_config, save_resolved
from robot.adapter import Arm, Target, forward_matrix
from robot.runner import single_lag_target
from robot.single import (ACTION_SIZE, OBS_SIZE, SingleObserver, SingleSpec, decode_action,
                          validate_manifest)
from robot.single_runtime import solve_single_step


POLICIES = ("P1", "P2", "P3", "P4", "P5")
SKILLS = ("approach", "grasp", "lift", "carry", "place", "retreat", "hold", "full")


@dataclass(frozen=True)
class Trial:
    policy: str
    trial_id: str
    path: Path
    run_index: int
    run_id: str
    sha: str


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _selections(path):
    """One stable trial identity per run. Never follow a CSV path outside the lab."""
    groups, identities = defaultdict(set), {}
    root = path.resolve().parent
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"policy", "trial_id", "control_jsonl", "run_index", "run_id",
                    "model_sha256", "skill", "start_step", "end_step"}
        _require(required <= set(reader.fieldnames or []), "missing columns in segments.csv")
        for row in reader:
            where = f"invalid selection at row {reader.line_num}"
            _require(all(row.get(k) for k in required) and row["policy"] in POLICIES
                     and row["skill"] in SKILLS, where)
            _require(re.fullmatch("[0-9a-f]{32}", row["run_id"]) and
                     re.fullmatch("[0-9a-f]{64}", row["model_sha256"]), where)
            log = Path(row["control_jsonl"])
            _require(not log.is_absolute() and (root / log).resolve().is_relative_to(root),
                     "control_jsonl must be inside the lab directory")
            trial = Trial(row["policy"], row["trial_id"], (root / log).resolve(),
                          int(row["run_index"]), row["run_id"], row["model_sha256"])
            start, end = int(row["start_step"]), int(row["end_step"])
            _require(trial.run_index >= 1 and 0 <= start <= end, where)
            _require(identities.setdefault(trial.run_id, trial) == trial, "conflicting run identity")
            groups[trial].add((start, end, row["skill"]))
    _require(groups, "no reviewed spans in segments.csv")
    # A full-trial label can be revoked in reviews.csv after the span was marked.
    full = {(t.trial_id, str(t.run_index), t.run_id) for t, spans in groups.items()
            if any(skill == "full" for _, _, skill in spans)}
    if full:
        with (root / "reviews.csv").open(encoding="utf-8-sig", newline="") as stream:
            reviewed = {(row["trial_id"], row["run_index"], row["run_id"]): row
                        for row in csv.DictReader(stream)}
        for key in full:
            _require(all(reviewed.get(key, {}).get(k) == "yes" for k in ("pick", "lift", "carry", "place", "hold")),
                     "full requires affirmative trial review")
    return groups


def _run_events(trial):
    started = 0
    events = []
    with trial.path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line)
            _require(isinstance(event, dict), "invalid control record")
            kind = event.get("event")
            if kind == "started":
                started += 1
            if started != trial.run_index:
                _require(event.get("run_id") != trial.run_id, "run_index/run_id mismatch")
                continue
            _require(kind != "corrupt", "corrupt trial")
            if kind not in ("started", "step", "published", "ik_feedback", "policy_sample", "finished", "planned"):
                continue
            if kind == "published" and "step_index" not in event:
                continue  # preparation before policy handoff
            _require(event.get("run_id") == trial.run_id and kind != "planned", "mixed run or preview")
            _require(not events or events[-1]["event"] != "finished", "events after finished")
            events.append(event)
    _require(events and events[0]["event"] == "started" and events[-1]["event"] == "finished",
             "missing completed run")
    header = events[0]
    _require(header.get("mode") == "policy" and header.get("single_policy") is True and
             header.get("real") is True and header.get("model_sha256") == trial.sha,
             "expected matching real single-policy run")
    # The operator, not finished.success, certifies a useful part of the trial.
    return events


def _vector(event, key, size):
    value = event.get(key)
    _require(isinstance(value, list) and len(value) == size and
             all(type(x) in (int, float) and math.isfinite(x) for x in value), f"invalid {key}")
    return np.asarray(value, dtype=float)


def _scalar(event, key):
    value = event.get(key)
    _require(type(value) in (int, float) and math.isfinite(value), f"invalid {key}")
    return value


def _stamp(event, key):
    value = event.get(key)
    _require(type(value) is int and value > 0, f"invalid {key}")
    return value


def _check_target(record, expected):
    _require(isinstance(record, dict)
             and record.get("opened") is expected.opened
             and np.allclose(_vector(record, "frame_xyz", 3), expected.frame_xyz, atol=1e-7, rtol=0)
             and all(math.isclose(_scalar(record, field), getattr(expected, field), abs_tol=1e-7)
                     for field in ("pitch", "roll", "gripper_rad")),
             "target differs from action or calibration")


class _TargetReplay:
    """Reconstruct both targets from measurements, including ticks outside the selected span."""

    def __init__(self, config):
        self.arm = Arm(config)
        self.arm.configure_calibration()
        self.sag = 0.
        self.previous_fk = None
        self.lag = np.zeros(3)
        self.schema = None

    def check(self, event, q, fk, centre, command):
        arm = self.arm
        # Older recordings had only an uncompensated target. Treat that as
        # the actual command, so differing publications still fail the join.
        fields = ("step_fraction", "pitch_sag_rad", "policy_target")
        schema = tuple(k for k in fields if k in event)
        if self.schema is None:
            self.schema = schema
        _require(self.schema == schema and schema == fields[:len(schema)],
                 "inconsistent compensation records")
        if "pitch_sag_rad" in event:
            gain = float(arm.real.get("single_pitch_sag_gain") or 0)
            limit = float(arm.real.get("single_pitch_sag_max_rad") or 0)
            if gain > 0:
                self.sag = float(np.clip(self.sag + gain * (sum(q[1:4]) - arm.pitch), -limit, limit))
            _require(math.isclose(_scalar(event, "pitch_sag_rad"), self.sag, abs_tol=1e-7),
                     "pitch compensation mismatch")
        pitch = arm.pitch - self.sag
        solution, fraction = solve_single_step(arm, q, centre, command, pitch, command.roll,
                                               arm.cfg["model"]["max_joint_delta_rad"])
        recorded = _scalar(event, "step_fraction") if "step_fraction" in event else 1.
        _require(recorded == fraction and
                 np.allclose(solution, _vector(event, "ik_solution", 5), atol=1e-7, rtol=0),
                 "IK solution or step fraction mismatch")
        grip = command.gripper_angle(arm.grip_angle(False), arm.grip_angle(True))
        target = Target(tuple(forward_matrix(solution)[:3, 3]), pitch, command.roll,
                        bool(grip >= arm.open_min), grip)
        if "policy_target" in event:
            _check_target(event["policy_target"], target)
            target, self.lag = single_lag_target(arm, target, fk, q, self.previous_fk, self.lag)
            self.previous_fk = fk
        _check_target(event.get("target"), target)


def _read_sample(event, observer, previous, trial, replay):
    """Recreate the history from reset for validation, including unselected ticks."""
    _require(event.get("real") is True and event.get("model_sha256") == trial.sha,
             "non-real or mismatched sample")
    obs = _vector(event, "observation", OBS_SIZE)
    action = _vector(event, "action", ACTION_SIZE)
    _require(np.max(np.abs(obs)) <= 1 and np.max(np.abs(action)) <= 1, "out-of-range sample")
    q, centre = _vector(event, "q", 6), _vector(event, "centre", 3)
    fk = _vector(event, "fk", 3)
    measured = fk + forward_matrix(q[:5])[:3, :3] @ replay.arm.offset
    _require(np.allclose(measured, centre, atol=1e-7, rtol=0), "grasp-centre calibration mismatch")
    _require(type(event.get("cube_visible")) is bool, "invalid cube visibility")
    expected = observer.observe(q, centre, _vector(event, "cube_xy", 2), _scalar(event, "cube_yaw_rad"),
                                event["cube_visible"], _scalar(event, "cube_age_s"), previous)
    _require(np.allclose(obs, expected, atol=2e-6, rtol=0), "observation history mismatch")
    command = decode_action(action, centre, q[4], observer.spec)
    _require(np.allclose(command.xyz, _vector(event, "desired_centre", 3), atol=1e-7, rtol=0),
             "target differs from action or calibration")
    replay.check(event, q, fk, centre, command)
    return obs, action


def _validated_run(trial, config):
    """Join an inference to publication, accepted IK and a subsequent measured FK.

    stamp_ns ties the PC request and reply together. Only fk_stamp_ns values share
    the Jetson clock and can demonstrate that a new measurement has arrived.
    """
    observer = SingleObserver(SingleSpec.from_config(config, real=True))
    replay = _TargetReplay(config)
    samples, steps, sent, replies = {}, {}, {}, {}
    previous = None
    for order, event in enumerate(_run_events(trial)):
        kind = event["event"]
        if kind in ("started", "finished"):
            continue
        fk = _stamp(event, "fk_stamp_ns") if kind != "step" else None
        if kind == "ik_feedback":
            stamp = _stamp(event, "stamp_ns")
            _require(stamp in sent and stamp not in replies and type(event.get("ok")) is bool,
                     "unmatched or duplicate IK reply")
            replies[stamp] = order, fk, event["ok"]
            continue
        idx = event.get("step_index")
        _require(type(idx) is int and idx >= 0, "invalid step_index")
        if kind == "policy_sample":
            _require(idx == len(samples), "missing or duplicate policy_sample")
            _require(idx == 0 or samples[idx-1][4] <= fk, "out-of-order FK stamp")
            obs, previous = _read_sample(event, observer, previous, trial, replay)
            samples[idx] = (obs, previous, event["target"], order, fk)
        elif kind == "step":
            _require(idx in samples and idx not in steps and
                     np.array_equal(_vector(event, "action", ACTION_SIZE), samples[idx][1]),
                     "step action mismatch")
            steps[idx] = order
        elif kind == "published":
            stamp = _stamp(event, "stamp_ns")
            _require(idx in steps and idx == len(samples) - 1 and stamp not in sent,
                     "publication without a unique current step")
            _require(all(event.get(k) == v for k, v in samples[idx][2].items()), "published target mismatch")
            sent[stamp] = idx, fk
    _require(samples and samples.keys() == steps.keys(), "incomplete step records")
    last_order, last_fk = samples[len(samples) - 1][3:]
    confirmed, rejected = set(), set()
    for stamp, (idx, fk) in sent.items():
        if stamp not in replies:
            continue
        order, ack_fk, ok = replies[stamp]
        if not ok:
            rejected.add(idx)
        elif samples[idx][4] <= fk <= ack_fk < last_fk and order < last_order:
            confirmed.add(idx)
    return samples, confirmed - rejected


def _dataset(csv_path, models, config):
    """Give equal mass to each skill, then each contributing run, then its ticks."""
    sources, policies, pairs, labels, spans = {}, {}, [], [], []
    for trial, selections in _selections(csv_path).items():
        path = models / trial.policy / "policy.zip"
        if trial.policy not in sources:
            sources[trial.policy] = validate_manifest(path, config)["sha256"]
        _require(sources[trial.policy] == trial.sha, "source policy SHA256 mismatch")
        samples, confirmed = _validated_run(trial, config)
        tags = defaultdict(set)
        for start, end, skill in sorted(selections):
            _require(end < len(samples), "span outside recorded run")
            valid = sorted(i for i in confirmed if start <= i <= end)
            _require(valid, f"no confirmed publications for {trial.trial_id} steps {start}-{end}")
            spans.append(dict(policy=trial.policy, run_id=trial.run_id, skill=skill, start=start, end=end,
                              confirmed=len(valid), excluded=end - start + 1 - len(valid), steps=valid))
            for i in valid:
                tags[i].add(skill)
        indices = sorted(tags)
        # Check normalized labels against the actual compatible source, independent of its architecture.
        if trial.policy not in policies:
            policies[trial.policy] = single._load(path, config, "cpu")
        x = np.stack([samples[i][0] for i in indices]).astype(np.float32)
        y = np.stack([samples[i][1] for i in indices]).astype(np.float32)
        predicted = policies[trial.policy].predict(x, deterministic=True)[0]
        _require(np.allclose(predicted, y, atol=3e-5, rtol=0), "source action mismatch")
        for i in indices:
            skills = tags[i] - {"full"} or tags[i]
            _require(len(skills) == 1, "overlapping skills on one step, review the boundaries")
            labels.append((skills.pop(), trial.run_id))
            pairs.append(samples[i][:2])
    sizes = Counter(labels)
    counts = Counter(skill for skill, _ in sizes)
    weights = [1 / (len(counts) * counts[k] * sizes[k, run]) for k, run in labels]
    x, y = zip(*pairs)
    summary = dict(sources=sources, spans=spans, unique_samples=len(labels),
                   samples_by_skill=dict(Counter(k for k, _ in labels)))
    return np.stack(x).astype(np.float32), np.stack(y).astype(np.float32), np.array(weights), summary


def _distill(model, x, y, weights, epochs, lr):
    """Fit the actor only. The initial parent's outputs limit drift on the same observations."""
    actor = model.actor
    obs, labels, weights = [torch.as_tensor(a, dtype=torch.float32) for a in (x, y, weights)]
    optimizer = torch.optim.Adam(actor.parameters(), lr=lr)
    with torch.no_grad():
        base = actor(obs, deterministic=True).detach()
        before = ((base - labels).square().mean(dim=1) * weights).sum().item()
    _require(before > 1e-12, "selected labels already match the parent, keep the existing model")
    for _ in range(epochs):
        prediction = actor(obs, deterministic=True)
        losses = (prediction - labels).square() + 0.5 * (prediction - base).square()
        loss = (losses.mean(dim=1) * weights).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        after = ((actor(obs, deterministic=True) - labels).square().mean(dim=1) * weights).sum().item()
    _require(math.isfinite(after) and after < before, "no reduction in imitation error, keep the parent")
    return dict(initial_mse=before, final_mse=after, epochs=epochs, lr=lr)


def _evaluate(path, dest, seeds, cfg):
    single.evaluate(argparse.Namespace(model=str(path), out=str(dest), device="cpu",
                                       seeds=seeds, video=False), cfg)
    with (dest / "trials.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    _require([int(row["seed"]) for row in rows] == seeds and
             all(row["near_start"] == "False" for row in rows), "incomplete full-start evaluation")
    return dict(success_seeds=[int(row["seed"]) for row in rows if row["success"] == "True"],
                ik_rejects=sum(int(row["ik_reject_count"]) for row in rows))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--segments", type=Path, required=True)
    p.add_argument("--models", type=Path, default=Path("runs/five"))
    p.add_argument("--parent", required=True, choices=POLICIES)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(300, 305)))
    args = p.parse_args(argv)
    _require(args.epochs > 0 and 0 < args.lr < math.inf, "invalid learning rate or epochs")
    _require(min(args.seeds) >= 0 and len(set(args.seeds)) == len(args.seeds), "invalid evaluation seeds")
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    cfg = load_config(args.config)
    parent = args.models / args.parent / "policy.zip"
    sha = validate_manifest(parent, cfg)["sha256"]
    x, y, weights, report = _dataset(args.segments, args.models, cfg)
    _require(set(report["sources"].values()) != {sha},
             "selected samples all come from the parent, keep the existing model")
    student = single._load(parent, cfg, "cpu")
    fit = _distill(student, x, y, weights, args.epochs, args.lr)
    args.out.mkdir(exist_ok=False, parents=True)
    candidate = args.out / "candidate.zip"
    single._save(student, candidate, cfg, kind="reviewed_real_bc_candidate", parent_sha256=sha,
                 samples=len(x), **fit)
    save_resolved(cfg, args.out, dict(parent=args.parent, seeds=args.seeds, **fit))
    original = _evaluate(parent, args.out / "parent_eval", args.seeds, cfg)
    merged = _evaluate(candidate, args.out / "candidate_eval", args.seeds, cfg)
    old, new = set(original["success_seeds"]), set(merged["success_seeds"])
    improved = old < new and merged["ik_rejects"] <= original["ik_rejects"]
    report.update(parent=args.parent, parent_sha256=sha, fit=fit, seeds=args.seeds,
                  parent_eval=original, candidate_eval=merged, lost_seeds=sorted(old - new),
                  gained_seeds=sorted(new - old), decision="review_candidate" if improved else "keep_parent")
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Simulation successes {len(old)} -> {len(new)} of {len(args.seeds)}. {report['decision']}")
    return report


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, csv.Error) as exc:
        raise SystemExit(f"Merge stopped. {exc}") from exc
