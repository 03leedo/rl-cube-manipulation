"""Offline-only evidence checks with synthetic sensor records. No ROS or hardware."""
import csv
import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from stable_baselines3 import SAC

from learning import single, single_merge
from learning.env import load_config, save_resolved
from learning.single_env import SinglePolicyEnv
from robot.adapter import Arm, forward_matrix
from robot.runner import single_lag_target
from robot.single import validate_manifest
from robot.single_runtime import SinglePolicy
from scripts.lab_five import REVIEWS, SEGMENTS, clean_event, write_csv


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    torch.set_num_threads(1)
    root = tmp_path_factory.mktemp("merge-models")
    cfg = load_config()
    cfg["task"].update(time_limit_s=0.15, hold_time_s=0.05)
    config = save_resolved(cfg, root)
    env = SinglePolicyEnv(config=cfg)
    try:
        for i, arch in enumerate(([16, 16], [32, 32, 16]), 1):
            student = SAC("MlpPolicy", env, policy_kwargs={"net_arch": arch},
                          seed=i, buffer_size=16, device="cpu")
            with torch.no_grad():
                student.actor.mu.weight.zero_()
                student.actor.mu.bias.fill_(i * 0.1)
            path = root / f"P{i}" / "policy.zip"
            path.parent.mkdir()
            single._save(student, path, cfg, kind="test")
    finally:
        env.close()
    return root, config, cfg


@pytest.fixture
def log(models, tmp_path, request):
    root, config, cfg = models
    source = SinglePolicy(Arm(cfg), root / "P2" / "policy.zip")
    run_id = "a" * 32
    q = np.array([0., -.85, 1.35, .06, 1.51, .63])
    compensated = getattr(request, "param", None) == "compensated"
    if compensated:
        q[3] += .02
    previous_fk, lag = None, np.zeros(3)
    fk = forward_matrix(q[:5])[:3, 3]
    cube = dict(x_m=.30, y_m=-.04, yaw_rad=.73)
    source.reset(q, fk, cube)
    events = [dict(event="started", run_id=run_id, real=True, mode="policy",
                   single_policy=True, **source.metadata)]
    for i in range(5):
        # Deliberately give the PC and Jetson unrelated timestamp epochs.
        keys = dict(run_id=run_id, step_index=i)
        obs = {}
        target, action = source.command(q, fk, cube, i != 1, .01, obs)
        if compensated:
            obs["policy_target"] = asdict(target)
            target, lag = single_lag_target(source.arm, target, fk, q, previous_fk, lag)
            previous_fk = fk
        events += [
            dict(event="policy_sample", **keys, **source.metadata, **obs, real=True,
                 q=q.tolist(), fk=fk.tolist(), fk_stamp_ns=100+i, action=action.tolist(),
                 cube_xy=[.30, -.04], cube_yaw_rad=.73, cube_visible=i != 1,
                 cube_age_s=.01, target=asdict(target)),
            dict(event="step", **keys, action=action.tolist()),
            dict(event="published", **keys, stamp_ns=10**15+i, fk_stamp_ns=100+i, **asdict(target)),
            dict(event="ik_feedback", run_id=run_id, stamp_ns=10**15+i, ok=True, fk_stamp_ns=100+i),
        ]
    events.append(dict(event="finished", run_id=run_id, reason="operator_stop", success=False))
    trial = "A-P2-r01"
    path = tmp_path / trial / "control.jsonl"
    path.parent.mkdir()
    segments = tmp_path / "segments.csv"

    def save(*spans, real_bundle=False):
        records = json.loads(json.dumps(events))
        if real_bundle:
            records = [clean_event(e, "P2") for e in records]
        path.write_text("".join(json.dumps(e) + "\n" for e in records), encoding="utf-8")
        write_csv(segments, SEGMENTS, [
            dict(policy="P2", trial_id=trial, run_index=1, run_id=run_id, skill=skill,
                 start_step=start, end_step=end, control_jsonl=f"{trial}/control.jsonl",
                 model_sha256=source.metadata["model_sha256"]) for skill, start, end in spans])

    return SimpleNamespace(save=save, events=events, root=root, cfg=cfg, config=config,
                           segments=segments, data=lambda: single_merge._dataset(segments, root, cfg))


@pytest.mark.parametrize("log", ["compensated"], indirect=True)
def test_compensated_targets_are_replayed_from_unselected_history(log):
    sample = log.events[9]
    assert sample["pitch_sag_rad"] > 0 and sample["target"] != sample["policy_target"]
    log.save(("approach", 2, 3), real_bundle=True)
    assert log.data()[0].shape == (2, 27)


@pytest.mark.parametrize("log", ["compensated"], indirect=True)
@pytest.mark.parametrize("bad", ["sag", "fraction", "ik", "policy", "published", "mixed", "legacy"])
def test_rejects_inconsistent_compensated_records(log, bad):
    sample, publication = log.events[9], log.events[11]
    if bad == "sag":
        sample["pitch_sag_rad"] += .01
    elif bad == "fraction":
        sample["step_fraction"] = .15
    elif bad == "ik":
        sample["ik_solution"][1] += .01
    elif bad == "policy":
        sample["policy_target"]["pitch"] += .01
    elif bad == "published":
        # Even editing both records consistently must fail the independent replay.
        sample["target"]["frame_xyz"] = (.31, .04, .02)
        publication.update(sample["target"])
    elif bad == "mixed":
        del sample["policy_target"]
    elif bad == "legacy":
        # Early field logs saved pre-compensation targets but sent different coordinates.
        for row in log.events:
            if row["event"] == "policy_sample":
                row["target"] = row.pop("policy_target")
    log.save(("approach", 2, 3))
    with pytest.raises(ValueError):
        log.data()


def test_legacy_full_step_without_compensation_still_validates(log):
    for row in log.events:
        if row["event"] == "policy_sample":
            assert row.pop("step_fraction") == 1.
            assert abs(row.pop("pitch_sag_rad")) < 1e-10
    log.save(("approach", 1, 2))
    assert log.data()[0].shape == (2, 27)


def test_reviewed_only_balanced_and_deduplicated_in_bundle(log):
    log.save(("grasp", 1, 1), ("grasp", 1, 1), ("lift", 2, 3), ("lift", 3, 4), real_bundle=True)
    obs, actions, weights, report = log.data()
    assert report["samples_by_skill"] == {"grasp": 1, "lift": 2}
    assert obs.shape == (3, 27) and actions.shape == (3, 5)
    np.testing.assert_allclose(weights, [.5, .25, .25])
    # Step 0 is context only; its action stays in step 1's original observation.
    np.testing.assert_allclose(obs[0, -5:], log.events[1]["action"])
    assert obs[0, 20] == 0


def test_repeated_publication_and_second_run_preserve_reset_and_trial_weights(log):
    # Simulate a second publish on the same control tick, then a completely new run.
    rows = log.events
    rows[5:5] = [dict(rows[3], stamp_ns=10**16), dict(rows[4], stamp_ns=10**16)]
    rows.extend([dict(event, run_id="b" * 32) for event in rows])
    log.save(("approach", 0, 0))
    segments = log.segments
    with segments.open(encoding="utf-8-sig", newline="") as f:
        row = next(csv.DictReader(f))
    write_csv(segments, SEGMENTS, [row, dict(row, run_index=2, run_id="b" * 32, end_step=1)])
    obs, _, weights, report = log.data()
    assert report["unique_samples"] == 3
    np.testing.assert_allclose(weights, [.5, .25, .25])
    np.testing.assert_allclose(obs[:2, -5:], 0)
    assert np.any(obs[2, -5:] != 0)


def test_parent_alone_cannot_teach_a_different_policy(log, tmp_path):
    log.save(("carry", 0, 2))
    out = tmp_path / "same"
    with pytest.raises(ValueError, match="all come from the parent"):
        single_merge.main(["--config", str(log.config), "--segments", str(log.segments),
                           "--models", str(log.root), "--parent", "P2", "--out", str(out)])
    assert not out.exists()


@pytest.mark.parametrize("bad", ["preview", "hash", "nan", "invalid_size", "duplicate",
                                  "reset", "wrong_target", "wrong_run", "stale", "nack",
                                  "missing_pub", "no_review", "last", "conflict"])
def test_rejects_unverified_training_data(log, bad):
    rows = log.events
    spans = [("grasp", 0, 0)]
    if bad == "preview":
        rows[0]["real"] = False
    elif bad == "hash":
        rows[1]["model_sha256"] = "f" * 64
    elif bad == "nan":
        rows[1]["action"][2] = float("nan")
    elif bad == "invalid_size":
        rows[1]["observation"] = [0] * 12
    elif bad == "duplicate":
        rows.insert(2, rows[1])
    elif bad == "reset":
        rows[1]["observation"][-1] = .3
    elif bad == "wrong_target":
        rows[3]["roll"] += .1
    elif bad == "wrong_run":
        rows[4]["run_id"] = "c" * 32
    elif bad == "stale":
        rows[4]["fk_stamp_ns"] = 104
    elif bad == "nack":
        rows[4]["ok"] = False
    elif bad == "missing_pub":
        del rows[3:5]
    elif bad == "no_review":
        spans = [("full", 0, 3)]
        write_csv(log.segments.with_name("reviews.csv"), REVIEWS, [])
    elif bad == "last":
        spans = [("place", 4, 4)]
    elif bad == "conflict":
        spans.append(("place", 0, 0))
    log.save(*spans)
    with pytest.raises(ValueError):
        log.data()


def test_actor_candidate_compares_same_seeds_and_never_replaces_parent(log, tmp_path):
    log.save(("carry", 0, 4))
    parent = log.root / "P1" / "policy.zip"
    original = parent.read_bytes()
    out = tmp_path / "merge"
    args = ["--config", str(log.config), "--segments", str(log.segments), "--models", str(log.root),
            "--parent", "P1", "--out", str(out), "--epochs", "3", "--seeds", "303", "304"]
    report = single_merge.main(args)
    assert report["fit"]["final_mse"] < report["fit"]["initial_mse"]
    assert report["decision"] == "keep_parent"
    assert report["unique_samples"] == 4
    assert original == parent.read_bytes()
    candidate = out / "candidate.zip"
    assert validate_manifest(candidate, log.cfg)["training"]["kind"] == "reviewed_real_bc_candidate"
    for key in ("parent_eval", "candidate_eval"):
        summary = json.loads((out / key / "summary.json").read_text(encoding="utf-8"))
        assert summary["seeds"] == [303, 304] and summary["trials"] == 2
    with pytest.raises(FileExistsError):
        single_merge.main(args)
