"""Rebuild the final GA3B SAC actor from servo_c and the archived demonstrations."""
import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from stable_baselines3 import SAC

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent / "policies/ga3b/policy_final.zip"
BASE_SHA = "df819aedbf8ad22893461ea7209a064ba561c35ea384d2d994bdaf84dba8d21e"
SAMPLES_SHA = "2ced5cab63259a0bf08ad348cb52f6a863e044e849a49326ee52060c2b14005b"
FINAL_SHA = "0b60d2044c1dd6eabddc085ceffa31072119f08dc65d1610df34e61584287713"


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected input file: {path}")
    return io.BytesIO(data)


def trajectories(archive, group, count):
    names = sorted(n for n in archive.namelist() if n.startswith(group + "/") and n.endswith(".npz"))
    if len(names) != count:
        raise ValueError(f"Expected {count} {group} trajectories, found {len(names)}")
    for name in names:
        with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as trial:
            yield trial


def with_bias(features):
    return torch.cat((features.double(), torch.ones(len(features), 1)), dim=1)


def smooth(action, sigma):
    kernel = np.exp(-0.5 * (np.arange(-12, 13) / sigma) ** 2)
    return np.convolve(np.pad(action, 12, mode="edge"), kernel / kernel.sum(), mode="valid")


def fit_height(actor, archive):
    """Reproduce fitb.py (ra5 and ra1) and avg.py (rb3) from the training archive."""
    rows = []
    for trial in trajectories(archive, "refine", 328):
        z = trial["z"]
        ticks = np.arange(len(z))
        close, release = int(trial["close"]), int(trial["release"])
        part = np.where(ticks < close, 0, np.where(ticks < release, 1, 2))
        edge = np.minimum(abs(ticks - close), abs(ticks - release))
        action = trial["act"][:, 2]
        rows.append((trial["obs"], part, z, edge, smooth(action, 3.5), smooth(action, 2.5)))

    obs, part, z, edge, target5, target1 = map(np.concatenate, zip(*rows))
    x = with_bias(actor.latent_pi(torch.from_numpy(obs)))
    prior = torch.cat((actor.mu.weight[2], actor.mu.bias[2:3])).double()
    baseline = x @ prior
    print(f"XY5Z   {len(rows)} trials, {len(obs)} frames")

    def fit(target, height, keep, penalty, phase_weights, retreat_mix):
        # Training supervision fades around each grasp and release.
        top = torch.from_numpy(np.clip((z - height) / 8, 0, 1))
        weight = top * torch.from_numpy(np.take(phase_weights, part))
        weight *= torch.from_numpy(np.clip((edge - 3) / 5, 0, 1))
        goal = torch.atanh(torch.from_numpy(target).clamp(-0.985, 0.985))
        retreat = torch.from_numpy((part == 2) & (z > 45.0))
        cap = torch.from_numpy(np.clip((61 - z) / 15, 0, 1) * 0.60)
        goal[retreat] = (torch.atanh(cap[retreat]) * retreat_mix
                         + (1 - retreat_mix) * goal[retreat])
        regularizer = top + (1 - top) * keep
        gram = x.T @ (x * regularizer[:, None]) + penalty * torch.eye(len(prior))
        update = torch.linalg.solve(gram, x.T @ ((goal - baseline) * weight))
        return (prior + update).float()

    ra5 = fit(target5, 44, 0.22, 4, (0.44, 0.79, 0.75), 0.5)
    ra1 = fit(target1, 42, 0.12, 2, (0.65, 1.0, 1.0), 0.6)
    actor.mu.weight[2].zero_()
    actor.mu.bias[2].zero_()
    for values, scale in ((ra5, 0.5), (ra1, 0.35), (prior.float(), 0.15)):
        actor.mu.weight[2].add_(values[:-1], alpha=scale)
        actor.mu.bias[2].add_(values[-1], alpha=scale)


def fit_grasp(actor, archive):
    """Reproduce the ga3 output layer from probe/learng.py."""
    rows = []
    for trial in trajectories(archive, "clean", 141):
        obs = trial["obs"]
        weight = (np.arange(len(obs)) < int(trial["close"])).astype(float)
        weight *= 0.35 if trial["early"] else 1.0
        rows.append((obs, trial["teacher"], weight))

    obs, teacher, weight = map(np.concatenate, zip(*rows))
    print(f"GA3    {len(rows)} trials, {len(obs)} frames")
    x = actor.latent_pi(torch.from_numpy(obs))
    y = actor.latent_pi(torch.from_numpy(teacher))
    residual = (actor.mu(y) - actor.mu(x)).double()
    x = with_bias(x)
    update = torch.linalg.solve(x.T @ x + 4 * torch.eye(x.shape[1]),
                                x.T @ (residual * torch.from_numpy(weight)[:, None]))
    update *= torch.tensor([0.8, 1.0, 0.4, 0.6, 0.6])
    actor.mu.weight.add_(update[:-1].T.float())
    actor.mu.bias.add_(update[-1].float())


@torch.no_grad()
def reproduce(reference, output):
    torch.set_num_threads(1)
    model = SAC.load(checked(HERE / "servo_c.zip", BASE_SHA), device="cpu")
    model.actor.eval()
    with ZipFile(checked(HERE / "samples.zip", SAMPLES_SHA)) as archive:
        fit_height(model.actor, archive)
        fit_grasp(model.actor, archive)

    # Load the field model only after fitting, strictly for verification.
    expected = SAC.load(checked(reference, FINAL_SHA), device="cpu").actor.state_dict()
    actual = model.actor.state_dict()
    if expected.keys() != actual.keys():
        raise ValueError("Actor parameter names differ")
    errors = {}
    for name, target in expected.items():
        torch.testing.assert_close(actual[name], target, rtol=0, atol=1e-6, msg=name)
        errors[name] = (actual[name] - target).abs().max().item()
    print(f"GA3B   {len(errors)} actor tensors, max absolute error {max(errors.values()):.9g}")
    if output is not None:
        with output.open("xb") as stream:
            model.save(stream, exclude=["demos"])
        print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=FINAL)
    parser.add_argument("--output", type=Path, help="Optional new .zip file for the rebuilt policy")
    args = parser.parse_args()
    reproduce(args.reference, args.output)
