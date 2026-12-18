"""Package only the development winner with each existing field calibration."""
import argparse
import json
from pathlib import Path
import shutil

from robot.adapter import load_policy, policy_config, read_yaml
from experiments.carry_smooth.compare import compare, rank
from experiments.carry_smooth.rollout import BASE_HASH, CALIBRATIONS, PARENT, check_calibration, sha


def package(work, dest):
    dev, final = compare(work / 'dev'), compare(work / 'test')
    if dev['split'] != 'dev' or final['split'] != 'test':
        raise ValueError('Mismatched validation splits')
    selected = min(dev['results'], key=lambda key: rank(dev['results'][key]))
    if list(final['results']) != [selected]:
        raise ValueError('The held-out check must use the development winner')
    src = work / 'models' / selected
    meta = json.loads((src / 'training.json').read_text())
    binary = src / 'policy_final.zip'
    digest = sha(binary)
    if (meta['parent'] != BASE_HASH or meta['sha256'] != digest
            or any(report['results'][selected]['sha256'] != digest for report in (dev, final))):
        raise ValueError('Different weights from evaluation')
    check_calibration(PARENT.with_name('config_resolved.yaml'))
    for name in CALIBRATIONS[1:]:
        base = Path('policies/final') / name
        if sha(base / binary.name) != BASE_HASH:
            raise ValueError(f'Unexpected parent in {base}')
        for file in ('config.yaml', 'config_resolved.yaml'):
            check_calibration(base / file)
    dest.mkdir(parents=True, exist_ok=False)
    for name in CALIBRATIONS[1:]:
        base = Path('policies/final') / name
        folder = dest / name
        folder.mkdir()
        for file in ('config.yaml', 'config_resolved.yaml'):
            shutil.copyfile(base / file, folder / file)
        model = folder / binary.name
        shutil.copyfile(binary, model)
        config = folder / 'config.yaml'
        load_policy(model, config, policy_config(read_yaml(config), config, model))
    meta.update(selected=selected, physical_validation=False, calibrations=list(CALIBRATIONS[1:]))
    (dest / 'training.json').write_text(json.dumps(meta, indent=2) + '\n')
    print('Offline adapter check passed', selected, digest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=Path('runs/carry'))
    parser.add_argument('--dest', type=Path, default=Path('policies/carry_smooth'))
    args = parser.parse_args()
    package(args.work, args.dest)
