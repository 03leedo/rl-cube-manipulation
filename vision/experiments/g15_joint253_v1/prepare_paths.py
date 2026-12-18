"""Resolve local paths without changing original samples or model files."""
from pathlib import Path
import yaml
root = Path(__file__).resolve().parents[2]
dataset = root / 'datasets/g15_253'
dest = root / 'runs/retrain253'
if Path.cwd() != root:
    raise SystemExit('Run from vision/')
data = yaml.safe_load((dataset / 'dataset.yaml').read_text())
data['path'] = str(dataset)
cfg = yaml.safe_load(Path(__file__).with_name('vision.yaml').read_text())
cfg['paths'].update(runs=str(dest), model=str(dest / 'candidate/vision_pose_best.pt'))
dest.mkdir(parents=True, exist_ok=False)
(dest / 'vision.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
(dataset / 'local.yaml').write_text(yaml.safe_dump(data, sort_keys=False))
