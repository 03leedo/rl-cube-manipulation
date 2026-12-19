"""Test both vision models on a blank frame, offline, with CPU inference."""
import os
import sys

import numpy as np
import yaml

from perception.calibration import ROOT, load_calibration
from perception.cube_net import CubeNet


def main():
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['YOLO_OFFLINE'] = 'true'
    sys.path.insert(0, str(ROOT / 'vision/week07_vision_control'))
    from week07_vision_control.vision_common import load_config, load_model, predict

    cfg = yaml.safe_load((ROOT / 'config.yaml').read_text(encoding='utf-8'))
    vision = cfg['vision']
    matrix = load_calibration(vision['calibration_path'])
    net = CubeNet(ROOT / vision['pose_model_path'], matrix, cfg['task']['cube_size_m'])
    frame = np.zeros((480, 640, 3), np.uint8)
    assert net(frame, [300, 220, 340, 260]) is None
    print('CubeNet and calibration loaded, blank crop rejected', flush=True)
    course = load_config(ROOT / vision['detector_config'])
    course.data['inference']['device'] = 'cpu'
    model = load_model(ROOT / vision['model_path'], course)
    assert predict(model, frame, course).get(vision['target_class']) is None
    print('YOLO loaded, blank image rejected')


if __name__ == '__main__':
    main()
