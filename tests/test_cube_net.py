"""학습한 큐브 윗면 신경망: 실제 사진에서 위치·각도를 내고, 빈 바닥과 많이 가린 큐브는 거부한다 (12/19)."""
import math

import cv2
import numpy as np
import pytest
import yaml

from perception.calibration import ROOT, load_calibration
from perception.observation import build_cube_packet, estimate_pose

torch = pytest.importorskip('torch')
DATA = ROOT / 'vision/datasets/g15_253'


@pytest.fixture(scope='module')
def net():
    from perception.cube_net import CubeNet
    path = yaml.safe_load((ROOT / 'config.yaml').read_text(encoding='utf-8'))['vision']['pose_model_path']
    return CubeNet(ROOT / path, load_calibration('calibration.yaml'), 0.025)


def photos():
    for image in sorted(DATA.glob('images/*/new_*.jpg')):
        label = DATA / 'labels' / image.parent.name / (image.stem + '.txt')
        for line in label.read_text().splitlines():
            values = np.array(line.split(), float)
            if len(values) and values[0] == 1:
                centre, size = values[1:3] * [640, 480], values[3:5] * [640, 480]
                yield cv2.imread(str(image)), np.r_[centre - size / 2, centre + size / 2]


def packet(net, frame, box):
    return build_cube_packet(frame, {'bbox': box, 'confidence': .9}, net.matrix, 1, 0., confidence_threshold=.35,
                             side_m=.025, side_tolerance=.22, target_class='purple_cube', pose_model=net)


def test_real_photos_agree_with_the_colour_fit_and_reject_covered_cubes(net):
    total = seen = covered = 0
    shift = []
    for frame, box in photos():
        total += 1
        result = packet(net, frame, box)
        seen += result['valid']
        rule = estimate_pose(frame, box, net.matrix, .025, .22, purple=True)
        if result['valid'] and rule is not None:
            shift.append([result['x_m'] - rule[0][0], result['y_m'] - rule[0][1]])
        x1, y1, x2, y2 = box.astype(int)
        frame[y1 - 2:y2 + 2, x1 - 2:(x1 + x2) // 2] = 60
        covered += packet(net, frame, box)['valid']
    assert total == 42 and seen >= 38 and covered == 0
    assert np.all(np.abs(np.mean(shift, axis=0)) < .001)          # 실물에서 맞춘 잡기 보정이 그대로 맞는다


def test_turning_the_picture_turns_the_angle(net):
    frame, box = next(photos())
    pose = net(frame, box)
    centre = (float(box[::2].mean()), float(box[1::2].mean()))
    half = cv2.warpAffine(frame, cv2.getRotationMatrix2D(centre, 180, 1), (640, 480), borderMode=cv2.BORDER_REFLECT)
    turned = net(half, box)
    assert abs(math.degrees(math.remainder(turned[1] - pose[1], math.pi / 2))) < 8


def test_empty_board_is_rejected(net):
    blank = np.full((480, 640, 3), 88, np.uint8)
    assert net(blank, np.array([290, 340, 314, 364.])) is None
