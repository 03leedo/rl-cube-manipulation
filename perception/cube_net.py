"""학습한 신경망으로 보라색 큐브 윗면의 중심·각도와 가려졌는지를 구한다 (12/19).

YOLO 상자 중심 둘레 64 mm를 카메라 보정으로 1 mm/px 평면으로 펴서 넣는다.
출력 5개: 중심까지 거리 2개(10 mm 단위), 각도 2개(cos 4θ, sin 4θ), 잘 보이는지(로짓).
원본 학습 기록은 저장소 README의 개발 보관본 링크에서 확인한다.
"""
import math

import cv2
import numpy as np

from .calibration import IMAGE_SIZE, pixel_to_base

PIXELS, METRES_PER_PIXEL, OFFSET_SCALE_M = 64, 0.001, 0.010


def build_network():
    from torch import nn

    def block(inputs, outputs, stride):
        return [nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU()]

    return nn.Sequential(*block(3, 16, 1), *block(16, 24, 2), *block(24, 32, 1), *block(32, 48, 2),
                         *block(48, 64, 1), *block(64, 96, 2), *block(96, 96, 1), nn.Flatten(),
                         nn.Linear(96 * 64, 128), nn.ReLU(), nn.Linear(128, 5))


def base_to_pixel(matrix, points):
    mapped = np.c_[points, np.ones(len(points))] @ np.linalg.inv(matrix).T
    return mapped[:, :2] / mapped[:, 2:]


def flat_view(frame, matrix, centre):
    """centre 둘레를 로봇 좌표축에 맞춰 편 64x64 그림."""
    grid = (np.arange(PIXELS) - (PIXELS - 1) / 2) * METRES_PER_PIXEL
    x, y = np.meshgrid(grid, grid, indexing="ij")
    pixels = base_to_pixel(matrix, np.c_[x.ravel() + centre[0], y.ravel() + centre[1]])
    pixels = pixels.reshape(PIXELS, PIXELS, 2).astype(np.float32)
    return cv2.remap(frame, pixels[..., 0], pixels[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class CubeNet:
    def __init__(self, path, matrix, side_m, visible_threshold=0.5):
        import torch
        self.torch, self.matrix, self.side, self.threshold = torch, matrix, float(side_m), float(visible_threshold)
        self.network = build_network()
        self.network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.network.eval()

    def __call__(self, frame, bbox):
        """(중심 xy m, 각도 rad, 윗면 넓이 px2). 가려졌거나 큐브가 아니면 None."""
        x1, y1, x2, y2 = bbox
        if not (0 <= x1 < x2 <= IMAGE_SIZE[0] and 0 <= y1 < y2 <= IMAGE_SIZE[1]):
            return None
        start = pixel_to_base(self.matrix, [[(x1 + x2) / 2, (y1 + y2) / 2]])[0]
        view = flat_view(frame, self.matrix, start)
        with self.torch.no_grad():
            tensor = self.torch.from_numpy(view).permute(2, 0, 1)[None].float() / 255 - 0.5
            out = self.network(tensor)[0].double().numpy()
        if not np.isfinite(out).all() or 1 / (1 + math.exp(-np.clip(out[4], -50, 50))) < self.threshold:
            return None
        centre, yaw = start + out[:2] * OFFSET_SCALE_M, math.atan2(out[3], out[2]) / 4
        c, s = math.cos(yaw), math.sin(yaw)
        square = self.side / 2 * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) @ np.array([[c, s], [-s, c]])
        pixels = base_to_pixel(self.matrix, square + centre)
        u, v = pixels.mean(axis=0)
        if np.any(pixels <= 0) or np.any(pixels >= np.array(IMAGE_SIZE) - 1) or not (x1 <= u <= x2 and y1 <= v <= y2):
            return None
        return centre, yaw, float(cv2.contourArea(pixels.astype(np.float32)))
