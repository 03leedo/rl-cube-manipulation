"""Estimate the cube top centre and square-symmetric yaw in the robot base frame."""
import math

import cv2
import numpy as np

from .calibration import IMAGE_SIZE, pixel_to_base


def invalid_packet(seq, stamp_sec, reason):
    return {"seq": seq, "capture_stamp_sec": stamp_sec, "frame_id": "base_link", "valid": False,
            "x_m": None, "y_m": None, "yaw_rad": None, "confidence": None, "top_face_area_px2": None, "reason": reason}


def square_pose(pixel_corners, matrix, side_m, side_tolerance):
    corners = pixel_to_base(matrix, pixel_corners)
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(np.abs(lengths / side_m - 1) > side_tolerance):
        return None
    axes = edges / lengths[:, None]
    # The four edge headings of a square agree modulo pi/2.
    if np.any(np.abs(np.sum(axes * np.roll(axes, -1, axis=0), axis=1)) > 0.25):
        return None
    angles = np.arctan2(axes[:, 1], axes[:, 0])
    vote = np.exp(4j * angles).mean()
    return corners.mean(axis=0), float(np.angle(vote) / 4)


def fit_purple_square(frame, bbox, matrix, side_m):
    """Fit the known cube-top square to purple colour. Returns (centre, yaw, area_px2) or None.

    On a black board square the cube and board have nearly equal brightness, and a cube turned
    45 degrees shows its side faces, so no closed four-sided contour exists (12/19: 5 of 19 photos).
    The size and the calibration are known, so only x, y and yaw are searched.
    """
    inverse = np.linalg.inv(matrix)
    b, g, r = cv2.split(cv2.GaussianBlur(frame, (3, 3), 0).astype(np.float32))
    purple = np.minimum(b, r) - g               # about zero on grey, white, black and red
    half, count, edge = side_m / 2, 15, 0.0022
    along = np.linspace(-0.95, 0.95, count) * half

    def ring(radius):
        fixed = np.full(count, radius)
        return np.concatenate([np.stack(pair, -1) for pair in
                               ((fixed, along), (along, fixed), (-fixed, along), (along, -fixed))])

    grid = np.linspace(-0.7, 0.7, 6) * half
    points = np.concatenate([ring(half - edge), ring(half + edge),
                             np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)])

    def score(poses):
        c, s = np.cos(poses[:, 2, None]), np.sin(poses[:, 2, None])
        x = poses[:, 0, None] + c * points[:, 0] - s * points[:, 1]
        y = poses[:, 1, None] + s * points[:, 0] + c * points[:, 1]
        u, v, w = (row[0] * x + row[1] * y + row[2] for row in inverse)
        values = cv2.remap(purple, (u / w).astype(np.float32), (v / w).astype(np.float32),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inside, outside = (values[:, k * 4 * count:(k + 1) * 4 * count].reshape(-1, 4, count) for k in (0, 1))
        body = values[:, 8 * count:]
        level, steps = np.median(body, axis=1), (inside - outside).mean(axis=2)
        # Uneven colour inside means the square also covers a darker side face.
        uneven = np.abs(body - level[:, None]).mean(axis=1)
        total = (np.minimum(steps, np.maximum(level, 1)[:, None]).mean(axis=1)
                 + 0.5 * steps.min(axis=1) - 3.0 * uneven)
        return total, level, steps.min(axis=1), body

    def around(pose, offsets, angles):
        return pose + np.stack(np.meshgrid(offsets, offsets, angles, indexing="ij"), -1).reshape(-1, 3)

    x1, y1, x2, y2 = bbox
    start = pixel_to_base(matrix, [[(x1 + x2) / 2, (y1 + y2) / 2]])[0]
    coarse = around(np.array([*start, 0.0]), np.arange(-0.010, 0.0101, 0.002), np.deg2rad(np.arange(0, 90, 6)))
    best, first = None, score(coarse)[0]
    for pose in coarse[np.argsort(-first)[:5]]:
        step, turn = 0.001, math.radians(3)
        for _ in range(5):
            near = around(pose, np.array([-step, 0, step]), np.array([-turn, 0, turn]))
            pose, step, turn = near[int(np.argmax(score(near)[0]))], step / 1.6, turn / 1.6
        value = float(score(pose[None])[0][0])
        if best is None or value > best[0]:
            best = value, pose
    pose = best[1]
    for _ in range(2):                          # average the near-best poses: less jitter than the single best
        near = around(pose, np.arange(-3, 4) * 0.0007, np.deg2rad(np.arange(-24, 25, 4)))
        value = score(near)[0]
        weight = np.exp((value - value.max()) / (0.05 * max(value.max(), 1.0)))
        pose = weight @ near / weight.sum()
    final, level, weakest, body = score(pose[None])
    turned = np.abs((coarse[:, 2] - pose[2] + math.pi / 4) % (math.pi / 2) - math.pi / 4) > math.radians(24)
    if final[0] <= 0 or first[turned].max() > 0.9 * final[0]:
        return None                             # a clearly different angle fits almost as well
    if level[0] < 21 or weakest[0] < 0.2 * level[0] or np.mean(body[0] > 0.6 * level[0]) < 0.95:
        return None                             # too little purple, a missing side, or partly covered
    c, s = math.cos(pose[2]), math.sin(pose[2])
    square = half * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) @ np.array([[c, s], [-s, c]]) + pose[:2]
    pixels = np.c_[square, np.ones(4)] @ inverse.T
    pixels = pixels[:, :2] / pixels[:, 2:]
    if np.any(pixels <= 0) or np.any(pixels >= np.array(IMAGE_SIZE) - 1):
        return None
    u, v = pixels.mean(axis=0)
    if not (x1 <= u <= x2 and y1 <= v <= y2):
        return None
    return pose[:2].copy(), math.remainder(float(pose[2]), math.pi / 2), float(cv2.contourArea(pixels.astype(np.float32)))


def estimate_pose(frame, bbox, matrix, side_m, side_tolerance, *, purple=False):
    width, height = IMAGE_SIZE
    x1, y1, x2, y2 = bbox
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return None
    if purple:
        # More accurate than contours near 45 degrees, so it goes first (12/19).
        pose = fit_purple_square(frame, bbox, matrix, side_m)
        if pose is not None:
            return pose
    # Include the box boundary so Canny can follow faces tightly enclosed by YOLO.
    left, top = max(0, math.floor(x1) - 4), max(0, math.floor(y1) - 4)
    right, bottom = min(width, math.ceil(x2) + 4), min(height, math.ceil(y2) + 4)
    # Use colour gradients so a cube and board of equal luminance still separate.
    roi = frame[top:bottom, left:right]
    edges = cv2.Canny(cv2.GaussianBlur(roi, (3, 3), 0), 35, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    poses = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        polygon = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if len(polygon) != 4 or not cv2.isContourConvex(polygon):
            continue
        points = polygon.reshape(4, 2) + [left, top]
        if np.any(points <= [0, 0]) or np.any(points >= [width - 1, height - 1]):
            continue
        centre = points.mean(axis=0)
        if not (x1 <= centre[0] <= x2 and y1 <= centre[1] <= y2):
            continue
        pose = square_pose(points, matrix, side_m, side_tolerance)
        if pose is not None:
            poses.append((*pose, float(cv2.contourArea(polygon))))
    if not poses and purple:
        # A checkerboard edge can interrupt the Canny contour. Require a closed
        # purple component and apply the same metric square checks as above.
        b, g, r = cv2.split(roi.astype(np.int16))
        mask = ((b - g > 24) & (r - g > 10)).astype(np.uint8)
        # Thin colour fringes along grid lines add spurious corners. Retry
        # the raw mask for rotated faces whose corners the opening cuts off.
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        # In shadow the top edge loses blue contrast. Only extend the
        # silhouette if most of its interior still has strong purple colour.
        extended = ((b - g > 16) & (r - g > 10)).astype(np.uint8)
        shadow = cv2.morphologyEx(extended, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        for candidate, support in ((cleaned, mask), (mask, mask), (shadow, extended)):
            components, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in components:
                x, y, w, h = cv2.boundingRect(contour)
                if x == 0 or y == 0 or x+w >= roi.shape[1] or y+h >= roi.shape[0]:
                    continue
                polygon = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
                if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                    continue
                inside = cv2.fillConvexPoly(np.zeros_like(mask), polygon, 1)
                if (np.sum(support & inside) < 0.90 * inside.sum()
                        or np.sum(mask & inside) < 0.65 * inside.sum()):
                    continue
                points = polygon.reshape(4, 2) + [left, top]
                u, v = points.mean(axis=0)
                if not (x1 <= u <= x2 and y1 <= v <= y2):
                    continue
                pose = square_pose(points, matrix, side_m, side_tolerance)
                if pose is not None:
                    poses.append((*pose, float(cv2.contourArea(polygon))))
            if poses:
                break
    if not poses:
        return None
    # Canny finds both sides of a line. Distinct cube-sized faces are ambiguous.
    centre, yaw, area_px2 = poses[0]
    for other, angle, _ in poses[1:]:
        if np.linalg.norm(other - centre) > side_m * 0.2 or abs(math.remainder(angle - yaw, math.pi/2)) > 0.16:
            return None
    return centre, yaw, area_px2


def build_cube_packet(frame, detection, matrix, seq, stamp_sec, *, confidence_threshold,
                      side_m, side_tolerance, target_class=None, pose_model=None):
    packet = invalid_packet(seq, stamp_sec, "no_target")
    if detection is None:
        return packet
    if frame.shape != (IMAGE_SIZE[1], IMAGE_SIZE[0], 3) or frame.dtype != np.uint8:
        return {**packet, "reason": "image_format"}
    score = float(detection["confidence"])
    bbox = np.asarray(detection["bbox"], dtype=float)
    if (not confidence_threshold <= score <= 1 or bbox.shape != (4,)
            or not np.isfinite(bbox).all()):
        return {**packet, "reason": "invalid_detection"}
    if pose_model is not None:                  # trained network; no contour or colour rules
        pose = pose_model(frame, bbox)
    else:
        pose = estimate_pose(frame, bbox, matrix, side_m, side_tolerance, purple=target_class == "purple_cube")
    if pose is None:
        return {**packet, "reason": "unreliable_face"}
    (x, y), yaw, area_px2 = pose
    return {**packet, "valid": True, "x_m": float(x), "y_m": float(y), "yaw_rad": yaw,
            "confidence": score, "top_face_area_px2": area_px2, "reason": "ok"}
