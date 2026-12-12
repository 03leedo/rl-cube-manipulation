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


def estimate_pose(frame, bbox, matrix, side_m, side_tolerance, *, purple=False):
    width, height = IMAGE_SIZE
    x1, y1, x2, y2 = bbox
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return None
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
                      side_m, side_tolerance, target_class=None):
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
    pose = estimate_pose(frame, bbox, matrix, side_m, side_tolerance, purple=target_class == "purple_cube")
    if pose is None:
        return {**packet, "reason": "unreliable_face"}
    (x, y), yaw, area_px2 = pose
    return {**packet, "valid": True, "x_m": float(x), "y_m": float(y), "yaw_rad": yaw,
            "confidence": score, "top_face_area_px2": area_px2, "reason": "ok"}
