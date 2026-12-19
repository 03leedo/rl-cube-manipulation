"""Estimate the cube top centre and square-symmetric yaw in the robot base frame."""



import numpy as np

from .calibration import IMAGE_SIZE


def invalid_packet(seq, stamp_sec, reason):
    return {"seq": seq, "capture_stamp_sec": stamp_sec, "frame_id": "base_link", "valid": False,
            "x_m": None, "y_m": None, "yaw_rad": None, "confidence": None, "top_face_area_px2": None, "reason": reason}


def build_cube_packet(frame, detection, seq, stamp_sec, *, confidence_threshold,
                      pose_model):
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
    pose = pose_model(frame, bbox)
    if pose is None:
        return {**packet, "reason": "unreliable_face"}
    (x, y), yaw, area_px2 = pose
    return {**packet, "valid": True, "x_m": float(x), "y_m": float(y), "yaw_rad": yaw,
            "confidence": score, "top_face_area_px2": area_px2, "reason": "ok"}
