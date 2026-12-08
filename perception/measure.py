"""Record cube observations on the PC and summarize one stationary placement per file."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import fmean, pstdev
import sys
import time


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def write_event(stream, kind, **fields):
    stream.write(json.dumps({"kind": kind, **fields}, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def record(args):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from std_msgs.msg import String
    import yaml

    if args.topic:
        topic = args.topic
    else:
        config = Path(__file__).resolve().parents[1] / args.config.expanduser()
        topic = yaml.safe_load(config.read_text(encoding="utf-8"))["vision"]["observation_topic"]
    rclpy.init()
    node = rclpy.create_node("g15_cube_recorder")
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            started = time.monotonic()
            count = 0
            write_event(stream, "start", version=1, label=args.label, topic=topic,
                        truth_xy_m=args.xy_m, truth_yaw_deg=args.yaw_deg)

            def received(message):
                nonlocal count
                pc_stamp = node.get_clock().now().nanoseconds / 1e9
                elapsed = time.monotonic() - started
                try:
                    packet = json.loads(message.data, parse_float=finite_float, parse_constant=finite_float)
                    if not isinstance(packet, dict):
                        raise ValueError("expected JSON object")
                except ValueError:
                    packet = {"valid": False, "reason": "malformed_packet"}
                write_event(stream, "observation", elapsed_s=elapsed, pc_receive_stamp_sec=pc_stamp,
                            packet=packet)
                count += 1

            node.create_subscription(String, topic, received, 100)
            try:
                while rclpy.ok():
                    wait = 0.25
                    if args.duration_s is not None:
                        wait = min(wait, args.duration_s - (time.monotonic() - started))
                        if wait <= 0:
                            break
                    rclpy.spin_once(node, timeout_sec=wait)
            except (KeyboardInterrupt, ExternalShutdownException):
                pass
            write_event(stream, "end", elapsed_s=time.monotonic() - started)
            print(f"{args.output}: {count} messages received on {topic}", file=sys.stderr)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite JSON value: {value}")
    return result


def stats(values):
    if not values:
        return None
    ordered = sorted(values)
    return {"n": len(values), "mean": fmean(values), "p95": ordered[math.ceil(.95 * len(values)) - 1],
            "max": ordered[-1]}


def square_angles(angles, reference):
    """Circular mean and RMS wrapped deviations in degrees, with a 90-degree period."""
    if not angles:
        return None, None, None
    sx = fmean(math.cos(4 * a) for a in angles)
    sy = fmean(math.sin(4 * a) for a in angles)
    if math.hypot(sx, sy) < 1e-8:
        return None, None, None
    mean = math.atan2(sy, sx) / 4
    residuals = [math.degrees(math.remainder(a - mean, math.pi / 2)) for a in angles]
    jitter = math.sqrt(fmean(d * d for d in residuals)) if len(angles) >= 2 else None
    degrees = math.degrees(mean)
    error = None if reference is None else math.remainder(degrees - reference, 90)
    return degrees, jitter, error


def read_events(stream):
    for line in stream:
        if line.strip():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                # A stopped process can leave its last write incomplete.
                if line.endswith("\n"):
                    raise
                return
            yield event


def summarize(path):
    with path.open(encoding="utf-8") as stream:
        return summarize_events(path, read_events(stream))


def summarize_events(path, events):
    header = next(events, {})
    if header.get("kind") != "start" or header.get("version") != 1:
        raise ValueError(f"{path}: expected a version 1 measurement header")
    poses, angles, areas = [], [], []
    processing_ms, reception_ms, intervals_ms = [], [], []
    reasons = Counter()
    missing_seq = repeated_seq = bad_clocks = timeout_events = 0
    latest_seq = {}
    first_valid = previous_valid = invalid_since = None
    invalid_intervals = []
    received_events = 0
    end = None
    last_elapsed = 0.0
    for row in events:
        if end is not None:
            raise ValueError(f"{path}: unexpected event after end of recording")
        elapsed = row["elapsed_s"]
        if not finite(elapsed) or elapsed < last_elapsed:
            raise ValueError(f"{path}: elapsed time moved backwards")
        last_elapsed = elapsed
        if row["kind"] == "end":
            end = elapsed
            continue
        if row["kind"] != "observation":
            raise ValueError(f"{path}: unexpected event {row['kind']!r}")
        received_events += 1
        p = row["packet"]
        session, seq = p.get("session_id"), p.get("seq")
        if type(seq) is int and (session is None or isinstance(session, str)):
            previous = latest_seq.get(session)
            if previous is not None:
                if seq <= previous:
                    repeated_seq += 1
                    continue
                missing_seq += seq - previous - 1
            latest_seq[session] = seq
        reason = p.get("reason", "unknown")
        capture, processed = p.get("capture_stamp_sec"), p.get("processed_stamp_sec")
        received = row["pc_receive_stamp_sec"]
        if reason == "camera_timeout":
            timeout_events += 1
        elif reason != "stale_or_unordered" and finite(capture) and capture > 0:
            if finite(processed) and processed >= capture:
                processing_ms.append(1000 * (processed - capture))
            pc_after_capture = finite(received) and received >= capture
            if pc_after_capture and (processed is None or (finite(processed) and capture <= processed <= received)):
                reception_ms.append(1000 * (received - capture))
            else:
                bad_clocks += 1
        coords = (p.get("x_m"), p.get("y_m"), p.get("yaw_rad"))
        if p.get("valid") is not True or p.get("frame_id") != "base_link" or not all(finite(v) for v in coords):
            reasons[str(reason) if p.get("valid") is False else "malformed_packet"] += 1
            if invalid_since is None:
                invalid_since = elapsed
            continue
        if invalid_since is not None:
            invalid_intervals.append({"start_s": invalid_since, "duration_s": elapsed - invalid_since,
                                      "recovered": True})
            invalid_since = None
        if previous_valid is not None:
            intervals_ms.append(1000 * (elapsed - previous_valid))
        else:
            first_valid = elapsed
        previous_valid = elapsed
        poses.append(coords[:2])
        angles.append(coords[2])
        if finite(p.get("top_face_area_px2")):
            areas.append(p["top_face_area_px2"])
    if invalid_since is not None:
        invalid_intervals.append({"start_s": invalid_since, "duration_s": last_elapsed - invalid_since,
                                  "recovered": False})
    truth = header["truth_xy_m"]
    xy_mean = [fmean(axis) for axis in zip(*poses)] if poses else None
    xy_std = [pstdev(axis) * 1000 for axis in zip(*poses)] if len(poses) > 1 else None
    bias = [1000 * (a - b) for a, b in zip(xy_mean, truth)] if xy_mean and truth else None
    errors = [1000 * math.dist(p, truth) for p in poses] if truth else []
    mean_yaw, jitter, yaw_error = square_angles(angles, header["truth_yaw_deg"])
    frame_count = len(poses) + sum(reasons.values()) - timeout_events
    return {"file": str(path), "label": header["label"], "complete": end is not None,
            "observed_duration_s": last_elapsed, "time_to_first_valid_s": first_valid,
            "time_since_last_valid_s": None if previous_valid is None else last_elapsed - previous_valid,
            "truth_xy_m": truth, "truth_yaw_deg": header["truth_yaw_deg"],
            "received_events": received_events, "valid_frames": len(poses),
            "valid_fraction": len(poses) / frame_count if frame_count else None,
            "invalid_events": sum(reasons.values()), "reasons": dict(reasons),
            "camera_timeout_events": timeout_events, "missing_seq": missing_seq, "repeated_seq": repeated_seq,
            "invalid_intervals": invalid_intervals, "mean_xy_m": xy_mean, "xy_bias_mm": bias,
            "xy_std_mm": xy_std, "xy_error_mm": stats(errors), "mean_yaw_deg": mean_yaw,
            "yaw_jitter_deg": jitter, "yaw_error_deg": yaw_error, "top_face_area_px2": stats(areas),
            "capture_to_processed_ms": stats(processing_ms), "capture_to_pc_ms": stats(reception_ms),
            "valid_arrival_interval_ms": stats(intervals_ms), "clock_order_errors": bad_clocks}


def csv_row(report):
    row = {key: report[key] for key in ("file", "label", "complete", "observed_duration_s",
                                       "time_to_first_valid_s", "time_since_last_valid_s",
                                       "received_events", "valid_frames", "valid_fraction",
                                       "invalid_events", "missing_seq", "repeated_seq", "clock_order_errors",
                                       "truth_yaw_deg", "mean_yaw_deg", "yaw_jitter_deg", "yaw_error_deg")}
    for key, columns in (("truth_xy_m", ("truth_x_m", "truth_y_m")),
                         ("mean_xy_m", ("mean_x_m", "mean_y_m")),
                         ("xy_bias_mm", ("bias_x_mm", "bias_y_mm")),
                         ("xy_std_mm", ("std_x_mm", "std_y_mm"))):
        row.update(zip(columns, report[key] or (None, None)))
    for key in ("xy_error_mm", "capture_to_processed_ms", "capture_to_pc_ms",
                "valid_arrival_interval_ms", "top_face_area_px2"):
        for statistic in ("mean", "p95", "max"):
            row[f"{statistic}_{key}"] = report[key][statistic] if report[key] else None
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    live = sub.add_parser("record", help="Record on the PC until Ctrl+C or the time limit")
    live.add_argument("output", type=Path)
    live.add_argument("--label", required=True, help="Placement or trial name")
    live.add_argument("--config", type=Path, default=Path("config.yaml"))
    live.add_argument("--topic", help="Override the configured observation topic")
    live.add_argument("--xy-m", type=float, nargs=2, metavar=("X", "Y"))
    live.add_argument("--yaw-deg", type=float)
    live.add_argument("--duration-s", type=float)
    summary = sub.add_parser("summary", help="Summarize recordings offline as JSON")
    summary.add_argument("files", nargs="+", type=Path)
    summary.add_argument("--csv", type=Path, help="Also write one row per recording to a new CSV")
    args = parser.parse_args(argv)
    if args.command == "summary":
        reports = [summarize(path) for path in args.files]
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            with args.csv.open("x", encoding="utf-8-sig", newline="") as stream:
                rows = [csv_row(report) for report in reports]
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
        print(json.dumps(reports, indent=2, ensure_ascii=False, allow_nan=False))
        return
    if args.duration_s is not None and (not finite(args.duration_s) or args.duration_s <= 0):
        parser.error("duration must be positive and finite")
    if not all(finite(n) for n in (args.xy_m or [])) or (args.yaw_deg is not None and not finite(args.yaw_deg)):
        parser.error("reference coordinates and angle must be finite")
    record(args)


if __name__ == "__main__":
    main()
