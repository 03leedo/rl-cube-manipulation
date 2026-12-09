"""Exercise the field recorder without a camera, ROS installation or motors."""
import csv
import json
import math
import sys
from types import SimpleNamespace

import pytest

from perception import measure
from perception.observation import invalid_packet
from perception.vision import FrameStream


def pose(seq, stamp, x, angle):
    return {"seq": seq, "capture_stamp_sec": stamp, "frame_id": "base_link", "valid": True,
            "reason": "ok", "x_m": x, "y_m": 0., "yaw_rad": math.radians(angle),
            "confidence": .9, "top_face_area_px2": 750.}


def processed(stream, seconds, observe):
    ns = round(seconds * 1e9)
    clock = iter((ns, ns + 20_000_000))
    return stream.process(ns, lambda: next(clock), observe)


def test_record_and_summary_cli(tmp_path, monkeypatch, capsys):
    # First two observations straddle the 90-degree symmetry boundary. The
    # camera times out, restarts, and sends its first fresh sequence number.
    stream = FrameStream(.4)
    a = processed(stream, 10., lambda seq, stamp: pose(seq, stamp, .299, 44))
    hidden = processed(stream, 10.05, lambda seq, stamp: invalid_packet(seq, stamp, "no_target"))
    stream.last_arrival -= 1
    timeout = stream.timeout()
    b = processed(FrameStream(.4), 10.55, lambda seq, stamp: pose(seq, stamp, .303, -44))
    messages = iter(((a, 10.03), (hidden, 10.08), (timeout, 10.50), (b, 10.58)))
    clock = {"ros": 10., "elapsed": 0.}
    callbacks = []
    topic = "/g15/cube_observation"
    def subscribe(kind, name, callback, depth):
        assert name == topic
        callbacks.append(callback)
    node = SimpleNamespace(create_subscription=subscribe, destroy_node=lambda: None,
                           get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(
                               nanoseconds=round(clock["ros"] * 1e9))))
    def spin_once(node, timeout_sec):
        try:
            packet, arrival = next(messages)
        except StopIteration:
            raise KeyboardInterrupt
        clock.update(ros=arrival, elapsed=arrival - 10.)
        callbacks[0](SimpleNamespace(data=json.dumps(packet)))
    monkeypatch.setattr(measure, "time", SimpleNamespace(monotonic=lambda: clock["elapsed"]))
    monkeypatch.setitem(sys.modules, "rclpy", SimpleNamespace(
        init=lambda: None, create_node=lambda name: node, ok=lambda: True, shutdown=lambda: None, spin_once=spin_once))
    monkeypatch.setitem(sys.modules, "rclpy.executors", SimpleNamespace(ExternalShutdownException=RuntimeError))
    monkeypatch.setitem(sys.modules, "std_msgs.msg", SimpleNamespace(String=str))

    log = tmp_path / "center.jsonl"
    args = ["record", str(log), "--label", "center", "--xy-m", ".300", "0", "--yaw-deg", "45"]
    measure.main(args)
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert events[0]["topic"] == topic
    assert events[-1]["kind"] == "end"
    assert events[1]["packet"]["session_id"] != events[-2]["packet"]["session_id"]
    assert events[2]["packet"]["processed_stamp_sec"] == pytest.approx(10.07)
    assert "processed_stamp_sec" not in events[3]["packet"]
    table = tmp_path / "results.csv"
    measure.main(["summary", str(log), "--csv", str(table)])
    report, = json.loads(capsys.readouterr().out)
    assert report["valid_frames"] == 2 and report["invalid_events"] == 2
    assert report["time_to_first_valid_s"] == pytest.approx(.03)
    assert report["time_since_last_valid_s"] == pytest.approx(0)
    assert report["valid_fraction"] == pytest.approx(2/3)
    assert report["reasons"] == {"no_target": 1, "camera_timeout": 1}
    assert report["missing_seq"] == report["repeated_seq"] == report["clock_order_errors"] == 0
    assert report["invalid_intervals"][0]["duration_s"] == pytest.approx(.5)
    assert report["invalid_intervals"][0]["recovered"]
    assert report["xy_bias_mm"] == pytest.approx([1, 0])
    assert report["xy_std_mm"] == pytest.approx([2, 0])
    assert report["xy_error_mm"]["mean"] == pytest.approx(2)
    assert report["xy_error_mm"]["max"] == pytest.approx(3)
    assert report["yaw_jitter_deg"] == pytest.approx(1)
    assert report["yaw_error_deg"] == pytest.approx(0)
    for key, expected in (("capture_to_processed_ms", 20), ("capture_to_pc_ms", 30)):
        assert report[key]["mean"] == pytest.approx(expected)
        assert report[key]["n"] == 3
    assert report["valid_arrival_interval_ms"]["max"] == pytest.approx(550)
    with table.open(encoding="utf-8-sig", newline="") as fh:
        row, = csv.DictReader(fh)
    assert row["label"] == "center"
    assert float(row["std_x_mm"]) == pytest.approx(2)
    with pytest.raises(FileExistsError):
        measure.main(args)
    with pytest.raises(FileExistsError):
        measure.main(["summary", str(log), "--csv", str(table)])


def test_incomplete_recording_clock_order_and_delivery_gaps(tmp_path):
    path = tmp_path / "stopped.jsonl"
    with path.open("w", encoding="utf-8") as f:
        measure.write_event(f, "start", version=1, label="edge", truth_xy_m=None, truth_yaw_deg=None)
        packet = dict(pose(1, 9.0, .3, 0), processed_stamp_sec=9.04)
        for seq in (1, 1, 3):
            measure.write_event(f, "observation", elapsed_s=seq / 10, pc_receive_stamp_sec=9.01,
                                packet=dict(packet, seq=seq))
        measure.write_event(f, "observation", elapsed_s=.4, pc_receive_stamp_sec=10.,
                            packet=invalid_packet(4, 9., "camera_timeout"))
        f.write('{"kind":"obs')
    report = measure.summarize(path)
    assert not report["complete"] and report["valid_frames"] == 2
    assert report["missing_seq"] == 1 and report["repeated_seq"] == 1
    assert report["clock_order_errors"] == 2 and report["capture_to_pc_ms"] is None
    assert report["time_since_last_valid_s"] == pytest.approx(.1)
    assert report["xy_bias_mm"] is None and report["xy_error_mm"] is None
    assert report["invalid_intervals"] == [{"start_s": .4, "duration_s": 0., "recovered": False}]


def test_empty_or_invalid_only_trial_and_ambiguous_angles(tmp_path):
    path = tmp_path / "empty.jsonl"
    with path.open("w", encoding="utf-8") as f:
        measure.write_event(f, "start", version=1, label="empty", truth_xy_m=[.3, 0], truth_yaw_deg=0)
        measure.write_event(f, "end", elapsed_s=1.)
    report = measure.summarize(path)
    assert report["complete"] and report["received_events"] == 0
    assert report["observed_duration_s"] == 1 and report["time_to_first_valid_s"] is None
    assert report["mean_xy_m"] is None and report["xy_std_mm"] is None
    assert measure.square_angles([0, math.pi/4], 0) == (None, None, None)
    assert measure.square_angles([0], 0) == (0, None, 0)
