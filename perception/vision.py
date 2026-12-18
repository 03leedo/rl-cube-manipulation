"""7주차 YOLO로 같은 /top_cam 영상의 검출·모서리를 읽어 큐브 관측을 발행한다."""
import argparse
import json
import math
import time
import uuid


class FrameStream:
    """Keep the original camera stamp and suppress late or replayed frames."""

    def __init__(self, max_age_s):
        if not math.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError("max_frame_age_s must be positive and finite")
        self.max_age_s = max_age_s
        self.session_id = uuid.uuid4().hex
        self.latest_ns = 0
        self.sequence = 0
        self.last_arrival = time.monotonic()
        self.silence_reported = False

    def process(self, stamp_ns, now_ns, observe):
        from .observation import invalid_packet
        self.sequence += 1
        seq, stamp = self.sequence, stamp_ns / 1e9
        if stamp_ns <= self.latest_ns or not 0 <= (now_ns() - stamp_ns) / 1e9 <= self.max_age_s:
            return dict(invalid_packet(seq, stamp, "stale_or_unordered"), session_id=self.session_id)
        self.latest_ns = stamp_ns
        self.last_arrival = time.monotonic()
        self.silence_reported = False
        packet = observe(seq, stamp)
        processed_ns = now_ns()
        if not 0 <= (processed_ns - stamp_ns) / 1e9 <= self.max_age_s:
            packet = invalid_packet(seq, stamp, "stale_after_inference")
        return dict(packet, session_id=self.session_id, processed_stamp_sec=processed_ns / 1e9)

    def timeout(self):
        from .observation import invalid_packet
        if self.silence_reported or time.monotonic() - self.last_arrival < self.max_age_s:
            return None
        self.sequence += 1
        self.silence_reported = True
        return dict(invalid_packet(self.sequence, self.latest_ns / 1e9, "camera_timeout"),
                    session_id=self.session_id)


def run(config_path, calibration_path, image_path):
    import cv2
    import yaml
    from week07_vision_control.vision_common import load_config, load_model, predict
    from .calibration import IMAGE_SIZE, load_calibration, project_path
    from .observation import build_cube_packet

    settings = yaml.safe_load(project_path(config_path).read_text(encoding="utf-8"))
    vision = settings["vision"]
    matrix = load_calibration(calibration_path or vision["calibration_path"])
    course = load_config(project_path(vision["detector_config"]))
    target = vision["target_class"]
    if not target or target not in course.names.values():
        raise ValueError("Set vision.target_class to the assigned cube class from the detector configuration")
    if (tuple(course.size) != IMAGE_SIZE
            or (vision["image_width"], vision["image_height"]) != IMAGE_SIZE):
        raise ValueError("Detector, calibration and image geometry must all match 640x480")
    threshold = vision["confidence_threshold"]
    threshold = float(course.data["inference"]["confidence"] if threshold is None else threshold)
    tolerance, side = float(vision["side_tolerance_ratio"]), float(settings["task"]["cube_size_m"])
    if not (0 <= threshold <= 1 and 0 < tolerance < 1 and 0 < side < math.inf):
        raise ValueError("Invalid detection threshold, cube size or side tolerance")
    stream = FrameStream(float(vision["max_frame_age_s"]))
    if not vision.get("model_path"):
        raise ValueError("Set vision.model_path to the trained team model")
    model = load_model(project_path(vision["model_path"]), course)

    pose_model = None
    if vision.get("pose_model_path"):
        if target != "purple_cube":
            raise ValueError("vision.pose_model_path is trained for purple_cube only")
        from .cube_net import CubeNet
        pose_model = CubeNet(project_path(vision["pose_model_path"]), matrix, side)

    def observe(frame, seq, stamp):
        if frame.shape != (IMAGE_SIZE[1], IMAGE_SIZE[0], 3):
            from .observation import invalid_packet
            return invalid_packet(seq, stamp, "image_format")
        detection = predict(model, frame, course).get(target)
        return build_cube_packet(frame, detection, matrix, seq, stamp, confidence_threshold=threshold,
                                 side_m=side, side_tolerance=tolerance, target_class=target,
                                 pose_model=pose_model)

    if image_path:
        frame = cv2.imread(str(project_path(image_path)))
        if frame is None:
            raise ValueError("Could not read the supplied image")
        print(json.dumps(observe(frame, 1, 0.0), allow_nan=False))
        return
    run_ros(vision, stream, observe)


def run_ros(vision, stream, observe):
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from .observation import invalid_packet

    rclpy.init()
    node = rclpy.create_node("g15_cube_vision")
    try:
        publisher = node.create_publisher(String, vision["observation_topic"], 1)
        bridge = CvBridge()

        def publish(packet):
            if packet is not None:
                publisher.publish(String(data=json.dumps(packet, allow_nan=False)))

        def image_received(msg):
            stamp = msg.header.stamp
            stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec

            def from_message(seq, seconds):
                try:
                    return observe(bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8"), seq, seconds)
                except Exception as exc:
                    node.get_logger().error(f"Frame processing failed: {exc}", throttle_duration_sec=2.0)
                    return invalid_packet(seq, seconds, "processing_error")

            publish(stream.process(stamp_ns, lambda: node.get_clock().now().nanoseconds, from_message))

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(Image, vision["image_topic"], image_received, qos)
        node.create_timer(stream.max_age_s / 2, lambda: publish(stream.timeout()))
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--calibration", help="Override vision.calibration_path")
    parser.add_argument("--image", help="Evaluate one recorded frame without ROS")
    args = parser.parse_args()
    run(args.config, args.calibration, args.image)


if __name__ == "__main__":
    main()
