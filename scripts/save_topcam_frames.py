"""Save /top_cam frames for later YOLO labelling. Subscribe only: never opens the camera."""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default=f'records/frames_{time.strftime("%Y%m%d_%H%M%S")}')
    parser.add_argument('--period', type=float, default=0.5)
    parser.add_argument('--topic', default='/top_cam')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = Node('topcam_frame_saver')
    last = [0.0]

    def save(msg):
        now = time.monotonic()
        if now - last[0] < args.period or msg.encoding not in ('bgr8', 'rgb8'):
            return
        last[0] = now
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step // 3, 3)[:, :msg.width]
        if msg.encoding == 'rgb8':
            img = img[:, :, ::-1]
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        cv2.imwrite(str(out / f'{stamp}.jpg'), img)

    node.create_subscription(Image, args.topic, save, qos_profile_sensor_data)
    node.get_logger().info(f'saving {args.topic} every {args.period}s to {out}')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
