"""perception/vision.py — 구현 골격 (동작 미구현).

담당: 박한별
참고: 7주차 yolo_object_detector.py, vision_common.py, vision.yaml
주차는 ZIP 파일명이 아닌 내부 강의 기준.
TODO: load_calibration / pixel_to_base / estimate_yaw / build_cube_packet / VisionNode
같은 프레임의 검출·ROI·시각을 묶어 base_link XY·yaw·valid를 발행한다.
설명: README.md 및 docs/practice.md.
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--calibration', default='calibration.yaml')
    parser.parse_args()
    raise SystemExit('미구현: 문서의 TODO를 완성한 뒤 실행하세요. 현재는 --help만 지원합니다.')


if __name__ == '__main__':
    main()
