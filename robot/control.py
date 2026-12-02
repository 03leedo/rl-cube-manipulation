"""robot/control.py — 구현 골격 (동작 미구현).

담당: 곽동헌
참고: 3~4주차 ROS 통신·서비스; 5~6주차 FK·IK·arm_driver·joints.yaml
주차는 ZIP 파일명이 아닌 내부 강의 기준.
TODO: PhaseController / run_manual_check / run_policy / ROS 입출력 어댑터
공통 8단계 제어는 ROS 없이 데이터만 처리한다. ROS import와 노드 생성은
실물 실행 함수 안으로 제한하고, 관측 만료·IK 실패·30초 종료를 처리한다.
기본 dry-run; --real에서만 실제 목표 발행. 현재는 어떤 모드도 구동하지 않는다.
설명: README.md 및 docs/practice.md.
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['manual', 'policy'], required=True)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--model')
    parser.add_argument('--record')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--real', action='store_true')
    parser.parse_args()
    raise SystemExit('미구현: 문서의 TODO를 완성한 뒤 실행하세요. 현재는 --help만 지원합니다.')


if __name__ == '__main__':
    main()
