"""learning/evaluate.py — 구현 골격 (동작 미구현).

담당: 이도헌
참고: 11주차 week11_sac/evaluate.py, env.py의 렌더링
주차는 ZIP 파일명이 아닌 내부 강의 기준.
TODO: check_environment / show_viewer / evaluate_policy / compare_results / record_video
모드별 필수 인자를 구현 시 검사하고, 모델의 확정 설정을 읽는다.
같은 seed 비교, 판정 경계 검사, 10회 전체 영상·시간 일치를 검증한다.
설명: README.md 및 docs/practice.md.
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['check', 'view', 'evaluate', 'compare', 'video'], required=True)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--check-success', action='store_true')
    parser.add_argument('--run')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--baseline')
    parser.add_argument('--improved')
    parser.add_argument('--output')
    parser.parse_args()
    raise SystemExit('미구현: 문서의 TODO를 완성한 뒤 실행하세요. 현재는 --help만 지원합니다.')


if __name__ == '__main__':
    main()
