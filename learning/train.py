"""learning/train.py — 구현 골격 (동작 미구현).

담당: 이도헌
참고: 11주차 week11_sac/train.py, config.yaml
주차는 ZIP 파일명이 아닌 내부 강의 기준.
TODO: 설정 검사 → baseline/smooth 보상 선택 → SAC 생성·학습·저장.
동일 학습 예산, 모델·확정 설정·실제 수행 Step·버전을 저장한다.
설명: README.md 및 docs/practice.md.
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--variant', choices=['baseline', 'smooth'], required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--steps', type=int, default=60000)
    parser.add_argument('--seed', type=int, default=12)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=1)
    parser.parse_args()
    raise SystemExit('미구현: 문서의 TODO를 완성한 뒤 실행하세요. 현재는 --help만 지원합니다.')


if __name__ == '__main__':
    main()
