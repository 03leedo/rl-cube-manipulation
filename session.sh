#!/usr/bin/env bash
set -e -o pipefail
if [[ $# != 1 || "$1" != ga3b ]]; then
    echo 'Usage: bash session.sh ga3b' >&2
    exit 2
fi
cd "$(dirname -- "$0")"
source ./ros_env.sh
unset PYTHONOPTIMIZE G15_PRACTICE_ZONE
M=policies/ga3b
for file in config.yaml config_resolved.yaml policy_final.zip join_low.yaml; do
    test -s "$M/$file" || { echo "Missing $M/$file" >&2; exit 1; }
done
mkdir -p records
record=$(mktemp -d records/session_XXXXXXXX)
echo "모델 로딩 중 | $record"
exec python3 -m robot.control --mode policy --config "$M/config.yaml" --model "$M/policy_final.zip" --ready-pose "$M/join_low.yaml" --configured-ready --no-open-empty-gripper --prepare-first --real --standby --record "$record"
