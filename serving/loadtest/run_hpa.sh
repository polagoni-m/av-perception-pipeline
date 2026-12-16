#!/usr/bin/env bash
# One HPA run: fresh single pod, HPA min 1 / max 4, a step load from loadtest.py, and
# `kubectl get hpa` + pod count + `kubectl top pods` logged every 5 s.
#   bash serving/loadtest/run_hpa.sh <name> <loadtest.py mode and args...>
#   bash serving/loadtest/run_hpa.sh openloop rate --stages 0.3:120,3:300,0.3:300
set -euo pipefail
cd "$(dirname "$0")/../.."
NAME=$1
shift
OUT=results/k8s_serving
URL=http://127.0.0.1:30080
ts() { date +%H:%M:%S; }

echo "== HPA run '$NAME': $*, $(ts)"
kubectl -n avp patch hpa avp-detector --type merge -p '{"spec":{"minReplicas":1,"maxReplicas":1}}' >/dev/null
kubectl -n avp rollout restart deploy/avp-detector >/dev/null   # start from one fresh pod
kubectl -n avp rollout status deploy/avp-detector --timeout=180s >/dev/null
until [[ $(kubectl -n avp get pods --no-headers | wc -l) == 1 ]]; do sleep 2; done
kubectl -n avp patch hpa avp-detector --type merge -p '{"spec":{"minReplicas":1,"maxReplicas":4}}' >/dev/null
sleep 45   # let metrics-server report the idle pod
(
  echo "# time | kubectl get hpa (targets, replicas) | ready/total pods | kubectl top pods (pod suffix: cpu/memory)"
  while true; do
    h=$(kubectl -n avp get hpa avp-detector --no-headers 2>/dev/null | awk '{print $3, $4, "min="$5, "max="$6, "replicas="$7}')
    pods=$(kubectl -n avp get pods --no-headers 2>/dev/null)
    ready=$(echo "$pods" | awk '$2=="1/1"' | wc -l)
    total=$(echo "$pods" | grep -c . || true)
    top=$(kubectl -n avp top pods --no-headers 2>/dev/null | awk '{printf "%s:%s/%s ", substr($1, length($1)-4), $2, $3}')
    echo "$(ts) | $h | ready=$ready total=$total | $top"
    sleep 5
  done
) >"$OUT/hpa_${NAME}_timeline.log" 2>&1 &
MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT
python serving/loadtest/loadtest.py "$@" --url $URL --window 15 --out "$OUT/hpa_${NAME}_load"
sleep 5
kill $MON
kubectl -n avp describe hpa avp-detector >"$OUT/hpa_${NAME}_describe.txt"
kubectl -n avp get events --sort-by=.lastTimestamp \
  | grep -E 'horizontalpodautoscaler|ScalingReplicaSet|LAST SEEN' >"$OUT/hpa_${NAME}_events.txt" || true
