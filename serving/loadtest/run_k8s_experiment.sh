#!/usr/bin/env bash
# Measurements behind the README's "Serving on Kubernetes" section. Expects the kind
# cluster from k8s/kind-config.yaml with metrics-server and k8s/ applied, the image
# avp-serving:0.1.0 (pretrained ONNX) built and loaded, and the KITTI subset on disk.
#   bash serving/loadtest/run_k8s_experiment.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=results/k8s_serving
mkdir -p "$OUT"
URL=http://127.0.0.1:30080
LEVELS="1 2 4 8 16"
DUR=30
LT="python serving/loadtest/loadtest.py"
ts() { date +%H:%M:%S; }

set_replicas() {  # pin the HPA to n replicas and wait until n pods are Ready
  kubectl -n avp patch hpa avp-detector --type merge -p "{\"spec\":{\"minReplicas\":$1,\"maxReplicas\":$2}}" >/dev/null
  for _ in $(seq 1 90); do
    r=$(kubectl -n avp get deploy avp-detector -o jsonpath='{.status.readyReplicas}')
    s=$(kubectl -n avp get deploy avp-detector -o jsonpath='{.spec.replicas}')
    [[ "${r:-0}" == "$1" && "$s" == "$1" ]] && return 0
    sleep 5
  done
  echo "replicas did not settle at $1" >&2
  return 1
}

# host load during the run: this laptop is shared with other jobs, so record it
( echo "# time | 1/5/15-min load average of the WSL2 VM ($(nproc) logical CPUs)"
  while true; do echo "$(ts) | $(cut -d' ' -f1-3 /proc/loadavg)"; sleep 10; done ) >"$OUT/host_load.log" &
LOADMON=$!
trap 'kill $LOADMON 2>/dev/null || true' EXIT

echo "== environment" | tee "$OUT/env.txt"
{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host: WSL2 Ubuntu 24.04, $(nproc) logical CPUs ($(lscpu | sed -n 's/^Model name: *//p')), $(free -g | awk '/Mem:/{print $2}') GiB RAM"
  echo "load average at start: $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "docker: $(docker version --format '{{.Server.Version}}')"
  echo "kind: $(kind version)"
  echo "kubectl: $(kubectl version --client | head -1)"
  echo "server: $(kubectl version | sed -n 's/Server Version: //p')"
  kubectl get nodes -o wide
  echo
  docker image ls avp-serving --format 'image {{.Repository}}:{{.Tag}} id={{.ID}} disk={{.DiskUsage}} content={{.ContentSize}}' 2>/dev/null || docker image ls avp-serving
  docker image inspect avp-serving:0.1.0 --format 'image size (bytes, docker image inspect): {{.Size}}'
  echo "layers:"; docker history avp-serving:0.1.0 --format '  {{.Size}}\t{{.CreatedBy}}' | cut -c1-110
  echo; kubectl -n avp get configmap avp-detector-config -o jsonpath='{.data}'; echo
} >>"$OUT/env.txt" 2>&1

echo "== parity: served vs in-process detector"
python serving/loadtest/check_parity.py --url $URL --model ~/data/av/serving_model/pointpillars.onnx --frames 20 --out "$OUT/parity.json"

echo "== docker baseline (one container, --cpus 2), $(ts)"
cid=$(docker run -d --rm --cpus 2 --memory 2g --env-file <(kubectl -n avp get configmap avp-detector-config -o go-template='{{range $k,$v := .data}}{{$k}}={{$v}}{{"\n"}}{{end}}') -p 127.0.0.1:18080:8080 avp-serving:0.1.0)
until curl -sf http://127.0.0.1:18080/readyz >/dev/null; do sleep 1; done
$LT sweep --url http://127.0.0.1:18080 -c $LEVELS --duration $DUR --out "$OUT/docker_1container_sweep"
docker stats --no-stream --format 'docker container after sweep: cpu {{.CPUPerc}}, mem {{.MemUsage}}' "$cid" | tee -a "$OUT/env.txt"
docker rm -f "$cid" >/dev/null

echo "== memory probe on a fresh container without a memory limit, $(ts)"
cid=$(docker run -d --rm --cpus 2 -p 127.0.0.1:18080:8080 avp-serving:0.1.0)
until curl -sf http://127.0.0.1:18080/readyz >/dev/null; do sleep 1; done
python serving/loadtest/memory_probe.py --url http://127.0.0.1:18080 --kitti 20 --worst 5 --out "$OUT/memory_probe.json"
docker rm -f "$cid" >/dev/null

echo "== kind, 1 replica (HPA pinned to 1), $(ts)"
set_replicas 1 1
$LT sweep --url $URL -c $LEVELS --duration $DUR --out "$OUT/kind_1replica_sweep"

echo "== kind memory limit check: 3 worst-case scans (300k uniform points -> 40000 pillars) on one pod, $(ts)"
{
  echo "pod memory before (kubectl top):"; kubectl -n avp top pods --no-headers
  python - <<'EOF'
import httpx, numpy as np
from serving.model import synthetic_scan
body = np.ascontiguousarray(synthetic_scan(300_000, seed=7), dtype="<f4").tobytes()
for _ in range(3):
    r = httpx.post("http://127.0.0.1:30080/predict", content=body, headers={"content-type": "application/octet-stream"}, timeout=120).json()
    print(f"request: {r['num_points']} points, {r['num_pillars']} pillars, net {r['timing']['net_ms']:.0f} ms")
m = httpx.get("http://127.0.0.1:30080/metrics").text
print([l for l in m.splitlines() if l.startswith("process_resident_memory_bytes")][0])
EOF
  sleep 20
  echo "pod memory after (kubectl top):"; kubectl -n avp top pods --no-headers
  kubectl -n avp get pods -o custom-columns=NAME:.metadata.name,RESTARTS:.status.containerStatuses[0].restartCount,LAST_TERMINATION:.status.containerStatuses[0].lastState.terminated.reason
} 2>&1 | tee "$OUT/memory.txt"

# HPA, min 1 / max 4. Closed loop: 1 -> 8 -> 1 workers. Open loop: 0.3 -> 3 -> 0.3 req/s.
bash serving/loadtest/run_hpa.sh closedloop profile --stages 1:60,8:300,1:240
bash serving/loadtest/run_hpa.sh openloop rate --stages 0.3:120,3:300,0.3:300

echo "== kind, 4 replicas (HPA pinned to 4), $(ts)"
set_replicas 4 4
$LT sweep --url $URL -c $LEVELS --duration $DUR --out "$OUT/kind_4replica_sweep"

echo "== metrics sample, $(ts)"
curl -s $URL/metrics | grep -E '^avp_|^# (HELP|TYPE) avp_|^process_resident' >"$OUT/metrics_sample.txt"
kubectl -n avp get deploy,pods,svc,hpa -o wide >"$OUT/cluster_state.txt"

set_replicas 1 4 || true   # restore the committed HPA bounds
echo "done $(ts)"
