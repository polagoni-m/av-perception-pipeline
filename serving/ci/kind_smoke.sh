#!/usr/bin/env bash
# Load the image into a running kind cluster, apply k8s/, wait for the rollout
# and send one request through the NodePort Service (127.0.0.1:30080).
#   bash serving/ci/kind_smoke.sh [kind cluster name] [image tag]
set -euo pipefail
CLUSTER=${1:-avp}
TAG=${2:-avp-serving:0.1.0}
cd "$(dirname "$0")/../.."

kind load docker-image "$TAG" --name "$CLUSTER"
# apply k8s/ with the image overridden by a temporary kustomize overlay
# (kustomize only accepts relative paths, so the overlay lives in the repo root)
overlay=$(mktemp -d -p "$PWD" .kind-overlay.XXXXXX)
trap 'rm -rf "$overlay"' EXIT
printf '%s\n' \
  "apiVersion: kustomize.config.k8s.io/v1beta1" \
  "kind: Kustomization" \
  "resources:" \
  "  - ../k8s" \
  "images:" \
  "  - name: avp-serving" \
  "    newName: ${TAG%%:*}" \
  "    newTag: ${TAG##*:}" >"$overlay/kustomization.yaml"
kubectl apply -k "$overlay"
kubectl -n avp rollout status deployment/avp-detector --timeout=180s
kubectl -n avp get deploy,pods,svc,hpa -o wide

python3 - <<'EOF'
import json
import struct
import time
import urllib.error
import urllib.request

base = "http://127.0.0.1:30080"
t0 = time.time()
while True:
    try:
        with urllib.request.urlopen(base + "/readyz", timeout=2) as r:
            print("readyz via NodePort:", r.status, r.read().decode())
            break
    except (urllib.error.URLError, ConnectionError):
        if time.time() - t0 > 60:
            raise SystemExit("service not reachable on 127.0.0.1:30080") from None
        time.sleep(1)
pts = [(x * 0.5, y * 0.5, -1.0, 0.5) for x in range(2, 120) for y in range(-40, 40)]
body = b"".join(struct.pack("<4f", *p) for p in pts)
req = urllib.request.Request(base + "/predict", data=body, headers={"Content-Type": "application/octet-stream"})
with urllib.request.urlopen(req, timeout=60) as r:
    out = json.load(r)
print("predict via NodePort:", out["num_points"], "points,", out["num_pillars"], "pillars,", len(out["detections"]), "boxes")
EOF
kubectl -n avp get events --sort-by=.lastTimestamp | tail -n 15
echo "kind_smoke: OK"
