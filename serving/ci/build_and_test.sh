#!/usr/bin/env bash
# Build the serving image, run the API tests inside it, and smoke-test the
# running container. Used by .github/workflows/serving.yml and run locally.
#   bash serving/ci/build_and_test.sh <dir containing pointpillars.onnx> [image tag]
set -euo pipefail
MODEL_DIR=${1:?usage: build_and_test.sh MODEL_DIR [TAG]}
TAG=${2:-avp-serving:0.1.0}
cd "$(dirname "$0")/../.."

echo "== build runtime image $TAG"
docker build -f serving/Dockerfile --build-context model="$MODEL_DIR" --target runtime -t "$TAG" .
echo "== build test image $TAG-test"
docker build -f serving/Dockerfile --build-context model="$MODEL_DIR" --target test -t "$TAG-test" .

echo "== image size"
docker image inspect "$TAG" --format 'runtime image {{.RepoTags}}: {{.Size}} bytes'
docker image inspect "$TAG-test" --format 'test image {{.RepoTags}}: {{.Size}} bytes'
docker image inspect "$TAG" --format 'user={{.Config.User}} cmd={{json .Config.Cmd}}'

echo "== API tests in the container"
docker run --rm --cpus 2 "$TAG-test"

echo "== container smoke test"
cid=$(docker run -d --rm --cpus 2 -p 127.0.0.1:18080:8080 "$TAG")
trap 'docker rm -f "$cid" >/dev/null 2>&1 || true' EXIT
python3 - <<'EOF'
import json
import struct
import time
import urllib.error
import urllib.request

base = "http://127.0.0.1:18080"
t0 = time.time()
while True:
    try:
        with urllib.request.urlopen(base + "/readyz", timeout=2) as r:
            print("readyz", r.status, r.read().decode(), f"after {time.time() - t0:.1f} s")
            break
    except (urllib.error.URLError, ConnectionError):
        if time.time() - t0 > 120:
            raise SystemExit("container did not become ready") from None
        time.sleep(0.5)
pts = [(x * 0.5, y * 0.5, -1.0, 0.5) for x in range(2, 120) for y in range(-40, 40)]
body = b"".join(struct.pack("<4f", *p) for p in pts)
req = urllib.request.Request(base + "/predict", data=body, headers={"Content-Type": "application/octet-stream"})
with urllib.request.urlopen(req, timeout=30) as r:
    out = json.load(r)
print("predict ok:", out["num_points"], "points,", out["num_pillars"], "pillars,", len(out["detections"]), "boxes, timing", out["timing"])
with urllib.request.urlopen(base + "/metrics", timeout=5) as r:
    m = r.read().decode()
assert "avp_model_ready 1.0" in m
print("metrics ok:", sum(1 for line in m.splitlines() if line.startswith("avp_")), "avp_* samples")
EOF
echo "== container user"
docker exec "$cid" id
echo "build_and_test: OK"
