#!/usr/bin/env bash
# ==============================================================================
# CLARITY* — Build Image & Deploy to Local Kubernetes (Docker Desktop / kind)
# ==============================================================================
set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

DOCKER_BIN="${DOCKER_BIN:-$(command -v docker || echo /Applications/Docker.app/Contents/Resources/bin/docker)}"
KUBECTL_BIN="${KUBECTL_BIN:-$(command -v kubectl || echo /Applications/Docker.app/Contents/Resources/bin/kubectl)}"

if ! "$KUBECTL_BIN" cluster-info >/dev/null 2>&1; then
  echo "No active Kubernetes cluster context found."
  echo "In Docker Desktop: Settings -> Kubernetes -> Enable Kubernetes -> Apply & Restart."
  exit 1
fi

echo "[1/3] Building clarity-lunar:latest image..."
"$DOCKER_BIN" build -t clarity-lunar:latest .

echo "[2/3] Applying Kubernetes manifests (k8s/)..."
"$KUBECTL_BIN" apply -k k8s/

echo "[3/3] Checking pod rollout in namespace clarity-lunar..."
"$KUBECTL_BIN" -n clarity-lunar get pods,svc,hpa,pvc
echo "Dashboard UI: http://localhost:8501 (or kubectl -n clarity-lunar port-forward svc/clarity-ui-svc 8501:8501)"
