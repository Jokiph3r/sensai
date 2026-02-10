#!/usr/bin/env bash
#
# Run 5h EKS-style on Sensai: EKS model + EKS traffic pattern (single URL).
# Start Prometheus and frontend port-forwards, then live script + k6.
#
# Usage: ./run_eks_style_5h.sh
# Optional: NAMESPACE=buffer-app FRONTEND_PORT=30877 PROM_PORT=9090 ./run_eks_style_5h.sh
#
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

NAMESPACE="${NAMESPACE:-buffer-app}"
FRONTEND_PORT="${FRONTEND_PORT:-30877}"
PROM_PORT="${PROM_PORT:-9090}"
DURATION="${DURATION:-18000}"
OUT_CHEB="${OUT_CHEB:-chebyshev_eks_5h.csv}"

echo "=============================================="
echo "EKS-style 5h on Sensai"
echo "=============================================="
echo "  Namespace:    $NAMESPACE"
echo "  Frontend:     localhost:$FRONTEND_PORT"
echo "  Prometheus:   localhost:$PROM_PORT"
echo "  Duration:     ${DURATION}s (5h)"
echo "  Output CSV:   $OUT_CHEB"
echo "  Model/scaler: this folder (.)"
echo "=============================================="
echo ""

# Port-forwards (background)
echo "Starting port-forwards..."
kubectl port-forward -n prometheus svc/prometheus-server "$PROM_PORT:80" &
PF_PROM=$!
kubectl port-forward -n "$NAMESPACE" svc/frontend "$FRONTEND_PORT:5000" &
PF_FRONT=$!
sleep 3

cleanup() {
  echo "Stopping port-forwards..."
  kill $PF_PROM $PF_FRONT 2>/dev/null || true
}
trap cleanup EXIT

# Live script (background)
echo "Starting Chebyshev live script (EKS model)..."
python3 chebyshev_live.py --model-dir . --prometheus-url "http://localhost:$PROM_PORT" \
  --namespace "$NAMESPACE" --duration "$DURATION" --interval 60 --out "$OUT_CHEB" &
LIVE_PID=$!

sleep 5
echo "Starting k6 (EKS 5h traffic pattern, single URL)..."
k6 run -e TARGET_URL="http://localhost:$FRONTEND_PORT" k6-5h-variable-load.js

echo "Waiting for live script to finish..."
wait $LIVE_PID 2>/dev/null || true

echo ""
echo "Done. Output: $OUT_CHEB"
