# eks-sensai — copy this folder to Sensai

This folder contains everything to run **EKS-style** (same model, same traffic pattern) on the Sensai machine.

## Contents

- **requests_model_full.h5** — EKS-trained esDNN model (RPM-only, 10-min lookback)
- **requests_scaler.pkl** — Scaler for the model
- **buffer_live.py** — Live Buffer pipeline (pred × 1.2) → CSV
- **chebyshev_live.py** — Live Chebyshev pipeline (pred + k×σ) → CSV
- **k6-5h-variable-load.js** — EKS 5h traffic pattern (ramping-arrival-rate, single URL)
- **run_eks_style_5h.sh** — Run 5h with one namespace + EKS model + EKS traffic

## Prerequisites on Sensai

- Python 3 with: `numpy`, `joblib`, `tensorflow` (or `tensorflow-cpu`)
- k6 installed
- `kubectl` configured to the Sensai cluster
- One namespace running (e.g. **buffer-app** or **chebyshev-app**) with hotel app and Prometheus scraping it

## Quick run (5h, EKS-style)

1. **Port-forward** (in separate terminals or background):
   ```bash
   kubectl port-forward -n prometheus svc/prometheus-server 9090:80
   kubectl port-forward -n buffer-app svc/frontend 30877:5000
   ```

2. **From this folder** on Sensai:
   ```bash
   chmod +x run_eks_style_5h.sh
   ./run_eks_style_5h.sh
   ```
   Or run steps manually (see below).

## Manual steps

**Terminal 1 — Prometheus**
```bash
kubectl port-forward -n prometheus svc/prometheus-server 9090:80
```

**Terminal 2 — Frontend (one namespace, e.g. buffer-app)**
```bash
kubectl port-forward -n buffer-app svc/frontend 30877:5000
```

**Terminal 3 — Live script (Chebyshev, EKS model in current dir)**
```bash
cd /path/to/eks-sensai
python3 chebyshev_live.py --model-dir . --prometheus-url http://localhost:9090 \
  --namespace buffer-app --duration 18000 --interval 60 --out chebyshev_eks_5h.csv
```

**Terminal 4 — k6 (EKS traffic pattern, single URL)**
```bash
cd /path/to/eks-sensai
k6 run -e TARGET_URL=http://localhost:30877 k6-5h-variable-load.js
```

After 5h you get `chebyshev_eks_5h.csv` with the same structure as your other runs; predictions use the EKS model and the same traffic shape as EKS.

## Options

- **Buffer instead of Chebyshev:**  
  `python3 buffer_live.py --model-dir . --namespace buffer-app --duration 18000 --interval 60 --out buffer_eks_5h.csv`
- **Different namespace:** Change `--namespace` to `chebyshev-app` and port-forward that frontend (e.g. 30444:5000), and set `TARGET_URL=http://localhost:30444` for k6.
- **Different frontend URL:** Set `TARGET_URL` to your Sensai frontend (e.g. `http://<sensai-ip>:30877`).

## Copy to Sensai

From your laptop (from the eks repo):
```bash
scp -r eks-sensai user@sensai:~/eks-sensai
```
Then on Sensai: `cd ~/eks-sensai` and run as above.
