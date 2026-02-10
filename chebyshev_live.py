# -*- coding: utf-8 -*-
"""
Live Chebyshev: actual RPM from Prometheus, predictor + Chebyshev, save adjusted RPM.

Flow: every interval -> Prometheus (actual RPM, optional RPS) + kubectl (CPU, mem)
  -> build metrics row -> feed to predictor -> raw predicted RPM -> Chebyshev
  -> save (actual_rpm, raw_pred_rpm, sigma, adjusted_rpm) to CSV.

No metrics CSV needed; everything from Prometheus + kubectl.

Usage:
  python3 chebyshev_live.py --prometheus-url http://localhost:9090 \\
    --namespace chebyshev-app --duration 18000 --interval 60
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np
import joblib
import tensorflow as tf

FEATURE_COLUMNS = ['cpu_millicores', 'memory_mib', 'rps', 'rpm']


class ChebyshevAdjuster:
    def __init__(self, k=1):
        self.k = k
        self.errors = []

    def add_observation(self, pred, real):
        self.errors.append(float(pred - real))

    def get_sigma(self):
        if len(self.errors) < 2:
            return 0.0
        return float(np.std(self.errors, ddof=0))

    def adjust(self, raw_pred):
        sigma = self.get_sigma()
        return raw_pred + self.k * sigma


_prometheus_warned = False

def query_prometheus(prometheus_url, query):
    """Return a single scalar from Prometheus instant query, or None on error."""
    global _prometheus_warned
    try:
        url = prometheus_url.rstrip('/') + '/api/v1/query?' + urllib.parse.urlencode({'query': query})
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = resp.read().decode()
    except Exception as e:
        if not _prometheus_warned:
            print(f'Prometheus query failed (actual_rpm=0): {e}', file=sys.stderr)
            print('  (Will continue; actual_rpm will be 0 until Prometheus is reachable.)', file=sys.stderr)
            _prometheus_warned = True
        return None
    try:
        j = json.loads(data)
        if j.get('status') != 'success' or j.get('data', {}).get('resultType') != 'vector':
            return None
        results = j.get('data', {}).get('result', [])
        if not results:
            return 0.0
        # value is [timestamp, "value"]
        return float(results[0].get('value', [None, 0])[1])
    except Exception:
        return None


def get_cpu_memory_namespace(namespace):
    """Return (cpu_millicores, memory_mib) for namespace via kubectl top pods."""
    try:
        out = subprocess.run(
            ['kubectl', 'top', 'pods', '-n', namespace, '--no-headers'],
            capture_output=True, text=True, timeout=10, check=False
        )
        if out.returncode != 0 or not out.stdout.strip():
            return None, None
        cpu_total = 0.0
        mem_total = 0.0
        for line in out.stdout.strip().splitlines():
            parts = line.split()
            if len(parts) >= 3:
                cpu_s = parts[1].replace('m', '')
                mem_s = parts[2].replace('Mi', '').replace('Gi', '')
                try:
                    cpu_total += float(cpu_s) if cpu_s else 0
                except ValueError:
                    pass
                try:
                    if 'Gi' in parts[2]:
                        mem_total += float(mem_s) * 1024
                    else:
                        mem_total += float(mem_s)
                except ValueError:
                    pass
        return round(cpu_total, 2), round(mem_total, 2)
    except Exception as e:
        print(f'kubectl top failed: {e}', file=sys.stderr)
        return None, None


def main():
    parser = argparse.ArgumentParser(
        description='Live: Prometheus (actual RPM) + kubectl (CPU/mem) -> predictor -> Chebyshev -> save adjusted RPM.'
    )
    parser.add_argument('--prometheus-url', default='http://localhost:9090', help='Prometheus base URL')
    parser.add_argument('--prometheus-rpm-query', default=None,
                        help='Prometheus query for RPM (requests per minute). Example: sum(rate(http_requests_total{namespace="chebyshev-app"}[2m]))*60')
    parser.add_argument('--namespace', default='chebyshev-app', help='Kubernetes namespace for kubectl top')
    parser.add_argument('--model-dir', default='.', help='Dir with model and scaler (default: this folder)')
    parser.add_argument('--out', default='chebyshev_comparison.csv', help='Output CSV')
    parser.add_argument('--interval', type=int, default=60, help='Seconds between steps')
    parser.add_argument('--duration', type=int, default=18000, help='Run duration in seconds (e.g. 18000 = 5h)')
    parser.add_argument('--k', type=int, default=1, help='Chebyshev k')
    args = parser.parse_args()

    rpm_query = args.prometheus_rpm_query
    if not rpm_query:
        rpm_query = f'sum(rate(http_requests_total{{namespace="{args.namespace}"}}[2m])) * 60'
        print(f'Using default RPM query: {rpm_query}')
        print('Override with --prometheus-rpm-query if your metric/labels differ.')

    model_dir = args.model_dir
    model_path = os.path.join(model_dir, 'requests_model.keras')
    if not os.path.isfile(model_path):
        model_path = os.path.join(model_dir, 'requests_model.h5')
    if not os.path.isfile(model_path):
        model_path = os.path.join(model_dir, 'requests_model_full.h5')
    scaler_path = os.path.join(model_dir, 'requests_scaler.pkl')
    if not os.path.isfile(model_path) or not os.path.isfile(scaler_path):
        print('Missing model or scaler. Run training first.', file=sys.stderr)
        sys.exit(1)

    print('Loading model and scaler...')
    model = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    rpm_only = getattr(scaler, 'n_features_in_', None) == 1
    # RPM-only: support (batch, timesteps, 1) e.g. AWS 10-min, or (batch, 1, n_in) e.g. Sensai RPM-only.
    n_in_rpm = 1
    rpm_shape_style = 'timesteps'
    if rpm_only and hasattr(model, 'input_shape') and model.input_shape and len(model.input_shape) >= 3:
        try:
            s1, s2 = int(model.input_shape[1]), int(model.input_shape[2])
            if s1 > 1 and s2 == 1:
                n_in_rpm, rpm_shape_style = s1, 'timesteps'
            elif s1 == 1 and s2 > 1:
                n_in_rpm, rpm_shape_style = s2, 'features'
            elif s1 > 1:
                n_in_rpm, rpm_shape_style = s1, 'timesteps'
        except (TypeError, IndexError, ValueError):
            pass
    if rpm_only:
        print('Using RPM-only model (no cpu/mem), lookback=%d steps (%s).' % (n_in_rpm, rpm_shape_style))

    cheb = ChebyshevAdjuster(k=args.k)
    buffer = []  # (ts, rpm) if rpm_only else (ts, cpu, mem, rps, rpm)
    step_count = 0
    write_header = True
    start = time.monotonic()
    fieldnames = ['timestamp', 'actual_rpm', 'raw_pred_rpm', 'sigma', 'adjusted_rpm', 'error_raw']

    print(f'Prometheus: {args.prometheus_url} | namespace: {args.namespace} | duration: {args.duration}s | interval: {args.interval}s')
    print(f'Output: {args.out}')
    print()

    while (time.monotonic() - start) < args.duration:
        try:
            ts = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
            rpm = query_prometheus(args.prometheus_url, rpm_query)
            if rpm is None:
                rpm = 0.0
            if rpm_only:
                buffer.append((ts, rpm))
            else:
                rps = rpm / 60.0 if rpm else 0.0
                cpu, mem = get_cpu_memory_namespace(args.namespace)
                if cpu is None:
                    cpu = 0.0
                if mem is None:
                    mem = 0.0
                buffer.append((ts, cpu, mem, rps, rpm))
            if len(buffer) >= (n_in_rpm + 1):
                actual_rpm = float(buffer[-1][1] if rpm_only else buffer[-1][4])
                if rpm_only:
                    rpms = [float(buffer[-n_in_rpm - 1 + i][1]) for i in range(n_in_rpm)]
                    scaled = [scaler.transform([[r]])[0, 0] for r in rpms]
                    if rpm_shape_style == 'timesteps':
                        inp = np.array(scaled, dtype=np.float32).reshape(1, n_in_rpm, 1)
                    else:
                        inp = np.array(scaled, dtype=np.float32).reshape(1, 1, n_in_rpm)
                    pred_scaled = model.predict(inp, verbose=0)
                    pred_scaled = pred_scaled.flat[0] if pred_scaled.size else pred_scaled[0, 0]
                    raw_pred_rpm = max(0.0, float(scaler.inverse_transform([[pred_scaled]])[0, 0]))
                else:
                    row_prev = np.array([buffer[-2][1], buffer[-2][2], buffer[-2][3], buffer[-2][4]], dtype=np.float32)
                    row_curr = np.array([buffer[-1][1], buffer[-1][2], buffer[-1][3], buffer[-1][4]], dtype=np.float32)
                    scaled_prev = scaler.transform(row_prev.reshape(1, -1))[0]
                    scaled_curr = scaler.transform(row_curr.reshape(1, -1))[0]
                    inp = np.concatenate([scaled_prev, scaled_curr[:3]]).astype(np.float32).reshape(1, 1, 7)
                    pred_scaled = model.predict(inp, verbose=0)[0, 0]
                    row_4_pred = np.array([[scaled_curr[0], scaled_curr[1], scaled_curr[2], pred_scaled]])
                    raw_pred_rpm = max(0.0, scaler.inverse_transform(row_4_pred)[0, 3])
                sigma = cheb.get_sigma()
                adjusted_rpm = cheb.adjust(raw_pred_rpm)
                error_raw = raw_pred_rpm - actual_rpm
                row_out = {
                    'timestamp': buffer[-1][0],
                    'actual_rpm': round(actual_rpm, 2),
                    'raw_pred_rpm': round(raw_pred_rpm, 2),
                    'sigma': round(sigma, 4),
                    'adjusted_rpm': round(adjusted_rpm, 2),
                    'error_raw': round(error_raw, 2),
                }
                mode = 'w' if write_header else 'a'
                with open(args.out, mode, newline='') as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    if write_header:
                        w.writeheader()
                        write_header = False
                    w.writerow(row_out)
                cheb.add_observation(raw_pred_rpm, actual_rpm)
                step_count += 1
                elapsed = time.monotonic() - start
                print(f'  step {step_count} | actual={actual_rpm:.0f} raw_pred={raw_pred_rpm:.0f} adjusted={adjusted_rpm:.0f} sigma={sigma:.2f} | {elapsed/60:.1f}m')
                buffer = buffer[-n_in_rpm:] if rpm_only and n_in_rpm > 1 else [buffer[-1]]
        except Exception as e:
            print(f'WARNING: {e}', file=sys.stderr)
        time.sleep(args.interval)

    print()
    print(f'Done. Wrote {step_count} rows to {args.out}')
    print('Columns: timestamp, actual_rpm, raw_pred_rpm, sigma, adjusted_rpm, error_raw')


if __name__ == '__main__':
    main()
