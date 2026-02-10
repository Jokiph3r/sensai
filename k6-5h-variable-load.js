/**
 * k6 Request Generator - 5 hours with variable peaks and lows
 * Traffic is split by service importance: high-importance paths get more traffic.
 *
 * Usage:
 *   Single URL:   k6 run k6-5h-variable-load.js
 *   Custom URL:   k6 run -e TARGET_URL=http://10.1.0.7:32588 k6-5h-variable-load.js
 *   Two URLs 50/50: k6 run -e TARGET_URLS="http://10.1.0.7:32588,http://10.1.0.7:31600" k6-5h-variable-load.js
 *
 * Environment:
 *   TARGET_URL   - Single base URL (default: AWS ELB from ACCESS_URLS.md)
 *   TARGET_URLS  - Comma-separated URLs for 50/50 split (overrides TARGET_URL)
 *   TRAFFIC_MIX  - Set to "deathstarbench" or "paper" for paper mix: 60% /hotels, 39% /recommendations, 1% /user + /reservation.
 *
 * See SERVICE_TRAFFIC_PATTERN.md and DEATHSTARBENCH_WORKLOAD_REFERENCE.md.
 * If you see a very high failure rate (e.g. 98%), see K6_FAILURE_RATE_AND_FIXES.md (likely empty MongoDBs or timeouts).
 */

import http from 'k6/http';
import { sleep } from 'k6';

// On Sensai use single URL (e.g. port-forward to buffer-app or chebyshev-app)
const SINGLE_URL = __ENV.TARGET_URL || 'http://localhost:30877';
const URLS_CSV = __ENV.TARGET_URLS || '';
const URLS = URLS_CSV ? URLS_CSV.split(',').map(u => u.trim()).filter(Boolean) : [SINGLE_URL];

// Sample query params (app accepts these; use your test user if needed)
const PARAMS = {
  inDate: '2015-04-09',
  outDate: '2015-04-10',
  lat: '37.7749',
  lon: '-122.4194',
  locale: 'en',
  require: 'rate',
  hotelId: '1',
  customerName: 'Test User',
  username: 'test',
  password: 'test',
  number: '1',
};

/** Build path + query string. Use DeathStarBench paper mix (60/39/1) if TRAFFIC_MIX=deathstarbench|paper, else default weights. */
function buildEndpoints(baseUrl) {
  const q = (path, keys) => {
    const s = keys.map(k => `${k}=${encodeURIComponent(PARAMS[k] || '')}`).join('&');
    return `${baseUrl}${path}?${s}`;
  };
  const mix = (__ENV.TRAFFIC_MIX || '').toLowerCase();
  if (mix === 'deathstarbench' || mix === 'paper') {
    // Paper: 60% /hotels, 39% /recommendations, 1% /user + /reservation
    return [
      { weight: 60, url: q('/hotels', ['inDate', 'outDate', 'lat', 'lon', 'locale']) },
      { weight: 39, url: q('/recommendations', ['lat', 'lon', 'require', 'locale']) },
      { weight: 0.5, url: q('/user', ['username', 'password']) },
      { weight: 0.5, url: q('/reservation', ['inDate', 'outDate', 'hotelId', 'customerName', 'username', 'password', 'number']) },
    ];
  }
  // Default: high/medium/low importance mix
  return [
    { weight: 40, url: q('/hotels', ['inDate', 'outDate', 'lat', 'lon', 'locale']) },
    { weight: 25, url: q('/recommendations', ['lat', 'lon', 'require', 'locale']) },
    { weight: 15, url: q('/reservation', ['inDate', 'outDate', 'hotelId', 'customerName', 'username', 'password', 'number']) },
    { weight: 10, url: q('/user', ['username', 'password']) },
    { weight: 2.5, url: q('/review', ['username', 'password', 'hotelId']) },
    { weight: 2.5, url: q('/restaurants', ['username', 'password', 'hotelId']) },
    { weight: 2.5, url: q('/museums', ['username', 'password', 'hotelId']) },
    { weight: 2.5, url: q('/cinema', ['username', 'password', 'hotelId']) },
  ];
}

/** Pick one endpoint by weight (0–100). */
function pickUrl(endpoints) {
  const r = Math.random() * 100;
  let acc = 0;
  for (const e of endpoints) {
    acc += e.weight;
    if (r < acc) return e.url;
  }
  return endpoints[0].url;
}

export const options = {
  // Avoid counting slow-but-successful responses as failures (e.g. under HPA scaling)
  timeout: '60s',
  scenarios: {
    variable_5h: {
      executor: 'ramping-arrival-rate',
      startRate: 0,
      timeUnit: '1m',
      preAllocatedVUs: 50,
      maxVUs: 200,
      stages: [
        // ═══ HOUR 1: Morning ramp with fluctuations (0 → ~3000 RPM) ═══
        { target: 80, duration: '2m' },   { target: 250, duration: '2m' },
        { target: 150, duration: '2m' }, { target: 500, duration: '3m' },
        { target: 350, duration: '2m' }, { target: 800, duration: '3m' },
        { target: 600, duration: '2m' }, { target: 1200, duration: '3m' },
        { target: 900, duration: '2m' },  { target: 1600, duration: '3m' },
        { target: 1300, duration: '2m' }, { target: 2000, duration: '3m' },
        { target: 1700, duration: '2m' }, { target: 2500, duration: '3m' },
        { target: 2200, duration: '2m' }, { target: 3000, duration: '3m' },
        { target: 2600, duration: '2m' }, { target: 2200, duration: '2m' },

        // ═══ HOUR 2: Mid-morning volatility (2000–5000 RPM) ═══
        { target: 2800, duration: '2m' }, { target: 3500, duration: '3m' },
        { target: 3000, duration: '2m' }, { target: 4200, duration: '3m' },
        { target: 3600, duration: '2m' }, { target: 4800, duration: '3m' },
        { target: 4000, duration: '2m' }, { target: 5000, duration: '3m' },
        { target: 4500, duration: '2m' }, { target: 3800, duration: '2m' },
        { target: 4200, duration: '2m' }, { target: 5000, duration: '3m' },
        { target: 4600, duration: '2m' }, { target: 3500, duration: '3m' },
        { target: 4000, duration: '2m' }, { target: 4500, duration: '2m' },
        { target: 3800, duration: '2m' }, { target: 3000, duration: '2m' },

        // ═══ HOUR 3: Peak with high fluctuations (5000–10000 RPM) ═══
        { target: 5500, duration: '2m' }, { target: 7000, duration: '3m' },
        { target: 6200, duration: '2m' }, { target: 8500, duration: '3m' },
        { target: 7500, duration: '2m' }, { target: 9200, duration: '3m' },
        { target: 8000, duration: '2m' }, { target: 10000, duration: '4m' },
        { target: 9000, duration: '2m' },  { target: 8200, duration: '2m' },
        { target: 9500, duration: '3m' },  { target: 7800, duration: '2m' },
        { target: 8800, duration: '2m' },  { target: 9800, duration: '3m' },
        { target: 8500, duration: '2m' },  { target: 7000, duration: '3m' },
        { target: 7500, duration: '2m' },  { target: 6500, duration: '2m' },

        // ═══ HOUR 4: Afternoon decline with bumps (2000–6000 RPM) ═══
        { target: 7000, duration: '2m' }, { target: 5500, duration: '3m' },
        { target: 6000, duration: '2m' }, { target: 4500, duration: '3m' },
        { target: 5200, duration: '2m' }, { target: 3800, duration: '3m' },
        { target: 4500, duration: '2m' }, { target: 3000, duration: '3m' },
        { target: 3800, duration: '2m' }, { target: 2500, duration: '2m' },
        { target: 3200, duration: '2m' }, { target: 4000, duration: '3m' },
        { target: 3500, duration: '2m' }, { target: 2800, duration: '2m' },
        { target: 3000, duration: '2m' },  { target: 2200, duration: '3m' },
        { target: 2600, duration: '2m' },  { target: 2000, duration: '2m' },

        // ═══ HOUR 5: Evening wind-down (0–2000 RPM) ═══
        { target: 1800, duration: '2m' }, { target: 1200, duration: '3m' },
        { target: 1500, duration: '2m' }, { target: 900, duration: '3m' },
        { target: 1200, duration: '2m' }, { target: 600, duration: '3m' },
        { target: 800, duration: '2m' },   { target: 1000, duration: '2m' },
        { target: 700, duration: '2m' },   { target: 400, duration: '3m' },
        { target: 600, duration: '2m' },   { target: 300, duration: '3m' },
        { target: 450, duration: '2m' },   { target: 200, duration: '3m' },
        { target: 280, duration: '2m' },   { target: 120, duration: '3m' },
        { target: 180, duration: '2m' },   { target: 60, duration: '3m' },
        { target: 100, duration: '2m' },  { target: 20, duration: '3m' },
        { target: 50, duration: '2m' },   { target: 0, duration: '4m' },
      ],
    },
  },
};

export default function () {
  const baseUrl = URLS[__VU % URLS.length];
  const endpoints = buildEndpoints(baseUrl);
  const url = pickUrl(endpoints);
  const res = http.get(url);
  if (res.status !== 200 && res.status !== 301 && res.status !== 302) {
    console.warn(`HTTP ${res.status} for ${url}`);
  }
}
