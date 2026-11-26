#!/usr/bin/env python3
"""
Semi-synthetic SAR tracking and dark-vessel experiment driven by REAL AIS trajectories (v7: causal online rules; v6: track-aware alerting; v5: size-dependent
detection, dark-vessel behaviour, cooperative AIS outages and irregular revisits; all off by default).

Ground truth  : real vessel trajectories from public AIS (persistent MMSI identities).
SAR passes    : every DELTA minutes the area of interest is observed.
Detector model: measured on RCShip-1.0 (presets rfdetr / yolo11m / yolo11s): detection probability,
                false-alarm density, range/azimuth position errors; moving ships are displaced in
                azimuth (Doppler). AIS velocities used for compensation are noisy (--ais-vel-noise).
Dark vessels  : --dark-frac of the vessels have ALL AIS removed.
Trackers      : NN, KF-CV (SORT-style), IMM (CV-low/CV-high), IMM+AIS (identity constraints).
Dark scoring  : snapshot (distance to nearest AIS), temporal (AIS-matched fraction of track),
                EMTV = error-model-aware temporal verification (proposed):
                  P(track is a real vessel)  from measured Pd and false-alarm density, and
                  P(track is NOT any AIS vessel) from identity-consistent AIS evidence over passes.
Metrics       : MOTA / IDF1 (py-motmetrics), identity recall for dark and AIS vessels separately;
                dark-vessel average precision (detection level) and dark-vessel recall at a fixed
                budget of false alerts per pass (vessel level).
Modes         : main  - sweep revisit intervals x seeds for one detector model
                sens  - sweep azimuth-error and false-alarm scale factors at fixed interval
                tune  - grid-search tracker process noise on a (different) tuning day
"""
import argparse, copy, itertools, json, math, os, sys, time
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

try:
    import motmetrics as mm
except ImportError:
    sys.exit("pip install motmetrics")

KN = 0.514444
CHI2_GATE = 13.8          # chi2(2) 99.9 %
# Detector error models measured on RCShip-1.0 test split (F1-optimal threshold, IoU 0.5).
# Pixel->metre: Sentinel-1 IW ~3.7 m ground range, ~14.1 m azimuth; tile = 54.6 km^2.
# sigma = median |centre error| / 0.6745; false alarms per km^2 = FP per tile / 54.6.
PRESETS = {
    'rfdetr':  dict(pd=0.842, fa_per_km2=0.00266, sigma_range_m=18.7, sigma_az_m=272.0),
    'yolo11m': dict(pd=0.794, fa_per_km2=0.00324, sigma_range_m=18.7, sigma_az_m=374.0),
    'yolo11s': dict(pd=0.775, fa_per_km2=0.00401, sigma_range_m=19.2, sigma_az_m=408.0),
}
TRACKERS = ('NN', 'KF-CV', 'IMM', 'IMM+AIS')


# ----------------------------------------------------------------------------- AIS loading
def _find(cols, *names):
    low = {c.lower().strip().lstrip('#').strip(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    return None


def load_ais(path, bbox, hours, start_hour, chunksize=2_000_000):
    lat0, lat1, lon0, lon1 = bbox
    head = pd.read_csv(path, nrows=5)
    c_t = _find(head.columns, 'timestamp', 'basedatetime', 'time', 'datetime')
    c_m = _find(head.columns, 'mmsi')
    c_la = _find(head.columns, 'latitude', 'lat')
    c_lo = _find(head.columns, 'longitude', 'lon')
    c_s, c_c = _find(head.columns, 'sog'), _find(head.columns, 'cog')
    c_ty = _find(head.columns, 'type of mobile')
    c_len = _find(head.columns, 'length')
    if None in (c_t, c_m, c_la, c_lo):
        sys.exit(f'could not identify time/mmsi/lat/lon columns in {list(head.columns)}')
    use = [c for c in (c_t, c_m, c_la, c_lo, c_s, c_c, c_ty, c_len) if c]
    parts = []
    for ch in pd.read_csv(path, usecols=use, chunksize=chunksize, low_memory=False):
        ch = ch[(ch[c_la] >= lat0) & (ch[c_la] <= lat1) & (ch[c_lo] >= lon0) & (ch[c_lo] <= lon1)]
        if c_ty:
            ch = ch[ch[c_ty] == 'Class A']
        if len(ch):
            parts.append(ch)
    if not parts:
        sys.exit('no AIS rows inside the bounding box')
    df = pd.concat(parts, ignore_index=True)
    s = df[c_t].astype(str)
    fmt = '%d/%m/%Y %H:%M:%S' if '/' in s.iloc[0] else None
    ts = pd.to_datetime(s, format=fmt, errors='coerce')
    df['t'] = (ts - pd.Timestamp('1970-01-01')).dt.total_seconds()
    df = df.rename(columns={c_m: 'mmsi', c_la: 'lat', c_lo: 'lon'})
    df['sog'] = pd.to_numeric(df[c_s], errors='coerce') if c_s else np.nan
    df['cog'] = pd.to_numeric(df[c_c], errors='coerce') if c_c else np.nan
    df['length'] = pd.to_numeric(df[c_len], errors='coerce') if c_len else np.nan
    df = df[['mmsi', 't', 'lat', 'lon', 'sog', 'cog', 'length']].dropna(subset=['t', 'lat', 'lon'])
    df = df[(df.mmsi >= 200_000_000) & (df.mmsi < 800_000_000)]
    t0 = df.t.min() - (df.t.min() % 86400) + start_hour * 3600
    df = df[(df.t >= t0) & (df.t < t0 + hours * 3600)]
    df = df.drop_duplicates(['mmsi', 't']).sort_values(['mmsi', 't'])
    df = df[df.groupby('mmsi').t.transform('size') >= 10]
    if df.empty:
        sys.exit('no vessels with >= 10 fixes in the selected box/time window')
    return df.reset_index(drop=True), t0


def to_xy(lat, lon, la0, lo0):
    return (lon - lo0) * math.cos(math.radians(la0)) * 111_320.0, (lat - la0) * 110_540.0


def prepare_tracks(df, bbox):
    la0, lo0 = (bbox[0] + bbox[1]) / 2, (bbox[2] + bbox[3]) / 2
    V = {}
    for m, g in df.groupby('mmsi'):
        x, y = to_xy(g.lat.values, g.lon.values, la0, lo0)
        t = g.t.values.astype(float)
        sog, cog = g.sog.values, g.cog.values
        ok = np.isfinite(sog) & np.isfinite(cog) & (sog <= 40) & (cog < 360)
        vx = np.where(ok, sog * KN * np.sin(np.radians(cog)), np.nan)
        vy = np.where(ok, sog * KN * np.cos(np.radians(cog)), np.nan)
        if len(t) > 1:
            gx, gy = np.gradient(x, t), np.gradient(y, t)
            vx = np.where(np.isfinite(vx), vx, gx); vy = np.where(np.isfinite(vy), vy, gy)
        L = g.length.values; L = L[np.isfinite(L) & (L > 0)]
        V[int(m)] = dict(t=t, x=x, y=y, vx=vx, vy=vy, length=float(np.median(L)) if len(L) else float('nan'))
    W = (bbox[3] - bbox[2]) * math.cos(math.radians(la0)) * 111_320.0
    H = (bbox[1] - bbox[0]) * 110_540.0
    return V, (W, H)


def truth_at(V, tk, max_gap=600.0):
    out = []
    for m, v in V.items():
        t = v['t']; i = np.searchsorted(t, tk)
        if i == 0 or i >= len(t):
            if i < len(t) and t[i] == tk:
                out.append((m, v['x'][i], v['y'][i], v['vx'][i], v['vy'][i]))
            continue
        a, b = i - 1, i
        if t[b] - t[a] > max_gap:
            continue
        w = (tk - t[a]) / (t[b] - t[a]); dt = t[b] - t[a]
        out.append((m, v['x'][a] + w * (v['x'][b] - v['x'][a]), v['y'][a] + w * (v['y'][b] - v['y'][a]),
                    (v['x'][b] - v['x'][a]) / dt, (v['y'][b] - v['y'][a]) / dt))
    return out


# ----------------------------------------------------------------------------- sensor and AIS models
def simulate_frame(truth, rng, a, area, sites=None):
    """x = east ~ ground range, y = north ~ azimuth. det = [x, y, true_vid or -1].
    v4 additions (both off by default, so v3 results are reproduced exactly):
      * duplicates: a detected vessel yields a second detection with probability a.dup_rate, drawn
        independently from the same position-error model (label = the vessel, as it is not clutter);
      * persistent clutter: fixed sites (platforms, turbines, coastal returns) seen in each pass with
        probability a.persist_pd, with the detector's position error (label -1, i.e. a false alarm)."""
    dets = []
    pdv = getattr(a, '_pd_v', None)
    for (m, x, y, vx, vy) in truth:
        if rng.random() > (pdv.get(m, a.pd) if pdv else a.pd):
            continue
        dets.append([x + rng.normal(0, a.sigma_range_m),
                     y - a.az_shift_s * vx + rng.normal(0, a.sigma_az_m), m])
        if a.dup_rate > 0 and rng.random() < a.dup_rate:
            dets.append([x + rng.normal(0, a.sigma_range_m),
                         y - a.az_shift_s * vx + rng.normal(0, a.sigma_az_m), m])
    W, H = area
    for _ in range(rng.poisson(a.fa_per_km2 * W * H / 1e6)):
        dets.append([rng.uniform(-W / 2, W / 2), rng.uniform(-H / 2, H / 2), -1])
    hiv = getattr(a, '_hi_v', None)
    if a.hi_pd < 1.0 or a.hi_fa < 1.0 or hiv:
        # dual operating point: each detection also passes the stricter verification threshold with the
        # measured probability (Pd_hi/Pd_lo for vessels, lambda_hi/lambda_lo for clutter); separate generator
        rh = a._rng_hi
        for d in dets:
            d.append(bool(rh.random() < ((hiv.get(d[2], a.hi_pd) if hiv else a.hi_pd) if d[2] != -1 else a.hi_fa)))
    if sites is not None:
        for (sx, sy) in sites:
            if rng.random() < a.persist_pd:
                dets.append([sx + rng.normal(0, a.sigma_range_m), sy + rng.normal(0, a.sigma_az_m), -1])
        k = int(round(a.mask_frac * len(sites)))
        if k > 0 and dets:
            # clutter map: detections inside the 3-sigma ellipse of a mapped site are discarded before association
            D = np.array([d[:2] for d in dets]); K = sites[:k]
            d2 = ((D[:, None, 0] - K[None, :, 0]) / a.sigma_range_m) ** 2 + ((D[:, None, 1] - K[None, :, 1]) / a.sigma_az_m) ** 2
            keep = ~(d2 < 9.0).any(axis=1)
            dets = [d for d, kp in zip(dets, keep) if kp]
    mp = getattr(a, 'map_pos', None)
    if mp is not None and len(mp) and dets:
        # learned clutter map (positions estimated from a previous day): same 3-sigma gate
        D = np.array([d[:2] for d in dets])
        d2 = ((D[:, None, 0] - mp[None, :, 0]) / a.sigma_range_m) ** 2 + ((D[:, None, 1] - mp[None, :, 1]) / a.sigma_az_m) ** 2
        keep = ~(d2 < 9.0).any(axis=1)
        dets = [d for d, kp in zip(dets, keep) if kp]
    return dets


def learn_clutter_map(Vl, area, t0l, a, seed):
    """Learn a clutter map on a previous day: simulate passes every a.learn_delta minutes with the same
    persistent sites, keep detections that no AIS report explains, and map every location where such
    unexplained detections recur in at least a.learn_q of the passes. No dark vessels are injected, but
    real AIS gaps and stationary vessels can still enter the map (a measured cost)."""
    rng = np.random.default_rng(50_000 + seed); W, H = area
    rs = np.random.default_rng(10_007 + seed)
    sites = np.c_[rs.uniform(-W / 2, W / 2, a.persist_n), rs.uniform(-H / 2, H / 2, a.persist_n)] if a.persist_n > 0 else None
    b = copy.copy(a); b.mask_frac = 0.0; b.map_pos = None
    times = np.arange(t0l + 60, t0l + a.hours * 3600, a.learn_delta * 60.0)
    pts, fr = [], []
    for f, tk in enumerate(times):
        truth = truth_at(Vl, tk)
        dets = simulate_frame(truth, rng, b, area, sites)
        aisd = ais_frame(Vl, [m for (m, *_) in truth], tk, b, rng)
        labels, *_ = associate_ais(dets, aisd, b)
        for d, l in zip(dets, labels):
            if l is None:
                pts.append(d[:2]); fr.append(f)
    if not pts:
        return np.zeros((0, 2))
    P = np.array(pts, float); F = np.array(fr); n = len(times)
    hits = np.zeros(len(P), int)
    for i in range(0, len(P), 2000):                      # number of distinct passes with an unexplained detection nearby
        d2 = ((P[i:i + 2000, None, 0] - P[None, :, 0]) / a.sigma_range_m) ** 2 + ((P[i:i + 2000, None, 1] - P[None, :, 1]) / a.sigma_az_m) ** 2
        near = d2 < 9.0
        hits[i:i + 2000] = [len(np.unique(F[row])) for row in near]
    order = np.argsort(-hits); taken = np.zeros(len(P), bool); centres = []
    for i in order:
        if taken[i] or hits[i] < a.learn_q * n:
            continue
        d2 = ((P[:, 0] - P[i, 0]) / a.sigma_range_m) ** 2 + ((P[:, 1] - P[i, 1]) / a.sigma_az_m) ** 2
        grp = (d2 < 9.0) & ~taken
        centres.append(P[grp].mean(0)); taken |= grp
    return np.array(centres).reshape(-1, 2)


def ais_frame(V, vis, tk, a, rng):
    """Latest AIS report within the window, dead-reckoned with NOISY reported velocity, and shifted by
    the azimuth displacement predicted from that velocity. Returns {mmsi: (x, y_sar)}."""
    out = {}
    for m in vis:
        v = V[m]; t = v['t']
        i = np.searchsorted(t, tk, side='right') - 1
        if i < 0 or tk - t[i] > a.ais_window_s:
            continue
        vx = v['vx'][i] + rng.normal(0, a.ais_vel_noise); vy = v['vy'][i] + rng.normal(0, a.ais_vel_noise)
        dt = tk - t[i]
        out[m] = (v['x'][i] + vx * dt, v['y'][i] + vy * dt - a.az_shift_s * vx)
    return out


def ais_sigmas(a):
    dr = a.ais_vel_noise * a.ais_window_s / 2           # typical dead-reckoning error
    sx = math.sqrt(a.sigma_range_m ** 2 + 50.0 ** 2 + dr ** 2)
    sy = math.sqrt(a.sigma_az_m ** 2 + 50.0 ** 2 + dr ** 2 + (a.az_shift_s * a.ais_vel_noise) ** 2)
    return sx, sy


def associate_ais(dets, aisd, a, rho_radius=5000.0):
    """Hard SAR-AIS matching (Hungarian, chi2 gate) + per-detection evidence for scoring."""
    n = len(dets)
    labels, snap_d2 = [None] * n, np.full(n, 1e9)
    cands = [dict() for _ in range(n)]
    rho = np.full(n, 1.0 / (math.pi * rho_radius ** 2))
    if n == 0 or not aisd:
        return labels, snap_d2, cands, rho
    sx, sy = ais_sigmas(a)
    M = list(aisd); A = np.array([aisd[m] for m in M]); Z = np.array([d[:2] for d in dets])
    D2 = ((Z[:, None, 0] - A[None, :, 0]) / sx) ** 2 + ((Z[:, None, 1] - A[None, :, 1]) / sy) ** 2
    E = np.hypot(Z[:, None, 0] - A[None, :, 0], Z[:, None, 1] - A[None, :, 1])
    snap_d2 = D2.min(axis=1)
    rho = np.maximum((E < rho_radius).sum(axis=1), 1) / (math.pi * rho_radius ** 2)
    for i, j in zip(*np.nonzero(D2 < 25.0)):
        cands[i][M[j]] = D2[i, j]
    C = np.where(D2 < CHI2_GATE, D2, 1e9)
    r, c = linear_sum_assignment(C)
    for i, j in zip(r, c):
        if C[i, j] < 1e8:
            labels[i] = M[j]
    return labels, snap_d2, cands, rho


# ----------------------------------------------------------------------------- trackers
def cv_FQ(dt, q):
    F = np.eye(4); F[0, 2] = F[1, 3] = dt
    G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
    return F, (q ** 2) * G @ G.T


Hm = np.array([[1., 0, 0, 0], [0, 1., 0, 0]])


class Track:
    _id = 0

    def __init__(self, z, R, nmod, mmsi, f, j):
        Track._id += 1; self.id = Track._id
        x0 = np.array([z[0], z[1], 0., 0.]); P0 = np.diag([R[0, 0], R[1, 1], 100.0, 100.0])
        self.x = [x0.copy() for _ in range(nmod)]; self.P = [P0.copy() for _ in range(nmod)]
        self.mu = np.ones(nmod) / nmod
        self.hits, self.miss, self.miss_total, self.mmsi = 1, 0, 0, mmsi
        self.n_ais = 1 if mmsi is not None else 0
        self.vids, self.hist, self.lls, self.rel, self.gaps = [], [(f, j)], [], [], []
        self.last_z = np.array(z[:2], float)

    def est(self):
        return sum(m * x for m, x in zip(self.mu, self.x))


class Tracker:
    def __init__(self, kind, a):
        self.kind, self.a = kind, a
        self.models = {'NN': [0.0], 'KF-CV': [a.q_kf], 'IMM': [a.q_low, a.q_high],
                       'IMM+AIS': [a.q_low, a.q_high]}[kind]
        self.Pi = np.array([[0.95, 0.05], [0.05, 0.95]])
        self.R = np.diag([a.sigma_range_m ** 2, a.sigma_az_m ** 2 + (a.az_shift_s * 1.0) ** 2])
        self.tracks, self.done = [], []

    def predict(self, dt):
        for tr in self.tracks:
            if len(self.models) > 1:
                c = self.Pi.T @ tr.mu
                mix = (self.Pi * tr.mu[:, None]) / np.maximum(c[None, :], 1e-12)
                xs, Ps = [], []
                for j in range(2):
                    xm = sum(mix[i, j] * tr.x[i] for i in range(2))
                    xs.append(xm)
                    Ps.append(sum(mix[i, j] * (tr.P[i] + np.outer(tr.x[i] - xm, tr.x[i] - xm)) for i in range(2)))
                tr.x, tr.P, tr.mu = xs, Ps, c
            for j, q in enumerate(self.models):
                F, Q = cv_FQ(dt, q)
                tr.x[j] = F @ tr.x[j]; tr.P[j] = F @ tr.P[j] @ F.T + Q

    def cost(self, dets, labels, dt):
        n, m = len(self.tracks), len(dets)
        C = np.full((n, m), 1e9)
        if n == 0 or m == 0:
            return C
        Z = np.array([d[:2] for d in dets])
        reach0 = 3 * math.hypot(self.a.sigma_range_m, self.a.sigma_az_m)
        for i, tr in enumerate(self.tracks):
            reach = self.a.vmax * dt * (tr.miss + 1) + reach0
            if self.kind == 'NN':
                d = np.linalg.norm(Z - tr.x[0][:2], axis=1)
                C[i] = np.where(d < reach, d, 1e9); continue
            x = tr.est()
            P = sum(mu * (Pj + np.outer(xj - x, xj - x)) for mu, xj, Pj in zip(tr.mu, tr.x, tr.P))
            S = Hm @ P @ Hm.T + self.R
            r = Z - x[:2]
            d2 = np.einsum('ij,jk,ik->i', r, np.linalg.inv(S), r)
            far = np.linalg.norm(Z - tr.last_z, axis=1) > reach
            C[i] = np.where((d2 < CHI2_GATE) & ~far, d2, 1e9)
            if self.kind == 'IMM+AIS' and tr.mmsi is not None:
                for j, l in enumerate(labels):
                    if l is not None:
                        C[i, j] = 0.0 if l == tr.mmsi else 1e9
        return C

    def update_track(self, tr, z, dens):
        if self.kind == 'NN':
            tr.x[0][:2] = z; tr.lls.append(None); tr.rel.append(0.0); return
        # association reliability: P(no unrelated detection inside the gate) under Poisson clutter
        Smix = sum(mu * (Hm @ Pj @ Hm.T) for mu, Pj in zip(tr.mu, tr.P)) + self.R
        gate_area = math.pi * CHI2_GATE * math.sqrt(max(np.linalg.det(Smix), 1e-9))
        tr.rel.append(math.exp(-dens * gate_area))
        lik = np.zeros(len(self.models))
        for j in range(len(self.models)):
            S = Hm @ tr.P[j] @ Hm.T + self.R
            K = tr.P[j] @ Hm.T @ np.linalg.inv(S)
            r = z - Hm @ tr.x[j]
            tr.x[j] = tr.x[j] + K @ r; tr.P[j] = (np.eye(4) - K @ Hm) @ tr.P[j]
            lik[j] = math.exp(-0.5 * r @ np.linalg.solve(S, r)) / (2 * math.pi * math.sqrt(np.linalg.det(S)))
        tot = float(tr.mu @ lik)
        tr.lls.append(math.log(max(tot, 1e-300)))
        if len(self.models) > 1:
            mu = tr.mu * (lik + 1e-300); tr.mu = mu / mu.sum()

    def step(self, dets, labels, dt, f, area):
        self.predict(dt)
        dens = max(len(dets) - 1, 0) / (area[0] * area[1])
        C = self.cost(dets, labels, dt)
        mt, md = set(), set()
        if C.size:
            for i, j in zip(*linear_sum_assignment(C)):
                if C[i, j] < 1e8:
                    mt.add(i); md.add(j); tr = self.tracks[i]
                    tr.gaps.append(tr.miss)
                    self.update_track(tr, np.array(dets[j][:2]), dens)
                    tr.hits += 1; tr.miss = 0; tr.vids.append(dets[j][2]); tr.hist.append((f, j))
                    tr.last_z = np.array(dets[j][:2], float); tr.last = j
                    if labels[j] is not None:
                        tr.n_ais += 1
                        if tr.mmsi is None:
                            tr.mmsi = labels[j]
        out = []
        for i, tr in enumerate(self.tracks):
            if i not in mt:
                tr.miss += 1; tr.miss_total += 1
            elif tr.hits >= self.a.confirm:
                out.append((tr.id, tr.est()[:2].copy()))
        keep = []
        for tr in self.tracks:
            (keep if tr.miss <= self.a.max_miss else self.done).append(tr)
        self.tracks = keep
        for j, d in enumerate(dets):
            if j not in md:
                tr = Track(d[:2], self.R, len(self.models), labels[j], f, j); tr.vids.append(d[2])
                self.tracks.append(tr)
        return out

    def all_tracks(self):
        return self.done + self.tracks


# ----------------------------------------------------------------------------- dark-vessel scoring
def emtv_track_scores(tracks, DETS, AIS, RHO, SNAP, a):
    """Error-model-aware temporal verification (EMTV). Returns {(f, j): log-score}.
    For detection k of a track, evidence from detection i of the same track is weighted by
    w_ik = prod of link reliabilities between i and k, where a link's reliability is the probability
    that no unrelated detection fell inside its association gate (Poisson clutter at the measured
    density). Evidence therefore propagates along reliable tracks and decays on ambiguous ones, so the
    method falls back to single-pass evidence when tracking is unreliable.
      existence  : log Pd + log g(innovation) - log lambda per link, plus log(1-Pd) per internal miss
      AIS        : log N(z; AIS_m, S_ais) - log rho_local per pass, for the best identity-consistent m
      score      : log P(real) + log P(not an AIS vessel)"""
    lam = max(a.fa_per_km2, 1e-7) / 1e6          # guard: zero observed false alarms
    sx, sy = ais_sigmas(a)
    log_norm = -math.log(2 * math.pi * sx * sy)
    W, H = a.area
    exp_fa = lam * W * H
    prior_exist = [math.log(max(len(d) - exp_fa, 0.5) / max(exp_fa, 1e-6)) for d in DETS]

    def log_sig(v):                      # exact log(sigmoid(v)), no saturation for large |v|
        return -math.log1p(math.exp(-v)) if v > -30 else v - math.log1p(math.exp(v))

    VARIANTS = ('emtv', 'emtv_noRel', 'emtv_noId', 'ipda_snap')
    out = {v: {} for v in VARIANTS + ('ipda_full', 'emtv_c', 'ipda_snap_c')}
    PS, PG = 0.99, 0.999          # IPDA: per-pass survival probability and gate probability
    for tr in tracks:
        n = len(tr.hist)
        # link t (t = 1..n-1) joins hit t-1 and hit t
        logr = np.array([math.log(max(r, 1e-12)) for r in tr.rel]) if n > 1 else np.zeros(0)
        cum = np.concatenate([[0.0], np.cumsum(logr)])                  # cum[k] = sum of log r up to hit k
        Wm = np.exp(-np.abs(cum[:, None] - cum[None, :]))               # w_ik
        # existence evidence attached to each hit (hit 0 has none)
        ex = np.zeros(n)
        for t in range(1, n):
            ll = tr.lls[t - 1]
            v = 0.0 if ll is None else min(max(math.log(a.pd) + ll - math.log(lam), -20.0), 20.0)
            ex[t] = v + tr.gaps[t - 1] * math.log(max(1 - a.pd, 1e-6))
        Wfull = np.ones((n, n))                                          # ablation: no reliability decay
        E_exist = Wm @ ex
        Wc = np.triu(Wm)                     # causal: Wc[i, k] = w_ik only for i <= k (evidence up to the current pass)
        E_exist_c = Wc.T @ ex
        h = np.full(n, -10.0)          # hits without any AIS candidate: strong evidence against every AIS vessel
        # AIS evidence per candidate vessel and hit
        cands = set()
        for (f, j) in tr.hist:
            cands |= set(CANDS_[f][j])
        if cands:
            Tm = np.zeros((len(cands), n))
            for ci, m in enumerate(cands):
                for k, (f, j) in enumerate(tr.hist):
                    if m in AIS[f]:
                        z = DETS[f][j]; ax, ay = AIS[f][m]
                        d2 = ((z[0] - ax) / sx) ** 2 + ((z[1] - ay) / sy) ** 2
                        Tm[ci, k] = max(log_norm - 0.5 * d2 - math.log(RHO[f][j]), -10.0)
            # a hit with no AIS candidate at all is evidence against every candidate
            for k, (f, j) in enumerate(tr.hist):
                if not CANDS_[f][j]:
                    Tm[:, k] = h[k]
            b = Tm.max(axis=0)                                           # best candidate per hit, any identity
            E_emtv_c = (Tm @ Wc).max(axis=0)                            # causal identity-consistent AIS evidence
            E = {'emtv': (Tm @ Wm).max(axis=0),                         # identity-consistent, reliability-weighted
                 'emtv_noRel': (Tm @ Wfull).max(axis=0),                # identity-consistent, full propagation
                 'emtv_noId': Wm @ b,                                   # reliability-weighted, identity may change
                 'ipda_snap': b}                                        # single-acquisition AIS evidence
        else:
            E = {'emtv': Wm @ h, 'emtv_noRel': Wfull @ h, 'emtv_noId': Wm @ h, 'ipda_snap': h}
            E_emtv_c = Wc.T @ h
        Ex = {'emtv': E_exist, 'emtv_noRel': Wfull @ ex, 'emtv_noId': E_exist, 'ipda_snap': E_exist}
        for v in VARIANTS:
            for k, (f, j) in enumerate(tr.hist):
                out[v][(f, j)] = log_sig(prior_exist[f] + Ex[v][k]) + log_sig(-E[v][k])
        for k, (f, j) in enumerate(tr.hist):          # causal (online) versions: only detections up to pass k
            out['emtv_c'][(f, j)] = log_sig(prior_exist[f] + E_exist_c[k]) + log_sig(-E_emtv_c[k])
            out['ipda_snap_c'][(f, j)] = log_sig(prior_exist[f] + E_exist_c[k]) + log_sig(-E['ipda_snap'][k])
        # standard IPDA baseline: causal Markov-chain existence probability (no reliability weighting),
        # combined with the same single-acquisition AIS evidence as 'ipda_snap'
        f0 = tr.hist[0][0]; P = 1.0 / (1.0 + math.exp(-min(max(prior_exist[f0], -30.0), 30.0))); logP = [math.log(max(P, 1e-12))]
        for t in range(1, n):
            for _ in range(tr.gaps[t - 1]):
                P = PS * P; P = (1 - a.pd * PG) * P / (1 - a.pd * PG * P)
            P = PS * P
            ll = tr.lls[t - 1]
            if ll is not None:
                ratio = math.exp(min(ll - math.log(lam), 27.0))
                dl = a.pd * PG - a.pd * ratio
                P = (1 - dl) * P / (1 - dl * P)
            P = min(max(P, 1e-12), 1.0); logP.append(math.log(P))
        bb = E['ipda_snap']
        for k, (f, j) in enumerate(tr.hist):
            out['ipda_full'][(f, j)] = logP[k] + log_sig(-bb[k])
    return out


CANDS_ = []   # per-frame candidate lists (set in run)


def average_precision(scores, labels):
    o = np.argsort(-scores, kind='stable'); y = labels[o].astype(float)
    if y.sum() == 0:
        return float('nan')
    prec = np.cumsum(y) / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def threshold_at_budget(scores, is_dark, n_frames, budget):
    o = np.argsort(-scores, kind='stable'); fp = 0
    for i in o:
        if not is_dark[i]:
            fp += 1
            if fp > budget * n_frames:
                return scores[i]
    return -np.inf


def vessel_recall_at_budget(scores, is_dark, vids, n_frames, budget):
    allowed = budget * n_frames
    o = np.argsort(-scores, kind='stable'); fp = 0; found = set()
    for i in o:
        if is_dark[i]:
            found.add(vids[i])
        else:
            fp += 1
            if fp > allowed:
                break
    total = len(set(vids[is_dark]))
    return len(found) / total if total else float('nan')


def vessel_timeliness(scores, is_dark, vids, frames, n_frames, budget, first_seen, delta_min, times=None):
    """At the threshold that admits `budget` false alerts per pass: share of ALL dark vessels present in the
    window that are flagged at least once (denominator includes never-detected ones), share flagged within
    60 min of first appearance, and median time to first flag (minutes; unflagged vessels censored at the end)."""
    thr = threshold_at_budget(scores, is_dark, n_frames, budget)
    flag = (scores > thr) & is_dark
    first_flag = {}
    for v, f in zip(vids[flag], frames[flag]):
        first_flag[v] = min(first_flag.get(v, f), f)
    if not first_seen:
        return float('nan'), float('nan'), float('nan')
    if times is None:
        lat = np.array([(first_flag[m] - f0) * delta_min if m in first_flag else (n_frames - f0) * delta_min
                        for m, f0 in first_seen.items()], float)
    else:
        lat = np.array([(times[first_flag[m]] - times[f0]) / 60 if m in first_flag else (times[-1] - times[f0]) / 60 + delta_min
                        for m, f0 in first_seen.items()], float)
    found = np.array([m in first_flag for m in first_seen])
    return float(found.mean()), float((found & (lat <= 60)).mean()), float(np.median(lat))


def found_by_bin(scores, is_dark, vids, n_frames, budget, first_seen, bins):
    """Share of dark vessels flagged at least once (at the budget threshold), per vessel size quintile."""
    thr = threshold_at_budget(scores, is_dark, n_frames, budget)
    flagged = set(vids[(scores > thr) & is_dark].tolist())
    out = {}
    for b in range(5):
        mem = [m for m in first_seen if bins.get(m) == b]
        out[b] = (float(np.mean([m in flagged for m in mem])) if mem else float('nan'), len(mem))
    return out


# ----------------------------------------------------------------------------- one run
def run(V, area, t0, a, delta_min, seed, trackers=TRACKERS, dark_scoring=True):
    global CANDS_
    rng = np.random.default_rng(seed)
    a.area = area
    mmsis = sorted(V)
    # vessel size quintiles from AIS length (rank-based); vessels without a length get a random quintile
    Lv = np.array([V[m].get('length', np.nan) for m in mmsis], float); kn = np.isfinite(Lv)
    bins = np.random.default_rng(70_001 + seed).integers(0, 5, len(mmsis))
    if kn.sum() >= 5:
        bins[kn] = np.minimum(Lv[kn].argsort(kind='stable').argsort(kind='stable') * 5 // kn.sum(), 4)
    a._bin = dict(zip(mmsis, bins.tolist()))
    a._pd_v = {m: float(a.size_pd[b]) for m, b in a._bin.items()} if getattr(a, 'size_pd', None) else None
    a._hi_v = {m: float(a.size_hi[b]) for m, b in a._bin.items()} if getattr(a, 'size_hi', None) else None
    n_dark = max(1, int(round(a.dark_frac * len(mmsis))))
    if a.dark_small_w == 1.0:
        dark = set(rng.choice(mmsis, size=n_dark, replace=False).tolist())
    else:                                   # small vessels (two smallest quintiles) more likely to be dark
        w = np.where(bins <= 1, a.dark_small_w, 1.0)
        dark = set(rng.choice(mmsis, size=n_dark, replace=False, p=w / w.sum()).tolist())
    if a.schedule == 'regular':
        times = np.arange(t0 + 60, t0 + a.hours * 3600, delta_min * 60.0)
    else:                                   # irregular revisits: exponential gaps with mean delta, at least 2 min
        rs = np.random.default_rng(70_007 + seed)
        gaps = np.maximum(rs.exponential(delta_min * 60.0, int(4 * a.hours * 60 / delta_min) + 10), 120.0)
        times = t0 + 60 + np.concatenate([[0.0], np.cumsum(gaps)]); times = times[times < t0 + a.hours * 3600]
    # AIS switch-off time of each dark vessel (start of window = dark all day, as in v3/v4)
    t_off = {m: -np.inf for m in dark}
    if a.dark_onset == 'random':
        ro = np.random.default_rng(70_003 + seed)
        for m in sorted(dark):
            tv = V[m]['t']; lo, hi = max(tv[0], times[0]), min(tv[-1], times[-1])
            t_off[m] = ro.uniform(lo, hi) if hi > lo else -np.inf
    # AIS outages of cooperative vessels (reception gaps or deliberate short switch-offs, not dark vessels)
    outage = {}
    if a.ais_outage_frac > 0:
        rq = np.random.default_rng(70_005 + seed); coop = [m for m in mmsis if m not in dark]
        for m in rq.choice(coop, size=int(round(a.ais_outage_frac * len(coop))), replace=False).tolist():
            st = rq.uniform(times[0], max(times[-1] - a.ais_outage_min * 60, times[0] + 1)); outage[m] = (st, st + a.ais_outage_min * 60)
    is_dark_at = lambda m, tk: m in t_off and tk >= t_off[m]
    silent_at = lambda m, tk: is_dark_at(m, tk) or (m in outage and outage[m][0] <= tk < outage[m][1])
    a.map_pos = getattr(a, 'learned_maps', {}).get(seed)
    a._rng_hi = np.random.default_rng(90_001 + seed)
    sites = None
    if a.persist_n > 0:
        rs = np.random.default_rng(10_007 + seed); W, H = area
        sites = np.c_[rs.uniform(-W / 2, W / 2, a.persist_n), rs.uniform(-H / 2, H / 2, a.persist_n)]
    T = {k: Tracker(k, a) for k in trackers}
    groups = ('all', 'dark', 'ais')
    acc = {(k, g): mm.MOTAccumulator(auto_id=True) for k in trackers for g in groups}
    DETS, AIS, RHO, CANDS_, SNAP, LAB = [], [], [], [], [], []
    first_seen = {}
    prev = None
    for f, tk in enumerate(times):
        truth = truth_at(V, tk)
        for (m, *_) in truth:
            if is_dark_at(m, tk) and m not in first_seen:
                first_seen[m] = f
        dets = simulate_frame(truth, rng, a, area, sites)
        aisd = ais_frame(V, [m for (m, *_) in truth if not silent_at(m, tk)], tk, a, rng)
        labels, snap_d2, cands, rho = associate_ais(dets, aisd, a)
        DETS.append(dets); AIS.append(aisd); RHO.append(rho); CANDS_.append(cands); SNAP.append(snap_d2); LAB.append(labels)
        dt = (tk - prev) if prev is not None else delta_min * 60.0; prev = tk
        ids = np.array([m for (m, *_) in truth]); G = np.array([[x, y] for (_, x, y, _, _) in truth]).reshape(-1, 2)
        isd = np.array([is_dark_at(m, tk) for m in ids], bool)
        for k, tracker in T.items():
            out = tracker.step(dets, labels, dt, f, area)
            hyp = [o[0] for o in out]; Hy = np.array([o[1] for o in out]).reshape(-1, 2)
            for g, sel in (('all', np.ones(len(ids), bool)), ('dark', isd), ('ais', ~isd)):
                Gs = G[sel]
                if len(Gs) and len(Hy):
                    D = np.linalg.norm(Gs[:, None, :] - Hy[None, :, :], axis=2); D[D > a.eval_m] = np.nan
                else:
                    D = np.empty((len(Gs), len(Hy)))
                acc[(k, g)].update(ids[sel].tolist(), hyp, D)
    mh = mm.metrics.create()
    rows = []
    for k in trackers:
        r = dict(tracker=k, delta_min=delta_min, seed=seed)
        s = mh.compute(acc[(k, 'all')], metrics=['mota', 'idf1', 'idp', 'idr', 'num_switches', 'motp',
                                                  'precision', 'recall', 'mostly_tracked', 'num_unique_objects'], name=k)
        r.update(s.iloc[0].to_dict())
        for g in ('dark', 'ais'):
            s = mh.compute(acc[(k, g)], metrics=['idr', 'recall', 'num_switches', 'mostly_tracked', 'num_unique_objects'], name=k)
            r.update({f'{g}_{c}': v for c, v in s.iloc[0].to_dict().items()})
        rows.append(r)
    if not dark_scoring:
        return rows, None
    # ---------------- dark-vessel scoring (all detections of all acquisitions)
    vid = np.array([d[2] for dets in DETS for d in dets])
    frm = np.array([f for f, dets in enumerate(DETS) for _ in dets])
    is_dark = np.array([is_dark_at(v, times[f]) for v, f in zip(vid, frm)], bool)
    snap = np.concatenate([s for s in SNAP]) if len(SNAP) else np.array([])
    hard_snap = np.array([l is None for lab in LAB for l in lab], bool)
    idx = {fj: n for n, fj in enumerate((f, j) for f, dets in enumerate(DETS) for j in range(len(dets)))}
    def temporal_rule(tracks):
        sc = np.zeros(len(vid)); hard = np.zeros(len(vid), bool)
        for tr in tracks:
            n = len(tr.hist); frac = tr.n_ais / n
            for fj in tr.hist:
                sc[idx[fj]] = (1 - frac) + 0.01 * min(n, 10)
                hard[idx[fj]] = n >= a.min_track_len and frac <= a.dark_ais_frac
        return sc, hard
    temporal = np.zeros(len(vid)); hard_temp = np.zeros(len(vid), bool)
    if 'IMM+AIS' in T:
        temporal, hard_temp = temporal_rule(T['IMM+AIS'].all_tracks())
    EM = {}
    # same-track comparison: every rule on both KF-CV tracks and IMM+AIS tracks
    track_sets = [('', T[a.emtv_tracker])] + ([('_immais', T['IMM+AIS'])] if a.same_tracks and 'IMM+AIS' in T and a.emtv_tracker != 'IMM+AIS' else [])
    for suf, trk in track_sets:
        for v, scores in emtv_track_scores(trk.all_tracks(), DETS, AIS, RHO, SNAP, a).items():
            arr = np.full(len(vid), -1e9)
            for fj, sc in scores.items():
                arr[idx[fj]] = sc
            EM[v + suf] = arr
    if a.same_tracks and a.emtv_tracker in T:
        EM['temporal_kfcv'] = temporal_rule(T[a.emtv_tracker].all_tracks())[0]
    if a.emtv_tracker in T:
        sc_c = np.zeros(len(vid))
        for tr in T[a.emtv_tracker].all_tracks():         # causal temporal rule on the same KF-CV tracks
            un = 0
            for kk, (f, j) in enumerate(tr.hist):
                un += LAB[f][j] is None
                sc_c[idx[(f, j)]] = un / (kk + 1) + 0.01 * min(kk + 1, 10)
        EM['temporal_kfcv_c'] = sc_c
    em = EM['emtv']
    nfr = len(times)

    def prf(flag):
        tp = (flag & is_dark).sum(); fp = (flag & ~is_dark).sum(); fn = (~flag & is_dark).sum()
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); return p, r, 2 * p * r / max(p + r, 1e-9)
    d = dict(delta_min=delta_min, seed=seed, n_vessels=len(mmsis), n_dark=len(first_seen), n_frames=nfr,
             n_dark_dets=int(is_dark.sum()), fa_per_pass=float((vid == -1).sum() / max(nfr, 1)))
    for name, p in (('snap', prf(hard_snap)), ('temporal', prf(hard_temp))):
        d.update({f'{name}_P': p[0], f'{name}_R': p[1], f'{name}_F1': p[2]})
    hi = np.array([dd[3] if len(dd) > 3 else True for dets in DETS for dd in dets], bool)
    if getattr(a, 'track_aware', False) and not hi.all() and a.emtv_tracker in T:
        # track-aware alerting: once a track has been associated with AIS, its later detections may raise an alert at the
        # tracking threshold (AIS switched off during an established track); tracks never seen with AIS need the stricter one
        for tr in T[a.emtv_tracker].all_tracks():
            seen = False
            for (f, j) in tr.hist:
                if seen:
                    hi[idx[(f, j)]] = True
                if LAB[f][j] is not None:
                    seen = True
    if not hi.all():
        snap = np.where(hi, snap, -1e9); temporal = np.where(hi, temporal, -1e9)
        EM = {k: np.where(hi, v, -1e9) for k, v in EM.items()}
        d['hi_share'] = float(hi.mean())
    for name, sc in [('snap', snap), ('temporal', temporal)] + list(EM.items()):
        d[f'{name}_AP'] = average_precision(sc, is_dark)
        d[f'{name}_VR1'] = vessel_recall_at_budget(sc, is_dark, vid, nfr, 1.0)
        d[f'{name}_VR02'] = vessel_recall_at_budget(sc, is_dark, vid, nfr, 0.2)
        d[f'{name}_VRall'], d[f'{name}_VR60'], d[f'{name}_latmed'] = vessel_timeliness(sc, is_dark, vid, frm, nfr, 1.0, first_seen, delta_min,
                                                                                         times=None if a.schedule == 'regular' else times)
        if name in ('ipda_snap', 'ipda_snap_c'):
            for b, (v, n) in found_by_bin(sc, is_dark, vid, nfr, 1.0, first_seen, a._bin).items():
                d[f'{name}_found_b{b}'] = v; d[f'n_dark_b{b}'] = n
    d['prevalence'] = float(is_dark.mean())
    if a.plot and delta_min == a.plot_delta and seed == 0:
        plot_map(V, dark, DETS, AIS, em, idx, area, a, threshold_at_budget(em, is_dark, nfr, 1.0))
    return rows, d


def plot_map(V, dark, DETS, AIS, em, idx, area, a, thr):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for m, v in V.items():
        ax.plot(v['x'] / 1e3, v['y'] / 1e3, '-', lw=0.5 if m not in dark else 1.4,
                color='#b8b8b8' if m not in dark else '#d62728', zorder=1 if m not in dark else 3)
    F = min(12, len(DETS))
    xs = [(d[0], d[1], d[2], em[idx[(f, j)]]) for f in range(F) for j, d in enumerate(DETS[f])]
    allx = np.array(xs)
    if len(allx):
        typ = np.where(allx[:, 2] == -1, 0, np.where(np.isin(allx[:, 2], list(dark)), 2, 1))
        for t, (c, mk, lab) in enumerate((('k', '.', 'false alarm'), ('#1f77b4', '.', 'AIS vessel det.'), ('#d62728', 'x', 'dark vessel det.'))):
            s = typ == t
            ax.scatter(allx[s, 0] / 1e3, allx[s, 1] / 1e3, s=10 if mk == '.' else 18, c=c, marker=mk, label=lab, zorder=4)
        s = allx[:, 3] > thr
        ax.scatter(allx[s, 0] / 1e3, allx[s, 1] / 1e3, s=60, facecolors='none', edgecolors='#ff7f0e', lw=1.2,
                   label='EMTV flag (1 FA/pass)', zorder=5)
    ax.set_xlabel('East (km)'); ax.set_ylabel('North (km)'); ax.set_aspect('equal')
    ax.set_xlim(-area[0] / 2e3, area[0] / 2e3); ax.set_ylim(-area[1] / 2e3, area[1] / 2e3)
    ax.legend(fontsize=7, loc='lower left', framealpha=0.9)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, 'track_map.png'), dpi=220); plt.close(fig)


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ais', required=True)
    ap.add_argument('--bbox', type=float, nargs=4, required=True, metavar=('LAT0', 'LAT1', 'LON0', 'LON1'))
    ap.add_argument('--mode', choices=['main', 'sens', 'tune', 'points'], default='main')
    ap.add_argument('--points-json', default=None, help='points mode: list of detector operating points (error models)')
    ap.add_argument('--hours', type=float, default=12); ap.add_argument('--start-hour', type=float, default=6)
    ap.add_argument('--deltas', type=float, nargs='+', default=[5, 15, 30, 60, 180])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--out', default='results_v2')
    ap.add_argument('--detector', choices=sorted(PRESETS), default='rfdetr')
    ap.add_argument('--dark-frac', type=float, default=0.10)
    ap.add_argument('--ais-window-s', type=float, default=300.0)
    ap.add_argument('--ais-vel-noise', type=float, default=0.3, help='std of AIS velocity error (m/s)')
    ap.add_argument('--az-shift-s', type=float, default=70.0)
    ap.add_argument('--q-kf', type=float, default=0.005); ap.add_argument('--q-low', type=float, default=0.005)
    ap.add_argument('--q-high', type=float, default=0.05); ap.add_argument('--params', default=None,
                    help='JSON with tuned q_kf/q_low/q_high (from --mode tune)')
    ap.add_argument('--vmax', type=float, default=12.0); ap.add_argument('--confirm', type=int, default=3)
    ap.add_argument('--max-miss', type=int, default=3); ap.add_argument('--min-track-len', type=int, default=3)
    ap.add_argument('--dark-ais-frac', type=float, default=0.2)
    ap.add_argument('--emtv-tracker', default='KF-CV', choices=list(TRACKERS))
    ap.add_argument('--eval-m', type=float, default=1000.0)
    ap.add_argument('--az-scales', type=float, nargs='+', default=[0.25, 0.5, 1.0])
    ap.add_argument('--fa-scales', type=float, nargs='+', default=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument('--dup-rate', type=float, default=0.0,
                    help='probability that a detected vessel produces a second (duplicate) detection')
    ap.add_argument('--persist-n', type=int, default=0, help='number of persistent clutter sites in the area')
    ap.add_argument('--persist-pd', type=float, default=0.8, help='probability a persistent site is detected per pass')
    ap.add_argument('--same-tracks', action='store_true',
                    help='also score every rule on IMM+AIS tracks and the temporal rule on KF-CV tracks')
    ap.add_argument('--learn-map-from', default=None, help='AIS file of an earlier day used to learn a clutter map')
    ap.add_argument('--learn-q', type=float, default=0.5, help='min share of passes with an unexplained detection to map a location')
    ap.add_argument('--learn-delta', type=float, default=15.0, help='revisit interval (min) on the learning day')
    ap.add_argument('--hi-pd', type=float, default=1.0, help='dual threshold: Pd_hi / Pd_lo (vessel detections passing the verification threshold)')
    ap.add_argument('--hi-fa', type=float, default=1.0, help='dual threshold: lambda_hi / lambda_lo (clutter passing the verification threshold)')
    ap.add_argument('--mask-frac', type=float, default=0.0,
                    help='share of persistent sites in a clutter map (e.g. infrastructure database); detections near them are removed')
    ap.add_argument('--size-pd', type=float, nargs=5, default=None, help='P_d per vessel length quintile (smallest first)')
    ap.add_argument('--size-hi', type=float, nargs=5, default=None, help='alert-threshold pass rate per length quintile')
    ap.add_argument('--dark-small-w', type=float, default=1.0, help='weight of the two smallest length quintiles when choosing dark vessels')
    ap.add_argument('--dark-onset', choices=['start', 'random'], default='start', help='dark all day, or AIS switched off at a random time')
    ap.add_argument('--ais-outage-frac', type=float, default=0.0, help='share of cooperative vessels with one AIS outage')
    ap.add_argument('--ais-outage-min', type=float, default=60.0, help='duration of a cooperative AIS outage (minutes)')
    ap.add_argument('--schedule', choices=['regular', 'random'], default='regular', help='regular passes, or exponential gaps with mean delta')
    ap.add_argument('--tag', default='', help='free label copied into the output rows')
    ap.add_argument('--track-aware', action='store_true',
                    help='dual threshold: tracks with earlier AIS association alert at the tracking threshold')
    ap.add_argument('--plot', action='store_true'); ap.add_argument('--plot-delta', type=float, default=15)
    ap.add_argument('--presets-json', default=None,
                    help='final_ckpt_results.json from the HPC; its <model>_final error models replace the presets')
    a = ap.parse_args()
    if a.presets_json:
        em_json = json.load(open(a.presets_json))['error_models']
        for name in list(PRESETS):
            key = f'{name}_final'
            if key in em_json:
                PRESETS[name] = {k: float(em_json[key][k]) for k in ('pd', 'fa_per_km2', 'sigma_range_m', 'sigma_az_m')}
        print('error models from', a.presets_json, PRESETS, flush=True)
    for k, v in PRESETS[a.detector].items():
        setattr(a, k, v)
    if a.params and os.path.exists(a.params):
        for k, v in json.load(open(a.params)).items():
            setattr(a, k, v)
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    df, t0 = load_ais(a.ais, a.bbox, a.hours, a.start_hour)
    V, area = prepare_tracks(df, a.bbox)
    print(f'[{a.mode}] detector={a.detector} | AIS {len(df):,} fixes, {len(V)} vessels, '
          f'{area[0]/1e3:.0f}x{area[1]/1e3:.0f} km, from {pd.to_datetime(t0, unit="s")} | '
          f'q_kf={a.q_kf} q_low={a.q_low} q_high={a.q_high}', flush=True)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    if a.learn_map_from:
        dfl, t0l = load_ais(a.learn_map_from, a.bbox, a.hours, a.start_hour)
        Vl, _ = prepare_tracks(dfl, a.bbox)
        a.learned_maps = {}
        for sd in a.seeds:
            m = learn_clutter_map(Vl, area, t0l, a, sd); a.learned_maps[sd] = m
            if a.persist_n > 0:
                rs = np.random.default_rng(10_007 + sd)
                S = np.c_[rs.uniform(-area[0] / 2, area[0] / 2, a.persist_n), rs.uniform(-area[1] / 2, area[1] / 2, a.persist_n)]
                cov = ((((S[:, None, 0] - m[None, :, 0]) / a.sigma_range_m) ** 2 + ((S[:, None, 1] - m[None, :, 1]) / a.sigma_az_m) ** 2) < 9.0).any(1).mean() if len(m) else 0.0
            else:
                cov = float('nan')
            print(f'  learned clutter map (seed {sd}): {len(m)} entries, covering {cov:.0%} of the persistent sites', flush=True)

    if a.mode == 'tune':
        res = []
        for q in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02):
            b = copy.copy(a); b.q_kf = q
            for dm, s in itertools.product(a.deltas, a.seeds):
                Track._id = 0; r, _ = run(V, area, t0, b, dm, s, trackers=('KF-CV',), dark_scoring=False)
                res.append(dict(tracker='KF-CV', q_kf=q, q_low=None, q_high=None, delta=dm, seed=s, idf1=r[0]['idf1']))
        for ql, qh in itertools.product((0.0005, 0.001, 0.002, 0.005), (0.01, 0.02, 0.05, 0.1)):
            if qh <= ql:
                continue
            b = copy.copy(a); b.q_low, b.q_high = ql, qh
            for dm, s in itertools.product(a.deltas, a.seeds):
                Track._id = 0; r, _ = run(V, area, t0, b, dm, s, trackers=('IMM',), dark_scoring=False)
                res.append(dict(tracker='IMM', q_kf=None, q_low=ql, q_high=qh, delta=dm, seed=s, idf1=r[0]['idf1']))
            print(f'  IMM q_low={ql} q_high={qh} done', flush=True)
        R = pd.DataFrame(res); R.to_csv(f'{a.out}/tune_all.csv', index=False)
        kf = R[R.tracker == 'KF-CV'].groupby('q_kf').idf1.mean()
        im = R[R.tracker == 'IMM'].groupby(['q_low', 'q_high']).idf1.mean()
        best = dict(q_kf=float(kf.idxmax()), q_low=float(im.idxmax()[0]), q_high=float(im.idxmax()[1]))
        json.dump(best, open(f'{a.out}/best_params.json', 'w'), indent=1)
        print('\n=== tuning (mean IDF1 over deltas and seeds) ===\nKF-CV:\n' + kf.round(3).to_string()
              + '\nIMM:\n' + im.round(3).to_string() + f'\nBEST: {best}')

    elif a.mode == 'points':
        # operating-point study: one simulated error model per detector operating point
        pts = json.load(open(a.points_json)); rows = []
        for n_pt, p in enumerate(pts):
            b = copy.copy(a)
            for k in ('pd', 'fa_per_km2', 'sigma_range_m', 'sigma_az_m', 'dup_rate'):
                setattr(b, k, float(p[k]))
            b.hi_pd = float(p.get('hi_pd', 1.0)); b.hi_fa = float(p.get('hi_fa', 1.0))
            b.size_pd = p.get('size_pd', a.size_pd); b.size_hi = p.get('size_hi', a.size_hi)
            b.track_aware = bool(p.get('track_aware', a.track_aware))
            for dm, s in itertools.product(a.deltas, a.seeds):
                Track._id = 0; r, d = run(V, area, t0, b, dm, s)
                row = {k: v for k, v in p.items() if not isinstance(v, (dict, list))}
                row.update({k: v for k, v in d.items() if k.endswith(('_AP', '_VR1', '_VRall', '_VR60', '_latmed')) or '_found_b' in k or k.startswith('n_dark')
                            or k in ('delta_min', 'seed', 'fa_per_pass', 'prevalence', 'hi_share', 'n_frames')})
                row['tag'] = a.tag
                for x in r:
                    row[f'idf1_{x["tracker"]}'] = x['idf1']
                rows.append(row)
            last = pd.DataFrame(rows[-len(a.deltas) * len(a.seeds):])
            print(f'  [{n_pt + 1}/{len(pts)}] {p["name"]}: AP50 {p.get("AP50", float("nan")):.3f} Pd {b.pd:.3f} lambda {b.fa_per_km2:.5f} '
                  f'-> selected AP {last.ipda_snap_AP.mean():.3f}, IDF1 IMM+AIS {last["idf1_IMM+AIS"].mean():.3f}', flush=True)
            pd.DataFrame(rows).to_csv(f'{a.out}/points_all_runs.csv', index=False)

    elif a.mode == 'sens':
        mot, dark = [], []
        for azs, fas in itertools.product(a.az_scales, a.fa_scales):
            b = copy.copy(a); b.sigma_az_m = a.sigma_az_m * azs; b.fa_per_km2 = a.fa_per_km2 * fas
            for dm, s in itertools.product(a.deltas, a.seeds):
                Track._id = 0; r, d = run(V, area, t0, b, dm, s)
                for x in r:
                    x.update(az_scale=azs, fa_scale=fas)
                d.update(az_scale=azs, fa_scale=fas); mot += r; dark.append(d)
            print(f'  az x{azs} fa x{fas}: dark AP emtv {np.mean([x["emtv_AP"] for x in dark[-len(a.seeds):]]):.3f} '
                  f'snap {np.mean([x["snap_AP"] for x in dark[-len(a.seeds):]]):.3f}', flush=True)
        M = pd.DataFrame(mot); D = pd.DataFrame(dark)
        M.to_csv(f'{a.out}/sens_mot_all.csv', index=False); D.to_csv(f'{a.out}/sens_dark_all.csv', index=False)
        print('\n=== Sensitivity: tracking (IDF1 all / IDR dark) ===')
        print(M[M.tracker.isin(['KF-CV', 'IMM+AIS'])].groupby(['delta_min', 'az_scale', 'fa_scale', 'tracker'])[['idf1', 'dark_idr']].mean().round(3).unstack('tracker').to_string())
        print('\n=== Sensitivity: dark vessels (AP and vessel recall at 1 FA/pass) ===')
        print(D.groupby(['delta_min', 'az_scale', 'fa_scale'])[['snap_AP', 'temporal_AP', 'emtv_AP', 'snap_VR1', 'temporal_VR1', 'emtv_VR1']].mean().round(3).to_string())

    else:
        mot, dark = [], []
        for dm in a.deltas:
            for s in a.seeds:
                Track._id = 0; r, d = run(V, area, t0, a, dm, s)
                mot += r; dark.append(d)
                best = max(r, key=lambda x: x['idf1'])
                print(f'  delta={dm:>5.0f} seed={s}: best IDF1 {best["idf1"]:.3f} ({best["tracker"]}) | dark AP '
                      f'snap {d["snap_AP"]:.3f} temporal {d["temporal_AP"]:.3f} EMTV {d["emtv_AP"]:.3f}', flush=True)
        M = pd.DataFrame(mot); D = pd.DataFrame(dark)
        M.to_csv(f'{a.out}/mot_all_runs.csv', index=False); D.to_csv(f'{a.out}/dark_all_runs.csv', index=False)
        c1 = ['mota', 'idf1', 'num_switches', 'motp', 'precision', 'recall']
        c2 = ['dark_idr', 'dark_num_switches', 'dark_mostly_tracked', 'ais_idr']
        print('\n=== MOT summary: mean (std over seeds); MOTP in metres ===')
        g = M.groupby(['delta_min', 'tracker'])
        print((g[c1].mean().round(3).astype(str) + ' (' + g[c1].std().round(3).astype(str) + ')').to_string())
        print('\n=== Identity recall by vessel group (mean) ===')
        print(g[c2].mean().round(3).to_string())
        cd = ['fa_per_pass', 'n_dark_dets', 'prevalence', 'snap_AP', 'temporal_AP', 'emtv_AP',
              'snap_VR1', 'temporal_VR1', 'emtv_VR1', 'snap_VR02', 'emtv_VR02']
        ca = ['emtv_AP', 'emtv_noRel_AP', 'emtv_noId_AP', 'ipda_snap_AP', 'emtv_VR1', 'emtv_noRel_VR1', 'emtv_noId_VR1', 'ipda_snap_VR1']
        h = D.groupby('delta_min')
        print('\n=== Dark vessels: mean (std); AP = detection-level average precision; VR1/VR02 = share of dark vessels found at 1 / 0.2 false alerts per pass ===')
        print((h[cd].mean().round(3).astype(str) + ' (' + h[cd].std().round(3).astype(str) + ')').to_string())
        print('\n=== EMTV ablation: mean (std); noRel = no reliability weighting, noId = no identity consistency, '
              'ipda_snap = temporal existence + single-acquisition AIS (IPDA-style) ===')
        print((h[ca].mean().round(3).astype(str) + ' (' + h[ca].std().round(3).astype(str) + ')').to_string())
    json.dump({k: v for k, v in vars(a).items()} | dict(n_vessels=len(V), n_fixes=len(df)),
              open(f'{a.out}/config_{a.mode}.json', 'w'), indent=1, default=str)
    print(f'\ndone in {time.time() - t_start:.0f} s -> {a.out}/', flush=True)


if __name__ == '__main__':
    main()