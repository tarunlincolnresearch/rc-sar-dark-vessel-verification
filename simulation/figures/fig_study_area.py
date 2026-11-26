"""Study areas and one representative acquisition.
(a) The three sea areas over the AIS traffic of 1 March 2024 (06:00-18:00 UTC; every 20th report shown).
(b) Kattegat: real AIS tracks of the Class A vessels used in Stage 2 (grey) and one acquisition at 12:00 UTC drawn
    with the RF-DETR error model (P_d = 0.882, lambda = 6.9e-4 per km2, sigma_rg = 22 m, sigma_az = 366 m) and
    10% of vessels dark, using the same vessel filter as the simulator. The draw shown is the one of 200
    whose numbers of missed vessels, false alarms and dark vessels are closest to their expected values.
Reads ais_data/aisdk-2024-03-01.csv once and caches the filtered reports in paper_figs/ais_0301.pkl."""
import sys, os; sys.path.insert(0, 'paper_figs')
import numpy as np, pandas as pd
from paper_style import plt, DOUBLE, OI, VESSEL, panel, save
import cartopy.crs as ccrs, cartopy.feature as cfeature

CACHE = 'paper_figs/ais_0301.pkl'
if not os.path.exists(CACHE):
    cols = ['# Timestamp', 'Type of mobile', 'MMSI', 'Latitude', 'Longitude']; parts = []
    for ch in pd.read_csv('ais_data/aisdk-2024-03-01.csv', usecols=cols, chunksize=2_000_000):
        ch = ch[(ch['Type of mobile'] == 'Class A') & ch.Latitude.between(54.0, 58.5) & ch.Longitude.between(3.5, 15.5)]
        parts.append(ch)
    a = pd.concat(parts); a['t'] = pd.to_datetime(a['# Timestamp'], format='%d/%m/%Y %H:%M:%S')
    a = a[(a.t.dt.hour >= 6) & (a.t.dt.hour < 18)][['t', 'MMSI', 'Latitude', 'Longitude']]
    a.to_pickle(CACHE); print('cached', len(a), 'reports')
a = pd.read_pickle(CACHE)
AREAS = {'Kattegat': (56.0, 57.0, 10.8, 12.6), 'Øresund': (55.4, 56.1, 12.3, 13.0), 'North Sea': (55.0, 56.6, 5.5, 8.0)}
LAND = os.environ.get('NO_LAND') is None
pc = ccrs.PlateCarree()
fig = plt.figure(figsize=(DOUBLE, 3.15))
ax1 = fig.add_axes([0.0, 0.0, 0.46, 0.94], projection=ccrs.LambertConformal(central_longitude=9.5, central_latitude=56))
ax2 = fig.add_axes([0.52, 0.0, 0.48, 0.94], projection=ccrs.LambertConformal(central_longitude=11.7, central_latitude=56.5))
for ax in (ax1, ax2):
    if LAND:
        ax.add_feature(cfeature.NaturalEarthFeature('physical', 'land', '10m'), facecolor='#EDEDED', edgecolor='#9A9A9A', lw=0.4, zorder=0)
    ax.set_facecolor('white')
# (a) overview
ax1.set_extent([4.2, 14.8, 54.3, 58.2], crs=pc)
s = a.iloc[::20]; ax1.scatter(s.Longitude, s.Latitude, s=0.15, color=OI['blue'], alpha=0.25, lw=0, transform=pc, rasterized=True)
for n, (la0, la1, lo0, lo1) in AREAS.items():
    e = np.linspace(0, 1, 50)                         # densified edges so the boxes follow the projection
    bx = np.r_[lo0 + (lo1 - lo0) * e, np.full(50, lo1), lo1 - (lo1 - lo0) * e, np.full(50, lo0)]
    by = np.r_[np.full(50, la0), la0 + (la1 - la0) * e, np.full(50, la1), la1 - (la1 - la0) * e]
    ax1.plot(bx, by, color=OI['vermillion'], lw=1.2, transform=pc)
    tx, ty, ha = {'Kattegat': (lo1 + 0.15, la1 - 0.05, 'left'), 'Øresund': (lo1 + 0.15, la0 + 0.15, 'left'),
                  'North Sea': (lo0 + 0.1, la1 + 0.12, 'left')}[n]
    ax1.text(tx, ty, n, transform=pc, fontsize=7, ha=ha, va='bottom', color='black')
g = ax1.gridlines(crs=pc, draw_labels=True, lw=0.3, color='#CCCCCC', x_inline=False, y_inline=False)
g.top_labels = g.right_labels = False; g.xlabel_style = {'size': 6, 'rotation': 0}; g.ylabel_style = {'size': 6}
panel(ax1, 'a', x=0.0, y=1.01)
# (b) Kattegat, one acquisition
la0, la1, lo0, lo1 = AREAS['Kattegat']; k = a[a.Latitude.between(la0, la1) & a.Longitude.between(lo0, lo1)]
cnt = k.groupby('MMSI').size(); k = k[k.MMSI.isin(cnt[cnt >= 10].index)].sort_values(['MMSI', 't'])
for _, v in k.groupby('MMSI'):
    ax2.plot(v.Longitude.values, v.Latitude.values, color='#B5B5B5', lw=0.35, transform=pc, zorder=1)
T0 = pd.Timestamp('2024-03-01 12:00:00'); pos = []
for m, v in k.groupby('MMSI'):
    v = v.set_index('t').sort_index()
    before, after = v[v.index <= T0].tail(1), v[v.index >= T0].head(1)
    if len(before) and len(after) and (after.index[0] - before.index[0]) <= pd.Timedelta('10min'):
        w = 0 if after.index[0] == before.index[0] else (T0 - before.index[0]) / (after.index[0] - before.index[0])
        pos.append((m, (1 - w) * before.Latitude.iloc[0] + w * after.Latitude.iloc[0], (1 - w) * before.Longitude.iloc[0] + w * after.Longitude.iloc[0]))
P = pd.DataFrame(pos, columns=['MMSI', 'lat', 'lon'])
allm = cnt[cnt >= 10].index.values
km_lat, km_lon = 111.0, 111.0 * np.cos(np.deg2rad(56.5)); area = (la1 - la0) * km_lat * (lo1 - lo0) * km_lon
def draw(seed):
    r = np.random.default_rng(seed); Q = P.copy()
    dark = set(r.choice(allm, size=int(round(0.1 * len(allm))), replace=False))
    Q['dark'] = Q.MMSI.isin(dark); Q['det'] = r.random(len(Q)) < 0.882
    Q['dlat'] = Q.lat + r.normal(0, 0.366, len(Q)) / km_lat; Q['dlon'] = Q.lon + r.normal(0, 0.022, len(Q)) / km_lon
    n = r.poisson(6.9e-4 * area); return Q, n, r.uniform(la0, la1, n), r.uniform(lo0, lo1, n)
exp_miss, exp_fa, exp_dark = (1 - 0.882) * len(P), 6.9e-4 * area, 0.1 * len(P)
def score(seed):                                   # distance of a draw from the expected counts
    Q, n, _, _ = draw(seed)
    return abs((~Q.det).sum() - exp_miss) / exp_miss + abs(n - exp_fa) / exp_fa + abs(Q.dark.sum() - exp_dark) / exp_dark
SEED = min(range(200), key=score)
P, nfa, fa_lat, fa_lon = draw(SEED)
print(f'representative draw: seed {SEED} | expected missed {exp_miss:.1f}, false alarms {exp_fa:.1f}, dark {exp_dark:.1f}')
ax2.set_extent([lo0, lo1, la0, la1], crs=pc)
d = P[P.det & ~P.dark]; ax2.scatter(d.dlon, d.dlat, s=9, color=VESSEL['ais'], transform=pc, zorder=3, lw=0, label=f'cooperative vessel, detected ({len(d)})')
d = P[P.det & P.dark]; ax2.scatter(d.dlon, d.dlat, s=22, marker='^', color=VESSEL['dark'], transform=pc, zorder=4, lw=0, label=f'dark vessel, detected ({len(d)})')
d = P[~P.det]; ax2.scatter(d.lon, d.lat, s=12, facecolors='none', edgecolors='black', lw=0.5, transform=pc, zorder=3, label=f'vessel missed ({len(d)})')
ax2.scatter(fa_lon, fa_lat, s=16, marker='x', color='black', lw=0.7, transform=pc, zorder=3, label=f'false alarm ({nfa})')
g = ax2.gridlines(crs=pc, draw_labels=True, lw=0.3, color='#CCCCCC', x_inline=False, y_inline=False)
g.top_labels = g.right_labels = False; g.xlabel_style = {'size': 6, 'rotation': 0}; g.ylabel_style = {'size': 6}
ax2.legend(loc='lower left', fontsize=6, frameon=True, framealpha=0.9, edgecolor='none', handletextpad=0.3, borderpad=0.4)
panel(ax2, 'b', x=0.0, y=1.01)
print(f'Kattegat: {len(allm)} vessels, {len(P)} present at 12:00, {int(P.dark.sum())} dark present, {nfa} false alarms')
save(fig, 'fig_study_area')
