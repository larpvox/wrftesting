from __future__ import annotations
import glob
import json
import os
import sys
import time
from datetime import datetime, timedelta
import numpy as np

class wrfout:
    G = 9.81
    RD, CP = (287.0, 1004.5)

    @staticmethod
    def _open(path):
        try:
            import warnings
            from scipy.io import netcdf_file
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                f = netcdf_file(path, 'r', mmap=False)
            return ({k: v.data.copy() for k, v in f.variables.items()}, dict(f._attributes))
        except Exception:
            import netCDF4
            with netCDF4.Dataset(path) as f:
                f.set_auto_mask(False)
                return ({k: f.variables[k][:] for k in f.variables}, {a: f.getncattr(a) for a in f.ncattrs()})
G = wrfout.G
RD, CP = (wrfout.RD, wrfout.CP)
ECHO_M = 1000.0
TOPS_DBZ = (18.0, 30.0)
M10_K = 263.15
LOW_CLOUD_M = 3657.6
Q_CLOUD = 1e-05
R_LIQ, R_ICE = (1e-05, 3e-05)
RHO_W, RHO_I = (1000.0, 917.0)
LOW_WIND_M = (250.0, 500.0)
WAVE_M = (3000.0, 4000.0, 5000.0)
TAU_MAX = 327.0
ECHO = ('u1', 0.5, -32.5)
PACK = {'echo_comp': ECHO, 'echo_1km': ECHO, 'echo_m10': ECHO, 'etop18': ('u2', 1.0, 0.0), 'etop30': ('u2', 1.0, 0.0), 't2': ('i2', 0.01, 273.15), 'td2': ('i2', 0.01, 273.15), 'u10': ('i2', 0.01, 0.0), 'v10': ('i2', 0.01, 0.0), 'psfc': ('i2', 2.0, 80000.0), 'rain': ('u2', 0.01, 0.0), 'wspd10max': ('i2', 0.01, 0.0), 'w_up_max': ('i2', 0.01, 0.0), 'lpi': ('i2', 0.1, 0.0), 'refmax_1km': ECHO, 'comp_max': ECHO, 'refd_max': ECHO, 'lpi_max': ('i2', 0.1, 0.0), 'wspd10max_h': ('i2', 0.01, 0.0), 'w_up_max_h': ('i2', 0.01, 0.0), 'uh_max': ('i2', 0.1, 0.0), 'grpl_max': ('i2', 0.01, 0.0), 'ctop': ('u2', 1.0, 0.0), 'tau': ('i2', 0.01, 0.0), 'cbase': ('u2', 1.0, 0.0), 'cf_low': ('u1', 0.004, 0.0), 'cf_all': ('u1', 0.004, 0.0), 'u250': ('i2', 0.01, 0.0), 'v250': ('i2', 0.01, 0.0), 'u500': ('i2', 0.01, 0.0), 'v500': ('i2', 0.01, 0.0), 'pblh': ('u2', 1.0, 0.0), 'hfx': ('i2', 0.1, 0.0), 'lh': ('i2', 0.1, 0.0), 'olr': ('i2', 0.1, 0.0), 'sw': ('i2', 0.1, 0.0), 'w3000': ('i2', 0.01, 0.0), 'w4000': ('i2', 0.01, 0.0), 'w5000': ('i2', 0.01, 0.0), 'ts_t2': ('i2', 0.01, 273.15), 'ts_td2': ('i2', 0.01, 273.15), 'ts_u10': ('i2', 0.01, 0.0), 'ts_v10': ('i2', 0.01, 0.0), 'ts_psfc': ('i2', 2.0, 80000.0), 'ts_rain': ('u2', 0.01, 0.0)}
FRAME5 = ('echo_comp', 'echo_1km', 'echo_m10', 'etop18', 'etop30', 't2', 'td2', 'u10', 'v10', 'psfc', 'rain', 'wspd10max', 'w_up_max', 'lpi')
FRAME15 = ('ctop', 'tau', 'cbase', 'cf_low', 'cf_all', 'u250', 'v250', 'u500', 'v500', 'pblh', 'hfx', 'lh', 'olr', 'sw')
HOURLY = (('refmax_1km', 'echo_1km'), ('comp_max', 'echo_comp'), ('refd_max', 'REFD_MAX'), ('lpi_max', 'lpi'), ('wspd10max_h', 'wspd10max'), ('w_up_max_h', 'w_up_max'), ('uh_max', 'UP_HELI_MAX'), ('grpl_max', 'GRPL_MAX'))
STAMP = '%Y-%m-%d_%H:%M:%S'

def _fill(name):
    info = np.iinfo(np.dtype(PACK[name][0]))
    return int(info.max if info.min == 0 else info.min)

def pack(name, a):
    dt, scale, off = PACK[name]
    info = np.iinfo(np.dtype(dt))
    fill = _fill(name)
    lo, hi = (0, info.max - 1) if info.min == 0 else (info.min + 1, info.max)
    a = np.asarray(a, np.float64)
    q = np.round((a - off) / scale)
    out = np.where(np.isfinite(q), np.clip(q, lo, hi), fill)
    if (dt, scale, off) != ECHO:
        out = np.where(np.isfinite(q) & ((q < lo) | (q > hi)), fill, out)
    return out.astype(dt)

def unpack(name, q, meta=None):
    scale, off, fill = (meta or {}).get(name) or (PACK[name][1], PACK[name][2], _fill(name))
    a = off + scale * np.asarray(q, np.float32)
    return np.where(np.asarray(q) == fill, np.nan, a).astype(np.float32)

def when_of(path):
    return datetime.strptime(os.path.basename(path).split('_', 2)[2][:19], STAMP)

def _raw(v, name):
    a = np.asarray(v[name])
    return a[0] if a.ndim >= 3 and a.shape[0] == 1 else a

def _first_index(mask):
    return (np.argmax(mask, axis=0), mask.any(axis=0))

def at_height(f, z, h):
    nz = z.shape[0]
    h = np.broadcast_to(np.asarray(h, np.float64), z.shape[1:])
    k1, above = _first_index(z >= h[None])
    k1 = np.where(above, np.maximum(k1, 1), nz - 1)
    k0 = k1 - 1
    g = lambda a, k: np.take_along_axis(a, k[None], 0)[0]
    z0, z1, f0, f1 = (g(z, k0), g(z, k1), g(f, k0), g(f, k1))
    w = np.clip((h - z0) / np.maximum(z1 - z0, 1e-06), 0.0, 1.0)
    out = f0 + w * (f1 - f0)
    return np.where(above, out, np.nan)

def at_crossing(f, c, value):
    below, any_ = _first_index(c <= value)
    k1 = np.maximum(below, 1)
    k0 = k1 - 1
    g = lambda a, k: np.take_along_axis(a, k[None], 0)[0]
    c0, c1, f0, f1 = (g(c, k0), g(c, k1), g(f, k0), g(f, k1))
    w = np.clip((c0 - value) / np.where(np.abs(c0 - c1) > 1e-09, c0 - c1, 1.0), 0.0, 1.0)
    out = np.where(below == 0, g(f, np.zeros_like(below)), f0 + w * (f1 - f0))
    return np.where(any_, out, np.nan)

def echo_top(dbz, z, thr):
    nz = dbz.shape[0]
    hit = dbz >= thr
    top = nz - 1 - np.argmax(hit[::-1], axis=0)
    any_ = hit.any(axis=0)
    g = lambda a, k: np.take_along_axis(a, k[None], 0)[0]
    up = np.minimum(top + 1, nz - 1)
    d0, d1, z0, z1 = (g(dbz, top), g(dbz, up), g(z, top), g(z, up))
    w = np.where((up > top) & (d0 > d1), np.clip((d0 - thr) / np.maximum(d0 - d1, 1e-06), 0, 1), 0.0)
    return np.where(any_, z0 + w * (z1 - z0), np.nan)

def earth(u, v, sa, ca):
    return (u * ca - v * sa, v * ca + u * sa)

def td_k(q, p):
    e = np.maximum(q, 1e-08) * p / (0.622 + 0.378 * q) / 100.0
    lg = np.log(e / 6.112)
    return 243.5 * lg / (17.67 - lg) + 273.15

class State:

    def __init__(self, path, wave=False):
        self.path, self.when = (path, when_of(path))
        v, _ = wrfout._open(path)
        r = lambda k: np.asarray(_raw(v, k), np.float64)
        zw = (r('PH') + r('PHB')) / G
        self.zw = zw
        self.z = 0.5 * (zw[:-1] + zw[1:])
        self.hgt = r('HGT')
        self.agl = self.z - self.hgt[None]
        p = r('P') + r('PB')
        self.t = (r('T') + 300.0) * (p / 100000.0) ** (RD / CP)
        self.v, self.p, self.wave = (v, p, wave)

    def cut(self):
        v, r = (self.v, lambda k: np.asarray(_raw(self.v, k), np.float64))
        out = {}
        q = lambda k: np.maximum(r(k), 0.0) if k in v else np.zeros_like(self.t)
        qc, qi, qs, qv = (q('QCLOUD'), q('QICE'), q('QSNOW'), q('QVAPOR'))
        # The boundary layer scheme's own cloud (MYNN, icloud_bl: shallow cumulus and stratocumulus the grid doesn't
        # resolve) where the history has it: the larger of it and the resolved cloud, never both counted.
        qc, qi = (np.maximum(qc, q('QC_BL')), np.maximum(qi, q('QI_BL')))
        rho = self.p / (RD * self.t * (1.0 + 0.608 * qv))
        dz = np.diff(self.zw, axis=0)
        tau = 1.5 * rho * dz * (qc / (RHO_W * R_LIQ) + (qi + qs) / (RHO_I * R_ICE))
        down = np.cumsum(tau[::-1], axis=0)
        reach = down >= 1.0
        k, any_ = _first_index(reach)
        kk = tau.shape[0] - 1 - k
        g = lambda a, i: np.take_along_axis(a, i[None], 0)[0]
        before = np.where(k > 0, g(down, np.maximum(k - 1, 0)), 0.0)
        lay = g(tau, kk)
        frac = np.clip((1.0 - before) / np.maximum(lay, 1e-12), 0.0, 1.0)
        top = g(self.zw, kk + 1) - frac * g(dz, kk)
        out['ctop'] = np.where(any_, top, np.nan)
        out['tau'] = np.minimum(tau.sum(axis=0), TAU_MAX)
        kb, anyb = _first_index(qc + qi >= Q_CLOUD)
        out['cbase'] = np.where(anyb, np.maximum(g(self.agl, kb), 0.0), np.nan)
        cf = np.clip(r('CLDFRA'), 0, 1) if 'CLDFRA' in v else (qc + qi >= Q_CLOUD).astype(np.float64)
        out['cf_low'] = np.where(self.agl <= LOW_CLOUD_M, cf, 0.0).max(axis=0)
        out['cf_all'] = cf.max(axis=0)
        u, vv = (r('U'), r('V'))
        um, vm = (0.5 * (u[..., :-1] + u[..., 1:]), 0.5 * (vv[..., :-1, :] + vv[..., 1:, :]))
        ue, ve = earth(um, vm, r('SINALPHA'), r('COSALPHA'))
        for h in LOW_WIND_M:
            out[f'u{h:.0f}'], out[f'v{h:.0f}'] = (at_height(ue, self.agl, h), at_height(ve, self.agl, h))
        for k2, name in (('pblh', 'PBLH'), ('hfx', 'HFX'), ('lh', 'LH'), ('olr', 'OLR'), ('sw', 'SWDOWN')):
            out[k2] = r(name) if name in v else np.full(self.hgt.shape, np.nan)
        if self.wave:
            w = r('W')
            wm = 0.5 * (w[:-1] + w[1:])
            for h in WAVE_M:
                out[f'w{h:.0f}'] = at_height(wm, self.z, h)
        return out

def cut_frame(path, state):
    v, _ = wrfout._open(path)
    r = lambda k: np.asarray(_raw(v, k), np.float64)
    shape = r('XLAT').shape
    nan = np.full(shape, np.nan)
    out = {}
    if 'REFL_10CM' in v:
        dbz = r('REFL_10CM')
        out['echo_comp'] = dbz.max(axis=0)
        if state is not None and state.z.shape == dbz.shape:
            out['echo_1km'] = at_height(dbz, state.agl, ECHO_M)
            out['echo_m10'] = at_crossing(dbz, state.t, M10_K)
            for thr in TOPS_DBZ:
                out[f'etop{thr:.0f}'] = echo_top(dbz, state.z, thr)
    sa, ca = (r('SINALPHA'), r('COSALPHA'))
    out['t2'] = r('T2')
    out['td2'] = td_k(r('Q2'), r('PSFC'))
    out['u10'], out['v10'] = earth(r('U10'), r('V10'), sa, ca)
    out['psfc'] = r('PSFC')
    out['rain'] = r('RAINNC') + (r('RAINC') if 'RAINC' in v else 0.0)
    for k, name in (('wspd10max', 'WSPD10MAX'), ('w_up_max', 'W_UP_MAX'), ('lpi', 'LPI'), ('REFD_MAX', 'REFD_MAX'), ('UP_HELI_MAX', 'UP_HELI_MAX'), ('GRPL_MAX', 'GRPL_MAX')):
        out[k] = r(name) if name in v else nan
    for k in FRAME5:
        out.setdefault(k, nan)
    statics = {'lat': r('XLAT'), 'lon': r('XLONG'), 'hgt': r('HGT')}
    if 'LANDMASK' in v:
        statics['land'] = r('LANDMASK')
    return (out, statics)

def _part_name(t, kind):
    return f'{t:%Y%m%d%H%M}.{kind}.npz'
STATE_AGE = timedelta(minutes=10)

def cut(run, domain='d02', wave=False, delete=False, only=None, final=None, log=print):
    parts = os.path.join(run, 'reduced')
    os.makedirs(parts, exist_ok=True)
    hist = sorted(glob.glob(os.path.join(run, f'wrfout_{domain}_*')), key=when_of)
    three = sorted(((when_of(p), p) for p in glob.glob(os.path.join(run, f'wrf3d_{domain}_*'))))
    if only is not None:
        only = set(map(os.path.abspath, only))
    if final is None:
        final = only is None
    want = lambda p: only is None or os.path.abspath(p) in only
    cache, done = ({}, [])

    def state_of(path):
        if path not in cache:
            cache.clear()
            cache[path] = State(path, wave)
        return cache[path]

    def state_at(t):
        best = None
        for when, p in three:
            if when > t:
                break
            best = (when, p)
        if best is None or t - best[0] > STATE_AGE:
            return None
        return state_of(best[1])
    events = sorted([(t, 0, p) for t, p in three if want(p)] + [(when_of(p), 1, p) for p in hist if want(p)])
    for t, kind, p in events:
        if kind == 0:
            name = os.path.join(parts, _part_name(t, '15'))
            if not os.path.exists(name):
                np.savez(name, **{k: np.asarray(a, np.float32) for k, a in state_of(p).cut().items()})
                done.append(name)
        else:
            name = os.path.join(parts, _part_name(t, '5'))
            if not os.path.exists(name):
                f, st = cut_frame(p, state_at(t))
                np.savez(name, **{k: np.asarray(a, np.float32) for k, a in f.items()})
                if not os.path.exists(os.path.join(parts, 'static.npz')):
                    np.savez(os.path.join(parts, 'static.npz'), **{k: np.asarray(a, np.float32) for k, a in st.items()})
                done.append(name)
            if delete:
                os.remove(p)
    if delete:
        cut5 = [datetime.strptime(os.path.basename(q).split('.')[0], '%Y%m%d%H%M') for q in glob.glob(os.path.join(parts, '*.5.npz'))]
        last5 = max(cut5) if cut5 else None
        for i, (t, p) in enumerate(three):
            if t.minute == 0 and t.second == 0 or not os.path.exists(os.path.join(parts, _part_name(t, '15'))):
                continue
            nxt = three[i + 1][0] if i + 1 < len(three) else None
            if nxt is None and final or (nxt is not None and last5 is not None and (last5 >= nxt)):
                os.remove(p)
    log(f'wrfreduce: {len(done)} frames cut into {parts}')
    return done

def _num(x):
    try:
        return float(x)
    except ValueError:
        return np.nan

def ts_rows(path):
    out = []
    with open(path, errors='ignore') as f:
        next(f, None)
        for line in f:
            p = line.split()
            if len(p) < 19:
                continue
            row = [_num(x) for x in p[:19]]
            if np.isfinite(row[1]):
                out.append(row)
    return np.array(out, np.float64).reshape(-1, 19)

def series(run, domain='d02', step_min=1):
    kp = os.path.join(run, 'tslist.json')
    if not os.path.exists(kp):
        return None
    with open(kp) as f:
        key = json.load(f)
    rows = {}
    last = 0.0
    for s in key:
        p = os.path.join(run, f"{s['pfx']}.{domain}.TS")
        if not os.path.exists(p):
            continue
        a = ts_rows(p)
        if a.size:
            rows[s['pfx']] = a
            last = max(last, a[:, 1].max())
    minutes = np.arange(0, int(round(last * 60)) + 1, step_min)
    out = {k: np.full((len(key), len(minutes)), np.nan) for k in ('ts_t2', 'ts_td2', 'ts_u10', 'ts_v10', 'ts_psfc', 'ts_rain')}
    for n, s in enumerate(key):
        a = rows.get(s['pfx'])
        if a is None:
            continue
        m = a[:, 1] * 60.0
        i = np.searchsorted(m, minutes - 1e-06)
        ok = i < len(m)
        i = np.minimum(i, len(m) - 1)
        b = a[i]
        t, q, u, v, ps = (b[:, 5], b[:, 6], b[:, 7], b[:, 8], b[:, 9])
        for k, val in (('ts_t2', t), ('ts_td2', td_k(q, ps)), ('ts_u10', u), ('ts_v10', v), ('ts_psfc', ps), ('ts_rain', b[:, 16] + b[:, 17])):
            out[k][n] = np.where(ok, val, np.nan)
    out['ts_minutes'] = minutes
    return (out, key)

def assemble(run, out_path, domain='d02', meta=None, log=print):
    parts = os.path.join(run, 'reduced')
    five = sorted(glob.glob(os.path.join(parts, '*.5.npz')))
    fift = sorted(glob.glob(os.path.join(parts, '*.15.npz')))
    if not five:
        raise SystemExit(f'wrfreduce: no frames cut in {parts}')
    tt = lambda p: datetime.strptime(os.path.basename(p).split('.')[0], '%Y%m%d%H%M')
    t5, t15 = ([tt(p) for p in five], [tt(p) for p in fift])
    data = {}
    frames = [dict(np.load(p)) for p in five]
    for k in FRAME5:
        data[k] = pack(k, np.stack([f[k] for f in frames]))
    hours = sorted({(t + timedelta(minutes=59, seconds=59)).replace(minute=0, second=0) for t in t5})
    counts = []
    hourly = {h: [] for h, _ in HOURLY}
    for h in hours:
        sel = [i for i, t in enumerate(t5) if h - timedelta(hours=1) < t <= h]
        counts.append(len(sel))
        for name, src in HOURLY:
            with np.errstate(all='ignore'):
                a = np.stack([frames[i][src] for i in sel])
                m = np.where(np.isfinite(a), a, -np.inf).max(axis=0)
                hourly[name].append(np.where(np.isfinite(m), m, np.nan))
    for name, _ in HOURLY:
        data[name] = pack(name, np.stack(hourly[name]))
    del frames
    if fift:
        fr = [dict(np.load(p)) for p in fift]
        for k in fr[0]:
            data[k] = pack(k, np.stack([f[k] for f in fr]))
    st = dict(np.load(os.path.join(parts, 'static.npz')))
    for k, a in st.items():
        data[k] = a.astype(np.float32)
    ts = series(run, domain)
    key = None
    if ts is not None:
        s, key = ts
        for k in ('ts_t2', 'ts_td2', 'ts_u10', 'ts_v10', 'ts_psfc', 'ts_rain'):
            data[k] = pack(k, s[k])
        data['ts_minutes'] = s['ts_minutes'].astype(np.int32)
    fmt = lambda ts_: [t.strftime(STAMP) for t in ts_]
    m = {'domain': domain, 'times5': fmt(t5), 'times15': fmt(t15), 'hours': fmt(hours), 'frames_in_hour': counts, 'pack': {k: [PACK[k][1], PACK[k][2], _fill(k)] for k in data if k in PACK}, 'ts_key': key, **(meta or {})}
    data['meta'] = np.array(json.dumps(m))
    np.savez_compressed(out_path, **data)
    log(f'wrfreduce: {out_path}: {len(t5)} 5-minute frames, {len(t15)} 15-minute, {len(hours)} hours, {os.path.getsize(out_path) / 1000000.0:.1f} MB')
    return m

def read(path):
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    out = {'meta': meta}
    for k in z.files:
        if k == 'meta':
            continue
        out[k] = unpack(k, z[k], meta['pack']) if k in meta['pack'] else z[k]
    return out

def reduce_run(run, out_path, domain='d02', wave=False, delete=False, meta=None, log=print):
    cut(run, domain, wave, delete, log=log)
    return assemble(run, out_path, domain, meta, log=log)

def follow(run, out_path, domain='d02', wave=False, delete=False, done_file=None, poll_s=20.0, log=print, sleep=time.sleep):
    done_file = done_file or os.path.join(run, 'rsl.out.0000')

    def finished():
        if not os.path.exists(done_file):
            return False
        with open(done_file, errors='ignore') as f:
            return 'SUCCESS COMPLETE WRF' in f.read()

    def failed():
        for path in glob.glob(os.path.join(run, 'rsl.error.*')):
            with open(path, 'rb') as f:
                f.seek(max(0, os.path.getsize(path) - 8192))
                if b'FATAL CALLED' in f.read():
                    return path
        return None
    while True:
        end = finished()
        ready = []
        for pre in ('wrfout', 'wrf3d'):
            fs = sorted(glob.glob(os.path.join(run, f'{pre}_{domain}_*')), key=when_of)
            ready += fs if end else fs[:-1]
        if ready:
            cut(run, domain, wave, delete, only=ready, final=end, log=log)
        if end:
            return assemble(run, out_path, domain, log=log)
        bad = failed()
        if bad:
            raise SystemExit(f"wrfreduce: WRF stopped ({bad}: FATAL CALLED); the frames cut so far are in {os.path.join(run, 'reduced')}")
        sleep(poll_s)

def main(argv):
    flag = lambda f: f in argv
    opt = lambda f, d=None: argv[argv.index(f) + 1] if f in argv else d
    if len(argv) >= 2 and argv[0] == 'cut':
        run, domain = (argv[1], opt('--domain', 'd02'))
        only = None
        if not flag('--all'):
            only = []
            for pre in ('wrfout', 'wrf3d'):
                only += sorted(glob.glob(os.path.join(run, f'{pre}_{domain}_*')), key=when_of)[:-1]
        cut(run, domain, flag('--wave'), flag('--delete'), only=only, final=flag('--all'))
        return 0
    if len(argv) < 3 or argv[0] not in ('reduce', 'follow'):
        print(__doc__)
        return 2
    what, run, out = argv[:3]
    domain = opt('--domain', 'd02')
    if what == 'reduce':
        reduce_run(run, out, domain, flag('--wave'), flag('--delete'))
    else:
        follow(run, out, domain, flag('--wave'), flag('--delete'), opt('--done'))
    return 0
if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
