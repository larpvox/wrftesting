"""The clouds at the start of a run: what the stations and the satellite saw of the sky just before it, put into the
model's air where its warm-up ends, the way the hourly-cycled models' cloud analysis does (the observations' clear
sky cleared, the low deck they report built, nothing else touched).

The case's side (wrfcase): each column of a domain gets, from the nearest METAR within SKY_KM and the satellite's
cloud mask, the height under which the sky is clear, the low deck to build and whether the satellite saw it clear
(columns, written as sky_d0N.npz beside the run's inputs). The run's side, at the start: the restart file's columns
changed by them (apply), by the case's run script as `python sky.py when DIR` (the start, if the run reaches it from
before) and `python sky.py apply DIR TIME`, with only numpy and netCDF4 (this file is copied into the case).

The rules, after the RAP's and HRRR's non-variational cloud analysis (Benjamin et al. 2016, Mon. Wea. Rev. 144,
1669-1694; Dowell et al. 2022, Wea. Forecasting 37, 1371-1395):
- Clear: under the height a METAR says is clear (CLR, NCD, CAVOK, NSC, SKC, or its lowest layer's base), and through
  the whole column where the satellite saw the pixel and its eight neighbours clear (and no deck is built there): the
  cloud water and ice taken out, and where there was cloud the vapour brought down to RH_CLEAR, so it doesn't form again
  at once.
- Build: a METAR's lowest layer covered SKY_BUILD or more (BKN, OVC, a hidden sky), from its base to the next layer's
  or LAYER_M up (a METAR has no tops), only within BUILD_AGL_M of the column's ground (the HRRR builds no higher) and
  not where the satellite saw clear: saturated, with a little cloud water (ice under T_ICE).
- Both keep the virtual potential temperature, so the vapour taken or added doesn't change the air's buoyancy.
Heights are above the sea: a valley station's deck lies at its height over the sea in the next valley, and a mountain
above it is out of it."""

import math
import os
import re
import sys
from datetime import datetime

import numpy as np

FMT = "%Y-%m-%d_%H:%M:%S"
# A layer's cover by its METAR code (FEW 1-2 oktas, SCT 3-4, BKN 5-7, OVC 8, VV the sky hidden: fog, snow).
SKY_COVER = {"FEW": 0.19, "SCT": 0.44, "BKN": 0.75, "OVC": 1.0, "VV": 1.0}
SKY_KM = 40.0          # a column takes the sky of the nearest station within this
SKY_BUILD = 0.6        # a layer covered this much is built
LAYER_M = 500.0        # a built deck's depth when the next layer isn't nearer
FOG_M = 200.0          # a hidden sky's fog: from the ground to twice the vertical visibility, at least this
BUILD_AGL_M = 1200.0
RH_CLEAR = 0.8
QC_MAX, QC_FRAC = 5.0e-5, 0.05     # built cloud water: the less of this (kg/kg) and this share of saturation's vapour
QI_MAX, QI_FRAC = 2.0e-5, 0.005    # built ice, the same
T_ICE = 263.15
ICE_MASS = math.pi / 6.0 * 890.0 * (50e-6) ** 3   # a built ice crystal's mass (50 um), for the ice's number
DROP_N = 1.0e8                     # a built cloud's droplets per kg, where the scheme carries them
RD, RV, CP, G = 287.0, 461.6, 1004.5, 9.81


def station_sky(st):
    """A station's (clear-under, deck base, deck top) in m above the sea; NaN where its report says nothing."""
    e = float(st["elev"])
    layers = sorted(((c, float(b)) for c, b in (st.get("sky") or []) if c in SKY_COVER), key=lambda x: x[1])
    clear = e + float(st["clear"]) if st.get("clear") is not None else math.nan
    base = top = math.nan
    for k, (code, b) in enumerate(layers):
        if SKY_COVER[code] < SKY_BUILD:
            continue
        if code == "VV":
            base, top = e, e + max(2.0 * b, FOG_M)
        else:
            above = [h for _, h in layers[k + 1:] if h > b]
            base, top = e + b, e + min([b + LAYER_M] + above)
        break
    return clear, base, top


def columns(lat, lon, hgt, stations, mask=None, km=SKY_KM):
    """Each column's sky (2-D arrays like lat): clear_top, base, top (m above the sea, NaN none) and sat (1 the
    satellite saw cloud, 0 it and its neighbours clear, -1 not seen or an edge). mask: {lat, lon (1-D, ascending),
    cloudy (2-D: 1, 0, NaN)} or None."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    out = {k: np.full(lat.shape, np.nan, np.float32) for k in ("clear_top", "base", "top")}
    out["sat"] = np.full(lat.shape, -1, np.int8)
    st = [s for s in stations if s.get("elev") is not None]
    if st:
        from scipy.spatial import cKDTree
        kx = 111.2 * math.cos(math.radians(float(np.mean(lat))))
        tree = cKDTree(np.c_[[s["lat"] * 111.2 for s in st], [s["lon"] * kx for s in st]])
        d, i = tree.query(np.c_[lat.ravel() * 111.2, lon.ravel() * kx])
        vals = np.array([station_sky(s) for s in st], np.float32)
        ok = d <= km
        for c, k in enumerate(("clear_top", "base", "top")):
            flat = out[k].reshape(-1)
            flat[ok] = vals[i[ok], c]
    if mask is not None:
        from scipy import ndimage
        c = np.asarray(mask["cloudy"], float)
        mlat, mlon = np.asarray(mask["lat"], float), np.asarray(mask["lon"], float)
        step_y, step_x = mlat[1] - mlat[0], mlon[1] - mlon[0]
        clear9 = ndimage.minimum_filter(np.where(np.isfinite(c) & (c == 0), 1, 0), size=3, mode="constant", cval=0) == 1
        iy = np.rint((lat - mlat[0]) / step_y).astype(int)
        ix = np.rint((lon - mlon[0]) / step_x).astype(int)
        inside = (iy >= 0) & (iy < c.shape[0]) & (ix >= 0) & (ix < c.shape[1])
        iy, ix = np.clip(iy, 0, c.shape[0] - 1), np.clip(ix, 0, c.shape[1] - 1)
        out["sat"][inside & clear9[iy, ix]] = 0
        out["sat"][inside & (c[iy, ix] == 1)] = 1
    return out


def write(path, cols, start):
    """A domain's sky, and the rules' numbers (so the run's side has none of its own)."""
    np.savez_compressed(path, start=np.array(start.strftime(FMT)), **cols,
                        build_agl_m=BUILD_AGL_M, rh_clear=RH_CLEAR, qc_max=QC_MAX, qc_frac=QC_FRAC, qi_max=QI_MAX,
                        qi_frac=QI_FRAC, t_ice=T_ICE, ice_mass=ICE_MASS, drop_n=DROP_N)


# --- The run's side --------------------------------------------------------------------------------------------------
def qsat(tk, p):
    """Saturation's mixing ratio (kg/kg): over water from T_ICE up, over ice under it (Magnus' fits)."""
    tc = tk - 273.15
    es = np.where(tk >= T_ICE, 611.2 * np.exp(17.67 * tc / (tc + 243.5)), 611.2 * np.exp(22.46 * tc / (tc + 272.62)))
    return 0.622 * es / np.maximum(p - es, 1.0)


def adjust(th, p, z, zs, qv, qc, qi, sky, theta_m=True):
    """The rules on a domain's columns (arrays k, y, x; the sky's 2-D): new (th, qv, qc, qi), the masks (cleared,
    dried, built) and the counts."""
    f = lambda k, d: float(sky[k]) if k in sky else d
    t_ice, rh_clear, build_agl = f("t_ice", T_ICE), f("rh_clear", RH_CLEAR), f("build_agl_m", BUILD_AGL_M)
    tk = th * (p / 1.0e5) ** (RD / CP)
    qs = qsat(tk, p)
    agl = z - zs[None]
    sat = np.asarray(sky["sat"])[None]
    with np.errstate(invalid="ignore"):
        built = (z >= sky["base"][None]) & (z <= sky["top"][None]) & (agl >= 0) & (agl <= build_agl) & (sat != 0)
        cleared = ((z < sky["clear_top"][None]) | np.broadcast_to(sat == 0, z.shape)) & ~built
    had = (qc + qi) > 1.0e-6
    thv = th * (1.0 + 0.608 * qv)
    qv, qc, qi = qv.copy(), qc.copy(), qi.copy()
    qc[cleared], qi[cleared] = 0.0, 0.0
    dried = cleared & had & (qv > rh_clear * qs)
    qv[dried] = rh_clear * qs[dried]
    qv[built] = np.maximum(qv, qs)[built]
    liquid, ice = built & (tk >= t_ice), built & (tk < t_ice)
    qc[liquid] = np.maximum(qc, np.minimum(f("qc_max", QC_MAX), f("qc_frac", QC_FRAC) * qs))[liquid]
    qi[ice] = np.maximum(qi, np.minimum(f("qi_max", QI_MAX), f("qi_frac", QI_FRAC) * qs))[ice]
    th2 = thv / (1.0 + 0.608 * qv)
    n = {"cleared": int((cleared & had).sum()), "dried": int(dried.sum()), "built": int(built.sum()),
         "columns_cleared": int((cleared & had).any(0).sum()), "columns_built": int(built.any(0).sum())}
    return th2, qv, qc, qi, (cleared, dried, built, liquid, ice), n


def apply(path, sky):
    """The sky into a restart (or input) file's air, in place: the counts."""
    import netCDF4
    with netCDF4.Dataset(path, "r+") as f:
        v = f.variables
        th_m = int(getattr(f, "USE_THETA_M", 1)) == 1
        moist = [k for k in ("THM_2", "THM", "THM_1") if k in v]
        qv = v["QVAPOR"][0].astype(np.float64)
        # (The air's theta from the model's own state, the moist theta when it carries one: T, the dry theta written
        # beside it, is a step behind in a restart.)
        th = (v[moist[0]][0].astype(np.float64) + 300.0) / ((1.0 + RV / RD * qv) if th_m else 1.0) if moist \
            else v["T"][0].astype(np.float64) + 300.0
        p = (v["P"][0] + v["PB"][0]).astype(np.float64)
        # (A restart holds the leapfrog's two levels, _1 and _2, of the geopotential and the moist theta; an input
        # file one, without the suffix.)
        ph = (v["PH_2" if "PH_2" in v else "PH"][0] + v["PHB"][0]).astype(np.float64) / G
        z = 0.5 * (ph[:-1] + ph[1:])
        zs = v["HGT"][0].astype(np.float64)
        qc, qi = (v[k][0].astype(np.float64) for k in ("QCLOUD", "QICE"))
        th2, qv2, qc2, qi2, (cleared, dried, built, liquid, ice), n = adjust(th, p, z, zs, qv, qc, qi, sky, th_m)
        # (Only the cells the rules touched change, each field by its own increment.)
        moved = dried | built
        dth = np.where(moved, th2 - th, 0.0)
        dthm = np.where(moved, (th2 * (1.0 + RV / RD * qv2) - th * (1.0 + RV / RD * qv)) if th_m else th2 - th, 0.0)
        v["T"][0] = v["T"][0] + dth
        for k in moist:
            v[k][0] = v[k][0] + dthm
        v["QVAPOR"][0] = np.where(moved, qv2, v["QVAPOR"][0])
        v["QCLOUD"][0] = np.where(cleared | liquid, qc2, v["QCLOUD"][0])
        v["QICE"][0] = np.where(cleared | ice, qi2, v["QICE"][0])
        if "QNICE" in v:
            ni = v["QNICE"][0].astype(np.float64)
            ni[cleared] = 0.0
            ni[ice] = np.maximum(ni, qi2 / float(sky.get("ice_mass", ICE_MASS)))[ice]
            v["QNICE"][0] = ni
        if "QNCLOUD" in v:
            nc = v["QNCLOUD"][0].astype(np.float64)
            nc[cleared] = 0.0
            nc[liquid] = np.maximum(nc, float(sky.get("drop_n", DROP_N)))[liquid]
            v["QNCLOUD"][0] = nc
    return n


def _start_of(text):
    get = lambda k: int(re.search(rf"^\s*start_{k}\s*=\s*(\d+)", text, re.M).group(1))
    return datetime(*(get(k) for k in ("year", "month", "day", "hour", "minute", "second")))


def when(w):
    """The sky's time if the run in w starts before it (so it runs to there first), else None."""
    p = os.path.join(w, "sky_d01.npz")
    if not os.path.exists(p):
        return None
    t = datetime.strptime(str(np.load(p)["start"]), FMT)
    with open(os.path.join(w, "namelist.input")) as f:
        return t if _start_of(f.read()) < t else None


def main(argv):
    what, w = argv[0], argv[1]
    if what == "when":
        t = when(w)
        print(t.strftime(FMT) if t else "")
        return 0
    if what == "apply":
        t = argv[2]
        for d in range(1, 10):
            sp = os.path.join(w, f"sky_d0{d}.npz")
            if not os.path.exists(sp):
                break
            target = os.path.join(w, f"wrfrst_d0{d}_{t}")
            if not os.path.exists(target):
                print(f"sky: no wrfrst_d0{d}_{t}")
                return 1
            sky = dict(np.load(sp))
            print(f"sky: d0{d} at {t}: {apply(target, sky)}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
