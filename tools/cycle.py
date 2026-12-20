"""A case's warm-up cycled by WRFDA's 3D-Var: an analysis every hour of da/da.json's, each domain's (the reports in
da/ob_<hour>.ascii, the blend at that hour as the large-scale constraint, da/fg_l_<hour>.nc), d01's edges updated to
it (da_update_bc), then wrf.exe an hour from the analyses, whose wrfinput at the hour's end is the next first guess.
The last analysis (the forecast's start) is left in wrfinput_d0N for the forecast; the stations' series of the
cycles kept in prev/ (as a leg's), the forecast's own on from them.

  python cycle.py run WORK DABIN [NP]"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta

FMT = "%Y-%m-%d_%H:%M:%S"
KEYS = ("year", "month", "day", "hour", "minute", "second")


def groups(text):
    """{group: {key: [values as text]}} of a namelist."""
    out, g = {}, None
    for line in text.splitlines():
        s = line.split("!")[0].strip()
        if s.startswith("&"):
            g = s[1:].strip().lower()
            out.setdefault(g, {})
        elif s == "/":
            g = None
        elif g and "=" in s:
            k, v = s.split("=", 1)
            out[g][k.strip().lower()] = [x.strip() for x in v.strip().rstrip(",").split(",") if x.strip() != ""]
    return out


def col(nml, g, k, d, default=None):
    """A namelist value for domain d (its column; a one-value key's own)."""
    v = nml.get(g, {}).get(k)
    if not v:
        return default
    return v[min(d - 1, len(v) - 1)]


def write_nml(path, gs):
    with open(path, "w") as f:
        for g, kv in gs.items():
            f.write(f"&{g}\n")
            for k, v in kv.items():
                f.write(f" {k} = {v},\n")
            f.write("/\n")


def da_namelist(nml, d, t, cfg, lsac, radar=False):
    """WRFDA's namelist for domain d's analysis at t: its grid and physics from the model's namelist, the reports
    within the window, CV3's background error, the blend's constraint."""
    win = cfg.get("window_min", 30)
    stamp = lambda x: f"'{x.strftime(FMT)}.0000'"
    sc = ", ".join(str(x) for x in cfg.get("be_scaling", {}).get(str(d), (0.25, 1.0, 1.5)))
    tc = {f"start_{k}": getattr(t, k) for k in KEYS} | {f"end_{k}": getattr(t, k) for k in KEYS}
    dom = {"e_we": col(nml, "domains", "e_we", d), "e_sn": col(nml, "domains", "e_sn", d),
           "e_vert": col(nml, "domains", "e_vert", d), "dx": col(nml, "domains", "dx", d),
           "dy": col(nml, "domains", "dy", d), "time_step": col(nml, "domains", "time_step", 1)}
    for k in ("hypsometric_opt",):
        if col(nml, "domains", k, d):
            dom[k] = col(nml, "domains", k, d)
    phy = {k: col(nml, "physics", k, d) for k in ("mp_physics", "ra_lw_physics", "ra_sw_physics", "sf_sfclay_physics",
                                                   "sf_surface_physics", "bl_pbl_physics", "cu_physics",
                                                   "num_land_cat", "num_soil_layers")
           if col(nml, "physics", k, d) is not None}
    dyn = {k: col(nml, "dynamics", k, d) for k in ("hybrid_opt", "etac", "use_theta_m") if col(nml, "dynamics", k, d)}
    lc = cfg["lsac"]
    gs = {"wrfvar1": {"print_detail_grad": ".false."}, "wrfvar2": {}, "wrfvar3": {"ob_format": 2},
          "wrfvar4": {"use_synopobs": ".true.", "use_metarobs": ".true.", "use_soundobs": ".true.",
                      "use_airepobs": ".true.", "use_shipsobs": ".false.", "use_pilotobs": ".true.",
                      "use_profilerobs": ".false.", "use_satemobs": ".false.", "use_geoamvobs": ".false.",
                      "use_polaramvobs": ".false.", "use_gpspwobs": ".false.",
                      "use_radarobs": ".true." if radar else ".false.", "use_radar_rv": ".false.",
                      "use_radar_rf": ".false.", "use_radar_rhv": ".true." if radar else ".false.",
                      "use_radar_rqv": ".true." if radar else ".false."},
          "wrfvar5": {"check_max_iv": ".true."},
          "wrfvar6": {"max_ext_its": 1, "ntmax": 100, "eps": 0.01},
          "wrfvar7": {"cv_options": 3, "cloud_cv_options": 0, "as1": sc, "as2": sc, "as3": sc, "as4": sc,
                      "as5": sc},
          "wrfvar8": {}, "wrfvar9": {}, "wrfvar10": {}, "wrfvar11": {},
          "wrfvar12": ({"use_lsac": ".true.", "lsac_nh_step": lc["nh_step"], "lsac_nv_step": lc["nv_step"],
                        "lsac_nv_start": 1, "lsac_u_error": lc["errors"]["u"], "lsac_v_error": lc["errors"]["v"],
                        "lsac_t_error": lc["errors"]["t"], "lsac_q_error": lc["errors"]["q"]} if lsac else {}),
          "wrfvar13": {}, "wrfvar14": {}, "wrfvar15": {}, "wrfvar16": {},
          "wrfvar17": {"analysis_type": "'3D-VAR'"}, "wrfvar18": {"analysis_date": stamp(t)},
          "wrfvar19": {}, "wrfvar20": {},
          "wrfvar21": {"time_window_min": stamp(t - timedelta(minutes=win))},
          "wrfvar22": {"time_window_max": stamp(t + timedelta(minutes=win))},
          "time_control": tc, "fdda": {}, "domains": dom, "dfi_control": {}, "tc": {}, "physics": phy,
          "scm": {}, "dynamics": dyn, "bdy_control": {}, "grib2": {}, "fire": {}, "namelist_quilt": {},
          "perturbation": {}, "radar_da": ({"radar_non_precip_opt": 1, "radar_non_precip_rf": -999.99}
                                           if radar else {})}
    return gs


def run(cmd, cwd, log):
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        return subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT).returncode


def analyse(w, dabin, d, t, fg, cfg, np_, log, lsac_ok=True):
    """Domain d's analysis at t from the first guess fg: da/run_d0N/wrfvar_output, or None. lsac_ok: the blend's
    constraint weighed (not at the first hour, whose first guess is the blend itself: it would only count it twice,
    and held the analysis to it: the aircraft's wind 4.1 m/s off before, 4.0 after; 3.0 without it)."""
    dd = os.path.join(w, "da", f"run_d0{d}")
    shutil.rmtree(dd, ignore_errors=True)
    os.makedirs(dd)
    shutil.copy(fg, os.path.join(dd, "fg"))
    for name in ("LANDUSE.TBL", "VEGPARM.TBL", "SOILPARM.TBL", "GENPARM.TBL"):
        if os.path.exists(os.path.join(w, name)):
            os.symlink(os.path.join(w, name), os.path.join(dd, name))
    os.symlink(os.path.join(dabin, "run", "be.dat.cv3"), os.path.join(dd, "be.dat"))
    ob = os.path.join(w, "da", f"ob_{t:%Y%m%d%H}.ascii")
    if os.path.exists(ob):
        os.symlink(ob, os.path.join(dd, "ob.ascii"))
    rad = os.path.join(w, "da", f"radar_{t:%Y%m%d%H}.txt.gz")
    radar = os.path.exists(rad) and os.environ.get("CYCLE_RADAR", "1") != "0"
    if radar:
        import gzip
        with gzip.open(rad, "rb") as src, open(os.path.join(dd, "ob.radar"), "wb") as dst:
            dst.write(src.read())
    fgl = os.path.join(w, "da", f"fg_l_{t:%Y%m%d%H}.nc")
    lsac = lsac_ok and cfg["lsac"]["on"] and os.path.exists(fgl)
    if lsac:
        os.symlink(fgl, os.path.join(dd, "fg_l"))
    nml = groups(open(os.path.join(w, "namelist.input")).read())
    write_nml(os.path.join(dd, "namelist.input"), da_namelist(nml, d, t, cfg, lsac, radar))
    e = run(["mpirun", "--oversubscribe", "-np", str(np_), os.path.join(dabin, "da_wrfvar.exe")], dd, log)
    out = os.path.join(dd, "wrfvar_output")
    if e != 0 or not os.path.exists(out):
        return None, {}
    did = {}
    st = os.path.join(dd, "statistics")
    if os.path.exists(st):
        did["statistics"] = open(st).read()[-3000:]
    text = open(os.path.join(dd, "rsl.out.0000"), errors="ignore").read() \
        if os.path.exists(os.path.join(dd, "rsl.out.0000")) else ""
    num = lambda pat: [float(x.replace("D", "E")) for x in re.findall(pat, text)]
    j0 = num(r"Starting cost function:\s*([-\d.DEe+]+|NaN)")
    j1 = num(r"Final cost function J\s*=\s*([-\d.DEe+]+|NaN)")
    did["J0"], did["J"] = (j0[0] if j0 else None), (j1[-1] if j1 else None)
    did["obs"] = {k: int(n) for k, n in re.findall(r"^\s+(\w+)\s+(\d+) global", text, re.M)}
    # (A cost that isn't a number leaves an analysis of NaNs: none, then.)
    if did["J"] is None or did["J"] != did["J"]:
        return None, did
    return out, did


def trim_bdy(src, dst, t):
    """d01's edges from t on: src's records from the one at t (da_update_bc brings a file's first record to the
    analysis, and the cycle's run starts at t). False when src has no record at t."""
    import netCDF4
    with netCDF4.Dataset(src) as f:
        times = ["".join(x.decode() if isinstance(x, bytes) else x for x in row).strip()
                 for row in f.variables["Times"][:].astype(str)]
        if t.strftime(FMT) not in times:
            return False
        k = times.index(t.strftime(FMT))
        with netCDF4.Dataset(dst, "w", format=f.data_model) as g:
            g.setncatts({a: f.getncattr(a) for a in f.ncattrs()})
            for a in ("START_DATE", "SIMULATION_START_DATE"):
                if a in f.ncattrs():
                    g.setncattr(a, t.strftime(FMT))
            for name, dim in f.dimensions.items():
                g.createDimension(name, None if dim.isunlimited() else len(dim))
            for name, v in f.variables.items():
                o = g.createVariable(name, v.dtype, v.dimensions)
                o.setncatts({a: v.getncattr(a) for a in v.ncattrs()})
                o[:] = v[k:] if v.dimensions and v.dimensions[0] == "Time" else v[:]
    return True


def update_bc(w, dabin, analysis, log):
    """d01's edges (wrfbdy_d01) brought to its analysis (da_update_bc's lateral update)."""
    dd = os.path.join(w, "da", "bc")
    shutil.rmtree(dd, ignore_errors=True)
    os.makedirs(dd)
    shutil.copy(os.path.join(w, "wrfbdy_d01"), os.path.join(dd, "wrfbdy_d01"))
    os.symlink(analysis, os.path.join(dd, "wrfvar_output"))
    write_nml(os.path.join(dd, "parame.in"), {"control_param": {
        "da_file": "'./wrfvar_output'", "wrf_bdy_file": "'./wrfbdy_d01'", "domain_id": 1, "debug": ".false.",
        "update_lateral_bdy": ".true.", "update_low_bdy": ".false.", "update_lsm": ".false.", "iswater": 17,
        "var4d_lbc": ".false."}})
    e = run([os.path.join(dabin, "da_update_bc.exe")], dd, log)
    if e != 0:
        return False
    shutil.copy(os.path.join(dd, "wrfbdy_d01"), os.path.join(w, "wrfbdy_d01"))
    return True


def set_key(text, key, value):
    pat = re.compile(rf"^(\s*{key}\s*=).*$", re.M)
    if pat.search(text):
        return pat.sub(lambda m: f"{m.group(1)} {value}", text, count=1)
    return re.sub(r"(&time_control\s*\n)", rf"\1 {key} = {value}\n", text, count=1)


def model_hour(w, t, n, np_, log):
    """wrf.exe an hour from the analyses in wrfinput_d0N at t: wrfinput_d0N_<t + 1 h> (its write_input), or None."""
    full = open(os.path.join(w, "namelist.input")).read()
    text = full
    t1 = t + timedelta(hours=1)
    for k in KEYS:
        text = set_key(text, f"start_{k}", ", ".join([str(getattr(t, k))] * n) + ",")
        text = set_key(text, f"end_{k}", ", ".join([str(getattr(t1, k))] * n) + ",")
    for k in ("run_days", "run_hours", "run_minutes", "run_seconds"):
        text = set_key(text, k, "0,")
    text = set_key(text, "restart", ".false.,")
    text = set_key(text, "restart_interval", "100000,")
    text = set_key(text, "write_input", ".true.,")
    text = set_key(text, "inputout_interval", ", ".join(["60"] * n) + ",")
    text = set_key(text, "inputout_begin_h", ", ".join(["1"] * n) + ",")
    text = set_key(text, "inputout_end_h", ", ".join(["1"] * n) + ",")
    text = set_key(text, "input_outname", "'wrfinput_d<domain>_<date>',")
    open(os.path.join(w, "namelist.input"), "w").write(text)
    e = run(["mpirun", "--oversubscribe", "-np", str(np_), "./wrf.exe"], w, log)
    open(os.path.join(w, "namelist.input"), "w").write(full)
    ok = e == 0 and "SUCCESS COMPLETE WRF" in open(os.path.join(w, "rsl.out.0000"), errors="ignore").read()
    outs = [os.path.join(w, f"wrfinput_d0{d}_{t1.strftime(FMT)}") for d in range(1, n + 1)]
    return outs if ok and all(os.path.exists(p) for p in outs) else None


def keep_series(w, k):
    """This cycle's stations' series into prev/ (k hours into the run), as a leg's are."""
    prev = os.path.join(w, "prev")
    os.makedirs(prev, exist_ok=True)
    for p in glob.glob(os.path.join(w, "*.TS")):
        q = os.path.join(prev, os.path.basename(p))
        lines = open(p, errors="ignore").read().splitlines()
        rows = []
        for line in lines[1:]:
            s = line.split()
            try:
                h = float(s[1])
            except (IndexError, ValueError):
                continue
            if h >= 1.0 - 1e-6:
                continue  # (the hour's end is the next cycle's start)
            rows.append(f"{s[0]:>2s} {h + k:13.6f}" + line[len(line.split(s[1], 1)[0]) + len(s[1]):])
        if not os.path.exists(q):
            open(q, "w").write((lines[0] if lines else "") + "\n")
        with open(q, "a") as f:
            f.write("".join(r + "\n" for r in rows))
        os.remove(p)


def cut(w):
    """The hour's frames cut and deleted as the leg's are (reduce.py cut; WAVE in the environment: --wave)."""
    t = os.path.dirname(os.path.realpath(__file__))
    cmd = [sys.executable, os.path.join(t, "reduce.py"), "cut", w, "--domain", "d02", "--delete"]
    if os.environ.get("WAVE"):
        cmd.append("--wave")
    with open(os.path.join(w, "da", "reduce.log"), "a") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)


def sky_in(w, n):
    """The case's sky at the forecast's start (sky.py, sky_d0N.npz) into the last analyses' air."""
    if not os.path.exists(os.path.join(w, "sky.py")):
        return
    import numpy as np
    sys.path.insert(0, w)
    import sky
    for d in range(1, n + 1):
        sp = os.path.join(w, f"sky_d0{d}.npz")
        if os.path.exists(sp):
            print(f"sky: d0{d} into the analysis: {sky.apply(os.path.join(w, f'wrfinput_d0{d}'), dict(np.load(sp)))}")


def main(argv):
    if argv[0] != "run":
        return 2
    w, dabin = os.path.realpath(argv[1]), os.path.realpath(argv[2])
    np_ = int(argv[3]) if len(argv) > 3 else os.cpu_count()
    cfg = json.load(open(os.path.join(w, "da", "da.json")))
    hours = [datetime.strptime(h, FMT) for h in cfg["hours"]]
    nml = groups(open(os.path.join(w, "namelist.input")).read())
    n = int(nml["domains"]["max_dom"][0])
    log = os.path.join(w, "da", "cycle.log")
    record = []
    fgs = [os.path.join(w, f"wrfinput_d0{d}") for d in range(1, n + 1)]
    shutil.copy(os.path.join(w, "wrfbdy_d01"), os.path.join(w, "da", "wrfbdy_d01.full"))
    for k, t in enumerate(hours):
        rec = {"t": t.strftime(FMT), "domains": {}}
        if not trim_bdy(os.path.join(w, "da", "wrfbdy_d01.full"), os.path.join(w, "wrfbdy_d01"), t):
            print(f"cycle: d01's edges have no record at {t:%Y-%m-%d %H:%M} (an hour apart needed)")
            return 1
        for d in range(1, n + 1):
            out, did = analyse(w, dabin, d, t, fgs[d - 1], cfg, np_, log, lsac_ok=k > 0)
            if out is None:
                print(f"cycle: d0{d} at {t:%Y-%m-%d %H:%M}: no analysis (da/cycle.log)")
                return 1
            shutil.copy(out, os.path.join(w, f"wrfinput_d0{d}"))
            rec["domains"][d] = did
            print(f"cycle: d0{d} at {t:%Y-%m-%d %H:%M}: J {did.get('J0')} -> {did.get('J')}, {did.get('obs')}")
        if not update_bc(w, dabin, os.path.join(w, "wrfinput_d01"), log):
            print(f"cycle: d01's edges at {t:%Y-%m-%d %H:%M} not updated (da/cycle.log)")
            return 1
        record.append(rec)
        if k == len(hours) - 1:
            break
        outs = model_hour(w, t, n, np_, log)
        if outs is None:
            print(f"cycle: wrf.exe from {t:%Y-%m-%d %H:%M} failed (da/cycle.log, rsl.out.0000)")
            return 1
        keep_series(w, k)
        cut(w)
        fgs = outs
    # The forecast from the last analysis (the sky put in): the namelist's start at it; the series so far in prev/.
    sky_in(w, n)
    t = hours[-1]
    text = open(os.path.join(w, "namelist.input")).read()
    for kk in KEYS:
        text = set_key(text, f"start_{kk}", ", ".join([str(getattr(t, kk))] * n) + ",")
    text = set_key(text, "run_hours", "0,")
    open(os.path.join(w, "namelist.input"), "w").write(text)
    run0 = hours[0]
    json.dump({"restart": t.strftime(FMT), "restart_h": (t - run0).total_seconds() / 3600.0},
              open(os.path.join(w, "prev", "leg.json"), "w")) if os.path.isdir(os.path.join(w, "prev")) else None
    json.dump(record, open(os.path.join(w, "da", "cycle.json"), "w"), indent=1)
    for p in glob.glob(os.path.join(w, "wrfinput_d0?_*")):
        os.remove(p)
    print(f"cycle: {len(hours)} analyses to {t:%Y-%m-%d %H:%M}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
