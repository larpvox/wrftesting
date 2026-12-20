import glob
import json
import math
import os
import re
import shutil
import sys
from datetime import datetime, timedelta

FMT = "%Y-%m-%d_%H:%M:%S"
KEYS = ("year", "month", "day", "hour", "minute", "second")


def when(path):
    m = re.search(r"(\d{4}-\d{2}-\d{2}_\d{2}:\d{2}:\d{2})", os.path.basename(path))
    return datetime.strptime(m.group(1), FMT) if m else None


def set_key(text, key, value):
    pat = re.compile(rf"^(\s*{key}\s*=).*$", re.M)
    if pat.search(text):
        return pat.sub(lambda m: f"{m.group(1)} {value}", text, count=1)
    return re.sub(r"(&time_control\s*\n)", rf"\1 {key} = {value}\n", text, count=1)


def ndom(text):
    return int(re.search(r"^\s*max_dom\s*=\s*(\d+)", text, re.M).group(1))


LHN_ALARM = 45  # WRF's AUXINPUT19_ALARM (inc/switches_and_alarms.inc)


def lhn_past(text, rh):
    """True where the radar's latent heat nudging is on in text and over by rh hours into the run."""
    end = re.search(r"^\s*lhn_end_h\s*=\s*([\d.,\s]+)", text, re.M)
    return bool(end and re.search(r"^\s*lhn_opt\s*=\s*1", text, re.M)
                and rh * 60 >= max(float(x) for x in end.group(1).replace(",", " ").split()) * 60)


def lhn_alarm_off(w, t):
    """A restart brings back each input stream's next ring from its file (share/input_wrf.F reads
    WRF_ALARM_SECS_TIL_NEXT_RING_nn whatever the namelist's interval): with the radar's stream off from the restart at
    t, its next ring put past any run, or WRF looks for the next quarter hour's wrflhn file and stops."""
    import netCDF4
    import numpy as np
    for p in glob.glob(os.path.join(w, f"wrfrst_d0?_{t:%Y-%m-%d_%H:%M:%S}")):
        with netCDF4.Dataset(p, "r+") as f:
            k = f"WRF_ALARM_SECS_TIL_NEXT_RING_{LHN_ALARM:02d}"
            if k in f.ncattrs():
                f.setncattr(k, np.int32(100 * 86400))
                f.setncattr(f"WRF_ALARM_ISRINGING_{LHN_ALARM:02d}", np.int32(0))
                print(f"leg: the radar's stream off in {os.path.basename(p)}")


def lhn_on(text, rh, n):
    """The radar's latent heat nudging from a restart rh hours into the run: its stream's end counted from the
    restart (WRF's alarms run from the restart's start), off with its stream once lhn_end_h is past."""
    end = re.search(r"^\s*lhn_end_h\s*=\s*([\d.,\s]+)", text, re.M)
    if not end or not re.search(r"^\s*lhn_opt\s*=\s*1", text, re.M):
        return text
    left = max(float(x) for x in end.group(1).replace(",", " ").split()) * 60 - rh * 60
    if left <= 0:
        text = set_key(text, "lhn_opt", ", ".join(["0"] * n) + ",")
        return set_key(text, "auxinput19_interval_m", ", ".join(["0"] * n) + ",")
    return set_key(text, "auxinput19_end_m", ", ".join([str(int(round(left)))] * n) + ",")


def prep(w, state, every_min):
    nml = os.path.join(w, "namelist.input")
    text = open(nml).read()
    n = ndom(text)
    text = set_key(text, "restart_interval", f"{every_min},")
    info = os.path.join(state, "leg.json") if state else ""
    if info and os.path.exists(info):
        t = datetime.strptime(json.load(open(info))["restart"], FMT)
        for k in KEYS:
            text = set_key(text, f"start_{k}", ", ".join([str(getattr(t, k))] * n) + ",")
        text = set_key(text, "restart", ".true.,")
        text = set_key(text, "run_days", "0,")
        text = set_key(text, "run_hours", "0,")
        text = set_key(text, "run_minutes", "0,")
        rh = json.load(open(info)).get("restart_h")
        if rh is not None:
            text = gfdda_from(text, rh, n)
        past = rh is not None and lhn_past(text, rh)
        if rh is not None:
            text = lhn_on(text, rh, n)
        for p in glob.glob(os.path.join(state, "wrfrst_*")) + glob.glob(os.path.join(state, "wrf3d_*")):
            shutil.copy(p, w)
        if past:
            lhn_alarm_off(w, t)
        if os.path.isdir(os.path.join(state, "reduced")):
            shutil.copytree(os.path.join(state, "reduced"), os.path.join(w, "reduced"), dirs_exist_ok=True)
        os.makedirs(os.path.join(w, "prev"), exist_ok=True)
        for p in glob.glob(os.path.join(state, "ts", "*")):
            shutil.copy(p, os.path.join(w, "prev"))
        shutil.copy(info, os.path.join(w, "prev", "leg.json"))
        print(f"leg: from {t:%Y-%m-%d %H:%M}")
    open(nml, "w").write(text)


def start_of(w):
    text = open(os.path.join(w, "namelist.input")).read()
    get = lambda k: int(re.search(rf"^\s*start_{k}\s*=\s*(\d+)", text, re.M).group(1))
    return datetime(*(get(k) for k in KEYS))


def complete(p):
    try:
        import netCDF4
        with netCDF4.Dataset(p) as f:
            return "Times" in f.variables and f.variables["Times"].shape[0] >= 1
    except Exception:
        return False


def latest_restart(w):
    times = sorted({when(p) for p in glob.glob(os.path.join(w, "wrfrst_d01_*"))}, reverse=True)
    for t in times:
        ps = glob.glob(os.path.join(w, f"wrfrst_d0*_{t.strftime(FMT)}"))
        if len(ps) >= 2 and all(complete(p) for p in ps):
            return t, ps
    return None, []


def ts_merge(w, until_h=None):
    """prev/ (the legs before) and this leg's .TS files joined into the run folder's, rows after until_h dropped."""
    names = {os.path.basename(p) for p in glob.glob(os.path.join(w, "*.TS")) + glob.glob(os.path.join(w, "prev", "*.TS"))}
    lj = os.path.join(w, "prev", "leg.json")
    restart_h = json.load(open(lj)).get("restart_h") if os.path.exists(lj) else None
    for name in names:
        rows, head = [], None
        for p in (os.path.join(w, "prev", name), os.path.join(w, name)):
            if not os.path.exists(p):
                continue
            with open(p, errors="ignore") as f:
                lines = f.read().splitlines()
            if not lines:
                continue
            head = head or lines[0]
            shift = 0.0
            for line in lines[1:]:
                q = line.split()
                try:
                    h = float(q[1])
                except (IndexError, ValueError):
                    continue
                # (A leg whose clock starts behind the series': at its restart, or at a cycled run's forecast start
                # (the cycle's hours ahead of it): its hours moved on to follow, to the nearest 5 minutes.)
                if p.endswith(os.path.join("", name)) and "prev" not in p and restart_h and not rows[-1:] == [] \
                        and shift == 0.0 and h < restart_h - 1e-3 and h < rows[-1][0] - 0.5:
                    shift = round((restart_h - h) * 12.0) / 12.0
                h += shift
                if shift:
                    line = f"{q[0]:>2s} {h:13.6f}" + line[len(line.split(q[1], 1)[0]) + len(q[1]):]
                if until_h is not None and h > until_h + 1e-6:
                    continue
                if rows and h <= rows[-1][0] + 1e-9:
                    continue
                rows.append((h, line))
        with open(os.path.join(w, name), "w") as f:
            f.write((head or "") + "\n" + "".join(r[1] + "\n" for r in rows))
    shutil.rmtree(os.path.join(w, "prev"), ignore_errors=True)


def save(w, state, run0):
    t, ps = latest_restart(w)
    if t is None:
        print("leg: no complete restart file")
        return 1
    for p in glob.glob(os.path.join(w, "wrfout_d0*_*")) + glob.glob(os.path.join(w, "wrf3d_d0*_*")):
        if when(p) and when(p) > t:
            os.remove(p)
    os.makedirs(os.path.join(state, "ts"), exist_ok=True)
    ts_merge(w, (t - run0).total_seconds() / 3600.0)
    for p in glob.glob(os.path.join(w, "*.TS")):
        shutil.copy(p, os.path.join(state, "ts"))
    for p in ps:
        shutil.copy(p, state)
    keep3d = os.path.join(w, f"wrf3d_d02_{t.strftime(FMT)}")
    if os.path.exists(keep3d):
        shutil.copy(keep3d, state)
    json.dump({"restart": t.strftime(FMT), "restart_h": (t - run0).total_seconds() / 3600.0},
              open(os.path.join(state, "leg.json"), "w"))
    print(f"leg: saved at {t:%Y-%m-%d %H:%M}")
    return 0


def until(w, t):
    """The run in w ended at t (its namelist as it was kept as namelist.full, for resume)."""
    nml = os.path.join(w, "namelist.input")
    text = open(nml).read()
    open(os.path.join(w, "namelist.full"), "w").write(text)
    n = ndom(text)
    t = datetime.strptime(t, FMT)
    for k in KEYS:
        text = set_key(text, f"end_{k}", ", ".join([str(getattr(t, k))] * n) + ",")
    for k in ("run_days", "run_hours", "run_minutes", "run_seconds"):
        text = set_key(text, k, "0,")
    open(nml, "w").write(text)
    print(f"leg: to {t:%Y-%m-%d %H:%M} first")


def gfdda_from(text, rh, n):
    """The grid nudging from a restart rh hours into the run. Its analyses' stream ends gfdda_end_h after the restart
    (WRF's alarms run from the restart's start), so the hours left are written, whole ones only; with under an hour
    left it is off, or the restart looks for analyses past the file's last."""
    end = re.search(r"^\s*gfdda_end_h\s*=\s*([\d,\s]+)", text, re.M)
    if not end:
        return text
    hs = [int(x) for x in end.group(1).replace(",", " ").split()]
    left = [max(0, int(math.floor(h - rh + 1e-6))) for h in hs]
    if max(left) < 1:
        return set_key(text, "grid_fdda", ", ".join(["0"] * n) + ",")
    return set_key(text, "gfdda_end_h", ", ".join(str(x) for x in left) + ",")


def resume(w, t, run0):
    """The run in w on from its restart at t with its whole namelist (until's), as a leg after it would: the series
    so far kept in prev/, the nudging off where it has ended by t."""
    t = datetime.strptime(t, FMT)
    rh = (t - run0).total_seconds() / 3600.0
    ts_merge(w, rh)
    os.makedirs(os.path.join(w, "prev"), exist_ok=True)
    for p in glob.glob(os.path.join(w, "*.TS")):
        shutil.move(p, os.path.join(w, "prev", os.path.basename(p)))
    json.dump({"restart": t.strftime(FMT), "restart_h": rh}, open(os.path.join(w, "prev", "leg.json"), "w"))
    text = open(os.path.join(w, "namelist.full")).read()
    n = ndom(text)
    for k in KEYS:
        text = set_key(text, f"start_{k}", ", ".join([str(getattr(t, k))] * n) + ",")
    text = set_key(text, "restart", ".true.,")
    for k in ("run_days", "run_hours", "run_minutes", "run_seconds"):
        text = set_key(text, k, "0,")
    text = gfdda_from(text, rh, n)
    end = re.search(r"^\s*fdda_end\s*=\s*([\d.,\s]+)", text, re.M)
    if end and re.search(r"^\s*obs_nudge_opt", text, re.M) and \
            rh * 60 >= max(float(x) for x in end.group(1).replace(",", " ").split()):
        text = set_key(text, "obs_nudge_opt", ", ".join(["0"] * n) + ",")
    past = lhn_past(text, rh)
    text = lhn_on(text, rh, n)
    open(os.path.join(w, "namelist.input"), "w").write(text)
    os.remove(os.path.join(w, "namelist.full"))
    if past:
        lhn_alarm_off(w, t)
    print(f"leg: on from {t:%Y-%m-%d %H:%M}")


def variant(w, table, name):
    """A case's variant (tools/variants.json): its namelist keys set in WORK, its environment printed for run.sh."""
    v = json.load(open(table))[name]
    nml = os.path.join(w, "namelist.input")
    text = open(nml).read()
    for k, val in v.get("namelist", {}).items():
        text = set_key(text, k, val)
    # Keys of a namelist group the case's namelist may not have (noah_mp's): set where they are, else added to the
    # group, the group added at the end where it isn't there.
    for grp, keys in v.get("groups", {}).items():
        for k, val in keys.items():
            if re.search(rf"^\s*{k}\s*=", text, re.M):
                text = set_key(text, k, val)
                continue
            if not re.search(rf"^\s*&{grp}\s*$", text, re.M):
                text = text.rstrip("\n") + f"\n&{grp}\n/\n"
            text = re.sub(rf"(^\s*&{grp}\s*\n)", rf"\1 {k} = {val}\n", text, count=1, flags=re.M)
    open(nml, "w").write(text)
    for k, val in v.get("env", {}).items():
        print(f"export {k}={val}")


def main(argv):
    what, w = argv[0], argv[1]
    if what == "prep":
        prep(w, argv[2] if len(argv) > 2 else "", int(argv[3]) if len(argv) > 3 else 60)
    elif what == "save":
        return save(w, argv[2], datetime.strptime(argv[3], FMT))
    elif what == "ts":
        ts_merge(w)
    elif what == "variant":
        variant(w, argv[2], argv[3])
    elif what == "until":
        until(w, argv[2])
    elif what == "resume":
        resume(w, argv[2], datetime.strptime(argv[3], FMT))
    elif what == "start":
        print(start_of(w).strftime(FMT))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
