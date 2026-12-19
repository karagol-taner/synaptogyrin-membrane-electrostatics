import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INP = os.path.join(ROOT, "md", "inputs")
OUT = os.path.join(ROOT, "results")
ACID = {"ASP", "GLU", "C-", "TYR", "CYS"}
BASE = {"LYS", "ARG", "HIS", "N+"}
PH_GRID = np.round(np.arange(4.0, 8.0001, 0.05), 2)
ISO_ORDER = ("SYNGR1", "SYNGR2", "SYNGR3", "SYNGR4")

spec = json.load(open(os.path.join(INP, "build_spec.json")))
ph_low, ph_high = spec["design"]["ph_low"], spec["design"]["ph_high"]
pk = pd.read_csv(os.path.join(INP, "syngr_propka_2024_models.csv"))


def part(r):
    t = spec["isoforms"][r.iso]["tail"]
    if r.face == "luminal":
        return "luminal face"
    if t["first"] <= r.resi <= t["last"] and r.res != "N+":
        return "cytosolic C-terminal tail"
    return "cytosolic face"


pk["part"] = [part(r) for r in pk.itertuples()]
if (pk[pk.part == "cytosolic C-terminal tail"].face != "cytosolic").any():
    raise SystemExit("a C-terminal tail group sits on the luminal side")
for iso in pk.iso.unique():
    ss = set(spec["isoforms"][iso]["disulfides"][0])
    if ((pk.iso == iso) & (pk.res == "CYS") & pk.resi.isin(ss)).any():
        raise SystemExit("%s: disulfide cystine present in titratable table" % iso)
    if spec["isoforms"][iso]["n_acetyl_met1"] and ((pk.iso == iso) & (pk.res == "N+")).any():
        raise SystemExit("%s: N-acetylated Met1 carries free N+ in titratable table" % iso)


def charge(df, pka_col, ph):
    a = df[df.res.isin(ACID)][pka_col].to_numpy()
    b = df[df.res.isin(BASE)][pka_col].to_numpy()
    return float(-(1 / (1 + 10.0 ** (a - ph))).sum() + (1 / (1 + 10.0 ** (ph - b))).sum())


present_isos = [i for i in ISO_ORDER if i in set(pk.iso)]
curves, summary = [], []
for iso in present_isos:
    d = pk[pk.iso == iso]
    parts = [(p, d[d.part == p]) for p in ("luminal face", "cytosolic face", "cytosolic C-terminal tail")]
    parts.append(("whole protein", d))
    for name, f in parts:
        for src, col in (("PROPKA", "pKa"), ("model pKa", "model_pKa")):
            for ph in PH_GRID:
                curves.append({"iso": iso, "part": name, "pKa_source": src, "pH": ph, "charge": round(charge(f, col, ph), 4)})
            lo, hi = charge(f, col, ph_low), charge(f, col, ph_high)
            summary.append({
                "iso": iso, "part": name, "pKa_source": src, "groups": len(f),
                "groups_pKa_in_window": int(((f[col] >= ph_low) & (f[col] <= ph_high)).sum()),
                "charge_pH_%g" % ph_low: round(lo, 2),
                "charge_pH_%g" % ph_high: round(hi, 2),
                "change": round(hi - lo, 2),
            })
summary = pd.DataFrame(summary)
os.makedirs(OUT, exist_ok=True)
pd.DataFrame(curves).to_csv(os.path.join(OUT, "face_charge_by_pH.csv"), index=False)
summary.to_csv(os.path.join(OUT, "face_charge_summary.csv"), index=False)
pd.set_option("display.width", 160)
print(summary[summary.pKa_source == "PROPKA"].to_string(index=False))
w = summary[summary.pKa_source == "PROPKA"].pivot(index="part", columns="iso", values="charge_pH_%g" % ph_high)
if {"SYNGR1", "SYNGR3"} <= set(w.columns):
    print("\nSYNGR3 minus SYNGR1 at pH %g:" % ph_high, (w.SYNGR3 - w.SYNGR1).round(2).to_dict())
