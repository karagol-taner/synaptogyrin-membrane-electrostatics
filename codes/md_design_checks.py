import hashlib
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from functools import reduce

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INP = os.path.join(ROOT, "md", "inputs")
REF = os.path.join(INP, "2024_reference")
ALL_ISOFORMS = ("SYNGR1", "SYNGR2", "SYNGR3", "SYNGR4")
MD_ISOFORMS = ("SYNGR1", "SYNGR3")
N_ACETYL_MET1 = {"SYNGR1": True, "SYNGR2": True, "SYNGR3": True, "SYNGR4": False}
FALLBACK_ORIENTED = {
    "SYNGR1": os.path.join(REF, "SNG1_act_step2_orient.pdb"),
    "SYNGR3": os.path.join(REF, "SNG3_act_step2_orient.pdb"),
}

DESIGN = {
    "water_thickness_A": 22.5,
    "box_xy_guess_A": 90.0,
    "kcl_M": 0.15,
    "ref_t": 303.15,
    "dt_production": 0.004,
    "ns_per_run": 100,
    "total_ns": 200,
    "target_frames": 2000,
    "replicates": 3,
    "his_state": "HSD",
    "burn_fraction": 0.2,
    "contact_cutoff_A": 4.0,
    "hbond_da_cutoff_A": 3.5,
    "hbond_hda_angle_deg": 30.0,
    "lipid_fraction_tolerance": 0.02,
    "ions": ["POT", "CLA"],
    "index_groups": ["SOLU", "MEMB", "SOLV", "SOLU_MEMB"],
    "plddt_floor": 70.0,
    "plddt_run": 5,
    "ph_low": 5.5,
    "ph_high": 7.25,
    "membrane_core_half_A": 15.0,
    "bilayer_slab_A": 48.0,
}
LIPIDS_PER_LEAFLET = {"CHL1": 60, "POPC": 26, "POPE": 30, "SOPS": 9, "PSM": 6, "SAPI": 2}
ANIONIC_LIPIDS = ["SOPS", "SAPI"]
A100_ATOM_STEPS_PER_S = 81.421e6
FULL_CHAIN_ATOMS = {"CHL1": 74, "POPC": 134, "POPE": 125, "SOPS": 130, "PSM": 124, "SAPI": 152}
LIPIDS = ["CHL1", "POPC", "POPE", "SOPS", "PSM", "SAPI"]
THREE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "HSD": "H", "HSE": "H", "HSP": "H", "ILE": "I", "LEU": "L",
    "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}
PROPKA_BIN = shutil.which("propka3") or os.path.join(os.path.dirname(sys.executable), "propka3")
if not os.path.isfile(PROPKA_BIN):
    raise SystemExit("propka3 executable not found")


def pdb_atoms(path):
    rows = []
    for l in open(path):
        if l.startswith(("ATOM", "HETATM")):
            rows.append({
                "name": l[12:16].strip(), "resn": l[17:21].strip(), "resi": int(l[22:26]),
                "x": float(l[30:38]), "y": float(l[38:46]), "z": float(l[46:54]),
                "b": float(l[60:66]) if len(l) > 65 and l[60:66].strip() else 0.0,
            })
    return pd.DataFrame(rows)


def rigid_ca_rmsd(df_a, df_b):
    ca_a = df_a[df_a.name == "CA"].sort_values("resi")
    ca_b = df_b[df_b.name == "CA"].sort_values("resi")
    if list(ca_a.resi) != list(ca_b.resi):
        raise SystemExit("CA residue numbers differ between AF3 model and oriented PDB")
    p = ca_a[["x", "y", "z"]].to_numpy()
    q = ca_b[["x", "y", "z"]].to_numpy()
    p = p - p.mean(0)
    q = q - q.mean(0)
    u, _, vt = np.linalg.svd(p.T @ q)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return float(np.sqrt(((p @ u @ vt - q) ** 2).sum(1).mean()))


def itp_atoms(path):
    sec, out = None, []
    for l in open(path):
        s = l.split(";")[0].strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"\[\s*(\w+)\s*\]", s)
        if m:
            sec = m.group(1).lower()
            continue
        if sec == "atoms":
            p = s.split()
            out.append({"resnr": int(p[2]), "resname": p[3], "name": p[4], "mass": float(p[7])})
    return pd.DataFrame(out)


def itp_bonds(path):
    sec, out = None, []
    for l in open(path):
        s = l.split(";")[0].strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"\[\s*(\w+)\s*\]", s)
        if m:
            sec = m.group(1).lower()
            continue
        if sec == "bonds":
            p = s.split()
            out.append((int(p[0]), int(p[1])))
    return out


def top_molecules(path):
    sec, out = None, {}
    for l in open(path):
        s = l.split(";")[0].strip()
        if not s:
            continue
        m = re.match(r"\[\s*(\w+)\s*\]", s)
        if m:
            sec = m.group(1).lower()
            continue
        if sec == "molecules":
            n, c = s.split()[:2]
            out[n] = out.get(n, 0) + int(c)
    return out


def str_value(path, key):
    for l in open(path):
        m = re.match(r"\s*SET\s+%s\s*=\s*(\S+)" % key, l, re.I)
        if m:
            return float(m.group(1))
    raise SystemExit("%s holds no %s" % (path, key))


def inp_value(path, key):
    for l in open(path):
        m = re.match(r"\s*(?:set|calc)\s+%s\s*=\s*(\S+)" % key, l, re.I)
        if m:
            return float(m.group(1))
    raise SystemExit("%s holds no %s" % (path, key))


def mdp_value(path, key):
    val = None
    for l in open(path):
        m = re.match(r"\s*([A-Za-z0-9_\-]+)\s*=\s*([^;]*)", l)
        if m and m.group(1).replace("_", "-").lower() == key:
            val = m.group(2).strip()
    return val


AF3 = {}
ORIENTED = {}
for iso in ALL_ISOFORMS:
    af_path = os.path.join(ROOT, "structures", "AF3_%s.pdb" % iso)
    if not os.path.isfile(af_path):
        if iso in MD_ISOFORMS:
            raise SystemExit("missing required MD structure %s" % af_path)
        continue
    or_cand = os.path.join(INP, "AF3_%s_orient.pdb" % iso)
    or_path = or_cand if os.path.isfile(or_cand) else FALLBACK_ORIENTED.get(iso)
    if not or_path or not os.path.isfile(or_path):
        raise SystemExit("%s is present in structures/ without PPM-oriented %s" % (af_path, or_cand))
    AF3[iso] = af_path
    ORIENTED[iso] = or_path

spec = {"design": DESIGN, "md_isoforms": list(MD_ISOFORMS), "isoforms": {}}
plddt_rows = []
for iso, path in AF3.items():
    df = pdb_atoms(path)
    df_or = pdb_atoms(ORIENTED[iso])
    rmsd_or = rigid_ca_rmsd(df, df_or)
    if rmsd_or > 0.05:
        raise SystemExit("%s and %s differ by %.3f A CA RMSD" % (path, ORIENTED[iso], rmsd_or))
    ca = df[df.name == "CA"].sort_values("resi")
    seq = "".join(THREE[r] for r in ca.resn)
    ok = (ca.b.values >= DESIGN["plddt_floor"]).astype(int)
    k = DESIGN["plddt_run"]
    last = max(int(ca.resi.values[i + k - 1]) for i in range(len(ok) - k + 1) if ok[i:i + k].all())
    tail = ca[ca.resi > last]
    sg = df[df.name == "SG"].set_index("resi")[["x", "y", "z"]]
    ss = [(int(a), int(b), round(float(np.linalg.norm(sg.loc[a] - sg.loc[b])), 2))
          for a, b in itertools.combinations(sorted(sg.index), 2)
          if np.linalg.norm(sg.loc[a] - sg.loc[b]) < 2.5]
    if len(ss) != 1:
        raise SystemExit("%s: expected 1 disulfide under 2.5 A, found %s" % (iso, ss))
    ca_or = df_or[df_or.name == "CA"].sort_values("resi")
    cyto_sign = float(np.sign(ca_or[ca_or.resi <= 15].z.mean()))
    res_face = {int(r.resi): ("cytosolic" if np.sign(r.z) == cyto_sign else "luminal")
                for r in ca_or[ca_or.resi <= last].itertuples()}
    tm_spans = []
    in_core = ca_or[ca_or.resi <= last]
    core_res = [int(r.resi) for r in in_core.itertuples() if abs(r.z) <= DESIGN["membrane_core_half_A"]]
    for _, grp in itertools.groupby(enumerate(core_res), lambda ix: ix[0] - ix[1]):
        seg = [v for _, v in grp]
        if len(seg) >= 10:
            tm_spans.append([seg[0], seg[-1]])
    if len(tm_spans) != 4:
        raise SystemExit("%s: expected 4 transmembrane core segments, found %s" % (iso, tm_spans))
    tail_seq = seq[last:]
    spec["isoforms"][iso] = {
        "af3_model": os.path.relpath(path, ROOT),
        "oriented_model": os.path.relpath(ORIENTED[iso], ROOT),
        "n_acetyl_met1": N_ACETYL_MET1[iso],
        "length": len(seq),
        "last_res": last,
        "seq": seq[:last],
        "full_seq": seq,
        "his": [i + 1 for i, a in enumerate(seq[:last]) if a == "H"],
        "his_full": [i + 1 for i, a in enumerate(seq) if a == "H"],
        "disulfides": [[a, b] for a, b, _ in ss],
        "sg_sg_A": [d for _, _, d in ss],
        "tm_core_spans": tm_spans,
        "cytosolic_residues": [r for r, f in res_face.items() if f == "cytosolic"],
        "luminal_residues": [r for r, f in res_face.items() if f == "luminal"],
        "tail": {
            "first": last + 1, "last": len(seq), "n": len(tail_seq),
            "mean_plddt": round(float(tail.b.mean()), 1),
            "asp_glu": sum(tail_seq.count(c) for c in "DE"),
            "lys_arg": sum(tail_seq.count(c) for c in "KR"),
            "net": sum(tail_seq.count(c) for c in "KR") - sum(tail_seq.count(c) for c in "DE"),
        },
    }
    for r, a, b in zip(ca.resi, seq, ca.b):
        plddt_rows.append({"iso": iso, "resi": int(r), "aa": a, "plddt": float(b)})

pd.DataFrame(plddt_rows).to_csv(os.path.join(INP, "syngr_af3_plddt.csv"), index=False)
md_pairs = {tuple(map(tuple, spec["isoforms"][i]["disulfides"])) for i in MD_ISOFORMS}
if len(md_pairs) != 1 or len(next(iter(md_pairs))) != 1:
    raise SystemExit("the MD AF3 models do not share one disulfide: %s" % md_pairs)
spec["disulfide"] = list(next(iter(md_pairs))[0])
his = spec["isoforms"]["SYNGR1"]["his"]
if len(his) != 1 or spec["isoforms"]["SYNGR3"]["his"]:
    raise SystemExit("expected one His in SYNGR1 and none in SYNGR3, found %s and %s"
                     % (his, spec["isoforms"]["SYNGR3"]["his"]))
spec["his_resid"] = his[0]

rename_atom = {("ILE", "CD"): "CD1", ("*", "OT1"): "O", ("*", "OT2"): "OXT"}
key_atom = {"ASP": ["CG"], "GLU": ["CD"], "HIS": ["NE2", "ND1"], "LYS": ["NZ"], "ARG": ["CZ"],
            "TYR": ["OH"], "CYS": ["SG"]}
rows = []
excluded_non_ionizable = []
work = tempfile.mkdtemp()
for iso, path in ORIENTED.items():
    df = pdb_atoms(path)
    heavy = df[~df.name.str.startswith("H")].copy()
    heavy["resn"] = heavy.resn.map(lambda r: "HIS" if r in ("HSD", "HSE", "HSP") else r)
    heavy["name"] = [rename_atom.get((r, n), rename_atom.get(("*", n), n)) for r, n in zip(heavy.resn, heavy.name)]
    with open(os.path.join(work, iso + ".pdb"), "w") as fh:
        for i, a in enumerate(heavy.itertuples(), 1):
            nm = " %-3s" % a.name if len(a.name) < 4 else a.name
            fh.write("ATOM  %5d %s %3s A%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s\n"
                     % (i, nm, a.resn, a.resi, a.x, a.y, a.z, a.name[0]))
        fh.write("END\n")
    subprocess.run([PROPKA_BIN, "-q", iso + ".pdb"], cwd=work, check=True)
    summ = open(os.path.join(work, iso + ".pka")).read().split("SUMMARY OF THIS PREDICTION")[1].split("----")[0]
    cyto = np.sign(df[(df.resi <= 15) & (df.name == "CA")].z.mean())
    iso_ss = spec["isoforms"][iso]["disulfides"][0]
    ss_z = df[df.resi.isin(iso_ss) & (df.name == "SG")].z
    if len(ss_z) != 2 or (np.sign(ss_z) == cyto).any():
        raise SystemExit("%s: the Cys%d-Cys%d disulfide is not on the side opposite the N-terminus, so "
                         "the luminal face cannot be assigned" % (iso, *iso_ss))
    for l in summ.splitlines():
        m = re.match(r"\s+(\S+)\s+(\d+)\s+(\w)\s+([-\d.]+)\s+([-\d.]+)", l)
        if not m:
            continue
        res, resi, pka, mpka = m.group(1), int(m.group(2)), float(m.group(4)), float(m.group(5))
        if res == "CYS" and resi in iso_ss:
            excluded_non_ionizable.append({"iso": iso, "res": res, "resi": resi, "reason": "disulfide_cystine"})
            continue
        if res == "N+" and N_ACETYL_MET1[iso]:
            excluded_non_ionizable.append({"iso": iso, "res": res, "resi": resi, "reason": "n_acetyl_met1"})
            continue
        names = key_atom.get(res, ["CA"])
        z = heavy[(heavy.resi == resi) & (heavy.name.isin(names))].z.mean()
        side = ("membrane core" if abs(z) <= DESIGN["membrane_core_half_A"]
                else ("cytosolic" if np.sign(z) == cyto else "luminal"))
        rows.append({"iso": iso, "res": res, "resi": resi, "pKa": pka, "model_pKa": mpka,
                     "z_A": round(float(z), 2), "side": side,
                     "face": "cytosolic" if np.sign(z) == cyto else "luminal",
                     "switches_between_pH": DESIGN["ph_low"] < pka < DESIGN["ph_high"]})
pk = pd.DataFrame(rows)
pk.to_csv(os.path.join(INP, "syngr_propka_2024_models.csv"), index=False)
h = pk[(pk.iso == "SYNGR1") & (pk.res == "HIS") & (pk.resi == spec["his_resid"])].iloc[0]
pk_md = pk[pk.iso.isin(MD_ISOFORMS)]
lum_md = pk_md[pk_md.face == "luminal"]
lum_window_md = int(((lum_md.pKa >= DESIGN["ph_low"]) & (lum_md.pKa <= DESIGN["ph_high"])).sum())
lum_all = pk[pk.face == "luminal"]
spec["propka"] = {
    "version": subprocess.run([PROPKA_BIN, "--version"], capture_output=True, text=True).stdout.strip(),
    "isoforms_analyzed": list(AF3.keys()),
    "groups": int(len(pk)),
    "md_groups": int(len(pk_md)),
    "switching_groups": int(pk.switches_between_pH.sum()),
    "md_switching_groups": int(pk_md.switches_between_pH.sum()),
    "luminal_groups": int(len(lum_all)),
    "md_luminal_groups": int(len(lum_md)),
    "luminal_groups_in_window": int(((lum_all.pKa >= DESIGN["ph_low"]) & (lum_all.pKa <= DESIGN["ph_high"])).sum()),
    "md_luminal_groups_in_window": lum_window_md,
    "excluded_non_ionizable": len(excluded_non_ionizable),
    "his_pKa": float(h.pKa),
    "his_side": h.side,
    "his_face": h.face,
    "his_z_A": float(h.z_A),
}
if lum_window_md:
    raise SystemExit("%d luminal groups in SYNGR1/SYNGR3 have pKa between pH %g and %g, so one fixed-protonation "
                     "build cannot stand for both pH values" % (lum_window_md, DESIGN["ph_low"], DESIGN["ph_high"]))

letters = "ABCDEFGH"[:DESIGN["replicates"]]
spec["runs"] = [{"run": "%s-%s" % (iso, L), "job": "%s_%s" % (iso, L), "iso": iso,
                 "his": DESIGN["his_state"] if spec["isoforms"][iso]["his"] else None}
                for L in letters for iso in MD_ISOFORMS]

nleaf_fixed = sum(LIPIDS_PER_LEAFLET.values())
g_fixed = reduce(math.gcd, [LIPIDS_PER_LEAFLET[l] for l in LIPIDS])
ratio = {l: LIPIDS_PER_LEAFLET[l] // g_fixed for l in LIPIDS}
off = {l: 0.0 for l in LIPIDS}
apl = 6946.1 / 133.0
aprot_map = {"SYNGR1": 696.2, "SYNGR3": 724.1}
nprot_fallback = {"SYNGR1": 2742, "SYNGR3": 2652}

if os.path.isdir(REF):
    systems = ["SNG1_rest", "SNG1_actCa", "SNG1_actnoca", "SNG3_rest", "SNG3_actCa", "SNG3_actnoca"]
    md5 = {s: hashlib.md5(open(os.path.join(REF, s + "_PROA.itp"), "rb").read()).hexdigest() for s in systems}
    tops = {s: top_molecules(os.path.join(REF, s + "_topol.top")) for s in systems}
    counts = tops["SNG1_rest"]
    g = reduce(math.gcd, [counts[l] for l in LIPIDS])
    ratio = {l: counts[l] // g for l in LIPIDS}
    if any({l: t[l] for l in LIPIDS} != {l: counts[l] for l in LIPIDS} for t in tops.values()):
        raise SystemExit("the 2024 systems do not share one lipid composition")

    rsum = float(sum(ratio.values()))
    off = {l: abs(LIPIDS_PER_LEAFLET[l] / nleaf_fixed - ratio[l] / rsum) for l in LIPIDS}
    if max(off.values()) > DESIGN["lipid_fraction_tolerance"]:
        raise SystemExit("fixed per-leaflet lipid counts miss the ratio tolerance: %s" % off)

    p1 = itp_atoms(os.path.join(REF, "SNG1_rest_PROA.itp"))
    popc = itp_atoms(os.path.join(REF, "SNG1_rest_POPC.itp"))
    tail_c = sorted({n for n in popc.name if re.match(r"C2\d$", n)})
    sg_bond = False
    names = itp_atoms(os.path.join(REF, "SNG1_rest_PROA.itp"))
    sg_idx = {int(r.resnr): i + 1 for i, r in enumerate(names.itertuples()) if r.name == "SG"}
    for a, b in itp_bonds(os.path.join(REF, "SNG1_rest_PROA.itp")):
        if {a, b} == {sg_idx.get(spec["disulfide"][0]), sg_idx.get(spec["disulfide"][1])}:
            sg_bond = True
    boxes = [str_value(os.path.join(REF, f), "A") for f in ("SNG3_rest_step5_assembly.str", "SNG1_act_step5_assembly.str")]
    spec["build_2024"] = {
        "protein_topology_identical_within_isoform": all(md5["SNG1_rest"] == md5[s] for s in systems[:3])
                                                      and all(md5["SNG3_rest"] == md5[s] for s in systems[3:]),
        "his_state": sorted(set(p1[p1.resnr == spec["his_resid"]].resname)),
        "n_term_atoms": sorted(set(p1[(p1.resnr == 1) & p1.name.isin(["HT1", "HT2", "HT3", "CAY"])].name)),
        "c_term_atoms": sorted(set(p1[(p1.resnr == p1.resnr.max()) & p1.name.isin(["OT1", "OT2", "NT"])].name)),
        "disulfide_bonded": sg_bond,
        "max_h_mass": float(p1[p1.name.str.startswith("H")].mass.max()),
        "dt_production": float(mdp_value(os.path.join(REF, "SNG1_actnoca_step7_production.mdp"), "dt")),
        "dcle_min": min(t.get("DCLE", 0) for t in tops.values()),
        "dcle_max": max(t.get("DCLE", 0) for t in tops.values()),
        "cal": {s: t.get("CAL", 0) for s, t in tops.items()},
        "popc_atoms": int(len(popc)),
        "tail_carbons_per_chain": len(tail_c),
        "lipid_counts": {l: counts[l] for l in LIPIDS},
        "box_xy_A": [round(min(boxes), 1), round(max(boxes), 1)],
        "water_thickness_A": inp_value(os.path.join(REF, "SNG3_rest_step3_size.inp"), "wboxZ"),
        "kcl_M": round(counts["CLA"] / counts["TIP3"] * 55.5, 2),
        "ref_t": sorted({float(x) for x in mdp_value(os.path.join(REF, "SNG1_actnoca_step7_production.mdp"), "ref-t").split()}),
    }
    liparea = inp_value(os.path.join(REF, "SNG3_rest_step3_size.inp"), "liptoparea")
    nlip = inp_value(os.path.join(REF, "SNG3_rest_step3_size.inp"), "nliptop")
    apl = liparea / nlip
    aprot_map = {
        "SYNGR1": str_value(os.path.join(REF, "SNG1_act_step5_assembly.str"), "A") ** 2 - liparea,
        "SYNGR3": str_value(os.path.join(REF, "SNG3_rest_step3_size.str"), "A") ** 2 - liparea,
    }

spec["lipid_ratio"] = ratio
spec["lipids_per_leaflet"] = {l: LIPIDS_PER_LEAFLET[l] for l in LIPIDS}
spec["lipid_counts"] = {l: 2 * LIPIDS_PER_LEAFLET[l] for l in LIPIDS}
spec["anionic_lipids"] = list(ANIONIC_LIPIDS)

lip_atoms_per_leaf = sum(LIPIDS_PER_LEAFLET[l] * FULL_CHAIN_ATOMS[l] for l in LIPIDS)
est = []
for iso in MD_ISOFORMS:
    df = pdb_atoms(ORIENTED[iso])
    last = spec["isoforms"][iso]["last_res"]
    kept = df[df.resi <= last]
    span = kept.z.max() - kept.z.min()
    itp_ref = os.path.join(REF, ("SNG1" if iso == "SYNGR1" else "SNG3") + "_rest_PROA.itp")
    nprot = (int((itp_atoms(itp_ref).resnr <= last).sum()) + 6) if os.path.isfile(itp_ref) else nprot_fallback[iso]
    nleaf = nleaf_fixed
    L = math.sqrt(nleaf * apl + aprot_map[iso])
    H = span + 2 * DESIGN["water_thickness_A"]
    nwat = 0.0334 * L * L * (H - DESIGN["bilayer_slab_A"])
    atoms = nprot + 2 * lip_atoms_per_leaf + 3 * nwat + 2 * round(nwat * DESIGN["kcl_M"] / 55.5) + 40
    nsday = A100_ATOM_STEPS_PER_S / atoms * 86400 * DESIGN["dt_production"] * 1e-3
    est.append({
        "iso": iso, "residues": "1-%d" % last, "box_xy_A": round(L, 1), "box_z_A": round(H, 1),
        "lipids_per_leaflet": nleaf, "protein_atoms": nprot, "atoms": int(round(atoms, -2)),
        "ns_per_day_A100": round(nsday, 1),
    })
est = pd.DataFrame(est)
est.to_csv(os.path.join(INP, "syngr_build_size_estimates.csv"), index=False)
nsd = est.set_index("iso").ns_per_day_A100
days = sum(DESIGN["ns_per_run"] / nsd[r["iso"]] for r in spec["runs"])
hours = DESIGN["ns_per_run"] / est.ns_per_day_A100 * 24
spec["estimate"] = {
    "box_xy_min_A": round(float(est.box_xy_A.min()), 1),
    "box_xy_max_A": round(float(est.box_xy_A.max()), 1),
    "atoms_min": int(est.atoms.min()),
    "atoms_max": int(est.atoms.max()),
    "hours_per_run_min": round(float(hours.min()), 1),
    "hours_per_run_max": round(float(hours.max()), 1),
    "runs": len(spec["runs"]),
    "a100_days": round(float(days), 1),
    "a100_days_at_total_ns": round(float(days * DESIGN["total_ns"] / DESIGN["ns_per_run"]), 1),
    "lipids_per_leaflet": int(nleaf_fixed),
    "lipids_total": int(2 * nleaf_fixed),
    "max_fraction_offset": round(float(max(off.values())), 4),
}

json.dump(spec, open(os.path.join(INP, "build_spec.json"), "w"), indent=1)
print(json.dumps({k: spec[k] for k in ("disulfide", "his_resid", "lipid_ratio", "lipids_per_leaflet", "lipid_counts", "propka", "runs", "estimate")}, indent=1))
for iso, v in spec["isoforms"].items():
    print(iso, "keep 1-%d" % v["last_res"], "TM", v["tm_core_spans"], "tail", v["tail"], "SG-SG", v["sg_sg_A"])
