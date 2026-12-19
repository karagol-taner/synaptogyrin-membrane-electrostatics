#!/usr/bin/env python3

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

PROJ = Path(__file__).resolve().parent.parent
INP = PROJ / "md/inputs"
OUT = PROJ / "results"
ISO_ORDER = ("SYNGR1", "SYNGR2", "SYNGR3", "SYNGR4")

ORIENTED_PDB = {
    "SYNGR1": INP / "AF3_SYNGR1_orient.pdb",
    "SYNGR2": INP / "AF3_SYNGR2_orient.pdb",
    "SYNGR3": INP / "AF3_SYNGR3_orient.pdb",
    "SYNGR4": INP / "AF3_SYNGR4_orient.pdb",
}

ACID_GROUPS = {"ASP", "GLU", "CYS", "TYR", "C-"}
BASE_GROUPS = {"HIS", "LYS", "ARG", "N+"}


MAX_SASA_TIEN = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}
VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "HSD": "H",
    "HSE": "H", "HSP": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
    "TRP": "W", "TYR": "Y", "VAL": "V",
}
MODEL_PKA = {"D": 3.8, "E": 4.5, "C": 9.0, "Y": 10.0, "H": 6.5, "K": 10.5, "R": 12.5, "C-": 3.2, "N+": 8.0}
ACID_1 = {"D", "E", "C", "Y", "C-"}
BASE_1 = {"H", "K", "R", "N+"}
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
MAMMAL_TAXA = {
    "Homininae", "Hominidae", "Hominoidea", "Catarrhini", "Simiiformes",
    "Haplorrhini", "Primates", "Euarchontoglires", "Boreoeutheria",
    "Eutheria", "Theria", "Mammalia",
}


def group_charge(res_type: str, pka: float, ph: float) -> float:
    if res_type in ACID_GROUPS:
        return -1.0 / (1.0 + 10.0 ** (pka - ph))
    if res_type in BASE_GROUPS:
        return +1.0 / (1.0 + 10.0 ** (ph - pka))
    return 0.0


def token_charge(tok: str, ph: float) -> float:
    pka = MODEL_PKA.get(tok)
    if pka is None:
        return 0.0
    if tok in ACID_1:
        return -1.0 / (1.0 + 10.0 ** (pka - ph))
    if tok in BASE_1:
        return +1.0 / (1.0 + 10.0 ** (ph - pka))
    return 0.0


def parse_pdb_heavy_atoms(pdb_path: Path, max_res: int = None):
    atoms = []
    for line in pdb_path.read_text().splitlines():
        if not line.startswith("ATOM  "):
            continue
        aname = line[12:16].strip()
        elem = line[76:78].strip() or aname[0]
        if elem == "H" or aname.startswith("H"):
            continue
        resi = int(line[22:26])
        if max_res is not None and resi > max_res:
            continue
        resn = line[17:20].strip()
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
        atoms.append({"resi": resi, "resn": resn, "name": aname, "elem": elem[0], "xyz": xyz})
    return atoms


def golden_sphere_points(n_pts: int = 92) -> np.ndarray:
    idx = np.arange(n_pts, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_pts)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * idx
    return np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])


def compute_shrake_rupley_sasa_and_surface(atoms, probe_r: float = 1.4, n_rays: int = 92):

    coords = np.array([a["xyz"] for a in atoms], dtype=float)
    radii = np.array([VDW_RADII.get(a["elem"], 1.70) + probe_r for a in atoms], dtype=float)
    rays = golden_sphere_points(n_rays)
    tree = cKDTree(coords)
    max_r = float(radii.max())

    res_sasa = {}
    res_aa = {}
    res_ca_z = {}
    surf_pts = []

    for i, a in enumerate(atoms):
        r_i = radii[i]
        ri = a["resi"]
        res_aa[ri] = AA3_TO_1.get(a["resn"], "X")
        if a["name"] == "CA":
            res_ca_z[ri] = float(a["xyz"][2])
        cand = [j for j in tree.query_ball_point(coords[i], r_i + max_r) if j != i]
        pts = coords[i][None, :] + r_i * rays
        if cand:
            nbr_xyz = coords[cand]
            nbr_r2 = radii[cand] ** 2

            diff = pts[:, None, :] - nbr_xyz[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
            exposed = np.all(d2 >= (nbr_r2[None, :] - 1e-9), axis=1)
        else:
            exposed = np.ones(n_rays, dtype=bool)
        n_exp = int(exposed.sum())
        area_i = 4.0 * math.pi * (r_i ** 2) * (n_exp / float(n_rays))
        res_sasa[ri] = res_sasa.get(ri, 0.0) + area_i
        if n_exp > 0:
            surf_pts.append(pts[exposed])

    surf_xyz = np.vstack(surf_pts) if surf_pts else np.zeros((0, 3))
    rows = []
    for ri in sorted(res_sasa.keys()):
        aa1 = res_aa[ri]
        sasa = res_sasa[ri]
        rsasa = min(1.5, sasa / MAX_SASA_TIEN.get(aa1, 200.0))
        rows.append({"resi": ri, "aa1": aa1, "z_ca_A": round(res_ca_z.get(ri, 0.0), 3), "sasa_A2": round(sasa, 3), "rsasa": round(rsasa, 4)})
    return pd.DataFrame(rows), surf_xyz


def charge_center_xyz(atoms_by_res, res_type: str, resi: int) -> np.ndarray:
    ratoms = atoms_by_res.get(resi, [])
    if not ratoms:
        return np.zeros(3)
    target_names = {
        "ASP": ("OD1", "OD2", "CG"),
        "GLU": ("OE1", "OE2", "CD"),
        "HIS": ("ND1", "NE2", "CG", "CE1"),
        "LYS": ("NZ",),
        "ARG": ("CZ", "NH1", "NH2", "NE"),
        "TYR": ("OH",),
        "CYS": ("SG",),
        "N+": ("N",),
        "C-": ("O", "OXT", "C"),
    }.get(res_type, ("CA",))
    sel = [a["xyz"] for a in ratoms if a["name"] in target_names]
    if not sel:
        sel = [a["xyz"] for a in ratoms if a["name"] == "CA"] or [ratoms[0]["xyz"]]
    return np.mean(sel, axis=0)


def run_propka_trimmed_vs_full(spec: dict, pk_full: pd.DataFrame):

    propka_bin = shutil.which("propka3") or str(Path(sys.executable).parent / "propka3")
    rows = []
    tmp_dir = Path(tempfile.mkdtemp(prefix="syngr_pk_"))
    try:
        for iso in ISO_ORDER:
            last_r = int(spec["isoforms"][iso]["last_res"])
            src_pdb = ORIENTED_PDB[iso]
            trim_pdb = tmp_dir / f"{iso}_core.pdb"
            kept_lines = []
            for ln in src_pdb.read_text().splitlines():
                if ln.startswith("ATOM  "):
                    if int(ln[22:26]) <= last_r:
                        if ln[17:20] in ("HSD", "HSE", "HSP"):
                            ln = ln[:17] + "HIS" + ln[20:]
                        kept_lines.append(ln)
            kept_lines.append("END")
            trim_pdb.write_text("\n".join(kept_lines) + "\n")
            subprocess.run([propka_bin, str(trim_pdb)], cwd=str(tmp_dir), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            pka_file = tmp_dir / f"{iso}_core.pka"
            in_sum = False
            trim_map = {}
            for ln in pka_file.read_text().splitlines():
                if ln.strip().startswith("SUMMARY OF THIS PREDICTION"):
                    in_sum = True
                    continue
                if in_sum:
                    if ln.strip().startswith("---") or not ln.strip():
                        if trim_map and ln.strip().startswith("---"):
                            break
                        continue
                    parts = ln.split()
                    if len(parts) >= 4 and parts[0] in ("ASP", "GLU", "HIS", "CYS", "TYR", "LYS", "ARG", "N+", "C-"):
                        try:
                            r_num = int(parts[1])
                            val = float(parts[3])
                            trim_map[(parts[0], r_num)] = val
                        except ValueError:
                            pass
            sub_f = pk_full[(pk_full.iso == iso) & (pk_full.resi <= last_r) & (pk_full.res != "C-")]
            diffs = []
            for r in sub_f.itertuples():
                k = (r.res, int(r.resi))
                if k not in trim_map:
                    raise RuntimeError(f"Missing {iso} {k} in trimmed PROPKA")
                dp = trim_map[k] - float(r.pKa)
                diffs.append(abs(dp))
                rows.append({
                    "iso": iso, "res": r.res, "resi": int(r.resi), "face": r.face,
                    "pKa_full_length": round(float(r.pKa), 3),
                    "pKa_trimmed_core": round(float(trim_map[k]), 3),
                    "delta_pKa_trim_minus_full": round(float(dp), 3),
                })
            print(f"  {iso} trimmed(1-{last_r}) vs full PROPKA: n={len(diffs)} groups, max |dpKa|={max(diffs):.3f}, mean |dpKa|={np.mean(diffs):.4f}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return pd.DataFrame(rows)


def main():
    spec = json.loads((INP / "build_spec.json").read_text())
    pk_df = pd.read_csv(INP / "syngr_propka_2024_models.csv")


    z_cuts = np.round(np.arange(-5.0, 5.01, 0.5), 2)
    z_rows = []
    for iso in ISO_ORDER:
        last_r = int(spec["isoforms"][iso]["last_res"])
        core_pk = pk_df[(pk_df.iso == iso) & (pk_df.resi <= last_r) & (pk_df.res != "C-")].copy()
        for zc in z_cuts:
            lum = core_pk[core_pk.z_A > zc]
            cyto = core_pk[core_pk.z_A <= zc]
            q_lum_55 = sum(group_charge(r.res, float(r.pKa), 5.5) for r in lum.itertuples())
            q_lum_725 = sum(group_charge(r.res, float(r.pKa), 7.25) for r in lum.itertuples())
            q_cyto_725 = sum(group_charge(r.res, float(r.pKa), 7.25) for r in cyto.itertuples())
            n_lum_win = sum(5.5 <= float(r.pKa) <= 7.25 for r in lum.itertuples())
            z_rows.append({
                "iso": iso,
                "z_cut_A": float(zc),
                "n_lum_groups": int(len(lum)),
                "n_lum_pKa_5.5_to_7.25": int(n_lum_win),
                "q_lum_pH5.5": round(q_lum_55, 4),
                "q_lum_pH7.25": round(q_lum_725, 4),
                "delta_q_lum_5.5_minus_7.25": round(q_lum_55 - q_lum_725, 4),
                "q_cyto_pH7.25": round(q_cyto_725, 4),
            })
    df_zsweep = pd.DataFrame(z_rows)
    df_zsweep.to_csv(OUT / "electrostatic_z_sweep.csv", index=False)


    df_trim_pk = run_propka_trimmed_vs_full(spec, pk_df)
    df_trim_pk.to_csv(OUT / "propka_trimmed_vs_full_core.csv", index=False)


    KE_OVER_EPS_MV_A = 14399.645 / 78.5
    KBT_MV = 8.617333262e-2 * 303.15
    LAMBDA_D_A = 7.85

    sasa_all = []
    pot_summary_rows = []
    pot_z_rows = []

    for iso in ISO_ORDER:
        last_r = int(spec["isoforms"][iso]["last_res"])
        core_atoms = parse_pdb_heavy_atoms(ORIENTED_PDB[iso], max_res=last_r)
        full_atoms = parse_pdb_heavy_atoms(ORIENTED_PDB[iso], max_res=None)
        atoms_by_res = {}
        for a in full_atoms:
            atoms_by_res.setdefault(a["resi"], []).append(a)

        df_sasa, surf_xyz = compute_shrake_rupley_sasa_and_surface(core_atoms, probe_r=1.4, n_rays=92)
        tm_set = set()
        for r0, r1 in spec["isoforms"][iso]["tm_core_spans"]:
            tm_set.update(range(r0, r1 + 1))
        df_sasa["iso"] = iso
        df_sasa["is_tm"] = df_sasa["resi"].isin(tm_set)
        df_sasa["exposure_class"] = [
            ("TM_buried" if rs < 0.20 else "TM_lipid_exposed") if itm else "Extramembranous_core"
            for itm, rs in zip(df_sasa["is_tm"], df_sasa["rsasa"])
        ]
        sasa_all.append(df_sasa)


        sub_pk_full = pk_df[pk_df.iso == iso].copy()
        sub_pk_core = sub_pk_full[(sub_pk_full.resi <= last_r) & (sub_pk_full.res != "C-")].copy()

        for scope_lbl, pk_sub in [("structured_core", sub_pk_core), ("full_length", sub_pk_full)]:
            q_xyz = np.array([charge_center_xyz(atoms_by_res, r.res, int(r.resi)) for r in pk_sub.itertuples()], dtype=float)
            for ph in (7.25, 5.5):
                q_vals = np.array([group_charge(r.res, float(r.pKa), ph) for r in pk_sub.itertuples()], dtype=float)

                diff = surf_xyz[:, None, :] - q_xyz[None, :, :]
                dist = np.maximum(1.4, np.linalg.norm(diff, axis=2))
                phi_mv = KE_OVER_EPS_MV_A * ((np.exp(-dist / LAMBDA_D_A) / dist) @ q_vals)

                lum_mask = surf_xyz[:, 2] > 15.0
                cyto_mask = surf_xyz[:, 2] < -15.0
                pot_summary_rows.append({
                    "iso": iso,
                    "charge_scope": scope_lbl,
                    "pH": ph,
                    "n_lum_surf_pts": int(lum_mask.sum()),
                    "n_cyto_surf_pts": int(cyto_mask.sum()),
                    "lum_phi_mean_mV": round(float(phi_mv[lum_mask].mean()), 3),
                    "lum_phi_median_mV": round(float(np.median(phi_mv[lum_mask])), 3),
                    "lum_phi_mean_kT_e": round(float(phi_mv[lum_mask].mean() / KBT_MV), 4),
                    "lum_phi_pos_frac": round(float((phi_mv[lum_mask] > 0).mean()), 4),
                    "cyto_phi_mean_mV": round(float(phi_mv[cyto_mask].mean()), 3),
                    "cyto_phi_median_mV": round(float(np.median(phi_mv[cyto_mask])), 3),
                    "cyto_phi_mean_kT_e": round(float(phi_mv[cyto_mask].mean() / KBT_MV), 4),
                    "cyto_phi_pos_frac": round(float((phi_mv[cyto_mask] > 0).mean()), 4),
                })

                if scope_lbl == "structured_core":
                    z_edges = np.arange(-32.0, 34.1, 2.0)
                    for z0, z1 in zip(z_edges[:-1], z_edges[1:]):
                        m_bin = (surf_xyz[:, 2] >= z0) & (surf_xyz[:, 2] < z1)
                        if m_bin.sum() >= 10:
                            pot_z_rows.append({
                                "iso": iso,
                                "pH": ph,
                                "z_mid_A": round(0.5 * (z0 + z1), 1),
                                "n_pts": int(m_bin.sum()),
                                "phi_mean_mV": round(float(phi_mv[m_bin].mean()), 3),
                                "phi_mean_kT_e": round(float(phi_mv[m_bin].mean() / KBT_MV), 4),
                            })

    df_sasa_all = pd.concat(sasa_all, ignore_index=True)
    df_sasa_all.to_csv(OUT / "core_residue_sasa_rsasa.csv", index=False)
    df_pot = pd.DataFrame(pot_summary_rows)
    df_pot.to_csv(OUT / "electrostatic_surface_potential.csv", index=False)
    pd.DataFrame(pot_z_rows).to_csv(OUT / "electrostatic_potential_z_profile.csv", index=False)


    pk_face = {(r.iso, int(r.resi)): r.face for r in pk_df.itertuples() if r.res not in ("N+", "C-")}
    perm_rows = []
    rng = np.random.default_rng(20261218)
    n_perm = 10000

    for iso in ISO_ORDER:
        info = spec["isoforms"][iso]
        h_seq = info["full_seq"]
        L = int(info["length"])
        last_core = int(info["last_res"])
        ss_a, ss_b = info["disulfides"][0]
        n_acet = bool(info["n_acetyl_met1"])
        lum_set = set(info["luminal_residues"])
        t0, t1 = info["tail"]["first"], info["tail"]["last"]

        pm = {}
        for r in range(1, L + 1):
            if t0 <= r <= t1:
                pm[r] = "cytosolic C-terminal tail"
            else:
                face = pk_face.get((iso, r), "luminal" if r in lum_set else "cytosolic")
                pm[r] = "luminal face" if face == "luminal" else "cytosolic face"

        hom_data = json.loads((PROJ / f"data/orthologs/{iso}_compara_orthologs.json").read_text())
        hom_list = hom_data.get("data", [{}])[0].get("homologies", [])
        seen_sp = set()
        sp_records = []
        for h in hom_list:
            if h.get("type") != "ortholog_one2one":
                continue
            sp = h["target"].get("species", "unknown")
            if sp in seen_sp:
                continue
            src_aln = h["source"]["align_seq"]
            tgt_aln = h["target"]["align_seq"]
            tgt_at_h = {}
            hi = 0
            for sc, tc in zip(src_aln, tgt_aln):
                if sc != "-":
                    hi += 1
                    tgt_at_h[hi] = tc
            core_cov = sum(1 for r in range(1, last_core + 1) if tgt_at_h.get(r, "-") in STANDARD_AA) / float(last_core)
            if core_cov < 0.80:
                continue
            seen_sp.add(sp)
            is_mammal = h.get("taxonomy_level", "") in MAMMAL_TAXA
            has_ss = (tgt_at_h.get(ss_a) == "C" and tgt_at_h.get(ss_b) == "C")
            sp_records.append((sp, is_mammal, has_ss, tgt_at_h))

        for subset_name, recs in [("all_vertebrates_qc80", sp_records), ("mammals_qc80", [x for x in sp_records if x[1]])]:
            n_sp = len(recs)
            for part_name, ph in [("luminal face", 5.5), ("luminal face", 7.25), ("cytosolic face", 7.25), ("cytosolic C-terminal tail", 7.25)]:
                cols = [r for r in range(1, L + 1) if pm[r] == part_name]
                mat_q = np.zeros((n_sp, len(cols)), dtype=float)
                n_rk = np.zeros(n_sp, dtype=int)
                n_de = np.zeros(n_sp, dtype=int)
                for si, (_, _, has_ss, tgt_map) in enumerate(recs):
                    for ci, r in enumerate(cols):
                        aa = tgt_map.get(r, "-")
                        if aa not in STANDARD_AA:
                            continue
                        if has_ss and aa == "C" and r in (ss_a, ss_b):
                            continue
                        mat_q[si, ci] = token_charge(aa, ph)
                        if aa in ("R", "K"):
                            n_rk[si] += 1
                        elif aa in ("D", "E"):
                            n_de[si] += 1
                const_q = 0.0
                if part_name == "cytosolic C-terminal tail":
                    const_q += token_charge("C-", ph)
                elif part_name == "cytosolic face" and not n_acet:
                    const_q += token_charge("N+", ph)

                obs_sum = mat_q.sum(axis=1) + const_q
                var_obs = float(np.var(obs_sum, ddof=1))

                var_indep_analytical = float(np.var(mat_q, axis=0, ddof=1).sum())


                perm_vars = np.empty(n_perm, dtype=float)
                for pi in range(n_perm):
                    tot = np.zeros(n_sp, dtype=float)
                    for ci in range(mat_q.shape[1]):
                        col_v = mat_q[:, ci]
                        if np.any(col_v != col_v[0]):
                            tot += col_v[rng.permutation(n_sp)]
                        else:
                            tot += col_v
                    perm_vars[pi] = np.var(tot, ddof=1)
                var_null_mean = float(perm_vars.mean())
                ratio = var_obs / var_null_mean if var_null_mean > 1e-12 else 1.0
                p_two = float((1 + np.sum(np.abs(perm_vars - var_null_mean) >= abs(var_obs - var_null_mean))) / (n_perm + 1))
                rk_de_r = float(np.corrcoef(n_rk, n_de)[0, 1]) if (np.std(n_rk) > 0 and np.std(n_de) > 0) else 0.0

                perm_rows.append({
                    "iso": iso,
                    "subset": subset_name,
                    "n_species": n_sp,
                    "compartment": part_name,
                    "pH": ph,
                    "mean_q_e": round(float(obs_sum.mean()), 4),
                    "sd_obs_e": round(math.sqrt(var_obs), 4),
                    "var_obs_e2": round(var_obs, 5),
                    "var_null_mean_e2": round(var_null_mean, 5),
                    "var_indep_analytical_e2": round(var_indep_analytical, 5),
                    "var_obs_over_null": round(ratio, 4),
                    "perm_two_sided_p": round(p_two, 4),
                    "rk_vs_de_pearson_r": round(rk_de_r, 4),
                })
    df_perm = pd.DataFrame(perm_rows)
    df_perm.to_csv(OUT / "ortholog_charge_variance_null.csv", index=False)


    cv_df = pd.read_csv(OUT / "clinvar_variants_by_side_and_charge.csv")
    gn_df = pd.read_csv(OUT / "gnomad_canonical_coding_by_side_and_charge.csv")
    cv_mis = cv_df[cv_df.consequence == "missense"].copy()
    gn_mis = gn_df[gn_df.consequence == "missense"].copy()
    gn_mis["resi"] = gn_mis["resi"].astype(int)

    sasa_lookup = {(r.iso, int(r.resi)): (float(r.rsasa), r.exposure_class) for r in df_sasa_all.itertuples()}
    cv_mis["rsasa"] = [sasa_lookup.get((r.iso, int(r.resi)), (np.nan, "CT_tail_disordered"))[0] for r in cv_mis.itertuples()]
    cv_mis["exposure_class"] = [sasa_lookup.get((r.iso, int(r.resi)), (np.nan, "CT_tail_disordered"))[1] for r in cv_mis.itertuples()]
    gn_mis["rsasa"] = [sasa_lookup.get((r.iso, int(r.resi)), (np.nan, "CT_tail_disordered"))[0] for r in gn_mis.itertuples()]
    gn_mis["exposure_class"] = [sasa_lookup.get((r.iso, int(r.resi)), (np.nan, "CT_tail_disordered"))[1] for r in gn_mis.itertuples()]

    tail_res_total = sum(int(spec["isoforms"][i]["tail"]["n"]) for i in ISO_ORDER)
    res_counts_by_exp = {
        "TM_buried": int((df_sasa_all.exposure_class == "TM_buried").sum()),
        "TM_lipid_exposed": int((df_sasa_all.exposure_class == "TM_lipid_exposed").sum()),
        "Extramembranous_core": int((df_sasa_all.exposure_class == "Extramembranous_core").sum()),
        "CT_tail_disordered": tail_res_total,
    }

    burial_rows = []
    for exp_cls in ("TM_buried", "TM_lipid_exposed", "Extramembranous_core", "CT_tail_disordered"):
        sub_cv = cv_mis[cv_mis.exposure_class == exp_cls]
        sub_gn = gn_mis[gn_mis.exposure_class == exp_cls]
        n_r = res_counts_by_exp[exp_cls]
        am_vals = sub_cv["alphamissense_score"].dropna().to_numpy(dtype=float)
        ph_vals = sub_cv["phylop_conservation"].dropna().to_numpy(dtype=float)
        gn_chg = sub_gn["delta_q_formal"].abs() >= 1
        burial_rows.append({
            "exposure_class": exp_cls,
            "n_human_residues": n_r,
            "mean_rsasa": round(float(df_sasa_all[df_sasa_all.exposure_class == exp_cls]["rsasa"].mean()), 4) if exp_cls != "CT_tail_disordered" else np.nan,
            "clinvar_missense_n": int(len(sub_cv)),
            "clinvar_am_mean": round(float(am_vals.mean()), 4) if len(am_vals) else np.nan,
            "clinvar_am_median": round(float(np.median(am_vals)), 4) if len(am_vals) else np.nan,
            "clinvar_am_likely_pathogenic_n": int((am_vals >= 0.564).sum()),
            "clinvar_am_likely_pathogenic_pct": round(100.0 * float((am_vals >= 0.564).mean()), 2) if len(am_vals) else 0.0,
            "clinvar_phylop_mean": round(float(ph_vals.mean()), 3) if len(ph_vals) else np.nan,
            "gnomad_missense_n": int(len(sub_gn)),
            "gnomad_missense_per_residue": round(len(sub_gn) / float(n_r), 4),
            "gnomad_charge_changing_n": int(gn_chg.sum()),
            "gnomad_charge_changing_pct": round(100.0 * float(gn_chg.mean()), 2) if len(sub_gn) else 0.0,
            "gnomad_ultra_rare_ac1_pct": round(100.0 * float((sub_gn["ac_total"] == 1).mean()), 2) if len(sub_gn) else 0.0,
        })
    df_bur = pd.DataFrame(burial_rows)
    df_bur.to_csv(OUT / "structural_burial_and_variants.csv", index=False)


    tm_cv = cv_mis[cv_mis.exposure_class.isin(["TM_buried", "TM_lipid_exposed"])].dropna(subset=["alphamissense_score", "rsasa"])
    am_bur = tm_cv[tm_cv.exposure_class == "TM_buried"]["alphamissense_score"].to_numpy(dtype=float)
    am_lip = tm_cv[tm_cv.exposure_class == "TM_lipid_exposed"]["alphamissense_score"].to_numpy(dtype=float)
    mw_u = stats.mannwhitneyu(am_bur, am_lip, alternative="two-sided")
    sp_tm_rsasa = stats.spearmanr(tm_cv["rsasa"], tm_cv["alphamissense_score"])


    z_pm3 = df_zsweep[(df_zsweep.z_cut_A >= -3.0) & (df_zsweep.z_cut_A <= 3.0)]
    z_pm5 = df_zsweep
    neur_lum_win_pm5 = int(z_pm5[z_pm5.iso.isin(["SYNGR1", "SYNGR3"])]["n_lum_pKa_5.5_to_7.25"].max())

    max_lum_shift_pm3 = 0.0
    max_cyto_shift_pm3 = 0.0
    for iso in ISO_ORDER:
        z0_row = df_zsweep[(df_zsweep.iso == iso) & (df_zsweep.z_cut_A == 0.0)].iloc[0]
        sub3 = z_pm3[z_pm3.iso == iso]
        max_lum_shift_pm3 = max(max_lum_shift_pm3, float((sub3["q_lum_pH5.5"] - z0_row["q_lum_pH5.5"]).abs().max()),
                                float((sub3["q_lum_pH7.25"] - z0_row["q_lum_pH7.25"]).abs().max()))
        max_cyto_shift_pm3 = max(max_cyto_shift_pm3, float((sub3["q_cyto_pH7.25"] - z0_row["q_cyto_pH7.25"]).abs().max()))

    receipt = {
        "midplane_z_sweep": {
            "range_A": [-5.0, 5.0],
            "step_A": 0.5,
            "n_cutoffs": len(z_cuts),
            "neuronal_max_lum_pKa_5.5_to_7.25_across_pm5A": neur_lum_win_pm5,
            "max_abs_lum_charge_shift_within_pm3A_e": round(max_lum_shift_pm3, 4),
            "max_abs_cyto_charge_shift_within_pm3A_e": round(max_cyto_shift_pm3, 4),
        },
        "trimmed_vs_full_propka": {
            "n_core_groups_compared": int(len(df_trim_pk)),
            "max_abs_delta_pKa_all4": round(float(df_trim_pk["delta_pKa_trim_minus_full"].abs().max()), 4),
            "mean_abs_delta_pKa_all4": round(float(df_trim_pk["delta_pKa_trim_minus_full"].abs().mean()), 4),
            "max_abs_delta_pKa_SYNGR1": round(float(df_trim_pk[df_trim_pk.iso == "SYNGR1"]["delta_pKa_trim_minus_full"].abs().max()), 4),
            "max_abs_delta_pKa_SYNGR3": round(float(df_trim_pk[df_trim_pk.iso == "SYNGR3"]["delta_pKa_trim_minus_full"].abs().max()), 4),
        },
        "screened_surface_potential": {
            "kcl_M": 0.15,
            "temp_K": 303.15,
            "dielectric_water": 78.5,
            "debye_length_A": LAMBDA_D_A,
            "thermal_voltage_mV": round(KBT_MV, 3),
            "summary_rows": pot_summary_rows,
        },
        "ortholog_permutation_variance_null": {
            "n_permutations": n_perm,
            "rows": perm_rows,
        },
        "transmembrane_burial_variants": {
            "tm_buried_rsasa_cutoff": 0.20,
            "rows": burial_rows,
            "tm_clinvar_buried_vs_lipid_mannwhitney_p": round(float(mw_u.pvalue), 4),
            "tm_clinvar_rsasa_vs_alphamissense_spearman_rho": round(float(sp_tm_rsasa.statistic), 4),
            "tm_clinvar_rsasa_vs_alphamissense_spearman_p": round(float(sp_tm_rsasa.pvalue), 4),
        },
    }
    (OUT / "electrostatic_sensitivity_receipt.json").write_text(json.dumps(receipt, indent=2))
    print("Wrote electrostatic_z_sweep.csv, propka_trimmed_vs_full_core.csv, core_residue_sasa_rsasa.csv, electrostatic_surface_potential.csv, electrostatic_potential_z_profile.csv, ortholog_charge_variance_null.csv, structural_burial_and_variants.csv, electrostatic_sensitivity_receipt.json")


if __name__ == "__main__":
    main()
