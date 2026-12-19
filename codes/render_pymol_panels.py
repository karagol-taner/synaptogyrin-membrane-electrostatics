#!/usr/bin/env python3

import csv
import json
import math
import os
import sys
import numpy as np
import pymol2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INP = os.path.join(ROOT, "md", "inputs")
RES = os.path.join(ROOT, "results")
REND = os.path.join(ROOT, "figures", "renders")
PSE = os.path.join(ROOT, "figures", "pymol_sessions")
ISO_ORDER = ("SYNGR1", "SYNGR2", "SYNGR3", "SYNGR4")


CB_BLUE = "0x2166AC"
CB_RED = "0xB2182B"
CB_PURPLE = "0x762A83"
CB_GREEN = "0x1B7837"
CB_BROWN = "0x8C510A"
CB_OCHRE = "0xBF812D"
CB_DARKGREY = "0x636363"
CB_LIGHTGREY = "cb_lightgrey"

ISO_COL = {
    "SYNGR1": CB_RED,
    "SYNGR2": CB_BROWN,
    "SYNGR3": CB_BLUE,
    "SYNGR4": CB_GREEN,
}


def apply_pub_style(cmd):
    cmd.set_color("cb_lightgrey", [217.0 / 255.0, 217.0 / 255.0, 217.0 / 255.0])
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("ray_shadows", 0)
    cmd.set("depth_cue", 0)
    cmd.set("antialias", 2)
    cmd.set("orthoscopic", 1)
    cmd.set("ambient", 0.44)
    cmd.set("direct", 0.62)
    cmd.set("specular", 0.16)
    cmd.set("shininess", 25.0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_cylindrical_helices", 0)
    cmd.set("cartoon_oval_length", 1.05)
    cmd.set("cartoon_oval_width", 0.24)
    cmd.set("cartoon_loop_radius", 0.18)


def align_xy_preserve_ppm_z(pdb_in, ref_tm_xy, target_tm_resis):

    lines = open(pdb_in).readlines()
    coords = []
    resis = []
    names = []
    atom_line_idx = []
    for idx, l in enumerate(lines):
        if l.startswith(("ATOM", "HETATM")):
            atom_line_idx.append(idx)
            names.append(l[12:16].strip())
            resis.append(int(l[22:26]))
            coords.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    xyz = np.asarray(coords, dtype=float)
    ca_by_res = {r: xyz[k] for k, (nm, r) in enumerate(zip(names, resis)) if nm == "CA"}
    tgt_pts = np.asarray([ca_by_res[r][:2] for r in target_tm_resis], dtype=float)
    tgt_c = tgt_pts.mean(axis=0)
    xyz[:, 0] -= tgt_c[0]
    xyz[:, 1] -= tgt_c[1]
    if ref_tm_xy is not None:
        P = tgt_pts - tgt_c
        Q = ref_tm_xy

        H = P.T @ Q
        theta = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        c, s = math.cos(theta), math.sin(theta)
        x_new = c * xyz[:, 0] - s * xyz[:, 1]
        y_new = s * xyz[:, 0] + c * xyz[:, 1]
        xyz[:, 0], xyz[:, 1] = x_new, y_new


    scr = np.column_stack([xyz[:, 0], xyz[:, 2], -xyz[:, 1]])
    out_lines = list(lines)
    for k, li in enumerate(atom_line_idx):
        l = out_lines[li]
        out_lines[li] = f"{l[:30]}{scr[k, 0]:8.3f}{scr[k, 1]:8.3f}{scr[k, 2]:8.3f}{l[54:]}"
    ca_rot = {r: np.array([ca_by_res[r][0] - tgt_c[0], ca_by_res[r][1] - tgt_c[1]]) for r in target_tm_resis}
    if ref_tm_xy is not None:
        for r in ca_rot:
            vx, vy = ca_rot[r]
            ca_rot[r] = np.array([c * vx - s * vy, s * vx + c * vy])
    new_tm_xy = np.asarray([ca_rot[r] for r in target_tm_resis], dtype=float)
    return "".join(out_lines), new_tm_xy


def write_unwrapped_eq_pdb(template_pdb, eq_gro, out_pdb):

    gro_lines = open(eq_gro).readlines()
    n_gro = int(gro_lines[1].strip())
    box = np.array([float(x) * 10.0 for x in gro_lines[-1].split()[:3]], dtype=float)
    gro_xyz = np.zeros((n_gro, 3), dtype=float)
    for i in range(n_gro):
        line = gro_lines[2 + i]
        gro_xyz[i, 0] = float(line[20:28]) * 10.0
        gro_xyz[i, 1] = float(line[28:36]) * 10.0
        gro_xyz[i, 2] = float(line[36:44]) * 10.0

    pdb_lines = open(template_pdb).readlines()
    atom_indices = []
    mol_groups = {}
    cur_chain_res = None
    mol_id = -1
    for li, l in enumerate(pdb_lines):
        if l.startswith(("ATOM", "HETATM")):
            ai = len(atom_indices)
            atom_indices.append(li)
            resn = l[17:21].strip()
            chain = l[21]
            resi_raw = l[22:27]
            seg = l[72:76].strip() if len(l) >= 76 else ""
            if seg == "PROA" or resn in ("ACE", "CT3") or chain == "A" and resn not in ("CHL1", "POPC", "POPE", "SOPS", "PSM", "SAPI", "TIP3", "POT", "CLA"):
                key = ("PROTEIN", 0)
            else:
                key = (seg or resn, chain, resi_raw)
            if key != cur_chain_res:
                if key == ("PROTEIN", 0) and ("PROTEIN", 0) in mol_groups:
                    pass
                else:
                    cur_chain_res = key
            mol_groups.setdefault(key, []).append(ai)

    if len(atom_indices) != n_gro:
        raise SystemExit(f"STOP: atom count mismatch {len(atom_indices)} vs {n_gro}")


    prot_idx = mol_groups[("PROTEIN", 0)]
    for k in range(1, len(prot_idx)):
        i_prev, i_cur = prot_idx[k - 1], prot_idx[k]
        d = gro_xyz[i_cur] - gro_xyz[i_prev]
        gro_xyz[i_cur] -= box * np.round(d / box)
    prot_com = gro_xyz[prot_idx].mean(axis=0)
    gro_xyz -= prot_com


    for key, idxs in mol_groups.items():
        if key == ("PROTEIN", 0):
            continue
        arr = gro_xyz[idxs]

        d_int = arr - arr[0]
        arr = arr - box * np.round(d_int / box)
        com = arr.mean(axis=0)
        arr = arr - box * np.round(com / box)
        gro_xyz[idxs] = arr


    p_zs = []
    for ai, li in enumerate(atom_indices):
        l = pdb_lines[li]
        if l[17:21].strip() in ("POPC", "POPE", "SOPS", "PSM", "SAPI") and l[12:16].strip() == "P":
            p_zs.append(gro_xyz[ai, 2])
    z_mid = float(np.mean(p_zs))
    gro_xyz[:, 2] -= z_mid


    scr = np.column_stack([gro_xyz[:, 0], gro_xyz[:, 2], -gro_xyz[:, 1]])
    out_lines = []
    ai = 0
    for l in pdb_lines:
        if l.startswith(("ATOM", "HETATM")):
            resn = l[17:21].strip()

            if resn not in ("TIP3", "HOH", "SOL", "POT", "CLA"):
                out_lines.append(f"{l[:30]}{scr[ai, 0]:8.3f}{scr[ai, 1]:8.3f}{scr[ai, 2]:8.3f}{l[54:]}")
            ai += 1
        elif l.startswith("END"):
            out_lines.append(l)
    open(out_pdb, "w").writelines(out_lines)
    return float(np.mean([abs(z - z_mid) for z in p_zs]))


def main():
    os.makedirs(REND, exist_ok=True)
    os.makedirs(PSE, exist_ok=True)
    spec = json.load(open(os.path.join(INP, "build_spec.json")))
    prof = list(csv.DictReader(open(os.path.join(RES, "ortholog_position_profiles.csv"))))
    cv_rows = list(csv.DictReader(open(os.path.join(RES, "clinvar_variants_by_side_and_charge.csv"))))

    tm_cols = [r for r in prof if all(r[f"{iso}_subregion"] == "membrane core" for iso in ISO_ORDER)]
    aligned_pdbs = {}
    ref_xy = None
    for iso in ISO_ORDER:
        tm_resis = [int(float(r[f"{iso}_resi"])) for r in tm_cols]
        src_pdb = os.path.join(ROOT, spec["isoforms"][iso]["oriented_model"])
        pdb_txt, xy = align_xy_preserve_ppm_z(src_pdb, ref_xy, tm_resis)
        if ref_xy is None:
            ref_xy = xy
        p_out = os.path.join(REND, f"_{iso}_ppm_screen.pdb")
        open(p_out, "w").write(pdb_txt)
        aligned_pdbs[iso] = p_out


    FIXED_VIEW = (
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        0.0, 0.0, -214.0,
        0.0, 1.5, 0.0,
        130.0, 300.0, 20.0,
    )
    W_PANEL, H_PANEL = 1000, 1520


    with pymol2.PyMOL() as p:
        cmd = p.cmd
        apply_pub_style(cmd)

        cmd.pseudoatom("cal_hi", pos=[0.0, 15.0, 0.0])
        cmd.pseudoatom("cal_lo", pos=[0.0, -15.0, 0.0])
        cmd.hide("everything")
        cmd.show("spheres", "cal_hi or cal_lo")
        cmd.set("sphere_scale", 0.6, "cal_hi or cal_lo")
        cmd.color("black", "cal_hi")
        cmd.color("red", "cal_lo")
        cmd.set_view(FIXED_VIEW)
        cal_png = os.path.join(REND, "_cal_ppm15.png")
        cmd.ray(W_PANEL, H_PANEL)
        cmd.png(cal_png, dpi=400)
        cmd.delete("all")


        import matplotlib.image as mpimg
        cimg = mpimg.imread(cal_png)[:, :, :3]

        hi_ys = np.where((cimg[:, :, 0] < 0.2) & (cimg[:, :, 1] < 0.2) & (cimg[:, :, 2] < 0.2))[0]
        lo_ys = np.where((cimg[:, :, 0] > 0.6) & (cimg[:, :, 1] < 0.2) & (cimg[:, :, 2] < 0.2))[0]
        y_hi_frac = float(np.mean(hi_ys)) / H_PANEL
        y_lo_frac = float(np.mean(lo_ys)) / H_PANEL

        for iso in ISO_ORDER:
            cmd.load(aligned_pdbs[iso], iso)
            last_r = spec["isoforms"][iso]["last_res"]
            ss_a, ss_b = spec["isoforms"][iso]["disulfides"][0]
            cmd.hide("everything", iso)

            cmd.show("cartoon", f"{iso} and resi 1-{last_r}")
            cmd.color(CB_LIGHTGREY, f"{iso} and resi 1-{last_r}")

            prox_end = min(spec["isoforms"][iso]["length"], last_r + 14)
            if prox_end > last_r:
                cmd.show("cartoon", f"{iso} and resi {last_r}-{prox_end}")
                cmd.color("0xCFCFCF", f"{iso} and resi {last_r + 1}-{prox_end}")
                cmd.set("cartoon_transparency", 0.55, f"{iso} and resi {last_r + 1}-{prox_end}")

            core_sel = f"{iso} and resi 1-{last_r}"

            bas_sel = f"({core_sel}) and resn LYS+ARG and (sidechain or name CA) and not elem H"
            cmd.show("sticks", bas_sel)
            cmd.set("stick_radius", 0.18, bas_sel)
            cmd.color(CB_BLUE, bas_sel)
            cmd.show("spheres", f"({core_sel}) and ((resn LYS and name NZ) or (resn ARG and name CZ))")
            cmd.set("sphere_scale", 0.34, f"({core_sel}) and ((resn LYS and name NZ) or (resn ARG and name CZ))")
            cmd.color(CB_BLUE, f"({core_sel}) and ((resn LYS and name NZ) or (resn ARG and name CZ))")


            acd_sel = f"({core_sel}) and resn ASP+GLU and (sidechain or name CA) and not elem H"
            cmd.show("sticks", acd_sel)
            cmd.set("stick_radius", 0.18, acd_sel)
            cmd.color(CB_RED, acd_sel)
            cmd.show("spheres", f"({core_sel}) and ((resn ASP and name CG) or (resn GLU and name CD))")
            cmd.set("sphere_scale", 0.34, f"({core_sel}) and ((resn ASP and name CG) or (resn GLU and name CD))")
            cmd.color(CB_RED, f"({core_sel}) and ((resn ASP and name CG) or (resn GLU and name CD))")


            his_list = spec["isoforms"][iso]["his_full"]
            if his_list:
                hsel = f"{iso} and resi {'+'.join(map(str, his_list))} and (sidechain or name CA) and not elem H"
                cmd.show("sticks", hsel)
                cmd.set("stick_radius", 0.26, hsel)
                cmd.color(CB_PURPLE, hsel)
                hring = f"{iso} and resi {'+'.join(map(str, his_list))} and name CG+ND1+CD2+CE1+NE2"
                cmd.show("spheres", hring)
                cmd.set("sphere_scale", 0.42, hring)
                cmd.color(CB_PURPLE, hring)


            dsel = f"{iso} and resi {ss_a}+{ss_b} and (sidechain or name CA) and not elem H"
            cmd.show("sticks", dsel)
            cmd.set("stick_radius", 0.24, dsel)
            cmd.color(CB_OCHRE, dsel)
            cmd.show("spheres", f"{iso} and resi {ss_a}+{ss_b} and name SG")
            cmd.set("sphere_scale", 0.44, f"{iso} and resi {ss_a}+{ss_b} and name SG")
            cmd.color(CB_OCHRE, f"{iso} and resi {ss_a}+{ss_b} and name SG")

        for iso in ISO_ORDER:
            cmd.disable("all")
            cmd.enable(iso)
            cmd.set_view(FIXED_VIEW)
            cmd.ray(W_PANEL, H_PANEL)
            cmd.png(os.path.join(REND, f"Fig1a_{iso}.png"), dpi=400)
        cmd.enable("all")
        cmd.save(os.path.join(PSE, "Fig1_4isoforms_side_charge.pse"))


    with pymol2.PyMOL() as p:
        cmd = p.cmd
        apply_pub_style(cmd)
        for iso in ISO_ORDER:
            cmd.load(aligned_pdbs[iso], iso)
            last_r = spec["isoforms"][iso]["last_res"]
            cmd.remove(f"{iso} and not resi 1-{last_r}")
        for iso in ("SYNGR2", "SYNGR3", "SYNGR4"):
            args = []
            for r in tm_cols:
                r1, ri = int(float(r["SYNGR1_resi"])), int(float(r[f"{iso}_resi"]))
                args.extend([f"{iso} and name CA and resi {ri}", f"SYNGR1 and name CA and resi {r1}"])
            cmd.pair_fit(*args)
        cmd.hide("everything")
        for iso in ISO_ORDER:
            cmd.show("cartoon", iso)
            cmd.color(ISO_COL[iso], iso)
            cmd.set("cartoon_transparency", 0.12, iso)
            ss_a, ss_b = spec["isoforms"][iso]["disulfides"][0]
            cmd.show("sticks", f"{iso} and resi {ss_a}+{ss_b} and (sidechain or name CA) and not elem H")
            cmd.set("stick_radius", 0.20, f"{iso} and resi {ss_a}+{ss_b}")
            cmd.color(CB_OCHRE, f"{iso} and resi {ss_a}+{ss_b} and name SG")
            for hp in spec["isoforms"][iso]["his"]:
                hsel = f"{iso} and resi {hp} and (sidechain or name CA) and not elem H"
                cmd.show("sticks", hsel)
                cmd.set("stick_radius", 0.26, hsel)
                cmd.show("spheres", f"{iso} and resi {hp} and name CE1+NE2+ND1")
                cmd.set("sphere_scale", 0.36, f"{iso} and resi {hp} and name CE1+NE2+ND1")
        SUPER_VIEW = (
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
            0.0, 0.0, -186.0,
            0.0, 4.0, 0.0,
            110.0, 260.0, 20.0,
        )
        cmd.set_view(SUPER_VIEW)
        cmd.ray(1150, 1350)
        cmd.png(os.path.join(REND, "Fig1b_4way_superposition.png"), dpi=400)
        cmd.save(os.path.join(PSE, "Fig1_4isoforms_tm_superposition.pse"))


    eq_pdbs = {}
    for iso, folder in (("SYNGR1", "charmm-gui-SYNGR1"), ("SYNGR3", "charmm-gui-SYNGR3")):
        tpdb = os.path.join(ROOT, "md", folder, "gromacs", "step5_input.pdb")
        egro = os.path.join(INP, f"{iso}-A_eq.gro")
        opdb = os.path.join(REND, f"_{iso}_A_eq_bilayer_screen.pdb")
        write_unwrapped_eq_pdb(tpdb, egro, opdb)
        eq_pdbs[iso] = opdb

    with pymol2.PyMOL() as p:
        cmd = p.cmd
        apply_pub_style(cmd)
        BILAYER_VIEW = (
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
            0.0, 0.0, -216.0,
            0.0, 0.5, 0.0,
            135.0, 300.0, 20.0,
        )
        for iso in ("SYNGR1", "SYNGR3"):
            cmd.load(eq_pdbs[iso], iso)
            prot = f"{iso} and polymer"
            lips = f"{iso} and resn CHL1+POPC+POPE+SOPS+PSM+SAPI"
            cmd.hide("everything", iso)
            cmd.color("0xDEDEDE", lips)


            cmd.show("cartoon", prot)
            cmd.color(CB_LIGHTGREY, prot)
            cyto_kr = f"({prot}) and resn LYS+ARG and (y < 0) and (sidechain or name CA) and not elem H"
            cmd.show("sticks", cyto_kr)
            cmd.set("stick_radius", 0.21, cyto_kr)
            cmd.color(CB_BLUE, cyto_kr)
            cmd.show("spheres", f"({prot}) and ((resn LYS and name NZ) or (resn ARG and name CZ)) and (y < 0)")
            cmd.set("sphere_scale", 0.34, f"({prot}) and ((resn LYS and name NZ) or (resn ARG and name CZ)) and (y < 0)")
            cmd.color(CB_BLUE, f"({prot}) and ((resn LYS and name NZ) or (resn ARG and name CZ)) and (y < 0)")

            if iso == "SYNGR1":
                h25 = f"({prot}) and resi 25 and (sidechain or name CA) and not elem H"
                cmd.show("sticks", h25)
                cmd.set("stick_radius", 0.24, h25)
                cmd.color(CB_PURPLE, h25)


            slab_bg = f"byres (({lips}) and (z > -18 and z < 16) and (x > -34 and x < 34))"
            cmd.show("lines", f"({slab_bg}) and not elem H")
            cmd.set("line_width", 1.1)
            cmd.color("0xE2E8F0", f"({slab_bg}) and resn POPC+POPE+PSM+SOPS+SAPI")
            cmd.color("0xC9D8E8", f"({slab_bg}) and resn CHL1")

            p_atoms = f"({slab_bg}) and name P"
            cmd.show("spheres", p_atoms)
            cmd.set("sphere_scale", 0.38, p_atoms)
            cmd.color("0x64748B", p_atoms)


            near_sops = f"byres (({iso} and resn SOPS) within 4.2 of ({prot}))"
            near_sapi = f"byres (({iso} and resn SAPI) within 4.2 of ({prot}))"
            if cmd.count_atoms(near_sops) > 0:
                cmd.show("sticks", f"({near_sops}) and not elem H")
                cmd.set("stick_radius", 0.22, near_sops)
                cmd.color(CB_RED, f"({near_sops}) and elem C")
                cmd.color("0x8A1020", f"({near_sops}) and elem O+N")
                cmd.color(CB_OCHRE, f"({near_sops}) and elem P")
            if cmd.count_atoms(near_sapi) > 0:
                cmd.show("sticks", f"({near_sapi}) and not elem H")
                cmd.set("stick_radius", 0.22, near_sapi)
                cmd.color(CB_PURPLE, f"({near_sapi}) and elem C")
                cmd.color("0x50185A", f"({near_sapi}) and elem O")
                cmd.color(CB_OCHRE, f"({near_sapi}) and elem P")


            cyto_anion_hg = f"(({near_sops}) or ({near_sapi})) and (y < 0) and (elem O or elem N)"
            cyto_prot_pol = f"({prot}) and (y < 0) and (elem N or elem O)"
            if cmd.count_atoms(cyto_anion_hg) > 0:
                dname = f"hb_{iso}"
                cmd.distance(dname, cyto_prot_pol, cyto_anion_hg, cutoff=3.5, mode=2)
                cmd.hide("labels", dname)
                cmd.color("0x18181B", dname)
                cmd.set("dash_width", 2.6, dname)
                cmd.set("dash_gap", 0.28, dname)

        for iso in ("SYNGR1", "SYNGR3"):
            cmd.disable("all")
            cmd.enable(iso)
            if f"hb_{iso}" in cmd.get_names("objects"):
                cmd.enable(f"hb_{iso}")
            cmd.set_view(BILAYER_VIEW)
            cmd.ray(1250, 1300)
            cmd.png(os.path.join(REND, f"Fig2a_{iso}_eq_bilayer.png"), dpi=400)
        cmd.enable("all")
        cmd.save(os.path.join(PSE, "Fig2_md_bilayer_SYNGR1_SYNGR3.pse"))


    with pymol2.PyMOL() as p:
        cmd = p.cmd
        apply_pub_style(cmd)
        for iso in ISO_ORDER:
            cmd.load(aligned_pdbs[iso], iso)
            last_r = spec["isoforms"][iso]["last_res"]
            prox_end = min(spec["isoforms"][iso]["length"], last_r + 18)
            cmd.hide("everything", iso)
            cmd.show("cartoon", f"{iso} and resi 1-{prox_end}")
            cmd.color("0xE2E2E2", f"{iso} and resi 1-{last_r}")
            if prox_end > last_r:
                cmd.color("0xECECEC", f"{iso} and resi {last_r + 1}-{prox_end}")
                cmd.set("cartoon_transparency", 0.45, f"{iso} and resi {last_r + 1}-{prox_end}")


            iso_cvs = [r for r in cv_rows if r["iso"] == iso and r["consequence"] == "missense" and r["resi"]]

            order_cls = {
                "charge_preserving (0)": (0, CB_DARKGREY),
                "charge_gaining (+1)": (1, CB_BLUE),
                "charge_losing (-1)": (2, CB_RED),
                "charge_reversing": (3, CB_PURPLE),
                "histidine_pH_switch": (4, CB_PURPLE),
            }
            iso_cvs.sort(key=lambda r: order_cls.get(r["charge_change_class"], (0, CB_DARKGREY))[0])
            for r in iso_cvs:
                resi = int(float(r["resi"]))
                if resi > prox_end:
                    continue
                col = order_cls.get(r["charge_change_class"], (0, CB_DARKGREY))[1]
                is_am = (r.get("alphamissense_class") == "likely_pathogenic")
                sel = f"{iso} and resi {resi} and name CA"
                cmd.show("spheres", sel)
                cmd.set("sphere_scale", 0.68 if is_am else 0.50, sel)
                cmd.color(col, sel)

        for iso in ISO_ORDER:
            cmd.disable("all")
            cmd.enable(iso)
            cmd.set_view(FIXED_VIEW)
            cmd.ray(W_PANEL, H_PANEL)
            cmd.png(os.path.join(REND, f"Fig4a_{iso}.png"), dpi=400)
        cmd.enable("all")
        cmd.save(os.path.join(PSE, "Fig4_clinvar_missense_4isoforms.pse"))

    json.dump(
        {"y_hi_15A_frac": round(y_hi_frac, 4), "y_lo_minus15A_frac": round(y_lo_frac, 4)},
        open(os.path.join(REND, "pymol_calibration.json"), "w"),
        indent=2,
    )
    if os.path.isfile(cal_png):
        os.remove(cal_png)
    print("Rendered all PyMOL panels and .pse sessions:", round(y_hi_frac, 4), round(y_lo_frac, 4))


if __name__ == "__main__":
    main()
