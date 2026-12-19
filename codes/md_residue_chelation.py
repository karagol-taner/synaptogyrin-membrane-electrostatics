#!/usr/bin/env python3

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

PROJ = Path(__file__).resolve().parent.parent
SPEC = json.loads((PROJ / "md/inputs/build_spec.json").read_text())
LIPIDS = ["CHL1", "POPC", "POPE", "SOPS", "PSM", "SAPI"]
ANCHOR_ATOM = {l: ("O3" if l == "CHL1" else "P") for l in LIPIDS}
TRAJ_DIR = Path(os.environ.get("SYNGR_TRAJ_DIR", PROJ / "md" / "results"))
CGUI_DIR = Path(os.environ.get("SYNGR_CGUI_DIR", PROJ / "md"))

RUN_CONFIG = [
    ("SYNGR1-A", "SYNGR1", "A", "charmm-gui-SYNGR1"),
    ("SYNGR1-B", "SYNGR1", "B", "charmm-gui-SYNGR1-B"),
    ("SYNGR1-C", "SYNGR1", "C", "charmm-gui-SYNGR1-C"),
    ("SYNGR3-A", "SYNGR3", "A", "charmm-gui-SYNGR3"),
    ("SYNGR3-B", "SYNGR3", "B", "charmm-gui-SYNGR3-B"),
    ("SYNGR3-C", "SYNGR3", "C", "charmm-gui-SYNGR3-C"),
]

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "HSD": "H",
    "HSE": "H", "HSP": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
    "TRP": "W", "TYR": "Y", "VAL": "V",
}
BACKBONE_NAMES = {"N", "HN", "CA", "HA", "HA1", "HA2", "C", "O", "CAY", "HY1", "HY2", "HY3", "CY", "OY", "NT", "HNT", "CAT", "HT1", "HT2", "HT3"}


def read_top_molecules(top_path: Path):
    mols, sec = [], None
    for line in top_path.read_text().splitlines():
        s = line.split(";")[0].strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"\[\s*(\w+)\s*\]", s)
        if m:
            sec = m.group(1).lower()
            continue
        if sec == "molecules":
            p = s.split()
            mols.append((p[0], int(p[1])))
    return mols


def parse_itp(path: Path):
    mol, sec, atoms, bonds = None, None, [], []
    for line in path.read_text().splitlines():
        s = line.split(";")[0].strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"\[\s*(\w+)\s*\]", s)
        if m:
            sec = m.group(1).lower()
            continue
        p = s.split()
        if sec == "moleculetype":
            if mol is not None:
                break
            mol = p[0]
        elif sec == "atoms":
            atoms.append({
                "nr": int(p[0]), "type": p[1], "resnr": int(p[2]),
                "resname": p[3], "name": p[4], "charge": float(p[6]),
            })
        elif sec == "bonds":
            bonds.append((int(p[0]), int(p[1])))
    return {"name": mol, "atoms": atoms, "bonds": bonds}


def read_gro_coords(path: Path):
    lines = path.read_text().splitlines()
    n = int(lines[1].strip())
    coords_A = np.zeros((n, 3), dtype=float)
    for i, l in enumerate(lines[2:2 + n]):
        coords_A[i, 0] = float(l[20:28]) * 10.0
        coords_A[i, 1] = float(l[28:36]) * 10.0
        coords_A[i, 2] = float(l[36:44]) * 10.0
    b = [float(x) * 10.0 for x in lines[2 + n].split()]
    return n, coords_A, np.array(b[:3], dtype=float)


def bfs_unwrap_edges(n_atoms, bonds):
    adj = [[] for _ in range(n_atoms)]
    for a, b in bonds:
        adj[a - 1].append(b - 1)
        adj[b - 1].append(a - 1)
    seen = [False] * n_atoms
    edges = []
    for root in range(n_atoms):
        if seen[root]:
            continue
        seen[root] = True
        q = [root]
        for u in q:
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    edges.append((u, v))
                    q.append(v)
    return edges


def is_hydrogen(atom):
    return atom["name"].startswith("H") or atom["type"].startswith("H")


def classify_sops_moiety(atom_name: str) -> str:
    if atom_name in ("O13A", "O13B"):
        return "serine_carboxylate"
    if atom_name == "N":
        return "serine_ammonium"
    if atom_name in ("O11", "O12", "O13", "O14", "P"):
        return "phosphate"
    if atom_name in ("O21", "O22", "O31", "O32"):
        return "glycerol_ester"
    return "other"


def classify_prot_chem(resname: str, atom_name: str) -> str:
    if atom_name in BACKBONE_NAMES:
        return "backbone"
    aa1 = AA3_TO_1.get(resname, "X")
    if aa1 == "R":
        return "Arg_sidechain"
    if aa1 == "K":
        return "Lys_sidechain"
    if aa1 in ("D", "E"):
        return "AspGlu_sidechain"
    return "polar_sidechain"


def classify_molecule_itp(itp):
    atoms = itp["atoms"]
    n = len(atoms)
    bonds = itp["bonds"]
    adj = [[] for _ in range(n)]
    for a, b in bonds:
        adj[a - 1].append(b - 1)
        adj[b - 1].append(a - 1)
    heavy_idx = [i for i, a in enumerate(atoms) if not is_hydrogen(a)]
    acceptors = []
    donors = []
    for i, a in enumerate(atoms):
        if is_hydrogen(a):
            continue
        if a["name"][0] in ("O", "N"):
            acceptors.append(i)
            for j in adj[i]:
                if is_hydrogen(atoms[j]):
                    donors.append((i, j))
    return {
        "n_atoms": n,
        "atoms": atoms,
        "edges": bfs_unwrap_edges(n, bonds),
        "heavy": np.array(heavy_idx, dtype=int),
        "acceptors": np.array(acceptors, dtype=int),
        "donors": np.array(donors, dtype=int).reshape((-1, 2)),
    }


def build_system(cgui_dir: Path, start_gro: Path, iso: str):
    top_path = cgui_dir / "gromacs/topol.top"
    toppar_dir = cgui_dir / "gromacs/toppar"
    mols = read_top_molecules(top_path)
    if not (mols and mols[0] == ("PROA", 1)):
        raise RuntimeError(f"Unexpected leading molecule in {top_path}: {mols[:2]}")
    itps = {}
    for name, _ in mols:
        p = toppar_dir / f"{name}.itp"
        if p.is_file() and name not in itps:
            itps[name] = parse_itp(p)

    proa_info = classify_molecule_itp(itps["PROA"])
    proa_atoms = proa_info["atoms"]
    n_prot = proa_info["n_atoms"]

    cyto_set = set(SPEC["isoforms"][iso]["cytosolic_residues"])
    lum_set = set(SPEC["isoforms"][iso]["luminal_residues"])
    res_face = {}
    res_name = {}
    ca_by_res = {}
    heavy_res = []
    heavy_idx = []
    for idx, a in enumerate(proa_atoms):
        r = a["resnr"]
        face = "cytosolic" if r in cyto_set else "luminal"
        res_face[r] = face
        res_name[r] = a["resname"]
        if a["name"] == "CA":
            ca_by_res[r] = idx
        if not is_hydrogen(a):
            heavy_idx.append(idx)
            heavy_res.append(r)

    prot_acc_idx = proa_info["acceptors"]
    prot_acc_res = np.array([proa_atoms[i]["resnr"] for i in prot_acc_idx], dtype=int)
    prot_acc_face = np.array([res_face[r] for r in prot_acc_res])
    prot_acc_chem = [classify_prot_chem(proa_atoms[i]["resname"], proa_atoms[i]["name"]) for i in prot_acc_idx]

    prot_don_pairs = proa_info["donors"]
    prot_don_res = np.array([proa_atoms[int(d)]["resnr"] for d, _ in prot_don_pairs], dtype=int)
    prot_don_face = np.array([res_face[r] for r in prot_don_res])
    prot_don_chem = [classify_prot_chem(proa_atoms[int(d)]["resname"], proa_atoms[int(d)]["name"]) for d, _ in prot_don_pairs]

    tm_spans = SPEC["isoforms"][iso]["tm_core_spans"]
    all_tm_ca = []
    for r0, r1 in tm_spans:
        for r in range(r0, r1 + 1):
            if r in ca_by_res:
                all_tm_ca.append(ca_by_res[r])

    cursor = 0
    lipid_blocks = {l: [] for l in LIPIDS}
    lip_templates = {l: classify_molecule_itp(itps[l]) for l in LIPIDS}
    anchor_local = {}
    for l in LIPIDS:
        matches = [i for i, a in enumerate(itps[l]["atoms"]) if a["name"] == ANCHOR_ATOM[l]]
        if len(matches) != 1:
            raise RuntimeError(f"Expected single anchor atom {ANCHOR_ATOM[l]} for {l}, found {len(matches)}")
        anchor_local[l] = matches[0]
    for name, count in mols:
        na = len(itps[name]["atoms"])
        if name in lipid_blocks:
            for _ in range(count):
                lipid_blocks[name].append(cursor)
                cursor += na
        else:
            cursor += count * na

    lipids = {}
    for l in LIPIDS:
        starts = np.array(lipid_blocks[l], dtype=int)
        atoms_l = lip_templates[l]["atoms"]
        acc_loc = lip_templates[l]["acceptors"]
        don_loc = lip_templates[l]["donors"]
        lipids[l] = {
            "starts": starts,
            "n_mols": len(starts),
            "n_atoms": lip_templates[l]["n_atoms"],
            "anchor_local": anchor_local[l],
            "edges": lip_templates[l]["edges"],
            "heavy_local": lip_templates[l]["heavy"],
            "acc_local": acc_loc,
            "acc_names": [atoms_l[i]["name"] for i in acc_loc],
            "don_local": don_loc,
            "don_names": [atoms_l[int(d)]["name"] for d, _ in don_loc],
        }

    n_gro, start_coords_A, start_box_A = read_gro_coords(start_gro)
    if n_gro != cursor:
        raise RuntimeError(f"Atom count mismatch: {n_gro} != {cursor}")

    return {
        "n_total": cursor,
        "n_prot": n_prot,
        "prot_edges": proa_info["edges"],
        "res_face": res_face,
        "res_name": res_name,
        "residues": sorted(ca_by_res.keys()),
        "ca_idx_ordered": np.array([ca_by_res[r] for r in sorted(ca_by_res.keys())], dtype=int),
        "cyto_ca": np.array([ca_by_res[r] for r in sorted(cyto_set) if r in ca_by_res], dtype=int),
        "lum_ca": np.array([ca_by_res[r] for r in sorted(lum_set) if r in ca_by_res], dtype=int),
        "all_tm_ca": np.array(sorted(set(all_tm_ca)), dtype=int),
        "heavy_idx": np.array(heavy_idx, dtype=int),
        "heavy_res": np.array(heavy_res, dtype=int),
        "heavy_face": np.array([res_face[r] for r in heavy_res]),
        "prot_acc_idx": prot_acc_idx,
        "prot_acc_res": prot_acc_res,
        "prot_acc_face": prot_acc_face,
        "prot_acc_chem": prot_acc_chem,
        "prot_don_pairs": prot_don_pairs,
        "prot_don_res": prot_don_res,
        "prot_don_face": prot_don_face,
        "prot_don_chem": prot_don_chem,
        "lipids": lipids,
        "start_coords_A": start_coords_A,
        "start_box_A": start_box_A,
    }


def unwrap_protein(coords_A, box_A, edges, n_prot):
    p = coords_A[:n_prot].copy()
    for u, v in edges:
        d = p[v] - p[u]
        p[v] -= box_A * np.round(d / box_A)
    return p


def unwrap_lipid_species(coords_A, box_A, lip_info, prot_center):
    starts = lip_info["starts"]
    na = lip_info["n_atoms"]
    idx = starts[:, None] + np.arange(na)[None, :]
    m = coords_A[idx].copy()
    for u, v in lip_info["edges"]:
        d = m[:, v, :] - m[:, u, :]
        m[:, v, :] -= box_A[None, :] * np.round(d / box_A[None, :])
    anch = m[:, lip_info["anchor_local"], :]
    shift = box_A[None, :] * np.round((anch - prot_center[None, :]) / box_A[None, :])
    m -= shift[:, None, :]
    return m


def kabsch_align_all(prot_ca_coords, tm_mask_in_ca, ref_tm_ca):

    P_tm = prot_ca_coords[tm_mask_in_ca]
    p_c = P_tm.mean(0)
    q_c = ref_tm_ca.mean(0)
    P0 = P_tm - p_c
    Q0 = ref_tm_ca - q_c
    u, _, vt = np.linalg.svd(P0.T @ Q0)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    rot = u @ vt
    return (prot_ca_coords - p_c) @ rot + q_c


def find_hbond_events(don_D, don_H, acc_A, da_cut=3.5, angle_deg=30.0):

    if len(don_D) == 0 or len(acc_A) == 0:
        return []
    tree = cKDTree(acc_A)
    pairs = tree.query_ball_point(don_D, r=da_cut)
    cos_cut = math.cos(math.radians(angle_deg))
    events = []
    for i, js in enumerate(pairs):
        if not js:
            continue
        d = don_D[i]
        vh = don_H[i] - d
        nh = np.linalg.norm(vh)
        if nh < 1e-6:
            continue
        va = acc_A[js] - d[None, :]
        na = np.linalg.norm(va, axis=1)
        for k_idx, j_acc in enumerate(js):
            if na[k_idx] <= 1e-6:
                continue
            cos_ang = float(np.dot(va[k_idx], vh) / (na[k_idx] * nh))
            if cos_ang >= cos_cut:
                events.append((i, j_acc))
    return events


def map_msa_and_topology():

    fasta = (PROJ / "results/syngr_4_isoforms_aligned.fasta").read_text().splitlines()
    seqs = {}
    cur = None
    for l in fasta:
        if l.startswith(">"):
            cur = l[1:].strip().split()[0]
            seqs[cur] = ""
        elif cur:
            seqs[cur] += l.strip()

    res_to_col = {iso: {} for iso in seqs}
    col_to_res = {iso: {} for iso in seqs}
    for iso, aln in seqs.items():
        r = 0
        for col_idx, ch in enumerate(aln, 1):
            if ch != "-":
                r += 1
                res_to_col[iso][r] = col_idx
                col_to_res[iso][col_idx] = (r, ch)
    return seqs, res_to_col, col_to_res


def segment_label(iso: str, r: int) -> str:
    tms = SPEC["isoforms"][iso]["tm_core_spans"]
    last_r = int(SPEC["isoforms"][iso]["last_res"])
    if r < tms[0][0]:
        return "NT"
    if tms[0][0] <= r <= tms[0][1]:
        return "TM1"
    if tms[0][1] < r < tms[1][0]:
        return "EL1"
    if tms[1][0] <= r <= tms[1][1]:
        return "TM2"
    if tms[1][1] < r < tms[2][0]:
        return "IL1"
    if tms[2][0] <= r <= tms[2][1]:
        return "TM3"
    if tms[2][1] < r < tms[3][0]:
        return "EL2"
    if tms[3][0] <= r <= tms[3][1]:
        return "TM4"
    if r <= last_r:
        return "CT_core"
    return "CT_tail"


def analyze_single_run(run_name, iso, build, cgui_sub, p2_ref: pd.DataFrame):
    xtc_cands = [TRAJ_DIR / f"{run_name}_100ns.xtc", TRAJ_DIR / f"{run_name}.xtc"]
    xtc_path = next((p for p in xtc_cands if p.is_file()), xtc_cands[0])
    gro_path = TRAJ_DIR / f"{run_name}_start.gro"
    if not xtc_path.is_file() or not gro_path.is_file():
        raise RuntimeError(f"Missing trajectory or starting coordinates in {TRAJ_DIR} for {run_name}")

    sys_idx = build_system(CGUI_DIR / cgui_sub, gro_path, iso)
    start_prot = unwrap_protein(sys_idx["start_coords_A"], sys_idx["start_box_A"], sys_idx["prot_edges"], sys_idx["n_prot"])
    ref_tm_ca = start_prot[sys_idx["all_tm_ca"]].copy()
    tm_set = set(sys_idx["all_tm_ca"].tolist())
    tm_mask_in_ca = np.array([idx in tm_set for idx in sys_idx["ca_idx_ordered"]], dtype=bool)

    residues = sys_idx["residues"]
    n_res = len(residues)
    res_to_pos = {r: i for i, r in enumerate(residues)}


    sops_contact_frames = np.zeros(n_res, dtype=int)
    sops_mol_contacts = np.zeros(n_res, dtype=int)
    sops_hb_sc = np.zeros(n_res, dtype=int)
    sops_hb_bb = np.zeros(n_res, dtype=int)
    sapi_hb_tot = np.zeros(n_res, dtype=int)
    anionic_contact_frames = np.zeros(n_res, dtype=int)
    anionic_hb_tot = np.zeros(n_res, dtype=int)
    chl1_mol_contacts = np.zeros(n_res, dtype=int)
    zwit_hb_tot = np.zeros(n_res, dtype=int)


    cyto_sops_chem_counts = {"Arg_sidechain": 0, "Lys_sidechain": 0, "AspGlu_sidechain": 0, "polar_sidechain": 0, "backbone": 0}
    cyto_sops_moiety_counts = {"serine_carboxylate": 0, "phosphate": 0, "serine_ammonium": 0, "glycerol_ester": 0, "other": 0}
    cyto_sops_hbonded_mol_frames = 0
    cyto_sops_multidentate_ge2_mol_frames = 0
    cyto_sops_tridentate_ge3_mol_frames = 0
    cyto_sops_same_res_bidentate_mol_frames = 0
    cyto_sops_multi_res_bridge_mol_frames = 0


    check_cyto_sops_hb = 0
    check_lum_sops_hb = 0
    check_cyto_sapi_hb = 0

    aligned_ca_frames = []

    reader = mda.coordinates.XTC.XTCReader(str(xtc_path))
    n_total_frames = len(reader)
    burn_frames = int(round(0.2 * n_total_frames))
    if not (n_total_frames == 1010 and burn_frames == 202):
        raise RuntimeError(f"{run_name}: unexpected frame count {n_total_frames}")


    face_heavy_mask = {f: (sys_idx["heavy_face"] == f) for f in ("cytosolic", "luminal")}
    face_acc_mask = {f: (sys_idx["prot_acc_face"] == f) for f in ("cytosolic", "luminal")}
    face_don_mask = {f: (sys_idx["prot_don_face"] == f) for f in ("cytosolic", "luminal")}

    for fi, ts in enumerate(reader):
        if fi < burn_frames:
            continue
        coords_A = np.asarray(ts.positions, dtype=float)
        box_A = np.asarray(ts.dimensions[:3], dtype=float)

        prot = unwrap_protein(coords_A, box_A, sys_idx["prot_edges"], sys_idx["n_prot"])
        prot_ca = prot[sys_idx["ca_idx_ordered"]]
        aligned_ca_frames.append(kabsch_align_all(prot_ca, tm_mask_in_ca, ref_tm_ca))

        tm_coords = prot[sys_idx["all_tm_ca"]]
        prot_center = tm_coords.mean(0)
        z_cyto_prot = float(prot[sys_idx["cyto_ca"], 2].mean())
        z_lum_prot = float(prot[sys_idx["lum_ca"], 2].mean())
        lum_dir = 1.0 if (z_lum_prot - z_cyto_prot) > 0 else -1.0

        lip_mols = {l: unwrap_lipid_species(coords_A, box_A, sys_idx["lipids"][l], prot_center) for l in LIPIDS}
        p_z_all = np.concatenate([lip_mols[l][:, sys_idx["lipids"][l]["anchor_local"], 2] for l in LIPIDS if l != "CHL1"])
        z_mid = float(p_z_all.mean())

        prot_heavy_coords = prot[sys_idx["heavy_idx"]]


        frame_res_sops_hit = np.zeros(n_res, dtype=bool)
        frame_res_anionic_hit = np.zeros(n_res, dtype=bool)

        for face in ("cytosolic", "luminal"):
            fh_mask = face_heavy_mask[face]
            fh_coords = prot_heavy_coords[fh_mask]
            fh_res = sys_idx["heavy_res"][fh_mask]
            fh_tree = cKDTree(fh_coords)

            fa_mask = face_acc_mask[face]
            p_acc_coords = prot[sys_idx["prot_acc_idx"][fa_mask]]
            p_acc_res = sys_idx["prot_acc_res"][fa_mask]
            p_acc_chem = [sys_idx["prot_acc_chem"][k] for k in np.where(fa_mask)[0]]

            fd_mask = face_don_mask[face]
            p_don_pairs = sys_idx["prot_don_pairs"][fd_mask]
            p_don_D = prot[p_don_pairs[:, 0]]
            p_don_H = prot[p_don_pairs[:, 1]]
            p_don_res = sys_idx["prot_don_res"][fd_mask]
            p_don_chem = [sys_idx["prot_don_chem"][k] for k in np.where(fd_mask)[0]]

            for l in LIPIDS:
                li = sys_idx["lipids"][l]
                mols_xyz = lip_mols[l]
                anch_z = mols_xyz[:, li["anchor_local"], 2]
                in_face = ((anch_z - z_mid) * lum_dir >= 0) if face == "luminal" else ((anch_z - z_mid) * lum_dir < 0)
                mol_ids = np.where(in_face)[0]
                if len(mol_ids) == 0:
                    continue


                sub_heavy = mols_xyz[mol_ids][:, li["heavy_local"], :]
                contact_mol_ids = []
                for mi_local, mid in enumerate(mol_ids):
                    hits_lists = fh_tree.query_ball_point(sub_heavy[mi_local], r=4.0)
                    hit_prot_idx = {h for lst in hits_lists for h in lst}
                    if not hit_prot_idx:
                        continue
                    contact_mol_ids.append(mid)
                    hit_residues = {int(fh_res[h]) for h in hit_prot_idx}
                    for r in hit_residues:
                        pos = res_to_pos[r]
                        if l == "SOPS":
                            sops_mol_contacts[pos] += 1
                            frame_res_sops_hit[pos] = True
                            frame_res_anionic_hit[pos] = True
                        elif l == "SAPI":
                            frame_res_anionic_hit[pos] = True
                        elif l == "CHL1":
                            chl1_mol_contacts[pos] += 1

                if len(contact_mol_ids) == 0:
                    continue


                nm = len(mol_ids)
                if len(li["acc_local"]) > 0:
                    l_acc = mols_xyz[mol_ids][:, li["acc_local"], :].reshape((-1, 3))
                    n_la = len(li["acc_local"])
                else:
                    l_acc = np.zeros((0, 3))
                    n_la = 0
                if len(li["don_local"]) > 0:
                    l_don_D = mols_xyz[mol_ids][:, li["don_local"][:, 0], :].reshape((-1, 3))
                    l_don_H = mols_xyz[mol_ids][:, li["don_local"][:, 1], :].reshape((-1, 3))
                    n_ld = len(li["don_local"])
                else:
                    l_don_D = np.zeros((0, 3))
                    l_don_H = np.zeros((0, 3))
                    n_ld = 0


                ev_p2l = find_hbond_events(p_don_D, p_don_H, l_acc, 3.5, 30.0)

                ev_l2p = find_hbond_events(l_don_D, l_don_H, p_acc_coords, 3.5, 30.0)

                if l == "SOPS":
                    if face == "cytosolic":
                        check_cyto_sops_hb += len(ev_p2l) + len(ev_l2p)
                    else:
                        check_lum_sops_hb += len(ev_p2l) + len(ev_l2p)
                elif l == "SAPI" and face == "cytosolic":
                    check_cyto_sapi_hb += len(ev_p2l) + len(ev_l2p)


                sops_mol_res_events = {} if (l == "SOPS" and face == "cytosolic") else None

                for i_pd, j_la in ev_p2l:
                    r = int(p_don_res[i_pd])
                    pos = res_to_pos[r]
                    chem = p_don_chem[i_pd]
                    mol_slot = j_la // n_la
                    atom_slot = j_la % n_la
                    if l == "SOPS":
                        if chem == "backbone":
                            sops_hb_bb[pos] += 1
                        else:
                            sops_hb_sc[pos] += 1
                        anionic_hb_tot[pos] += 1
                        if face == "cytosolic":
                            cyto_sops_chem_counts[chem] += 1
                            moi = classify_sops_moiety(li["acc_names"][atom_slot])
                            cyto_sops_moiety_counts[moi] += 1
                            sops_mol_res_events.setdefault(mol_slot, []).append(r)
                    elif l == "SAPI":
                        sapi_hb_tot[pos] += 1
                        anionic_hb_tot[pos] += 1
                    elif l in ("POPC", "POPE", "PSM"):
                        zwit_hb_tot[pos] += 1

                for i_ld, j_pa in ev_l2p:
                    r = int(p_acc_res[j_pa])
                    pos = res_to_pos[r]
                    chem = p_acc_chem[j_pa]
                    mol_slot = i_ld // n_ld
                    atom_slot = i_ld % n_ld
                    if l == "SOPS":
                        if chem == "backbone":
                            sops_hb_bb[pos] += 1
                        else:
                            sops_hb_sc[pos] += 1
                        anionic_hb_tot[pos] += 1
                        if face == "cytosolic":
                            cyto_sops_chem_counts[chem] += 1
                            moi = classify_sops_moiety(li["don_names"][atom_slot])
                            cyto_sops_moiety_counts[moi] += 1
                            sops_mol_res_events.setdefault(mol_slot, []).append(r)
                    elif l == "SAPI":
                        sapi_hb_tot[pos] += 1
                        anionic_hb_tot[pos] += 1
                    elif l in ("POPC", "POPE", "PSM"):
                        zwit_hb_tot[pos] += 1

                if sops_mol_res_events is not None:
                    for _, r_list in sops_mol_res_events.items():
                        cyto_sops_hbonded_mol_frames += 1
                        k_hb = len(r_list)
                        if k_hb >= 2:
                            cyto_sops_multidentate_ge2_mol_frames += 1
                        if k_hb >= 3:
                            cyto_sops_tridentate_ge3_mol_frames += 1
                        counts_per_r = {}
                        for rr in r_list:
                            counts_per_r[rr] = counts_per_r.get(rr, 0) + 1
                        if any(v >= 2 for v in counts_per_r.values()):
                            cyto_sops_same_res_bidentate_mol_frames += 1
                        if len(counts_per_r) >= 2:
                            cyto_sops_multi_res_bridge_mol_frames += 1

        sops_contact_frames += frame_res_sops_hit.astype(int)
        anionic_contact_frames += frame_res_anionic_hit.astype(int)

    reader.close()

    n_post = len(aligned_ca_frames)
    if n_post != 808:
        raise RuntimeError(f"{run_name}: expected 808 post-burn frames, got {n_post}")


    ref_cyto_sops = float(p2_ref[(p2_ref.run == run_name) & (p2_ref.face == "cytosolic") & (p2_ref.lipid == "SOPS")]["hbonds"].iloc[0])
    ref_lum_sops = float(p2_ref[(p2_ref.run == run_name) & (p2_ref.face == "luminal") & (p2_ref.lipid == "SOPS")]["hbonds"].iloc[0])
    ref_cyto_sapi = float(p2_ref[(p2_ref.run == run_name) & (p2_ref.face == "cytosolic") & (p2_ref.lipid == "SAPI")]["hbonds"].iloc[0])
    if abs(check_cyto_sops_hb / n_post - ref_cyto_sops) >= 1e-3:
        raise RuntimeError(f"{run_name} cyto SOPS mismatch: {check_cyto_sops_hb/n_post} vs {ref_cyto_sops}")
    if abs(check_lum_sops_hb / n_post - ref_lum_sops) >= 1e-3:
        raise RuntimeError(f"{run_name} lum SOPS mismatch")
    if abs(check_cyto_sapi_hb / n_post - ref_cyto_sapi) >= 1e-3:
        raise RuntimeError(f"{run_name} cyto SAPI mismatch")

    ca_arr = np.stack(aligned_ca_frames, axis=0)
    mean_ca = ca_arr.mean(axis=0)
    rmsf_A = np.sqrt(((ca_arr - mean_ca[None, :, :]) ** 2).sum(axis=2).mean(axis=0))

    rows = []
    for i, r in enumerate(residues):
        rn = sys_idx["res_name"][r]
        aa1 = AA3_TO_1.get(rn, "X")
        rows.append({
            "run": run_name,
            "iso": iso,
            "build": build,
            "resnr": r,
            "resname": rn,
            "aa1": aa1,
            "face": sys_idx["res_face"][r],
            "segment": segment_label(iso, r),
            "sops_contact_occupancy": round(float(sops_contact_frames[i] / n_post), 6),
            "sops_contacts_per_frame": round(float(sops_mol_contacts[i] / n_post), 6),
            "sops_hbonds_sidechain": round(float(sops_hb_sc[i] / n_post), 6),
            "sops_hbonds_backbone": round(float(sops_hb_bb[i] / n_post), 6),
            "sops_hbonds_total": round(float((sops_hb_sc[i] + sops_hb_bb[i]) / n_post), 6),
            "sapi_hbonds_total": round(float(sapi_hb_tot[i] / n_post), 6),
            "anionic_contact_occupancy": round(float(anionic_contact_frames[i] / n_post), 6),
            "anionic_hbonds_total": round(float(anionic_hb_tot[i] / n_post), 6),
            "chl1_contacts_per_frame": round(float(chl1_mol_contacts[i] / n_post), 6),
            "zwitterionic_hbonds_total": round(float(zwit_hb_tot[i] / n_post), 6),
            "ca_rmsf_A": round(float(rmsf_A[i]), 6),
        })

    moiety_row = {
        "run": run_name,
        "iso": iso,
        "build": build,
        "frames_post_burn": n_post,
        "cyto_sops_hbonds_per_frame": round(check_cyto_sops_hb / n_post, 6),
        **{f"chem_{k}_per_frame": round(v / n_post, 6) for k, v in cyto_sops_chem_counts.items()},
        **{f"moiety_{k}_per_frame": round(v / n_post, 6) for k, v in cyto_sops_moiety_counts.items()},
        "hbonded_sops_mol_frames": int(cyto_sops_hbonded_mol_frames),
        "multidentate_ge2_frac": round(cyto_sops_multidentate_ge2_mol_frames / cyto_sops_hbonded_mol_frames, 6) if cyto_sops_hbonded_mol_frames > 0 else 0.0,
        "tridentate_ge3_frac": round(cyto_sops_tridentate_ge3_mol_frames / cyto_sops_hbonded_mol_frames, 6) if cyto_sops_hbonded_mol_frames > 0 else 0.0,
        "same_res_bidentate_frac": round(cyto_sops_same_res_bidentate_mol_frames / cyto_sops_hbonded_mol_frames, 6) if cyto_sops_hbonded_mol_frames > 0 else 0.0,
        "multi_res_bridge_frac": round(cyto_sops_multi_res_bridge_mol_frames / cyto_sops_hbonded_mol_frames, 6) if cyto_sops_hbonded_mol_frames > 0 else 0.0,
    }
    print(f"  {run_name}: verified cyto SOPS H-bonds={check_cyto_sops_hb/n_post:.4f} (ref {ref_cyto_sops:.4f}), multidentate_ge2={moiety_row['multidentate_ge2_frac']:.3f}, mean TM RMSF={np.mean([r['ca_rmsf_A'] for r in rows if r['segment'].startswith('TM')]):.3f} A")
    return rows, moiety_row


def main():
    p2_ref = pd.read_csv(PROJ / "results/part2_per_build_contacts_hbonds.csv")
    _, res_to_col, col_to_res = map_msa_and_topology()

    all_rows = []
    moiety_rows = []
    for cfg in RUN_CONFIG:
        r_rows, m_row = analyze_single_run(*cfg, p2_ref=p2_ref)
        all_rows.extend(r_rows)
        moiety_rows.append(m_row)

    df_bld = pd.DataFrame(all_rows)
    df_bld["msa_col"] = [res_to_col[r.iso][int(r.resnr)] for r in df_bld.itertuples()]
    df_bld.to_csv(PROJ / "results/md_residue_chelation_per_build.csv", index=False)

    df_moi = pd.DataFrame(moiety_rows)
    df_moi.to_csv(PROJ / "results/md_sops_geometry_and_moieties.csv", index=False)


    metric_cols = [
        "sops_contact_occupancy", "sops_contacts_per_frame",
        "sops_hbonds_sidechain", "sops_hbonds_backbone", "sops_hbonds_total",
        "sapi_hbonds_total", "anionic_contact_occupancy", "anionic_hbonds_total",
        "chl1_contacts_per_frame", "zwitterionic_hbonds_total", "ca_rmsf_A",
    ]
    sum_rows = []
    for (iso, resnr), grp in df_bld.groupby(["iso", "resnr"], sort=True):
        first = grp.iloc[0]
        col = int(first["msa_col"])
        other_iso = "SYNGR1" if iso == "SYNGR3" else "SYNGR3"
        hom_r, hom_aa = col_to_res[other_iso].get(col, (None, "-"))
        row = {
            "iso": iso,
            "resnr": int(resnr),
            "aa1": first["aa1"],
            "label": f"{first['aa1']}{int(resnr)}",
            "face": first["face"],
            "segment": first["segment"],
            "msa_col": col,
            "homolog_in_pair": f"{hom_aa}{hom_r}" if hom_r is not None else "-",
            "is_basic_RK": first["aa1"] in ("R", "K"),
            "is_pair_acquired_basic": (first["aa1"] in ("R", "K")) and (hom_aa not in ("R", "K")),
        }
        for mc in metric_cols:
            row[f"{mc}_mean"] = round(float(grp[mc].mean()), 6)
            row[f"{mc}_sd"] = round(float(grp[mc].std(ddof=1)), 6)
        sum_rows.append(row)

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(PROJ / "results/md_residue_chelation_summary.csv", index=False)


    receipt = {"per_build_moieties": moiety_rows, "isoform_summaries": {}}
    for iso in ("SYNGR1", "SYNGR3"):
        sub_m = df_moi[df_moi.iso == iso]
        sub_m_active = sub_m[sub_m.hbonded_sops_mol_frames > 0]
        sub_s = df_sum[df_sum.iso == iso]
        cyto_s = sub_s[sub_s.face == "cytosolic"]

        tot_cyto_sops_hb = float(cyto_s["sops_hbonds_total_mean"].sum())
        rk_hb = float(cyto_s[cyto_s.is_basic_RK]["sops_hbonds_total_mean"].sum())
        acq_rk_hb = float(cyto_s[cyto_s.is_pair_acquired_basic]["sops_hbonds_total_mean"].sum())
        cons_rk_hb = rk_hb - acq_rk_hb

        top_cyto_ps = cyto_s.sort_values("sops_hbonds_total_mean", ascending=False).head(10)
        seg_rmsf = {}
        for seg_key, mask in [
            ("TM_core", sub_s.segment.str.startswith("TM")),
            ("EL1_disulfide_loop", sub_s.segment == "EL1"),
            ("EL2_loop", sub_s.segment == "EL2"),
            ("IL1_loop", sub_s.segment == "IL1"),
            ("NT_segment", sub_s.segment == "NT"),
            ("CT_core_segment", sub_s.segment == "CT_core"),
            ("extramembranous_all", ~sub_s.segment.str.startswith("TM")),
        ]:

            seg_res_set = set(sub_s[mask]["resnr"].tolist())
            bld_means = [
                float(df_bld[(df_bld.iso == iso) & (df_bld.build == b) & (df_bld.resnr.isin(seg_res_set))]["ca_rmsf_A"].mean())
                for b in ("A", "B", "C")
            ]
            seg_rmsf[seg_key] = {
                "n_residues": len(seg_res_set),
                "mean_A": round(float(np.mean(bld_means)), 4),
                "sd_A": round(float(np.std(bld_means, ddof=1)), 4),
            }

        chem_tot = float(sub_m["cyto_sops_hbonds_per_frame"].mean())
        chem_shares = {}
        for ck in ("Arg_sidechain", "Lys_sidechain", "AspGlu_sidechain", "polar_sidechain", "backbone"):
            col_c = f"chem_{ck}_per_frame"
            m_val = float(sub_m[col_c].mean())
            sd_val = float(sub_m[col_c].std(ddof=1))
            chem_shares[ck] = {
                "per_frame_mean": round(m_val, 4),
                "per_frame_sd": round(sd_val, 4),
                "share_pct": round(100.0 * m_val / chem_tot, 2) if chem_tot > 0 else 0.0,
            }

        moiety_shares = {}
        for mk in ("serine_carboxylate", "phosphate", "serine_ammonium", "glycerol_ester"):
            col_m = f"moiety_{mk}_per_frame"
            m_val = float(sub_m[col_m].mean())
            sd_val = float(sub_m[col_m].std(ddof=1))
            moiety_shares[mk] = {
                "per_frame_mean": round(m_val, 4),
                "per_frame_sd": round(sd_val, 4),
                "share_pct": round(100.0 * m_val / chem_tot, 2) if chem_tot > 0 else 0.0,
            }

        receipt["isoform_summaries"][iso] = {
            "total_cyto_sops_hbonds_mean": round(tot_cyto_sops_hb, 4),
            "basic_RK_cyto_sops_hbonds_mean": round(rk_hb, 4),
            "basic_RK_cyto_sops_hbonds_pct": round(100.0 * rk_hb / tot_cyto_sops_hb, 2) if tot_cyto_sops_hb > 0 else 0.0,
            "acquired_RK_cyto_sops_hbonds_mean": round(acq_rk_hb, 4),
            "acquired_RK_cyto_sops_hbonds_pct": round(100.0 * acq_rk_hb / tot_cyto_sops_hb, 2) if tot_cyto_sops_hb > 0 else 0.0,
            "conserved_RK_cyto_sops_hbonds_mean": round(cons_rk_hb, 4),
            "conserved_RK_cyto_sops_hbonds_pct": round(100.0 * cons_rk_hb / tot_cyto_sops_hb, 2) if tot_cyto_sops_hb > 0 else 0.0,
            "cyto_basic_RK_residue_count": int(cyto_s["is_basic_RK"].sum()),
            "cyto_acquired_basic_RK_residue_count": int(cyto_s["is_pair_acquired_basic"].sum()),
            "chem_breakdown": chem_shares,
            "moiety_breakdown": moiety_shares,
            "multidentate_ge2_pct_mean_active_builds": round(100.0 * float(sub_m_active["multidentate_ge2_frac"].mean()), 2),
            "multidentate_ge2_pct_min_active": round(100.0 * float(sub_m_active["multidentate_ge2_frac"].min()), 2),
            "multidentate_ge2_pct_max_active": round(100.0 * float(sub_m_active["multidentate_ge2_frac"].max()), 2),
            "tridentate_ge3_pct_mean_active_builds": round(100.0 * float(sub_m_active["tridentate_ge3_frac"].mean()), 2),
            "same_res_bidentate_pct_mean_active_builds": round(100.0 * float(sub_m_active["same_res_bidentate_frac"].mean()), 2),
            "multi_res_bridge_pct_mean_active_builds": round(100.0 * float(sub_m_active["multi_res_bridge_frac"].mean()), 2),
            "segment_ca_rmsf_A": seg_rmsf,
            "top_cytosolic_sops_residues": [
                {
                    "label": r.label,
                    "resnr": int(r.resnr),
                    "segment": r.segment,
                    "msa_col": int(r.msa_col),
                    "homolog_in_pair": r.homolog_in_pair,
                    "is_pair_acquired_basic": bool(r.is_pair_acquired_basic),
                    "sops_hbonds_mean": round(float(r.sops_hbonds_total_mean), 4),
                    "sops_hbonds_sd": round(float(r.sops_hbonds_total_sd), 4),
                    "sops_occupancy_mean": round(float(r.sops_contact_occupancy_mean), 4),
                    "anionic_hbonds_mean": round(float(r.anionic_hbonds_total_mean), 4),
                }
                for r in top_cyto_ps.itertuples()
            ],
        }


    s3_m = df_moi[(df_moi.iso == "SYNGR3") & (df_moi.hbonded_sops_mol_frames > 0)]
    s1_m = df_moi[(df_moi.iso == "SYNGR1") & (df_moi.hbonded_sops_mol_frames > 0)]
    receipt["comparisons"] = {
        "arg_hbonds_SYNGR3_vs_SYNGR1_welch_p": round(float(stats.ttest_ind(
            df_moi[df_moi.iso == "SYNGR3"]["chem_Arg_sidechain_per_frame"],
            df_moi[df_moi.iso == "SYNGR1"]["chem_Arg_sidechain_per_frame"],
            equal_var=False,
        ).pvalue), 4),
        "multidentate_ge2_SYNGR3_vs_SYNGR1_active_welch_p": round(float(stats.ttest_ind(
            s3_m["multidentate_ge2_frac"], s1_m["multidentate_ge2_frac"], equal_var=False,
        ).pvalue), 4),
    }

    (PROJ / "results/md_chelation_receipt.json").write_text(json.dumps(receipt, indent=2))
    print("Wrote results/md_residue_chelation_per_build.csv, md_residue_chelation_summary.csv, md_sops_geometry_and_moieties.csv, md_chelation_receipt.json")


if __name__ == "__main__":
    main()
