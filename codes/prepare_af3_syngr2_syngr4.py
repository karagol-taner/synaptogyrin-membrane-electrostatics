import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRUCT = os.path.join(ROOT, "structures")
INP = os.path.join(ROOT, "md", "inputs")
PPM_SRC = os.environ.get("PPM2_DIR", os.path.join(ROOT, "ppm2"))

THREE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def read_fasta(path):
    lines = [l.strip() for l in open(path) if l.strip()]
    return "".join(lines[1:]).upper()


def cif_to_pdb(cif_path, pdb_path, expected_seq):
    cols = []
    atoms = []
    in_atom_loop = False
    for raw in open(cif_path):
        s = raw.strip()
        if s == "loop_":
            cols = []
            in_atom_loop = False
            continue
        if s.startswith("_atom_site."):
            cols.append(s.split(".", 1)[1])
            in_atom_loop = True
            continue
        if in_atom_loop:
            if not s or s.startswith("#") or s.startswith("_"):
                in_atom_loop = False
                continue
            p = s.split()
            rec = dict(zip(cols, p))
            if rec["group_PDB"] not in ("ATOM", "HETATM"):
                continue
            if int(rec.get("pdbx_PDB_model_num", "1")) != 1:
                continue
            atoms.append({
                "serial": int(rec["id"]),
                "elem": rec["type_symbol"],
                "name": rec["label_atom_id"],
                "resn": rec["label_comp_id"],
                "chain": rec["auth_asym_id"],
                "resi": int(rec["auth_seq_id"]),
                "x": float(rec["Cartn_x"]),
                "y": float(rec["Cartn_y"]),
                "z": float(rec["Cartn_z"]),
                "occ": float(rec["occupancy"]),
                "b": float(rec["B_iso_or_equiv"]),
            })
    ca_seq = "".join(THREE[a["resn"]] for a in atoms if a["name"] == "CA")
    if ca_seq != expected_seq:
        raise SystemExit("%s sequence differs from FASTA" % cif_path)
    with open(pdb_path, "w") as fh:
        for i, a in enumerate(atoms, 1):
            nm = " %-3s" % a["name"] if len(a["name"]) < 4 else "%-4s" % a["name"][:4]
            fh.write(
                "ATOM  %5d %s %3s %1s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f      %-4s%2s  \n"
                % (i, nm, a["resn"], a["chain"], a["resi"], a["x"], a["y"], a["z"], a["occ"], a["b"], a["chain"], a["elem"])
            )
        fh.write("TER\nEND\n")
    return len(atoms)


def rigid_ca_rmsd(path_a, path_b):
    def ca_xyz(p):
        rows = [
            (int(l[22:26]), float(l[30:38]), float(l[38:46]), float(l[46:54]))
            for l in open(p) if l.startswith("ATOM") and l[12:16].strip() == "CA"
        ]
        rows.sort()
        return [r[0] for r in rows], np.array([r[1:] for r in rows])

    ra, pa = ca_xyz(path_a)
    rb, pb = ca_xyz(path_b)
    if ra != rb:
        raise SystemExit("CA residue mismatch between %s and %s" % (path_a, path_b))
    pa = pa - pa.mean(0)
    pb = pb - pb.mean(0)
    u, _, vt = np.linalg.svd(pa.T @ pb)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return float(np.sqrt(((pa @ u @ vt - pb) ** 2).sum(1).mean()))


for iso, folder in (("SYNGR2", "syngr2"), ("SYNGR4", "syngr4")):
    seq = read_fasta(os.path.join(STRUCT, "%s.fasta" % iso))
    cif_p = os.path.join(STRUCT, folder, "fold_%s_model_0.cif" % folder)
    conf_p = os.path.join(STRUCT, folder, "fold_%s_summary_confidences_0.json" % folder)
    req_p = os.path.join(STRUCT, folder, "fold_%s_job_request.json" % folder)
    req = json.load(open(req_p))
    req_seq = req[0]["sequences"][0]["proteinChain"]["sequence"]
    if req_seq != seq:
        raise SystemExit("%s sequence in job_request.json differs from %s.fasta" % (iso, iso))
    conf = json.load(open(conf_p))
    out_pdb = os.path.join(STRUCT, "AF3_%s.pdb" % iso)
    nat = cif_to_pdb(cif_p, out_pdb, seq)
    print("%s: wrote %s (%d atoms, %d aa, ptm=%s, ranking_score=%s)" % (
        iso, out_pdb, nat, len(seq), conf["ptm"], conf["ranking_score"]))


immers_bin = os.path.join(PPM_SRC, "immers")
res_lib = os.path.join(PPM_SRC, "res.lib")
if not (os.path.isfile(immers_bin) and os.path.isfile(res_lib)):
    raise SystemExit("PPM 2.0 immers binary or res.lib not found in %s" % PPM_SRC)

work = tempfile.mkdtemp()
shutil.copy2(immers_bin, os.path.join(work, "immers"))
shutil.copy2(res_lib, os.path.join(work, "res.lib"))
inp_lines = []
for iso in ("SYNGR1", "SYNGR2", "SYNGR3", "SYNGR4"):
    tag = iso.lower() + ".pdb"
    shutil.copy2(os.path.join(STRUCT, "AF3_%s.pdb" % iso), os.path.join(work, tag))
    inp_lines.append(" 0 in  %s" % tag)
open(os.path.join(work, "ppm.inp"), "w").write("\n".join(inp_lines) + "\n")
subprocess.run("./immers < ppm.inp > ppm.out", shell=True, cwd=work, check=True)


for iso in ("SYNGR2", "SYNGR4"):
    raw_out = os.path.join(work, iso.lower() + "out.pdb")
    src_pdb = os.path.join(STRUCT, "AF3_%s.pdb" % iso)
    dst_or = os.path.join(INP, "AF3_%s_orient.pdb" % iso)
    bfac = {
        (int(l[22:26]), l[12:16].strip()): float(l[60:66])
        for l in open(src_pdb) if l.startswith("ATOM")
    }
    out_lines = []
    for l in open(raw_out):
        if l.startswith("ATOM"):
            resi = int(l[22:26])
            aname = l[12:16].strip()
            b = bfac.get((resi, aname), 0.0)
            out_lines.append(l[:60] + ("%6.2f" % b) + l[66:])
        elif not l.startswith("HETATM"):
            out_lines.append(l)
    open(dst_or, "w").writelines(out_lines)
    rmsd = rigid_ca_rmsd(src_pdb, dst_or)
    if rmsd > 0.05:
        raise SystemExit("%s oriented CA RMSD %.4f > 0.05 A" % (iso, rmsd))
    print("%s: wrote %s (CA RMSD vs AF3 model = %.5f A)" % (iso, dst_or, rmsd))


par_map = {}
for l in open(os.path.join(work, "datapar1")):
    if ";" in l:
        parts = [x.strip() for x in l.split(";")]
        iso = parts[0].replace(".pdb", "").upper()
        par_map[iso] = {
            "iso": iso,
            "hydrophobic_thickness_A": float(parts[1]),
            "thickness_sd_A": float(parts[2]),
            "tilt_deg": float(parts[3]),
            "tilt_sd_deg": float(parts[4]),
            "transfer_energy_kcal_mol": float(parts[5]),
        }
for l in open(os.path.join(work, "datasub1")):
    if ";" in l:
        parts = [x.strip() for x in l.split(";")]
        iso = parts[0].replace(".pdb", "").upper()
        if iso in par_map:
            par_map[iso]["ppm2_tm_segments"] = parts[3]

ppm_df = pd.DataFrame([par_map[i] for i in ("SYNGR1", "SYNGR2", "SYNGR3", "SYNGR4")])
ppm_csv = os.path.join(INP, "syngr_ppm2_parameters.csv")
ppm_df.to_csv(ppm_csv, index=False)
print("\nPPM 2.0 summary across all 4 isoforms:")
print(ppm_df.to_string(index=False))
