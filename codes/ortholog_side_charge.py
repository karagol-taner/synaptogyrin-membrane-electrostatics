#!/usr/bin/env python3

import json
import math
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INP = os.path.join(ROOT, "md", "inputs")
ORTH_DIR = os.path.join(ROOT, "data", "orthologs")
OUT = os.path.join(ROOT, "results")
ISO_ORDER = ("SYNGR1", "SYNGR2", "SYNGR3", "SYNGR4")
AAS = tuple("ACDEFGHIKLMNPQRSTVWY")
STANDARD_AA = set(AAS)

MODEL_PKA = {
    "D": 3.8, "E": 4.5, "C": 9.0, "Y": 10.0,
    "H": 6.5, "K": 10.5, "R": 12.5,
    "C-": 3.2, "N+": 8.0,
}
ACID_KEYS = {"D", "E", "C", "Y", "C-"}
BASE_KEYS = {"H", "K", "R", "N+"}


_B62_ROWS = "ARNDCQEGHILKMFPSTWYV"
_B62_VALS = [
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0],
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3],
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3],
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3],
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2],
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2],
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3],
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3],
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3],
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1],
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2],
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1],
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1],
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2],
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2],
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0],
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3],
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1],
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4],
]
BLOSUM62 = {(a, b): _B62_VALS[i][j] for i, a in enumerate(_B62_ROWS) for j, b in enumerate(_B62_ROWS)}

MAMMAL_TAXA = {
    "Homininae", "Hominidae", "Hominoidea", "Catarrhini", "Simiiformes",
    "Haplorrhini", "Primates", "Euarchontoglires", "Boreoeutheria",
    "Eutheria", "Theria", "Mammalia",
}


def clade_of(tax_level):
    if tax_level in MAMMAL_TAXA:
        return "Mammals"
    if tax_level == "Amniota":
        return "Birds and reptiles"
    if tax_level in ("Tetrapoda", "Sarcopterygii"):
        return "Amphibians and lobe-finned"
    if tax_level == "Euteleostomi":
        return "Ray-finned fishes"
    return "Basal chordates and other"


def hh_charge(tokens, ph):
    q = 0.0
    for tok in tokens:
        pka = MODEL_PKA.get(tok)
        if pka is None:
            continue
        if tok in ACID_KEYS:
            q -= 1.0 / (1.0 + 10.0 ** (pka - ph))
        elif tok in BASE_KEYS:
            q += 1.0 / (1.0 + 10.0 ** (ph - pka))
    return q


def build_part_maps(spec, pk_df):
    part_map, sub_map = {}, {}
    pk_face = {(r.iso, int(r.resi)): r.face for r in pk_df.itertuples() if r.res not in ("N+", "C-")}
    for iso in ISO_ORDER:
        info = spec["isoforms"][iso]
        lum = set(info["luminal_residues"])
        tm = set()
        for a, b in info["tm_core_spans"]:
            tm.update(range(a, b + 1))
        t0, t1 = info["tail"]["first"], info["tail"]["last"]
        pm, sm = {}, {}
        for r in range(1, info["length"] + 1):
            if t0 <= r <= t1:
                pm[r] = "cytosolic C-terminal tail"
                sm[r] = "cytosolic C-terminal tail"
                continue
            face = pk_face.get((iso, r), "luminal" if r in lum else "cytosolic")
            if face == "luminal":
                pm[r] = "luminal face"
                sm[r] = "membrane core" if r in tm else "luminal extramembrane"
            else:
                pm[r] = "cytosolic face"
                sm[r] = "membrane core" if r in tm else "cytosolic extramembrane"
        part_map[iso] = pm
        sub_map[iso] = sm
    return part_map, sub_map


def profile_align(prof_a, prof_b, gap_open=-10.0, gap_ext=-1.0):

    n, m = len(prof_a), len(prof_b)
    neg_inf = -1e12
    M = np.full((n + 1, m + 1), neg_inf)
    Ix = np.full((n + 1, m + 1), neg_inf)
    Iy = np.full((n + 1, m + 1), neg_inf)
    tbM = np.zeros((n + 1, m + 1), dtype=np.int8)
    tbX = np.zeros((n + 1, m + 1), dtype=np.int8)
    tbY = np.zeros((n + 1, m + 1), dtype=np.int8)
    M[0, 0] = 0.0
    for i in range(1, n + 1):
        Ix[i, 0] = gap_open + (i - 1) * gap_ext
        tbX[i, 0] = 1
    for j in range(1, m + 1):
        Iy[0, j] = gap_open + (j - 1) * gap_ext
        tbY[0, j] = 2

    def col_score(ca, cb):
        aa_a = [x for x in ca if x != "-"]
        aa_b = [y for y in cb if y != "-"]
        if not aa_a or not aa_b:
            return -2.0
        return sum(BLOSUM62[(x, y)] for x in aa_a for y in aa_b) / (len(aa_a) * len(aa_b))

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sc = col_score(prof_a[i - 1], prof_b[j - 1])
            cands_m = (M[i - 1, j - 1], Ix[i - 1, j - 1], Iy[i - 1, j - 1])
            bm = int(np.argmax(cands_m))
            M[i, j] = cands_m[bm] + sc
            tbM[i, j] = bm

            cands_x = (M[i - 1, j] + gap_open, Ix[i - 1, j] + gap_ext, Iy[i - 1, j] + gap_open)
            bx = int(np.argmax(cands_x))
            Ix[i, j] = cands_x[bx]
            tbX[i, j] = bx

            cands_y = (M[i, j - 1] + gap_open, Ix[i, j - 1] + gap_open, Iy[i, j - 1] + gap_ext)
            by = int(np.argmax(cands_y))
            Iy[i, j] = cands_y[by]
            tbY[i, j] = by

    end_states = (M[n, m], Ix[n, m], Iy[n, m])
    state = int(np.argmax(end_states))
    out = []
    i, j = n, m
    w_a, w_b = len(prof_a[0]), len(prof_b[0])
    while i > 0 or j > 0:
        if state == 0:
            prev = int(tbM[i, j])
            out.append(prof_a[i - 1] + prof_b[j - 1])
            i -= 1
            j -= 1
            state = prev
        elif state == 1:
            prev = int(tbX[i, j])
            out.append(prof_a[i - 1] + ("-",) * w_b)
            i -= 1
            state = prev
        else:
            prev = int(tbY[i, j])
            out.append(("-",) * w_a + prof_b[j - 1])
            j -= 1
            state = prev
    out.reverse()
    return out


def bootstrap_spearman(x, y, n_boot=2000, seed=20261218):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 5 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan, np.nan, np.nan
    res = stats.spearmanr(x, y)
    rho, pval = float(res.statistic), float(res.pvalue)
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    xb = rx[idx]
    yb = ry[idx]
    xm = xb - xb.mean(axis=1, keepdims=True)
    ym = yb - yb.mean(axis=1, keepdims=True)
    den = np.sqrt((xm ** 2).sum(axis=1) * (ym ** 2).sum(axis=1))
    valid = den > 1e-12
    if not np.any(valid):
        return rho, pval, np.nan, np.nan
    r_boot = (xm[valid] * ym[valid]).sum(axis=1) / den[valid]
    return rho, pval, float(np.percentile(r_boot, 2.5)), float(np.percentile(r_boot, 97.5))


def partial_spearman(x, y, z, n_boot=2000, seed=20261218):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    def _pcorr(xa, ya, za):
        rx = stats.rankdata(xa)
        ry = stats.rankdata(ya)
        rz = stats.rankdata(za)
        if np.std(rx) == 0 or np.std(ry) == 0 or np.std(rz) == 0:
            return np.nan
        rxy = np.corrcoef(rx, ry)[0, 1]
        rxz = np.corrcoef(rx, rz)[0, 1]
        ryz = np.corrcoef(ry, rz)[0, 1]
        denom = math.sqrt(max(1e-15, (1.0 - rxz ** 2) * (1.0 - ryz ** 2)))
        return float((rxy - rxz * ryz) / denom)

    rho = _pcorr(x, y, z)
    n = len(x)
    if math.isnan(rho) or n <= 4:
        return np.nan, np.nan, np.nan, np.nan
    t_stat = rho * math.sqrt((n - 3) / max(1e-15, 1.0 - min(0.999999, rho ** 2)))
    pval = float(2.0 * stats.t.sf(abs(t_stat), df=n - 3))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = [_pcorr(x[b], y[b], z[b]) for b in idx]
    boots = [v for v in boots if not math.isnan(v)]
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else (np.nan, np.nan)
    return rho, pval, lo, hi


def main():
    spec = json.load(open(os.path.join(INP, "build_spec.json")))
    pk_ref = pd.read_csv(os.path.join(INP, "syngr_propka_2024_models.csv"))
    fc_ref = pd.read_csv(os.path.join(OUT, "face_charge_summary.csv"))
    ph_low, ph_high = float(spec["design"]["ph_low"]), float(spec["design"]["ph_high"])
    part_map, sub_map = build_part_maps(spec, pk_ref)


    for iso in ISO_ORDER:
        info = spec["isoforms"][iso]
        seq = info["full_seq"]
        ss = set(info["disulfides"][0])
        tokens_by_part = {"luminal face": [], "cytosolic face": [], "cytosolic C-terminal tail": []}
        for r, aa in enumerate(seq, 1):
            if aa == "C" and r in ss:
                continue
            tokens_by_part[part_map[iso][r]].append(aa)
        tokens_by_part["cytosolic C-terminal tail"].append("C-")
        if not info["n_acetyl_met1"]:
            tokens_by_part["cytosolic face"].append("N+")
        for p_name, toks in tokens_by_part.items():
            q_hi = round(hh_charge(toks, ph_high), 2)
            ref_row = fc_ref[(fc_ref.iso == iso) & (fc_ref.part == p_name) & (fc_ref.pKa_source == "model pKa")]
            ref_hi = float(ref_row[f"charge_pH_{ph_high:g}"].iloc[0])
            if abs(q_hi - ref_hi) > 0.02:
                raise SystemExit(f"STOP: {iso} {p_name} model pKa check {q_hi} != {ref_hi}")

    per_orth_rows = []
    pos_counts = {}
    motif_summary = {}

    for iso in ISO_ORDER:
        info = spec["isoforms"][iso]
        h_seq = info["full_seq"]
        L = info["length"]
        last_core = info["last_res"]
        ss_a, ss_b = info["disulfides"][0]
        n_acet = bool(info["n_acetyl_met1"])
        pm = part_map[iso]

        orth_path = os.path.join(ORTH_DIR, f"{iso}_compara_orthologs.json")
        if not os.path.isfile(orth_path):
            raise SystemExit(f"STOP: missing {orth_path}")
        hom_data = json.load(open(orth_path))
        hom_list = hom_data.get("data", [{}])[0].get("homologies", [])

        counts_mat = np.zeros((L, len(AAS)), dtype=int)
        seen_species_one2one = set()
        n_total = len(hom_list)
        n_one2one_raw = 0
        n_one2one_qc = 0

        for h in hom_list:
            htype = h.get("type", "")
            src_aln = h["source"]["align_seq"]
            tgt_aln = h["target"]["align_seq"]
            if len(src_aln) != len(tgt_aln):
                raise SystemExit(f"STOP: {iso} alignment length mismatch")
            if src_aln.replace("-", "") != h_seq:
                raise SystemExit(f"STOP: {iso} source sequence differs from canonical FASTA")

            sp = h["target"].get("species", "unknown")
            tax = h.get("taxonomy_level", "unknown")
            clade = clade_of(tax)
            perc_id = float(h["target"].get("perc_id", 0.0))


            tgt_at_human = {}
            ins_by_part = {"luminal face": [], "cytosolic face": [], "cytosolic C-terminal tail": []}
            h_idx = 0
            for s_ch, t_ch in zip(src_aln, tgt_aln):
                if s_ch != "-":
                    h_idx += 1
                    tgt_at_human[h_idx] = t_ch
                else:
                    if t_ch in STANDARD_AA:
                        if h_idx == 0:
                            ins_by_part["cytosolic face"].append(t_ch)
                        elif h_idx >= info["tail"]["first"]:
                            ins_by_part["cytosolic C-terminal tail"].append(t_ch)
                        else:
                            ins_by_part[pm[h_idx]].append(t_ch)

            core_covered = sum(1 for r in range(1, last_core + 1) if tgt_at_human.get(r, "-") in STANDARD_AA)
            core_cov_frac = core_covered / float(last_core)
            tail_len_human = info["tail"]["n"]
            tail_covered = sum(1 for r in range(info["tail"]["first"], L + 1) if tgt_at_human.get(r, "-") in STANDARD_AA)
            tail_cov_frac = tail_covered / float(tail_len_human)

            is_one2one = (htype == "ortholog_one2one")
            if is_one2one:
                n_one2one_raw += 1
            qc_pass = is_one2one and (core_cov_frac >= 0.80) and (sp not in seen_species_one2one)
            if qc_pass:
                seen_species_one2one.add(sp)
                n_one2one_qc += 1
                for r in range(1, L + 1):
                    aa = tgt_at_human[r]
                    if aa in STANDARD_AA:
                        counts_mat[r - 1, AAS.index(aa)] += 1

            has_disulfide = (tgt_at_human.get(ss_a) == "C" and tgt_at_human.get(ss_b) == "C")
            toks_aln = {"luminal face": [], "cytosolic face": [], "cytosolic C-terminal tail": []}
            for r in range(1, L + 1):
                aa = tgt_at_human[r]
                if aa not in STANDARD_AA:
                    continue
                if has_disulfide and aa == "C" and r in (ss_a, ss_b):
                    continue
                toks_aln[pm[r]].append(aa)

            toks_full = {k: list(v) + ins_by_part[k] for k, v in toks_aln.items()}
            toks_aln["cytosolic C-terminal tail"].append("C-")
            toks_full["cytosolic C-terminal tail"].append("C-")
            if not n_acet:
                toks_aln["cytosolic face"].append("N+")
                toks_full["cytosolic face"].append("N+")

            row = {
                "iso": iso,
                "species": sp,
                "homology_type": htype,
                "taxonomy_level": tax,
                "clade": clade,
                "perc_id": round(perc_id, 2),
                "core_cov_frac": round(core_cov_frac, 4),
                "tail_cov_frac": round(tail_cov_frac, 4),
                "qc_one2one": qc_pass,
                "disulfide_CC_conserved": has_disulfide,
            }
            for p_key, p_short in (("luminal face", "lum"), ("cytosolic face", "cyto"), ("cytosolic C-terminal tail", "tail")):
                ta = toks_aln[p_key]
                tf = toks_full[p_key]
                q55_a = hh_charge(ta, ph_low)
                q725_a = hh_charge(ta, ph_high)
                q725_f = hh_charge(tf, ph_high)
                kr_de = sum(1 for x in ta if x in ("K", "R")) - sum(1 for x in ta if x in ("D", "E"))
                n_his = sum(1 for x in ta if x == "H")
                n_his_full = sum(1 for x in tf if x == "H")
                row[f"{p_short}_q_pH5.5"] = round(q55_a, 3)
                row[f"{p_short}_q_pH7.25"] = round(q725_a, 3)
                row[f"{p_short}_dq_7.25_minus_5.5"] = round(q725_a - q55_a, 3)
                row[f"{p_short}_q_pH7.25_with_indels"] = round(q725_f, 3)
                row[f"{p_short}_formal_KR_minus_DE"] = int(kr_de)
                row[f"{p_short}_his_count"] = int(n_his)
                row[f"{p_short}_his_count_with_indels"] = int(n_his_full)


            for h_pos in info["his_full"]:
                row[f"pos{h_pos}_aa"] = tgt_at_human.get(h_pos, "-")
            per_orth_rows.append(row)

        pos_counts[iso] = counts_mat
        qc_df = pd.DataFrame([r for r in per_orth_rows if r["iso"] == iso and r["qc_one2one"]])
        motif_summary[iso] = {
            "compara_total": n_total,
            "one2one_raw": n_one2one_raw,
            "one2one_qc": n_one2one_qc,
            "disulfide_CC_frac": round(float(qc_df["disulfide_CC_conserved"].mean()), 4),
            "zero_luminal_his_frac": round(float((qc_df["lum_his_count"] == 0).mean()), 4),
            "any_luminal_his_frac": round(float((qc_df["lum_his_count"] >= 1).mean()), 4),
            "zero_luminal_his_with_indels_frac": round(float((qc_df["lum_his_count_with_indels"] == 0).mean()), 4),
            "lum_q_pH5.5_median": round(float(qc_df["lum_q_pH5.5"].median()), 2),
            "lum_q_pH7.25_median": round(float(qc_df["lum_q_pH7.25"].median()), 2),
            "cyto_q_pH7.25_median": round(float(qc_df["cyto_q_pH7.25"].median()), 2),
            "cyto_q_pH7.25_iqr_low": round(float(qc_df["cyto_q_pH7.25"].quantile(0.25)), 2),
            "cyto_q_pH7.25_iqr_high": round(float(qc_df["cyto_q_pH7.25"].quantile(0.75)), 2),
            "tail_q_pH7.25_median": round(float(qc_df["tail_q_pH7.25"].median()), 2),
            "focal_his_retention": {
                f"His{p}": round(float((qc_df[f"pos{p}_aa"] == "H").mean()), 4)
                for p in info["his_full"]
            },
        }

    orth_df = pd.DataFrame(per_orth_rows)
    os.makedirs(OUT, exist_ok=True)
    orth_df.to_csv(os.path.join(OUT, "ortholog_per_species_side_charge.csv"), index=False)


    sum_rows = []
    for iso in ISO_ORDER:
        sub_all = orth_df[orth_df.iso == iso]
        tiers = [
            ("one2one_qc80", sub_all[sub_all.qc_one2one]),
            ("one2one_all", sub_all[sub_all.homology_type == "ortholog_one2one"]),
            ("all_homologs", sub_all),
        ]
        for clade_name, cdf in sub_all[sub_all.qc_one2one].groupby("clade"):
            tiers.append((f"clade:{clade_name}", cdf))
        for tier_name, df_t in tiers:
            if df_t.empty:
                continue
            sum_rows.append({
                "iso": iso,
                "subset": tier_name,
                "n_species": int(len(df_t)),
                "perc_id_median": round(float(df_t.perc_id.median()), 2),
                "disulfide_CC_pct": round(100.0 * float(df_t.disulfide_CC_conserved.mean()), 2),
                "lum_zero_his_pct": round(100.0 * float((df_t.lum_his_count == 0).mean()), 2),
                "lum_any_his_pct": round(100.0 * float((df_t.lum_his_count >= 1).mean()), 2),
                "lum_q_pH5.5_mean": round(float(df_t["lum_q_pH5.5"].mean()), 2),
                "lum_q_pH5.5_sd": round(float(df_t["lum_q_pH5.5"].std(ddof=1)) if len(df_t) > 1 else 0.0, 2),
                "lum_q_pH7.25_mean": round(float(df_t["lum_q_pH7.25"].mean()), 2),
                "lum_q_pH7.25_sd": round(float(df_t["lum_q_pH7.25"].std(ddof=1)) if len(df_t) > 1 else 0.0, 2),
                "lum_dq_mean": round(float(df_t["lum_dq_7.25_minus_5.5"].mean()), 2),
                "cyto_q_pH7.25_mean": round(float(df_t["cyto_q_pH7.25"].mean()), 2),
                "cyto_q_pH7.25_sd": round(float(df_t["cyto_q_pH7.25"].std(ddof=1)) if len(df_t) > 1 else 0.0, 2),
                "cyto_q_pH7.25_median": round(float(df_t["cyto_q_pH7.25"].median()), 2),
                "cyto_q_pH7.25_with_indels_mean": round(float(df_t["cyto_q_pH7.25_with_indels"].mean()), 2),
                "tail_q_pH7.25_mean": round(float(df_t["tail_q_pH7.25"].mean()), 2),
                "tail_q_pH7.25_sd": round(float(df_t["tail_q_pH7.25"].std(ddof=1)) if len(df_t) > 1 else 0.0, 2),
                "tail_q_pH7.25_with_indels_mean": round(float(df_t["tail_q_pH7.25_with_indels"].mean()), 2),
            })
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(os.path.join(OUT, "ortholog_side_charge_summary.csv"), index=False)


    p1 = [(c,) for c in spec["isoforms"]["SYNGR1"]["full_seq"]]
    p3 = [(c,) for c in spec["isoforms"]["SYNGR3"]["full_seq"]]
    p2 = [(c,) for c in spec["isoforms"]["SYNGR2"]["full_seq"]]
    p4 = [(c,) for c in spec["isoforms"]["SYNGR4"]["full_seq"]]
    p13 = profile_align(p1, p3)
    p132 = profile_align(p13, p2)
    p1324 = profile_align(p132, p4)

    msa_cols = [(c[0], c[2], c[1], c[3]) for c in p1324]


    with open(os.path.join(OUT, "syngr_4_isoforms_aligned.fasta"), "w") as f:
        for k, iso in enumerate(ISO_ORDER):
            aln_str = "".join(c[k] for c in msa_cols)
            if aln_str.replace("-", "") != spec["isoforms"][iso]["full_seq"]:
                raise SystemExit(f"STOP: 4-isoform MSA corrupted {iso}")
            f.write(f">{iso}\n{aln_str}\n")

    col_rows = []
    idx_track = [0, 0, 0, 0]
    cys_cols = []
    for col_i, col in enumerate(msa_cols, 1):
        rec = {"msa_col": col_i}
        parts_here = []
        for k, iso in enumerate(ISO_ORDER):
            ch = col[k]
            rec[f"{iso}_aa"] = ch
            if ch != "-":
                idx_track[k] += 1
                r = idx_track[k]
                rec[f"{iso}_resi"] = r
                rec[f"{iso}_part"] = part_map[iso][r]
                rec[f"{iso}_subregion"] = sub_map[iso][r]
                parts_here.append(part_map[iso][r])
                cnts = pos_counts[iso][r - 1]
                tot = int(cnts.sum())
                rec[f"{iso}_orth_n"] = tot
                if tot > 0:
                    probs = cnts[cnts > 0] / float(tot)
                    ent = -float(np.sum(probs * np.log2(probs)))
                    cons = 1.0 - ent / math.log2(20.0)
                    for aa_i, aa in enumerate(AAS):
                        rec[f"{iso}_pct_{aa}"] = round(100.0 * cnts[aa_i] / float(tot), 4)
                else:
                    cons = np.nan
                    for aa in AAS:
                        rec[f"{iso}_pct_{aa}"] = np.nan
                rec[f"{iso}_conservation"] = round(cons, 4) if not math.isnan(cons) else np.nan
            else:
                rec[f"{iso}_resi"] = np.nan
                rec[f"{iso}_part"] = ""
                rec[f"{iso}_subregion"] = ""
                rec[f"{iso}_orth_n"] = 0
                rec[f"{iso}_conservation"] = np.nan
                for aa in AAS:
                    rec[f"{iso}_pct_{aa}"] = np.nan
        if all(col[k] == "C" for k in range(4)):
            cys_cols.append((col_i, tuple(int(rec[f"{iso}_resi"]) for iso in ISO_ORDER)))
        rec["consensus_part"] = max(set(parts_here), key=parts_here.count) if parts_here else ""
        col_rows.append(rec)


    expected_disulf = [(59, 59, 59, 57), (68, 68, 68, 66)]
    got_disulf = [t[1] for t in cys_cols if t[1] in expected_disulf]
    if got_disulf != expected_disulf:
        raise SystemExit(f"STOP: luminal disulfide columns did not align across 4 paralogs: {cys_cols}")

    col_df = pd.DataFrame(col_rows)
    col_df.to_csv(os.path.join(OUT, "ortholog_position_profiles.csv"), index=False)


    corr_rows = []
    partial_rows = []
    pairs = [
        ("SYNGR1", "SYNGR3"),
        ("SYNGR1", "SYNGR2"),
        ("SYNGR2", "SYNGR3"),
        ("SYNGR1", "SYNGR4"),
        ("SYNGR2", "SYNGR4"),
        ("SYNGR3", "SYNGR4"),
    ]
    for a, b in pairs:
        shared = col_df[col_df[f"{a}_resi"].notna() & col_df[f"{b}_resi"].notna()].copy()
        core_shared = shared[
            (shared[f"{a}_resi"] <= spec["isoforms"][a]["last_res"])
            & (shared[f"{b}_resi"] <= spec["isoforms"][b]["last_res"])
        ]
        for scope_name, sdf in [
            ("all_aligned", shared),
            ("structured_core", core_shared),
            ("luminal_face", shared[shared[f"{a}_part"] == "luminal face"]),
            ("cytosolic_face", shared[shared[f"{a}_part"] == "cytosolic face"]),
            ("cytosolic_tail", shared[shared[f"{a}_part"] == "cytosolic C-terminal tail"]),
        ]:
            if len(sdf) < 8:
                continue
            rho_c, p_c, lo_c, hi_c = bootstrap_spearman(sdf[f"{a}_conservation"], sdf[f"{b}_conservation"])
            corr_rows.append({
                "pair": f"{a}_vs_{b}", "scope": scope_name, "feature": "Conservation",
                "n_cols": int(len(sdf)), "rho": round(rho_c, 4), "p_value": p_c,
                "ci95_low": round(lo_c, 4), "ci95_high": round(hi_c, 4),
                "mean_pct_a": round(float(sdf[f"{a}_conservation"].mean()), 4),
                "mean_pct_b": round(float(sdf[f"{b}_conservation"].mean()), 4),
                "nonzero_cols": int(len(sdf)),
                "rho_nonzero_only": round(rho_c, 4),
                "rho_divergent_human_only": np.nan,
            })
            for aa in AAS:
                xa = sdf[f"{a}_pct_{aa}"].to_numpy()
                xb = sdf[f"{b}_pct_{aa}"].to_numpy()
                rho, pv, lo, hi = bootstrap_spearman(xa, xb)
                nz_mask = (xa > 0) | (xb > 0)
                rho_nz = bootstrap_spearman(xa[nz_mask], xb[nz_mask], n_boot=500)[0] if nz_mask.sum() >= 8 else np.nan
                div_mask = (sdf[f"{a}_aa"].to_numpy() != aa) & (sdf[f"{b}_aa"].to_numpy() != aa)
                rho_div = bootstrap_spearman(xa[div_mask], xb[div_mask], n_boot=500)[0] if div_mask.sum() >= 8 else np.nan
                corr_rows.append({
                    "pair": f"{a}_vs_{b}", "scope": scope_name, "feature": aa,
                    "n_cols": int(len(sdf)),
                    "rho": round(rho, 4) if not math.isnan(rho) else np.nan,
                    "p_value": pv,
                    "ci95_low": round(lo, 4) if not math.isnan(lo) else np.nan,
                    "ci95_high": round(hi, 4) if not math.isnan(hi) else np.nan,
                    "mean_pct_a": round(float(np.mean(xa)), 3),
                    "mean_pct_b": round(float(np.mean(xb)), 3),
                    "nonzero_cols": int(nz_mask.sum()),
                    "rho_nonzero_only": round(rho_nz, 4) if not math.isnan(rho_nz) else np.nan,
                    "rho_divergent_human_only": round(rho_div, 4) if not math.isnan(rho_div) else np.nan,
                })


        for ch_aa in ("K", "R", "E", "D"):
            xa = shared[f"{a}_pct_{ch_aa}"].to_numpy()
            xb = shared[f"{b}_pct_{ch_aa}"].to_numpy()
            base_rho, base_p, base_lo, base_hi = bootstrap_spearman(xa, xb)
            for ctrl_iso, ctrl_aa in ((a, "H"), (b, "H"), (a, "N"), (b, "N")):
                zc = shared[f"{ctrl_iso}_pct_{ctrl_aa}"].to_numpy()
                prho, pp, plo, phi = partial_spearman(xa, xb, zc)
                partial_rows.append({
                    "pair": f"{a}_vs_{b}",
                    "charged_aa": ch_aa,
                    "control": f"{ctrl_aa} ({ctrl_iso})",
                    "n_cols": int(len(shared)),
                    "uncontrolled_rho": round(base_rho, 4),
                    "partial_rho": round(prho, 4) if not math.isnan(prho) else np.nan,
                    "delta_rho": round(prho - base_rho, 4) if not math.isnan(prho) else np.nan,
                    "p_value": pp,
                    "ci95_low": round(plo, 4) if not math.isnan(plo) else np.nan,
                    "ci95_high": round(phi, 4) if not math.isnan(phi) else np.nan,
                })

    corr_df = pd.DataFrame(corr_rows)
    partial_df = pd.DataFrame(partial_rows)
    corr_df.to_csv(os.path.join(OUT, "ortholog_aa_correlations.csv"), index=False)
    partial_df.to_csv(os.path.join(OUT, "ortholog_partial_correlations.csv"), index=False)


    s13_aa = corr_df[(corr_df.pair == "SYNGR1_vs_SYNGR3") & (corr_df.scope == "all_aligned") & (corr_df.feature != "Conservation")].copy()
    s13_aa["mean_abundance"] = 0.5 * (s13_aa["mean_pct_a"] + s13_aa["mean_pct_b"])
    s13_aa["blosum62_diag"] = [BLOSUM62[(aa, aa)] for aa in s13_aa["feature"]]
    ab_res = stats.spearmanr(s13_aa["rho"], s13_aa["mean_abundance"])
    bl_res = stats.spearmanr(s13_aa["rho"], s13_aa["blosum62_diag"])
    nz_res = stats.spearmanr(s13_aa["rho"], s13_aa["nonzero_cols"])

    receipt = {
        "motifs": motif_summary,
        "msa_columns_total": len(msa_cols),
        "aligned_disulfide_columns": [
            {"msa_col": c, "residues": dict(zip(ISO_ORDER, res_tuple))}
            for c, res_tuple in cys_cols if res_tuple in expected_disulf
        ],
        "confound_checks_SYNGR1_vs_SYNGR3_20AA": {
            "rho_vs_mean_abundance_spearman": round(float(ab_res.statistic), 4),
            "rho_vs_mean_abundance_p": round(float(ab_res.pvalue), 4),
            "rho_vs_nonzero_columns_spearman": round(float(nz_res.statistic), 4),
            "rho_vs_nonzero_columns_p": round(float(nz_res.pvalue), 4),
            "rho_vs_blosum62_diag_spearman": round(float(bl_res.statistic), 4),
            "rho_vs_blosum62_diag_p": round(float(bl_res.pvalue), 4),
        },
    }
    json.dump(receipt, open(os.path.join(OUT, "ortholog_analysis_receipt.json"), "w"), indent=2)
    print(sum_df[sum_df.subset == "one2one_qc80"].to_string(index=False))
    print("\nMotif summary:", json.dumps(motif_summary, indent=2))
    print("\nConfound checks (SYNGR1 vs SYNGR3 20-AA ranking):", json.dumps(receipt["confound_checks_SYNGR1_vs_SYNGR3_20AA"], indent=2))


if __name__ == "__main__":
    main()
