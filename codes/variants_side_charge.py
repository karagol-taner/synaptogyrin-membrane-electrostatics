#!/usr/bin/env python3

import json
import math
import os
import re
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INP = os.path.join(ROOT, "md", "inputs")
VAR_DIR = os.path.join(ROOT, "data", "variants")
def _resolve_fetch_dir(var_dir):
    env_d = os.environ.get("SYNGR_VARIANT_CACHE")
    if env_d and os.path.isdir(env_d):
        return env_d
    cache_d = os.path.join(var_dir, "cache")
    if os.path.isdir(cache_d):
        return cache_d
    if os.path.isdir(var_dir):
        for sub in sorted(os.listdir(var_dir)):
            cand = os.path.join(var_dir, sub)
            if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "SYNGR1_ensembl_variation.json")):
                return cand
    return cache_d


FETCH_DIR = _resolve_fetch_dir(VAR_DIR)
OUT = os.path.join(ROOT, "results")
ISO_ORDER = ("SYNGR1", "SYNGR2", "SYNGR3", "SYNGR4")

CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
AA3 = {
    "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys",
    "Q": "Gln", "E": "Glu", "G": "Gly", "H": "His", "I": "Ile",
    "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro",
    "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val", "*": "Ter",
}
AA3_REV = {v.lower(): k for k, v in AA3.items()}
MODEL_PKA = {"D": 3.8, "E": 4.5, "C": 9.0, "Y": 10.0, "H": 6.5, "K": 10.5, "R": 12.5}
ACID_AA = {"D", "E", "C", "Y"}
BASE_AA = {"H", "K", "R"}


def formal_q(aa):
    if aa in ("K", "R"):
        return 1
    if aa in ("D", "E"):
        return -1
    return 0


def single_res_hh(aa, ph, pka_override=None, is_disulfide=False):
    if is_disulfide and aa == "C":
        return 0.0
    pka = pka_override if pka_override is not None else MODEL_PKA.get(aa)
    if pka is None:
        return 0.0
    if aa in ACID_AA:
        return -1.0 / (1.0 + 10.0 ** (pka - ph))
    if aa in BASE_AA:
        return 1.0 / (1.0 + 10.0 ** (ph - pka))
    return 0.0


def build_part_and_z_maps(spec, pk_df):
    part_map, sub_map, z_map, wt_pka_map = {}, {}, {}, {}
    pk_face = {}
    for r in pk_df.itertuples():
        if r.res not in ("N+", "C-"):
            pk_face[(r.iso, int(r.resi))] = r.face
            wt_pka_map[(r.iso, int(r.resi))] = float(r.pKa)
    for iso in ISO_ORDER:
        info = spec["isoforms"][iso]
        lum = set(info["luminal_residues"])
        tm = set()
        for a, b in info["tm_core_spans"]:
            tm.update(range(a, b + 1))
        t0, t1 = info["tail"]["first"], info["tail"]["last"]
        pm, sm, zm = {}, {}, {}
        pdb_path = os.path.join(ROOT, info["oriented_model"])
        for line in open(pdb_path):
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                zm[int(line[22:26])] = round(float(line[46:54]), 2)
        for r in range(1, info["length"] + 1):
            if t0 <= r <= t1:
                pm[r] = "cytosolic C-terminal tail"
                sm[r] = "cytosolic C-terminal tail"
            else:
                face = pk_face.get((iso, r), "luminal" if r in lum else "cytosolic")
                if face == "luminal":
                    pm[r] = "luminal face"
                    sm[r] = "membrane core" if r in tm else "luminal extramembrane"
                else:
                    pm[r] = "cytosolic face"
                    sm[r] = "membrane core" if r in tm else "cytosolic extramembrane"
        part_map[iso] = pm
        sub_map[iso] = sm
        z_map[iso] = zm
    return part_map, sub_map, z_map, wt_pka_map


class CanonicalMapper:
    def __init__(self, iso, expected_seq):
        self.iso = iso
        lk = json.load(open(os.path.join(FETCH_DIR, f"{iso}_mane_lookup.json")))
        self.cds_seq = open(os.path.join(FETCH_DIR, f"{iso}_mane_cds.txt")).read().strip().upper()
        self.chrom = str(lk["seq_region_name"])
        self.strand = int(lk["strand"])
        if self.strand != 1:
            raise SystemExit(f"STOP: expected forward strand for {iso}, got {self.strand}")
        self.enst_base = lk["id"]
        self.enst_full = f"{lk['id']}.{lk.get('version')}"
        tr = lk["Translation"]
        c_start, c_end = int(tr["start"]), int(tr["end"])
        exons = sorted(lk["Exon"], key=lambda e: int(e["start"]))
        cds_pos = []
        splice_sites = set()
        for idx_e, ex in enumerate(exons):
            es, ee = int(ex["start"]), int(ex["end"])
            if idx_e > 0:
                splice_sites.update([es - 2, es - 1])
            if idx_e < len(exons) - 1:
                splice_sites.update([ee + 1, ee + 2])
            lo, hi = max(es, c_start), min(ee, c_end)
            if lo <= hi:
                cds_pos.extend(range(lo, hi + 1))
        if len(cds_pos) != len(self.cds_seq):
            raise SystemExit(f"STOP: {iso} CDS genomic positions {len(cds_pos)} != sequence {len(self.cds_seq)}")
        prot = "".join(CODON_TABLE[self.cds_seq[i:i + 3]] for i in range(0, len(self.cds_seq), 3))
        if prot != expected_seq + "*":
            raise SystemExit(f"STOP: {iso} translated CDS does not match UniProt FASTA")
        self.pos_to_idx = {g: i for i, g in enumerate(cds_pos)}
        self.splice_sites = splice_sites
        self.prot_len = len(expected_seq)

    def map_allele(self, pos, ref, alt):
        pos = int(pos)
        ref = str(ref).upper()
        alt = str(alt).upper()
        span_positions = list(range(pos, pos + len(ref)))
        cds_hits = [self.pos_to_idx[p] for p in span_positions if p in self.pos_to_idx]
        is_splice = any(p in self.splice_sites for p in span_positions)
        if not cds_hits:
            if is_splice:
                return {"in_canonical_coding": True, "consequence": "canonical_splice", "resi": None, "ref_aa": None, "alt_aa": None, "hgvsp": None}
            return {"in_canonical_coding": False, "consequence": "non_coding_or_alt_transcript", "resi": None, "ref_aa": None, "alt_aa": None, "hgvsp": None}

        if len(ref) == 1 and len(alt) == 1 and set(ref + alt) <= set("ACGT"):
            idx = cds_hits[0]
            if self.cds_seq[idx] != ref:
                raise SystemExit(f"STOP: {self.iso} pos {pos} expected ref {self.cds_seq[idx]}, got {ref}")
            c_idx = idx // 3
            b_off = idx % 3
            wt_codon = self.cds_seq[3 * c_idx:3 * c_idx + 3]
            mut_codon = wt_codon[:b_off] + alt + wt_codon[b_off + 1:]
            ref_aa = CODON_TABLE[wt_codon]
            alt_aa = CODON_TABLE[mut_codon]
            resi = c_idx + 1
            if resi == self.prot_len + 1:
                cons = "stop_retained" if alt_aa == "*" else "stop_lost"
                hgvsp = f"p.Ter{resi}=" if alt_aa == "*" else f"p.Ter{resi}{AA3[alt_aa]}ext"
                return {"in_canonical_coding": True, "consequence": cons, "resi": self.prot_len, "ref_aa": ref_aa, "alt_aa": alt_aa, "hgvsp": hgvsp}
            if alt_aa == "*":
                return {"in_canonical_coding": True, "consequence": "stop_gained", "resi": resi, "ref_aa": ref_aa, "alt_aa": "*", "hgvsp": f"p.{AA3[ref_aa]}{resi}Ter"}
            if resi == 1 and alt_aa != "M":
                return {"in_canonical_coding": True, "consequence": "start_lost", "resi": 1, "ref_aa": ref_aa, "alt_aa": alt_aa, "hgvsp": f"p.Met1?"}
            if alt_aa == ref_aa:
                return {"in_canonical_coding": True, "consequence": "synonymous", "resi": resi, "ref_aa": ref_aa, "alt_aa": alt_aa, "hgvsp": f"p.{AA3[ref_aa]}{resi}="}
            return {"in_canonical_coding": True, "consequence": "missense", "resi": resi, "ref_aa": ref_aa, "alt_aa": alt_aa, "hgvsp": f"p.{AA3[ref_aa]}{resi}{AA3[alt_aa]}"}

        first_resi = min(cds_hits[0] // 3 + 1, self.prot_len)
        ref_aa = CODON_TABLE[self.cds_seq[3 * (first_resi - 1):3 * first_resi]]
        if abs(len(alt) - len(ref)) % 3 != 0:
            return {"in_canonical_coding": True, "consequence": "frameshift", "resi": first_resi, "ref_aa": ref_aa, "alt_aa": "fs", "hgvsp": f"p.{AA3[ref_aa]}{first_resi}fs"}
        return {"in_canonical_coding": True, "consequence": "inframe_indel", "resi": first_resi, "ref_aa": ref_aa, "alt_aa": "indel", "hgvsp": f"p.{AA3[ref_aa]}{first_resi}delins"}


def normalize_clinsig(raw_str):
    s = raw_str.lower().replace("_", " ").strip()
    parts = [p.strip() for p in re.split(r"[,;/|]", s) if p.strip()]
    has_path = any("pathogenic" in p and "conflicting" not in p for p in parts)
    has_ben = any("benign" in p for p in parts)
    has_vus = any("uncertain" in p for p in parts)
    has_conf = any("conflicting" in p for p in parts)
    if has_path and not has_ben:
        return "Pathogenic or Likely pathogenic"
    if has_conf or (has_vus and has_ben):
        return "Conflicting or VUS"
    if has_vus:
        return "Uncertain significance"
    if has_ben:
        return "Benign or Likely benign"
    return raw_str.strip() or "Other"


def classify_charge(iso, resi, ref_aa, alt_aa, ph_low, ph_high, wt_pka_map, disulf_set):
    qf_ref, qf_alt = formal_q(ref_aa), formal_q(alt_aa)
    dq_f = qf_alt - qf_ref
    is_ss = resi in disulf_set
    wt_pka = wt_pka_map.get((iso, resi))
    q725_ref = single_res_hh(ref_aa, ph_high, pka_override=wt_pka, is_disulfide=is_ss)
    q725_alt = single_res_hh(alt_aa, ph_high, pka_override=None, is_disulfide=False)
    q55_ref = single_res_hh(ref_aa, ph_low, pka_override=wt_pka, is_disulfide=is_ss)
    q55_alt = single_res_hh(alt_aa, ph_low, pka_override=None, is_disulfide=False)
    if abs(dq_f) == 2:
        cls = "charge_reversing"
    elif dq_f > 0:
        cls = "charge_gaining (+1)"
    elif dq_f < 0:
        cls = "charge_losing (-1)"
    elif ref_aa == "H" or alt_aa == "H":
        cls = "histidine_pH_switch"
    else:
        cls = "charge_preserving (0)"

    if is_ss and ref_aa == "C" and alt_aa != "C":
        cys_alert = "luminal_disulfide_cys_lost"
    elif alt_aa == "C" and ref_aa != "C":
        cys_alert = "unpaired_cys_gained"
    elif ref_aa == "C" and alt_aa != "C":
        cys_alert = "free_cys_lost"
    else:
        cys_alert = "none"

    return {
        "delta_q_formal": int(dq_f),
        "delta_q_pH7.25": round(q725_alt - q725_ref, 3),
        "delta_q_pH5.5": round(q55_alt - q55_ref, 3),
        "charge_change_class": cls,
        "cys_alert": cys_alert,
    }


def main():
    spec = json.load(open(os.path.join(INP, "build_spec.json")))
    pk_ref = pd.read_csv(os.path.join(INP, "syngr_propka_2024_models.csv"))
    prof_df = pd.read_csv(os.path.join(OUT, "ortholog_position_profiles.csv"))
    ph_low, ph_high = float(spec["design"]["ph_low"]), float(spec["design"]["ph_high"])
    part_map, sub_map, z_map, wt_pka_map = build_part_and_z_maps(spec, pk_ref)

    orth_cons_map = {}
    for r in prof_df.itertuples():
        for iso in ISO_ORDER:
            rv = getattr(r, f"{iso}_resi")
            cv = getattr(r, f"{iso}_conservation")
            if pd.notna(rv) and pd.notna(cv):
                orth_cons_map[(iso, int(rv))] = float(cv)

    mappers = {iso: CanonicalMapper(iso, spec["isoforms"][iso]["full_seq"]) for iso in ISO_ORDER}


    gnomad_af_lookup = {}
    gnomad_coding_rows = []
    gnomad_constraint = {}
    non_canonical_missense_excluded = {}

    for iso in ISO_ORDER:
        mp = mappers[iso]
        disulf_set = set(spec["isoforms"][iso]["disulfides"][0])
        c_json = json.load(open(os.path.join(FETCH_DIR, f"{iso}_gnomad_constraint.json")))
        gc = c_json.get("data", {}).get("gene", {}).get("gnomad_constraint") or {}
        gnomad_constraint[iso] = {
            "pli": round(float(gc["pli"]), 6) if gc.get("pli") is not None else None,
            "oe_lof": round(float(gc["oe_lof"]), 4) if gc.get("oe_lof") is not None else None,
            "loeuf": round(float(gc["oe_lof_upper"]), 4) if gc.get("oe_lof_upper") is not None else None,
            "oe_mis": round(float(gc["oe_mis"]), 4) if gc.get("oe_mis") is not None else None,
            "oe_mis_lower": round(float(gc["oe_mis_lower"]), 4) if gc.get("oe_mis_lower") is not None else None,
            "oe_mis_upper": round(float(gc["oe_mis_upper"]), 4) if gc.get("oe_mis_upper") is not None else None,
        }

        v_json = json.load(open(os.path.join(FETCH_DIR, f"{iso}_gnomad_variants.json")))
        v_list = v_json.get("data", {}).get("gene", {}).get("variants", [])
        n_noncanon_mis = 0
        for v in v_list:
            vid = v["variant_id"]
            chrom, pos_s, ref, alt = vid.split("-")
            pos = int(pos_s)
            ex = v.get("exome") or {}
            ge = v.get("genome") or {}
            ac = int(ex.get("ac") or 0) + int(ge.get("ac") or 0)
            an = int(ex.get("an") or 0) + int(ge.get("an") or 0)
            hom = int(ex.get("homozygote_count") or 0) + int(ge.get("homozygote_count") or 0)
            if ac <= 0 or an <= 0:
                continue
            af = ac / float(an)
            gnomad_af_lookup[(iso, chrom, pos, ref, alt)] = (ac, an, af, hom)

            mapped = mp.map_allele(pos, ref, alt)
            if not mapped["in_canonical_coding"]:
                if v.get("consequence") == "missense_variant":
                    n_noncanon_mis += 1
                continue

            resi = mapped["resi"]
            row = {
                "iso": iso,
                "mane_enst": mp.enst_full,
                "variant_id": vid,
                "genomic_hg38": f"chr{chrom}:{pos}:{ref}>{alt}",
                "rsid": ",".join(v.get("rsids") or []),
                "consequence": mapped["consequence"],
                "resi": resi,
                "ref_aa": mapped["ref_aa"],
                "alt_aa": mapped["alt_aa"],
                "hgvsp": mapped["hgvsp"],
                "part": part_map[iso].get(resi, "") if resi else "",
                "subregion": sub_map[iso].get(resi, "") if resi else "",
                "z_ca_A": z_map[iso].get(resi, np.nan) if resi else np.nan,
                "ortholog_conservation": orth_cons_map.get((iso, resi), np.nan) if resi else np.nan,
                "ac_total": ac,
                "an_total": an,
                "af_total": af,
                "homozygote_count": hom,
            }
            if mapped["consequence"] == "missense":
                row.update(classify_charge(iso, resi, mapped["ref_aa"], mapped["alt_aa"], ph_low, ph_high, wt_pka_map, disulf_set))
            else:
                row.update({"delta_q_formal": np.nan, "delta_q_pH7.25": np.nan, "delta_q_pH5.5": np.nan, "charge_change_class": "", "cys_alert": "none"})
            gnomad_coding_rows.append(row)
        non_canonical_missense_excluded[iso] = n_noncanon_mis

    gnomad_df = pd.DataFrame(gnomad_coding_rows)
    gnomad_df.to_csv(os.path.join(OUT, "gnomad_canonical_coding_by_side_and_charge.csv"), index=False)


    vep_path = os.path.join(FETCH_DIR, "ensembl_clinvar_vep.json")
    if not os.path.isfile(vep_path):
        raise SystemExit(f"STOP: missing {vep_path}")
    vep_list = json.load(open(vep_path))
    vep_by_id = {rec.get("id"): rec for rec in vep_list if rec.get("id")}

    clinvar_records = {}


    cv_xlsx = pd.read_excel(os.path.join(VAR_DIR, "Clinvar-SYNGR.xlsx"), sheet_name=None)
    local_xlsx_verified = 0
    for iso in ("SYNGR1", "SYNGR3"):
        mp = mappers[iso]
        for r in cv_xlsx[iso].itertuples():
            spdi = str(getattr(r, "Canonical_SPDI", "") if hasattr(r, "Canonical_SPDI") else r._13)

        for _, r in cv_xlsx[iso].iterrows():
            spdi = str(r.get("Canonical SPDI") or "")
            m_spdi = re.match(r"^NC_0+(\d+)\.\d+:(\d+):([ACGT]*):([ACGT]*)$", spdi)
            if not m_spdi:
                continue
            chrom = str(int(m_spdi.group(1)))
            pos0 = int(m_spdi.group(2))
            ref = m_spdi.group(3)
            alt = m_spdi.group(4)
            if not ref or not alt:
                continue
            pos1 = pos0 + 1
            mapped = mp.map_allele(pos1, ref, alt)

            nm_name = str(r.get("Name") or "")
            m_p = re.search(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)", nm_name)
            if m_p and mapped["consequence"] == "missense" and ("NM_004711" in nm_name or "NM_004209" in nm_name):
                exp_ref = AA3_REV[m_p.group(1).lower()]
                exp_pos = int(m_p.group(2))
                exp_alt = AA3_REV[m_p.group(3).lower()]
                if (mapped["resi"], mapped["ref_aa"], mapped["alt_aa"]) != (exp_pos, exp_ref, exp_alt):
                    raise SystemExit(f"STOP: ClinVar mapper mismatch on {nm_name}: got {mapped}")
                local_xlsx_verified += 1

            key = (iso, chrom, pos1, ref, alt)
            clinvar_records[key] = {
                "iso": iso,
                "chrom": chrom,
                "pos": pos1,
                "ref": ref,
                "alt": alt,
                "rsid": f"rs{int(r['dbSNP ID'])}" if pd.notna(r.get("dbSNP ID")) and str(r.get("dbSNP ID")).isdigit() else "",
                "clinvar_accession": str(r.get("Accession") or ""),
                "clinvar_variation_id": str(r.get("VariationID") or ""),
                "condition": str(r.get("Condition(s)") or ""),
                "clinical_significance_raw": str(r.get("Germline classification") or ""),
                "review_status": str(r.get("Germline review status") or ""),
                "source_tag": "ClinVar_xlsx",
            }


    for iso in ("SYNGR1", "SYNGR3"):
        mp = mappers[iso]
        csv_p = os.path.join(VAR_DIR, f"{iso}-all.csv")
        df_all = pd.read_csv(csv_p, low_memory=False)
        df_cv = df_all[(df_all["Transcript"] == mp.enst_full) & df_all["ClinVar Clinical Significance"].notna()]
        for _, r in df_cv.iterrows():
            chrom = str(r["Chromosome"]).replace("chr", "")
            pos1 = int(r["Position"])
            ref = str(r["Reference"]).upper()
            alt = str(r["Alternate"]).upper()
            key = (iso, chrom, pos1, ref, alt)
            vid_cv = str(int(r["ClinVar Variation ID"])) if pd.notna(r["ClinVar Variation ID"]) and str(r["ClinVar Variation ID"]).replace(".0", "").isdigit() else str(r.get("ClinVar Variation ID") or "")
            if key not in clinvar_records:
                clinvar_records[key] = {
                    "iso": iso, "chrom": chrom, "pos": pos1, "ref": ref, "alt": alt,
                    "rsid": str(r["rsIDs"]) if pd.notna(r.get("rsIDs")) else "",
                    "clinvar_accession": "",
                    "clinvar_variation_id": vid_cv,
                    "condition": "",
                    "clinical_significance_raw": str(r["ClinVar Clinical Significance"]),
                    "review_status": "",
                    "source_tag": "gnomAD_ClinVar",
                }
            else:
                if not clinvar_records[key]["rsid"] and pd.notna(r.get("rsIDs")):
                    clinvar_records[key]["rsid"] = str(r["rsIDs"])
                clinvar_records[key]["source_tag"] += "+gnomAD_ClinVar"


    vep_scores_by_key = {}
    for iso in ISO_ORDER:
        mp = mappers[iso]
        ev_list = json.load(open(os.path.join(FETCH_DIR, f"{iso}_ensembl_variation.json")))
        for ev in ev_list:
            if not ev.get("clinical_significance"):
                continue
            vid = ev.get("id", "")
            chrom = str(ev["seq_region_name"])
            pos1 = int(ev["start"])
            alleles = ev.get("alleles") or []
            if len(alleles) < 2:
                continue
            ref = str(alleles[0]).upper()
            alts_all = [str(a).upper() for a in alleles[1:] if str(a).upper() != ref and "-" not in str(a)]


            vrec = vep_by_id.get(vid)
            allele_sigs = {}
            if vrec:
                for cv in vrec.get("colocated_variants") or []:
                    csa = cv.get("clin_sig_allele")
                    if csa:
                        for token in str(csa).split(";"):
                            if ":" in token:
                                al_c, sig_c = token.split(":", 1)
                                al_c = al_c.strip().upper()
                                if al_c in alts_all:
                                    allele_sigs.setdefault(al_c, []).append(sig_c.replace("_", " "))
                for tc in vrec.get("transcript_consequences") or []:
                    if tc.get("transcript_id") == mp.enst_base:
                        al_tc = str(tc.get("variant_allele") or "").upper()
                        am_obj = tc.get("alphamissense") or {}
                        vep_scores_by_key[(iso, chrom, pos1, ref, al_tc)] = {
                            "polyphen_score": tc.get("polyphen_score"),
                            "polyphen_prediction": tc.get("polyphen_prediction"),
                            "sift_score": tc.get("sift_score"),
                            "sift_prediction": tc.get("sift_prediction"),
                            "alphamissense_score": am_obj.get("am_pathogenicity") if isinstance(am_obj, dict) else tc.get("am_pathogenicity"),
                            "alphamissense_class": am_obj.get("am_class") if isinstance(am_obj, dict) else tc.get("am_class"),
                            "phylop_conservation": tc.get("conservation"),
                        }

            if not allele_sigs:

                chosen_alts = alts_all[:1] if len(alts_all) == 1 else alts_all
                default_sig = ", ".join(ev.get("clinical_significance") or [])
                allele_sigs = {a: [default_sig] for a in chosen_alts}

            for alt, sig_list in allele_sigs.items():
                if not set(ref + alt) <= set("ACGT"):
                    continue
                key = (iso, chrom, pos1, ref, alt)
                sig_joined = ", ".join(sorted(set(sig_list)))
                if key not in clinvar_records:
                    clinvar_records[key] = {
                        "iso": iso, "chrom": chrom, "pos": pos1, "ref": ref, "alt": alt,
                        "rsid": vid, "clinvar_accession": "", "clinvar_variation_id": "",
                        "condition": "", "clinical_significance_raw": sig_joined,
                        "review_status": "", "source_tag": "Ensembl_ClinVar",
                    }
                else:
                    if not clinvar_records[key]["rsid"]:
                        clinvar_records[key]["rsid"] = vid
                    clinvar_records[key]["source_tag"] += "+Ensembl_ClinVar"


    clinvar_rows = []
    clinvar_noncoding_count = {iso: 0 for iso in ISO_ORDER}
    for key in sorted(clinvar_records.keys(), key=lambda k: (ISO_ORDER.index(k[0]), k[2], k[4])):
        rec = clinvar_records[key]
        iso, chrom, pos1, ref, alt = key
        mp = mappers[iso]
        disulf_set = set(spec["isoforms"][iso]["disulfides"][0])
        mapped = mp.map_allele(pos1, ref, alt)
        if not mapped["in_canonical_coding"]:
            clinvar_noncoding_count[iso] += 1
            continue
        resi = mapped["resi"]
        gn = gnomad_af_lookup.get(key)
        vsc = vep_scores_by_key.get(key, {})
        row = {
            "iso": iso,
            "mane_enst": mp.enst_full,
            "genomic_hg38": f"chr{chrom}:{pos1}:{ref}>{alt}",
            "chrom": chrom,
            "pos": pos1,
            "ref": ref,
            "alt": alt,
            "rsid": rec["rsid"],
            "clinvar_accession": rec["clinvar_accession"],
            "clinvar_variation_id": rec["clinvar_variation_id"],
            "clinical_significance": normalize_clinsig(rec["clinical_significance_raw"]),
            "clinical_significance_raw": rec["clinical_significance_raw"],
            "review_status": rec["review_status"],
            "condition": rec["condition"],
            "consequence": mapped["consequence"],
            "resi": resi,
            "ref_aa": mapped["ref_aa"],
            "alt_aa": mapped["alt_aa"],
            "hgvsp": mapped["hgvsp"],
            "part": part_map[iso].get(resi, "") if resi else "",
            "subregion": sub_map[iso].get(resi, "") if resi else "",
            "z_ca_A": z_map[iso].get(resi, np.nan) if resi else np.nan,
            "ortholog_conservation": orth_cons_map.get((iso, resi), np.nan) if resi else np.nan,
            "gnomad_ac": gn[0] if gn else 0,
            "gnomad_af": gn[2] if gn else 0.0,
            "polyphen_score": vsc.get("polyphen_score"),
            "polyphen_prediction": vsc.get("polyphen_prediction"),
            "sift_score": vsc.get("sift_score"),
            "sift_prediction": vsc.get("sift_prediction"),
            "alphamissense_score": vsc.get("alphamissense_score"),
            "alphamissense_class": vsc.get("alphamissense_class"),
            "phylop_conservation": vsc.get("phylop_conservation"),
            "source_tag": rec["source_tag"],
        }
        if mapped["consequence"] == "missense":
            row.update(classify_charge(iso, resi, mapped["ref_aa"], mapped["alt_aa"], ph_low, ph_high, wt_pka_map, disulf_set))
        else:
            row.update({"delta_q_formal": np.nan, "delta_q_pH7.25": np.nan, "delta_q_pH5.5": np.nan, "charge_change_class": "", "cys_alert": "none"})
        clinvar_rows.append(row)

    cv_df = pd.DataFrame(clinvar_rows)
    cv_df.to_csv(os.path.join(OUT, "clinvar_variants_by_side_and_charge.csv"), index=False)


    parts_order = ("luminal face", "cytosolic face", "cytosolic C-terminal tail")
    sub_order = ("luminal extramembrane", "membrane core", "cytosolic extramembrane", "cytosolic C-terminal tail")

    cv_sum_rows = []
    for iso in list(ISO_ORDER) + ["ALL_SYNGR1_4"]:
        sub_cv = cv_df if iso == "ALL_SYNGR1_4" else cv_df[cv_df.iso == iso]
        mis_cv = sub_cv[sub_cv.consequence == "missense"]
        for p_name in list(parts_order) + ["whole protein"]:
            df_p = mis_cv if p_name == "whole protein" else mis_cv[mis_cv.part == p_name]
            n_res = (
                sum(spec["isoforms"][i]["length"] for i in ISO_ORDER) if (iso == "ALL_SYNGR1_4" and p_name == "whole protein")
                else spec["isoforms"][iso]["length"] if p_name == "whole protein"
                else sum(sum(1 for v in part_map[i].values() if v == p_name) for i in ISO_ORDER) if iso == "ALL_SYNGR1_4"
                else sum(1 for v in part_map[iso].values() if v == p_name)
            )
            cv_sum_rows.append({
                "iso": iso,
                "part": p_name,
                "n_residues": int(n_res),
                "clinvar_coding_total": int(len(sub_cv if p_name == "whole protein" else sub_cv[sub_cv.part == p_name])),
                "clinvar_missense": int(len(df_p)),
                "pathogenic_or_likely_pathogenic": int((df_p.clinical_significance == "Pathogenic or Likely pathogenic").sum()),
                "vus_or_conflicting": int(df_p.clinical_significance.isin(["Uncertain significance", "Conflicting or VUS"]).sum()),
                "benign_or_likely_benign": int((df_p.clinical_significance == "Benign or Likely benign").sum()),
                "charge_changing_formal": int((df_p.delta_q_formal.abs() >= 1).sum()),
                "charge_gaining_pos1": int((df_p.delta_q_formal == 1).sum()),
                "charge_losing_neg1": int((df_p.delta_q_formal == -1).sum()),
                "charge_reversing_abs2": int((df_p.delta_q_formal.abs() == 2).sum()),
                "histidine_pH_switch": int((df_p.charge_change_class == "histidine_pH_switch").sum()),
                "charge_preserving": int((df_p.charge_change_class == "charge_preserving (0)").sum()),
                "cys_alerts": int((df_p.cys_alert != "none").sum()),
                "alphamissense_likely_pathogenic": int((df_p.alphamissense_class == "likely_pathogenic").sum()),
            })
    cv_sum_df = pd.DataFrame(cv_sum_rows)
    cv_sum_df.to_csv(os.path.join(OUT, "clinvar_side_charge_summary.csv"), index=False)


    TRANSITIONS = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}
    codon_opp = {}
    for iso in ISO_ORDER:
        cds = mappers[iso].cds_seq
        L = spec["isoforms"][iso]["length"]
        for r in range(1, L + 1):
            wt_c = cds[3 * (r - 1):3 * r]
            wt_aa = CODON_TABLE[wt_c]
            mu, cu, mt, ct = 0.0, 0.0, 0.0, 0.0
            for b_i in range(3):
                wt_b = wt_c[b_i]
                for alt_b in "ACGT":
                    if alt_b == wt_b:
                        continue
                    alt_aa = CODON_TABLE[wt_c[:b_i] + alt_b + wt_c[b_i + 1:]]
                    if alt_aa == "*" or alt_aa == wt_aa or (r == 1 and alt_aa != "M"):
                        continue
                    w = 2.0 if (wt_b, alt_b) in TRANSITIONS else 1.0
                    is_chg = 1.0 if abs(formal_q(alt_aa) - formal_q(wt_aa)) >= 1 else 0.0
                    mu += 1.0
                    cu += is_chg
                    mt += w
                    ct += w * is_chg
            codon_opp[(iso, r)] = (mu, cu, mt, ct)

    def expected_chg_rates(iso_scope, reg_scheme, reg_name):
        isos = ISO_ORDER if iso_scope == "ALL_SYNGR1_4" else (iso_scope,)
        mu_s, cu_s, mt_s, ct_s = 0.0, 0.0, 0.0, 0.0
        for i_s in isos:
            for r_s in range(1, spec["isoforms"][i_s]["length"] + 1):
                if reg_scheme == "part_3way" and part_map[i_s][r_s] != reg_name:
                    continue
                if reg_scheme == "subregion_4way" and sub_map[i_s][r_s] != reg_name:
                    continue
                mu, cu, mt, ct = codon_opp[(i_s, r_s)]
                mu_s += mu; cu_s += cu; mt_s += mt; ct_s += ct
        return (100.0 * cu_s / mu_s if mu_s else np.nan, 100.0 * ct_s / mt_s if mt_s else np.nan)

    gn_sum_rows = []
    scheme_specs = (
        [("subregion_4way", sr) for sr in sub_order]
        + [("part_3way", pr) for pr in parts_order]
        + [("whole", "whole protein")]
    )
    for iso in list(ISO_ORDER) + ["ALL_SYNGR1_4"]:
        sub_gn = gnomad_df if iso == "ALL_SYNGR1_4" else gnomad_df[gnomad_df.iso == iso]
        mis_gn = sub_gn[sub_gn.consequence == "missense"]
        plof_gn = sub_gn[sub_gn.consequence.isin(["stop_gained", "frameshift", "canonical_splice", "start_lost"])]
        for scheme, sr_name in scheme_specs:
            if scheme == "whole":
                df_g = mis_gn
                df_lof = plof_gn
                n_res = sum(spec["isoforms"][i]["length"] for i in ISO_ORDER) if iso == "ALL_SYNGR1_4" else spec["isoforms"][iso]["length"]
            elif scheme == "part_3way":
                df_g = mis_gn[mis_gn.part == sr_name]
                df_lof = plof_gn[plof_gn.part == sr_name]
                n_res = sum(sum(1 for v in part_map[i].values() if v == sr_name) for i in ISO_ORDER) if iso == "ALL_SYNGR1_4" else sum(1 for v in part_map[iso].values() if v == sr_name)
            else:
                df_g = mis_gn[mis_gn.subregion == sr_name]
                df_lof = plof_gn[plof_gn.subregion == sr_name]
                n_res = sum(sum(1 for v in sub_map[i].values() if v == sr_name) for i in ISO_ORDER) if iso == "ALL_SYNGR1_4" else sum(1 for v in sub_map[iso].values() if v == sr_name)
            n_mis = len(df_g)
            n_chg = int((df_g.delta_q_formal.abs() >= 1).sum()) if n_mis else 0
            obs_pct = 100.0 * n_chg / float(n_mis) if n_mis else np.nan
            exp_u_pct, exp_tv_pct = expected_chg_rates(iso, scheme, sr_name)
            binom_p = float(stats.binomtest(n_chg, n_mis, p=exp_tv_pct / 100.0).pvalue) if (n_mis > 0 and not math.isnan(exp_tv_pct)) else np.nan
            gn_sum_rows.append({
                "iso": iso,
                "scheme": scheme,
                "region": sr_name,
                "n_residues": int(n_res),
                "gnomad_missense_variants": int(n_mis),
                "missense_per_residue": round(n_mis / float(n_res), 3) if n_res else np.nan,
                "gnomad_plof_variants": int(len(df_lof)),
                "sum_allele_count": int(df_g.ac_total.sum()) if n_mis else 0,
                "singleton_pct": round(100.0 * float((df_g.ac_total == 1).mean()), 2) if n_mis else np.nan,
                "charge_changing_missense": n_chg,
                "charge_changing_pct": round(obs_pct, 2) if n_mis else np.nan,
                "expected_chg_pct_codon_uniform": round(exp_u_pct, 2),
                "expected_chg_pct_codon_titv2": round(exp_tv_pct, 2),
                "obs_over_exp_chg_titv2": round(obs_pct / exp_tv_pct, 3) if (n_mis and exp_tv_pct > 0) else np.nan,
                "binom_p_vs_codon_titv2": binom_p,
                "cys_alert_missense": int((df_g.cys_alert != "none").sum()) if n_mis else 0,
            })
    gn_sum_df = pd.DataFrame(gn_sum_rows)
    gn_sum_df.to_csv(os.path.join(OUT, "gnomad_side_charge_summary.csv"), index=False)


    all_mis_gn = gnomad_df[gnomad_df.consequence == "missense"]
    core_mis = all_mis_gn[all_mis_gn.subregion == "membrane core"]
    noncore_mis = all_mis_gn[all_mis_gn.subregion != "membrane core"]
    tab_chg = [
        [int((core_mis.delta_q_formal.abs() >= 1).sum()), int((core_mis.delta_q_formal.abs() == 0).sum())],
        [int((noncore_mis.delta_q_formal.abs() >= 1).sum()), int((noncore_mis.delta_q_formal.abs() == 0).sum())],
    ]
    fisher_or, fisher_p = stats.fisher_exact(tab_chg)

    receipt = {
        "local_clinvar_xlsx_snvs_verified_exact": local_xlsx_verified,
        "non_canonical_gnomad_missense_excluded": non_canonical_missense_excluded,
        "clinvar_noncoding_excluded": clinvar_noncoding_count,
        "gnomad_v4_gene_constraint": gnomad_constraint,
        "clinvar_total_canonical_coding": int(len(cv_df)),
        "clinvar_total_missense": int((cv_df.consequence == "missense").sum()),
        "clinvar_pathogenic_count": int((cv_df.clinical_significance == "Pathogenic or Likely pathogenic").sum()),
        "gnomad_total_canonical_coding": int(len(gnomad_df)),
        "gnomad_total_canonical_missense": int(len(all_mis_gn)),
        "gnomad_charge_changing_membrane_core_vs_extramembrane_fisher": {
            "core_charge_changing": tab_chg[0][0],
            "core_charge_neutral": tab_chg[0][1],
            "core_charge_changing_pct": round(100.0 * tab_chg[0][0] / max(1, sum(tab_chg[0])), 2),
            "extramembrane_charge_changing": tab_chg[1][0],
            "extramembrane_charge_neutral": tab_chg[1][1],
            "extramembrane_charge_changing_pct": round(100.0 * tab_chg[1][0] / max(1, sum(tab_chg[1])), 2),
            "odds_ratio": round(float(fisher_or), 4),
            "fisher_two_sided_p": float(fisher_p),
        },
    }
    json.dump(receipt, open(os.path.join(OUT, "variants_analysis_receipt.json"), "w"), indent=2)
    print("ClinVar summary:\n", cv_sum_df[cv_sum_df.part != "whole protein"].to_string(index=False))
    print("\nClinVar whole-protein:\n", cv_sum_df[cv_sum_df.part == "whole protein"].to_string(index=False))
    print("\ngnomAD 4-way subregion summary (ALL_SYNGR1_4):\n", gn_sum_df[(gn_sum_df.iso == "ALL_SYNGR1_4") & (gn_sum_df.scheme == "subregion_4way")].to_string(index=False))
    print("\nVariants receipt:\n", json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
