import json
import os

SEED = 20261218
ISOFORMS = ("SYNGR1", "SYNGR2", "SYNGR3", "SYNGR4")
MISSING_ISOFORMS = ("SYNGR2", "SYNGR4")
AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")
THREE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRUCT = os.path.join(ROOT, "structures")
OUT_ALL = os.path.join(STRUCT, "syngr_4_isoforms_af3_server.json")
OUT_MISSING = os.path.join(STRUCT, "syngr2_syngr4_af3_server.json")


def read_single_fasta(path):
    lines = [l.strip() for l in open(path) if l.strip()]
    if not lines or not lines[0].startswith(">"):
        raise SystemExit("invalid FASTA header in %s" % path)
    if any(l.startswith(">") for l in lines[1:]):
        raise SystemExit("multiple records in %s" % path)
    seq = "".join(lines[1:]).upper()
    bad = sorted(set(seq) - AMINO_ACIDS)
    if not seq or bad:
        raise SystemExit("non-standard residues %s in %s" % (bad, path))
    return seq


def pdb_ca_sequence(path):
    by_resi = {}
    for l in open(path):
        if l.startswith("ATOM") and l[12:16].strip() == "CA":
            by_resi[int(l[22:26])] = THREE[l[17:20].strip()]
    return "".join(by_resi[k] for k in sorted(by_resi))


seqs = {}
for iso in ISOFORMS:
    fasta_path = os.path.join(STRUCT, "%s.fasta" % iso)
    if not os.path.isfile(fasta_path):
        raise SystemExit("missing %s" % fasta_path)
    seqs[iso] = read_single_fasta(fasta_path)
    pdb_path = os.path.join(STRUCT, "AF3_%s.pdb" % iso)
    if os.path.isfile(pdb_path):
        pdb_seq = pdb_ca_sequence(pdb_path)
        if pdb_seq != seqs[iso]:
            raise SystemExit("%s sequence differs from %s" % (pdb_path, fasta_path))


def server_job(iso):
    return {
        "name": iso,
        "modelSeeds": [SEED],
        "sequences": [
            {
                "proteinChain": {
                    "sequence": seqs[iso],
                    "count": 1,
                }
            }
        ],
        "dialect": "alphafoldserver",
        "version": 1,
    }


def write_checked(path, subset):
    if any(ch in os.path.basename(path) for ch in (",", ":")):
        raise SystemExit("comma or colon in filename %s" % path)
    payload = [server_job(iso) for iso in subset]
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=1)
        fh.write("\n")
    reloaded = json.load(open(path))
    if len(reloaded) != len(subset):
        raise SystemExit("job count mismatch after reload of %s" % path)
    for item, iso in zip(reloaded, subset):
        if item["name"] != iso or item["sequences"][0]["proteinChain"]["sequence"] != seqs[iso]:
            raise SystemExit("sequence mismatch after reload of %s" % path)
    print("wrote %s (%d jobs, seed %d)" % (path, len(subset), SEED))


write_checked(OUT_ALL, ISOFORMS)
write_checked(OUT_MISSING, MISSING_ISOFORMS)
