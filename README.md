# Membrane-Side Electrostatics of Human Synaptogyrins Links Cytosolic Lipid Chelation and Luminal Protonation to Synaptic Vesicle Regulation

**Taner Karagöl**<sup>1,2,\*,‡</sup>, **Alper Karagöl**<sup>1,3,\*,‡</sup>

<sup>1</sup> Istanbul University Istanbul Medical Faculty, Istanbul, Turkey  
<sup>2</sup> Present Address: McGovern Institute for Brain Research, Massachusetts Institute of Technology, Cambridge, MA 02139, USA  
<sup>3</sup> Present Address: Department of Mechanical Engineering, Massachusetts Institute of Technology, Cambridge, MA 02139, USA  
<sup>\*</sup> These authors contributed equally.  
<sup>‡</sup> To whom correspondence should be addressed.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Abstract

Human synaptogyrins (SYNGR1-SYNGR4) regulate synaptic-vesicle size, monoamine transporter coupling, pathogenic Tau clustering and microvesicle sorting on one four-helix fold. Whole-protein isoelectric points (4.27-9.12) sum compartments that never share one pH, because vesicle acidification drops luminal pH from 7.25 to 5.5 while cytoplasm stays near pH 7.25. We partitioned PPM 2.0-oriented AlphaFold 3 models (0.33-0.51 Å transmembrane Cα deviation) across the bilayer midplane and tail boundary to titrate 184 groups with PROPKA 3.5.1 and map screened Debye-Hückel potentials. Neuronal SYNGR1 and SYNGR3 exclude luminal groups titrating across pH 5.5-7.25 (0 of 26 sites) and diverge by +4.99 e on their cytosolic belt (+7.01 e and +19.95 mV versus +2.02 e and +6.29 mV) above -6.00 e and -8.00 e tails. Non-neuronal SYNGR2 (His52 pKa 6.60) and SYNGR4 (His56 pKa 6.58 and His130 pKa 7.11) invert luminal charge and potential from negative at pH 7.25 to positive at pH 5.5. In 6 × 100 ns 266-lipid (45.1 mol% cholesterol) vesicle simulations normalized per contacting lipid, 28.95-36.51 ns survival times left gross anionic contacts indistinguishable (p = 0.68) while SYNGR3 strengthened cytosolic phosphatidylserine chelation via bidentate arginine clamps (3.25 ± 0.45 versus 0.09 ± 0.16 hydrogen bonds/frame, p = 0.0034). Null-calibrated analyses across 432 vertebrate orthologs, 126 ClinVar and 1,330 gnomAD v4 variants confirmed compensatory face-charge stabilization and burial-dependent transmembrane pathogenicity (0.53 versus 0.25, p = 0.0061). Separating constant-pH cytosolic lipid chelation from luminal histidine switching guides mutagenesis of Tau and transporter complexes, variant prioritization across vesicle disorders and pH-selective membrane protein design.

## Keywords

Synaptogyrins, Synaptic vesicle regulation, Phosphatidylserine chelation, Luminal histidine titration, Molecular dynamics simulations, Neurological coding variants

## Repository layout

```
synaptogyrin-membrane-electrostatics/
├── README.md
├── LICENSE
├── Supplementary_Information.pdf
├── Supplementary_Tables.xlsx
├── codes/
│   ├── md_design_checks.py                        PROPKA 3.5.1 audit, transmembrane spans, build_spec.json
│   ├── prepare_af3_syngr2_syngr4.py               SYNGR2 and SYNGR4 coordinate conversion and PPM 2.0 orientation
│   ├── make_af3_jobs.py                           four-paralog AlphaFold Server job specification
│   ├── face_charge.py                             compartment titration curves across pH 4.00 to 8.00
│   ├── electrostatic_sensitivity_and_potential.py Shrake-Rupley rSASA, Debye-Hückel potential, cutoff sweeps
│   ├── md_residue_chelation.py                    per-residue lipid coordination, SOPS moieties, C-alpha RMSF
│   ├── ortholog_side_charge.py                    vertebrate 1:1 ortholog side charges and permutation null
│   ├── variants_side_charge.py                    canonical ClinVar and gnomAD v4 compartment and codon nulls
│   ├── render_pymol_panels.py                     PyMOL 3.1 structural panel renders
│   ├── build_structural_figures.py                Figures 1 to 6 and Supplementary Figures S1 to S5
│   ├── requirements.txt                           Python package dependencies
│   └── colab/
│       ├── SYNGR_MD_1_runs.ipynb                  6 x 100 ns CHARMM36m all-atom production simulations
│       └── SYNGR_MD_2_analysis.ipynb              post-burn lipid contacts, hydrogen bonds, survival times, tilt
├── structures/                                    full-length AlphaFold 3 models, FASTA sequences, superposition
├── md/inputs/                                     CHARMM-GUI build_spec.json, oriented/trimmed PDBs, snapshots
├── data/orthologs/                                Ensembl Compara vertebrate ortholog responses for SYNGR1-SYNGR4
├── results/                                       derived electrostatic, trajectory, ortholog, and variant tables
└── figures/                                       Figures 1 to 6 and Supplementary Figures S1 to S5 (400 dpi PNG)
```

## Dataset summary

| Path | Contents | Files | Size |
| --- | --- | ---: | ---: |
| `codes/` | Analysis pipeline, figure builders, dependencies, and GPU/CPU execution files | 13 | 378 kB |
| `structures/` | Canonical FASTA sequences, AlphaFold 3 models, four-way superposition, and job JSON | 11 | 1.4 MB |
| `md/inputs/` | System specification (`build_spec.json`), PPM 2.0-oriented models, PROPKA tables, snapshots | 13 | 12.8 MB |
| `data/orthologs/` | Ensembl Compara vertebrate homolog records for human `SYNGR1` to `SYNGR4` | 4 | 939 kB |
| `results/` | All derived CSV, FASTA, and JSON summary tables underlying the tables and figures | 34 | 1.8 MB |
| `figures/` | Figures 1 to 6 and Supplementary Figures S1 to S5 at 400 dpi (PNG) and structural panel renders | 23 | 15.5 MB |
| `Supplementary_Information.pdf` | Supplementary Tables S1 to S3 and Supplementary Figures S1 to S5 | 1 | 2.1 MB |
| `Supplementary_Tables.xlsx` | Machine-readable workbook containing Supplementary Tables S4 to S16 | 1 | 668 kB |

## Reproducing

Install Python dependencies from the repository root:

```bash
pip install -r codes/requirements.txt
```

Run the structural, continuum electrostatic, evolutionary, variant, and figure analyses from the repository root:

```bash
python3 codes/md_design_checks.py
python3 codes/face_charge.py
python3 codes/electrostatic_sensitivity_and_potential.py
python3 codes/ortholog_side_charge.py
python3 codes/variants_side_charge.py
python3 codes/build_structural_figures.py
```

All-atom bilayer assemblies (`6 x 100 ns`, `SYNGR1` and `SYNGR3` replicates `A`, `B`, and `C`) are constructed with CHARMM-GUI Membrane Builder from `md/inputs/build_spec.json`, `md/inputs/AF3_SYNGR1_1_177.pdb`, and `md/inputs/AF3_SYNGR3_1_175.pdb`. Production trajectories are executed with `codes/colab/SYNGR_MD_1_runs.ipynb` and analyzed with `codes/colab/SYNGR_MD_2_analysis.ipynb` and `codes/md_residue_chelation.py` (pointing `SYNGR_TRAJ_DIR` and `SYNGR_CGUI_DIR` at the trajectory and topology directories). Re-rendering structural ray-traced panels from scratch runs `codes/render_pymol_panels.py` under open-source PyMOL 3.1.

## Software dependencies

| Software | Version | Used for |
| --- | --- | --- |
| Python | >= 3.10 | Analysis and figure pipeline in `codes/` |
| NumPy | >= 1.26 | Coordinate geometry, Kabsch alignment, permutation nulls |
| pandas | >= 2.1 | Tabular aggregation across compartments, clades, and variants |
| SciPy | >= 1.11 | Rank correlations, KD-tree neighbor queries, exact and Welch tests |
| PROPKA | 3.5.1 | Three-dimensional continuum `pKa` calculations (`md_design_checks.py`) |
| MDAnalysis | >= 2.7 | GROMACS `.xtc` trajectory parsing (`SYNGR_MD_2_analysis.ipynb`, `md_residue_chelation.py`) |
| Matplotlib | >= 3.8 | Publication figure compositing (`build_structural_figures.py`) |
| Pillow | >= 10.0 | High-resolution panel cropping and layout inspection |
| PyMOL | 3.1 (open-source) | Structural and bilayer ray-traced panel rendering (`render_pymol_panels.py`) |
| AlphaFold Server | AlphaFold 3 | Monomeric structure prediction of human `SYNGR1` to `SYNGR4` |
| PPM | 2.0 | Implicit bilayer orientation and hydrophobic thickness (`prepare_af3_syngr2_syngr4.py`) |
| CHARMM-GUI | Membrane Builder | All-atom CHARMM36m six-lipid synaptic-vesicle system assembly |
| GROMACS | 2024+ (CUDA) | All-atom NPT equilibration and `100 ns` production dynamics |

## Data availability

* Canonical human protein sequences and annotations are from UniProt (`O43759`, `O43760`, `O43761`, `O95473`) and Ensembl MANE Select (`ENST00000328933.10`, `ENST00000225777.8`, `ENST00000248121.7`, `ENST00000344846.7`).
* Predicted monomeric structures in `structures/` and `md/inputs/` are AlphaFold 3 outputs subject to the AlphaFold Server Output Terms of Use (`structures/terms_of_use.md`, https://alphafoldserver.com/output-terms).
* Vertebrate comparative homolog records are from Ensembl Compara (`data/orthologs/`).
* Human coding variants and population allele frequencies are queried from Ensembl Variation, ClinVar, gnomAD v4, and AlphaMissense by `codes/variants_side_charge.py` (using cached responses under `SYNGR_VARIANT_CACHE` or `data/variants/cache/`), and all derived variant tables are provided in `results/` and `Supplementary_Tables.xlsx`.
* Post-burn molecular dynamics summary tables, time series, and residue-level chelation profiles are provided in `results/`, and equilibrated bilayer coordinate snapshots are in `md/inputs/`. Raw molecular dynamics trajectories are available from the corresponding authors upon reasonable request.

## Citation

Karagöl T., Karagöl A. *Membrane-Side Electrostatics of Human Synaptogyrins Links Cytosolic Lipid Chelation and Luminal Protonation to Synaptic Vesicle Regulation*. bioRxiv. https://doi.org/10.1101/2025.03.03.641025

## Contact

Taner Karagöl, taner.karagol@gmail.com, karagolt@mit.edu, ORCID 0009-0005-1011-7661  
Alper Karagöl, alper.karagol@gmail.com, akaragol@mit.edu, ORCID 0009-0001-7864-0732

## License

The code in this repository is released under the MIT License (`LICENSE`). AlphaFold 3 coordinate files in `structures/` and `md/inputs/` are subject to the AlphaFold Server Output Terms of Use (`structures/terms_of_use.md`), and upstream biological records remain under the terms of UniProt, Ensembl, ClinVar, gnomAD, and AlphaMissense.
