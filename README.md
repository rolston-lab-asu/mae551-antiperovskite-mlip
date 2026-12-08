# Fine-Tuning MACE-MP-0 for Antiperovskite Solid Electrolytes

Code and results for fine-tuning the foundation interatomic potential **MACE-MP-0b3-medium** on
in-house VASP data for antiperovskite solid electrolytes (Na₃OX, Na₂OHX, K₃OX, Na₃SX, cluster-anion
variants), and for testing whether a fine-tuned model still gets thermodynamic stability right.

MAE 551 (Fall 2026), Hithesh Rai Purushothama, Rolston Lab, Arizona State University.
Paper: [`report/paper/`](report/paper/) (`latexmk -pdf main.tex`).

## Main findings

48 fine-tuning runs (full vs. 5-layer-frozen × 8 budgets of 25–3,632 frames × 3 seeds). Force MAE in
meV/Å, reaction MAE in meV/atom, means over seeds.

| Model | Seen F | Held-out F | Seen reactions | Held-out reactions | ~460 K AIMD F |
|---|---:|---:|---:|---:|---:|
| Zero-shot MACE-MP-0b3 | 49.5 | 85.1 | 25.5 | 51.8 | 26.0 |
| Full fine-tune, 3,632 frames | **5.4** | 68.8 | 12.6 | 36.1 | **20.0** |
| Frozen 5 layers, 3,632 frames | 9.8 | 75.9 | 17.5 | **31.4** | 24.5 |

- **Seen compositions:** force error falls about 9×.
- **Held-out compositions:** force error falls only about 19%, almost all on the SCN compounds;
  K₂OHX barely changes.
- **Lost error cancellation:** plain fine-tuned models predict Li₃OCl (from 200 frames) and Li₃OBr
  (from 400) stable against Li₂O + LiX, the opposite of DFT. The zero-shot model gets these signs right
  partly because its errors on Li₃OX and on the references cancel; fine-tuning fixes the references
  but over-shifts Li₃OX.
- **Multihead replay** (1,000 MPtrj structures, seeds 0-2) restores the DFT sign of all 12 held-out
  reactions in every seed at both budgets (0/36 wrong; plain 5/36 and 6/36, single-head control 4/36 and 6/36),
  at a cost of 18% (3,632 frames) to 46% (200 frames) of the held-out force gain. One base model, one replay size.
- Held-out compositions are held out from fine-tuning only: three of the 15 (Li₃OCl, Li₃OBr, K₂OHBr) have a formula match in MPtrj
  (structures not compared).
- **Baselines:** predicting zero force scores 12.8 (seen) / 30.8 (held-out) meV/Å, so fine-tuned held-out forces (68.8) are worse than
  that. Zero-shot GRACE-3L gets all 42 reaction signs right; MACE-OMAT-0 and GRACE-2L do not beat zero force on held-out forces.
- **Per reaction (exploratory):** reaction error exceeds the zero-shot error for 11–19 of 42 reactions (budgets 200, 1,600, 3,632;
  both strategies, at least 2 of 3 seeds). Robust sign reversals: Li₃OCl, Li₃OBr; Na₂OH(BF₄) with frozen fine-tuning only.

![](results/figures/report/fig1_learning_curves.png)

## Quick start

```bash
python scripts/build_manifest.py --repo "<lab archive>/repository"   # manifest + frames
python scripts/make_splits.py                                        # splits
sbatch --array=0-47%8 slurm/grid.slurm                               # 48 fine-tuning runs (GPU)
sbatch slurm/eval.slurm                                              # reactions + AIMD evaluation
python scripts/plot_report_figures.py                                # figures + LaTeX tables
python scripts/li3ox_error_decomposition.py                          # Li₃OX reaction-error split
sbatch --array=0-1 slurm/replay.slurm && sbatch slurm/eval.slurm     # multihead replay (seeds 0-2: slurm/replay_seeds12.slurm, uni_seeds12.slurm); python scripts/replay_three_seed.py -> Table 3
```

Aggregate result files (metrics, summaries, figures) are under `results/`. Trained models
(about 4 GB) are not committed. Environment: Python 3.12, torch 2.5.1+cu124, mace-torch 0.3.17, ase 3.29
(`slurm/build_env.sh`).

## Data

VASP (PBE, PAW; ENCUT 520 eV, non-spin-polarised, same settings throughout) energies, forces and
stresses from the Rolston Lab antiperovskite screen: 208 relaxation/static runs, 6,725 ionic steps.
Raw frames and per-structure DFT energies are not redistributed (`data/runs.csv` is the run manifest). The per-frame and per-reaction result files that contain DFT energies (`eval/frames.csv`, reaction `structures.csv`/`reactions.csv`, the reaction benchmark) are also withheld; they are available from the Rolston Lab on request, so the scripts that read them cannot be rerun from this repository alone. The aggregate tables and figures here are reproducible from the committed summaries.

- **Seen compositions:** each relaxation is split in time: first 70% train pool, 10% gap, last 20%
  plus single-frame statics → `id_test`. Budgets are nested and stratified by composition.
- **Held-out compositions:** Li₃OX, K₂OHX, Na₃SeX, Na₃TeX (X = Cl, Br, I) and the SCN compounds,
  scored on the same last-20% frames (307 of 1,493). K₂OHX and SCN are hypothetical candidates.
- **Tests:** 42 decomposition reactions from 71 DFT statics outside the pool, and 1,050 frames of
  Na₃OCl AIMD (~460 K, constant energy) as an unseen thermal state.

## Layout

```
scripts/    manifest, splits, fine-tuning, evaluation, MD, figures
slurm/      GPU job scripts
data/       run manifest and split summary
results/    per-run metrics, reactions, AIMD, MD, figures
report/     paper (LaTeX), abstract, bibliography
```

