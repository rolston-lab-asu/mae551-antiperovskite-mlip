# Fine-Tuning a Foundation Interatomic Potential for Antiperovskite Solid Electrolytes: Per-Frame Accuracy Does Not Guarantee Correct Stability

**Hithesh Rai Purushothama**
School for Engineering of Matter, Transport and Energy, Arizona State University
Rolston Lab · MAE 551, Fall 2026

Full report: [`report/paper/`](report/paper/) (`latexmk -pdf main.tex`)

## Abstract

Foundation interatomic potentials can be fine-tuned with little data, but per-frame test errors may not
show whether a fine-tuned model still gets stability right. We fine-tune MACE-MP-0b3-medium on 25 to
3,632 DFT frames of antiperovskite solid electrolytes (all weights, or only the product and readout
blocks; three seeds) and test on 56 seen and 15 held-out compositions. Seen-composition force errors fall
from 49.5 to 5.4 meV/Å. Yet every plain fine-tuned model predicts Li₃OCl (from 200 frames) and Li₃OBr
(from 400) stable against decomposition into Li₂O + LiX, the opposite of DFT: fine-tuning removes an error
cancellation that the pretrained model relied on. Multihead replay of 1,000 pretraining structures
restores all 12 held-out reaction signs in all three seeds at both budgets; a single-head control with
the same loss and step count does not. On held-out compositions the force error falls only from 85.1 to
68.8 meV/Å, worse than predicting zero force (30.8). Without any fine-tuning, GRACE-3L gets all 42
reaction signs right, while MACE-OMAT-0 and GRACE-2L are good on reactions but no better than zero force
on held-out forces. Pretrained potentials should be scored on a small DFT reaction test before
fine-tuning, and reaction signs and a zero-force baseline checked before any potential is used for
stability screening.

## 1. Methods

**Model.** MACE-MP-0b3-medium (9.06 M parameters, two message-passing layers, 6 Å cutoff), pretrained on
MPtrj. Two fine-tuning strategies: *full* (all weights) and *frozen* (`--freeze 5`: embedding and
interaction blocks fixed, products and readouts trained; 14.9% of parameters).

**Data.** 6,725 PBE frames from 208 VASP runs over 71 compositions. Each seen relaxation is split in time
(first 70% pool, 10% gap, last 20% test). Fifteen compositions are held out from fine-tuning: Li₃OX,
K₂OHX, Na₃SeX, Na₃TeX (X = Cl, Br, I) and three SCN compounds. Nested fine-tuning sets of 25 to 3,632
frames, three seeds, two strategies: 48 runs.

**Tests.** Force and centered-energy errors on seen and held-out frames; 42 balanced decomposition
reactions (30 seen, 12 held-out) scored by error and by the sign of the reaction energy; 1,050 frames of
Na₃OCl AIMD (~460 K); short MD with radial distribution functions; a force-rescaling control; multihead
replay (1,000 MPtrj structures) with a single-head control; three other pretrained potentials with no
fine-tuning (MACE-OMAT-0, GRACE-2L, GRACE-3L).

## 2. Results

Force MAE in meV/Å, reaction MAE in meV/atom, means over three seeds.

| Model | Seen F | Held-out F | Seen reactions | Held-out reactions | ~460 K AIMD F |
|---|---:|---:|---:|---:|---:|
| Zero-shot MACE-MP-0b3 | 49.5 | 85.1 | 25.5 | 51.8 | 26.0 |
| Full fine-tune, 3,632 frames | **5.4** | 68.8 | 12.6 | 36.1 | **20.0** |
| Frozen 5 layers, 3,632 frames | 9.8 | 75.9 | 17.5 | **31.4** | 24.5 |

1. **Seen compositions improve a lot, held-out ones a little.** Seen force error falls about 9×;
   held-out force error falls about 19%, almost all on the SCN compounds. Predicting zero force scores
   12.8 (seen) and 30.8 (held-out), so the fine-tuned held-out forces (68.8) are worse than that.
2. **Fine-tuning loses an error cancellation.** Plain fine-tuned models predict Li₃OCl (from 200 frames)
   and Li₃OBr (from 400) stable against Li₂O + LiX, the opposite of DFT. The zero-shot model gets these
   signs right partly because its errors on Li₃OX and on the references cancel; fine-tuning corrects the
   references but over-shifts Li₃OX.
3. **Multihead replay repairs the signs.** All 12 held-out reaction signs are correct in every seed at
   both budgets (0 of 36 wrong; plain fine-tuning 5 and 6 of 36, single-head control 4 and 6 of 36), at a
   cost of 18% (3,632 frames) to 46% (200 frames) of the held-out force gain. One base model, one replay
   size.
4. **Other pretrained potentials are a strong baseline.** Zero-shot GRACE-3L gets all 42 reaction signs
   right; MACE-OMAT-0 and GRACE-2L are accurate on reactions but no better than zero force on held-out
   forces.

![Learning curves](results/figures/report/fig1_learning_curves.png)

## 3. Limitations

One functional (PBE, no dispersion), one base model, one freeze level, untuned hyperparameters. The
held-out force set is small (298 frames from K₂OHX and the SCN compounds), and the SCN family was moved
to the held-out set after the zero-shot evaluation. Three of the 15 held-out compositions (Li₃OCl,
Li₃OBr, K₂OHBr) have a formula match in MPtrj (structures not compared). Replay was tested at one size
and without measuring forgetting on the pretraining distribution. The MD test is 10 ps of one composition
in a 40-atom cell, so ion transport is not validated. The foundation-model comparison covers single
checkpoints whose training data could not be fully checked.

## 4. Data availability

The DFT data were computed in the Rolston Lab (ASU) and belong to the lab. Atomic structures, forces and
per-structure DFT energies are **not** in this repository. The result files that contain DFT energies
(per-frame `eval/frames.csv`, per-reaction `structures.csv` and `reactions.csv`, and the external reaction
benchmark) are also withheld and are available from the Rolston Lab on request. `data/runs.csv` is the
run manifest, and `data/split_def/` gives the split definitions. Aggregate metrics, summaries and the
figures used in the report are under `results/`. Trained models (about 4 GB) are kept on ASU's Sol
cluster and are not committed.

## 5. Code and reproducing the work

Environment: Python 3.12, torch 2.5.1+cu124, mace-torch 0.3.17, ase 3.29 (`slurm/build_env.sh`).

```bash
python scripts/build_manifest.py --repo "<lab archive>/repository"   # manifest + frames (needs the lab data)
python scripts/make_splits.py                                        # splits
sbatch --array=0-47%8 slurm/grid.slurm                               # 48 fine-tuning runs (GPU)
sbatch slurm/eval.slurm                                              # reactions + AIMD evaluation
python scripts/plot_report_figures.py                                # figures + LaTeX tables
python scripts/li3ox_error_decomposition.py                          # Li₃OX reaction-error split
sbatch --array=0-1 slurm/replay.slurm && sbatch slurm/eval.slurm     # multihead replay
```

Running the pipeline end to end needs the lab's DFT data. Scripts that read the withheld per-frame and
per-reaction files cannot be rerun from this repository alone; the report in `report/paper/` builds from
the files included here.

```
scripts/    manifest, splits, fine-tuning, evaluation, MD, figures
slurm/      GPU job scripts
data/       run manifest and split definitions
results/    aggregate metrics, AIMD, MD, figures
report/     paper (LaTeX), abstract, bibliography
```

## Acknowledgements

Nick Rolston and Qijun Hong provided guidance; the DFT data were computed with VASP under a license
provided by Qijun Hong. Fine-tuning and evaluation ran on the Sol supercomputer of ASU Research Computing.
The report was written for MAE 551 (Dr. Houlong Zhuang, Fall 2026); its AI-use statement is in the report.
