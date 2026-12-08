# Claims sheet B: foundation models, fine-tuning, forgetting, OOD generalization, benchmarking

Written 2026-11-29 from full-text reading of the local PDFs and text extracts. Each entry gives a verified summary, verbatim quotes with locations, what the paper can and cannot be cited for, and how it compares honestly with our results.

## What was read, and file caveats

| Key | Local file actually read | Version on disk vs bib | Coverage |
|---|---|---|---|
| batatia2025foundation | pdfs/txt/batatia2025foundation.txt | **arXiv:2401.00096v3** (4 Sep 2025), not the JCP typeset version. Page numbers below are arXiv-PDF pages (`[pN]`). | Main text (Secs 1–6, Methods) and App. C.1–C.2 (training + fine-tuning protocol) read in full. The ~120 pages of application appendices (A.1–A.32, B, D) were **keyword-searched only** (fine-tun*, replay, forgett*, E0/isolated, soft*, electrolyte), not read line by line. |
| radova2025finetuning | txt | npj Comput. Mater. 11, 237 published version; npj page numbers | Full |
| deng2025systematic | txt | npj Comput. Mater. 11, 9 published version; npj page numbers | Full |
| deng2024overcoming_arxiv | pdfs/deng2024overcoming_arxiv.pdf and txt | **Byte-identical (same md5) to deng2025systematic**, i.e. the npj paper, not arXiv v1. arXiv v1 is not on disk. **Nothing in this sheet was read from v1.** | n/a |
| kim2025forgetting | **PDF** (pdftotext -layout) for quotes; txt for reading | npj "Article in Press" accepted manuscript (unedited); PDF page numbers | Full. **The txt is unusable for verbatim quotes**: the two columns are interleaved and the "ARTICLE IN PRESS" watermark letters are spliced into sentences. Kim quotes below were transcribed from the PDF layout text. |
| kirkpatrick2017overcoming | txt | **arXiv:1612.00796v2**, not the PNAS typeset version; arXiv page numbers | Full main text; appendix not in the extract |
| kovacs2023evaluation | txt | **arXiv:2305.14247v2**, not the JCP typeset version; arXiv page numbers | Main text read through Sec. IX; QM9 section and appendices skimmed |
| kaur2025dataefficient | txt | **arXiv:2405.20217v1** (May 2024), not the Faraday Discuss. version; arXiv page numbers. Numbers may differ slightly from the published version. | Full |
| liu2025finetuning | txt | arXiv:2506.07401v1 (preprint; this is the bib entry) | Full |
| focassio2025performance | txt | **arXiv:2403.04217v2**, not the ACS AMI typeset version; arXiv page numbers | Full main text; SI not on disk |
| mohandas2026steels | txt | J. Phase Equilib. Diffus. online version (no volume/pages); PDF page numbers | Full |
| meredig2018can | txt | MSDE 3, 819–825 published version; journal page numbers (p. 819 = PDF p. 1) | Full |
| li2025probing | txt | Commun. Mater. 6, 9 published version; article page numbers | Full; SI not on disk |
| omee2024structure | txt | npj Comput. Mater. 10, 144 published version; article page numbers | Full |
| riebesell2025framework | txt | Nat. Mach. Intell. 7, 836–847 published version; journal page numbers (p. 836 = PDF p. 1) | Full main text; SI and Author Correction not on disk |

Missing or unreadable: none, apart from the Kim txt (use the PDF), arXiv v1 of Deng (not on disk), and all supplementary-information files.

Typography: quotes are verbatim, except that PDF ligatures (ﬁ, ﬂ) are written as fi and fl. Original typos are kept and marked [sic].

Reference points for our study, used in the "Comparison" paragraphs:
- Our model is MACE-MP-0b3-medium, fine-tuned on 6,725 PBE antiperovskite frames.
- We compare full fine-tuning with `--freeze 5`: embedding and interaction blocks frozen, product basis and readouts trainable.
- Nested budgets run from 25 to 3,632 frames, with 3 seeds each.
- Results: large gains on seen compositions; about a 19% gain on 15 held-out ternary compositions that saturates early; full fine-tuning beats frozen on seen data; reaction energies degrade for a held-out Li family.
- Per NOTES.md we fine-tune at lr = 1e-4. A lr = 1e-3 smoke test diverged.

---

## 1. batatia2025foundation (MACE-MP-0)

**Summary.**
- MACE-MP-0 is a MACE model trained on MPtrj, about 1.5 M PBE/PBE+U configurations from MP relaxation trajectories, with no dispersion correction.
- Architecture and training (Methods, pp. 14–15):
  - two MACE layers, 128x0e+128x1o (L = 1, "medium"), 6 Å cutoff;
  - Huber loss with (λE, λF, λσ) = (1, 10, 10);
  - AMSGrad, lr 1e-3, EMA 0.99999.
- The medium model reaches an MPtrj energy MAE of 18 meV/atom and a force MAE of 39 meV/Å (p. 15).
- Unless stated otherwise, all results use the b3 version (p. 4, p. 14).
- **Fine-tuning recommendation (Sec. 3, App. C.2): multi-head replay fine-tuning.**
  - A replay buffer of pretraining data is kept in the loss. One readout head serves the pretraining data and one the new data; the descriptor part is shared.
  - In the applications they used:
    - about 100 configurations per task, recomputed with MPtrj DFT settings (p. 11, p. 138);
    - 100,000 random MPtrj configurations as the replay buffer;
    - lr 1e-4, EMA decay 0.9999, Adam, batch size 16, and a 10% validation split (p. 138).
  - The paper does **not** recommend layer freezing anywhere in the parts read.
  - On E0s, App. C.2.1 says each head must predict its own isolated-atom energies, because these differ between the pretraining and fine-tuning datasets (p. 138).
- **Forgetting is quantified as a "forgetting ratio"** (p. 142, Fig. S65). A model fine-tuned on one task (A01) is evaluated on configurations from the *other* application tasks, and its RMSE is divided by the pretrained model's RMSE.
  - Multi-head replay: force ratios of about 1.4 (MP-0) and 1.1 (MPA-0).
  - Naive fine-tuning (no replay): force ratio of about 4.0.
  - Energy and stress ratios: roughly an order of magnitude better with replay.
- **r2SCAN example (Table S8, p. 138).** Energy MAE on the GNoME test set:
  - 0.543 eV from scratch;
  - 0.162 eV for naive fine-tuning;
  - 0.077, 0.039 and 0.032 eV for replay + heads with 300, 3,000 and 17,200 r2SCAN configurations.
- In Fig. S64 (p. 142), fine-tuning improves on from-scratch models by "x4 to x10".
- The abstract's "a handful" in practice means:
  - five single points per NEB profile in the catalysis example (p. 8);
  - about 100 configurations in the SI tasks (p. 11);
  - specific SI cases with 50–159 configurations (e.g. 72, 104 and 159 configurations in App. A tasks, found by keyword search).

**Verbatim quotes.**
> "can be fine-tuned on just a handful of application-specific data points to reach ab initio accuracy" (Abstract, p. 3)

> "We used approximately 100 new configurations for each application during fine-tuning. To prevent catastrophic forgetting (91) and retain the robustness of the foundation model, we introduce a new fine-tuning protocol: multi-head replay fine-tuning." (Sec. 3 "Fine-tuning", p. 11)

> "The most naive protocols consist of just continuing training the model on the new dataset and restarting from the pre-trained model parameters. However, this approach is prone to catastrophic forgetting (91)" (App. C.2, p. 137)

> "We use randomly selected 100000 configurations fron MPtraj as the replay buffer, a learning rate of 0.0001 and exponential moving average decay of 0.9999, with Adam optimizer and a batch size of 16." [sic "fron"] (App. C.2.2, p. 138)

> "As the isolated atomic energies are different for the pre-training and fine-tuning datasets, we need to ensure that the model is able to predict the energy of the isolated atoms correctly for both datasets." (App. C.2.1, p. 138)

> "We observe minimal force forgetting in the multihead replay fine-tuned model (forgetting ratios of approximately 1.1 for MPA-0 and 1.4 for MP-0), while the naively fine-tuned model (without replay) shows forgetting ratios around 4.0 for forces." (App. C.2.2, p. 142)

> "it likely requires fine-tuning for specific simulation tasks to achieve quantatively accurate predictions" [sic] (Sec. 4, p. 12)

**Cite for.**
- **Methods:** the source of the pretrained model, its MPtrj/PBE(+U) training data and architecture; b3 is the version used throughout the paper.
- **Intro:** the claim that the foundation model is meant to be fine-tuned for quantitative accuracy, with about 100 configurations per application.
- **Background/Discussion:** naive fine-tuning risks catastrophic forgetting, and multi-head replay is the authors' remedy. Give the forgetting-ratio numbers.
- **Methods (E0s):** isolated-atom energies are part of the energy normalization, and they differ between datasets.

**Do NOT cite for.**
- Any recommendation to freeze layers. They recommend replay, not freezing.
- The claim that "a handful" means fewer than 10 frames in general. Five frames is one catalysis case; the SI tasks use about 100.
- Forgetting *within* a fine-tuned chemical family. Their forgetting ratio is measured on other application tasks.
- Accuracy numbers for antiperovskites or solid electrolytes. None are reported.
- Settings for naive full fine-tuning such as ours. Their lr 1e-4 is for multihead replay, and their fine-tuning data were recomputed with MPtrj settings.

**Comparison to our results.**
- *Model version:* the same family and same b3 version as ours.
- *Protocol difference:* their fine-tuning is multihead replay with 100k MPtrj frames. Ours is naive single-head fine-tuning with no replay, either full or `--freeze 5`.
- *Data needed:* our seen-composition curves can be compared qualitatively with their claim that about 100 configurations per application suffice. Ask whether our seen-composition errors are already near their plateau by about 100 frames.
- *Learning rate:* our lr = 1e-4 equals their multihead lr, but without replay. Their naive-FT forgetting ratio of about 4 is the reference for what no replay costs *outside* the fine-tuning domain. We have not measured anything comparable, because we have no MPtrj evaluation.
- *Li-family result:* our Li-family reaction-energy degradation is **not** the same quantity as their forgetting ratio. Ours is inside the fine-tuned family (unseen compositions); theirs is on other tasks.
- *E0 mismatch:* our DFT settings differ from MPtrj (the K POTCAR). Their E0 discussion supports treating isolated-atom references as dataset-specific, but only in the sense of a per-element constant. A constant per-element shift cancels exactly in a stoichiometrically balanced reaction energy. So their E0 point cannot by itself explain a reaction-energy degradation (see Synthesis).

---

## 2. radova2025finetuning (frozen transfer learning of MACE-MP)

**Summary.**
- The authors froze layers of MACE-MP using their own `mace-freeze` patch.
  - fN denotes the freeze setting.
  - f6 trains only the readouts. f5 also trains the products. f4 also trains the interaction parameters. f0 trains everything (p. 3).
  - Our `--freeze 5` therefore corresponds to their f5 *by definition*: products and readouts trainable, embedding and interactions frozen. The implementations are different code (their fork vs. mace-torch's built-in option). The mace-torch semantics of `--freeze 5` are taken from literature_notes.md (`get_params_options` in `mace/tools/scripts_utils.py`) and were **not re-checked** in this pass.
- **H2/Cu (4,230 structures, SRP48 functional, FHI-aims)**, small model; learning curves at 2–100% of the data:
  - all frozen settings except f6 beat from-scratch MACE in the low-data regime;
  - performance "peaking at f4", with f0 similar to f4. In Fig. 2 f5 is therefore below f4/f0;
  - f4 with 20% of the data (664 configurations) matches from-scratch MACE trained on all 3,376 (p. 3);
  - model size (small/medium/large) did not change accuracy much (Supp. Fig. S3).
- **Ti-Al-V (8,507 structures, PBE, CASTEP):**
  - f4 surpasses the ACE baseline at <5% data for energies and forces;
  - f5 surpasses ACE at about 10% (energies) and 5% (forces), but never surpasses ACE on virials (p. 6);
  - f4 "converged more rapidly" than f5. The authors read this as a sign that data farther from the foundation model's representation need more trainable flexibility (paraphrase; Discussion, p. 8).
- Hyperparameters (Methods, p. 8):
  - lr 0.01;
  - 1,500 epochs (H2/Cu) or 2,000 with SWA (Ti-Al-V);
  - batch 16 or 32.
- A 5-member committee of f4 models on different 10% subsamples showed "considerable variation" between members (p. 6–7).
- The authors state that frozen transfer "inevitably reduces the transferability" and suggest combining it with multihead replay in future (p. 8).

**Verbatim quotes.**
> "frozen transfer learning with 10–20% of the data (hundreds of datapoints) achieves similar accuracies to models trained from scratch (on thousands of datapoints)" (Abstract, p. 1)

> "As the number of frozen layers decreases, the predictive performance on energies and forces improves, peaking at f4. Allowing more flexibility by further reducing the number of frozen layers does not improve the predictive performance" (Results, H2/Cu, p. 3)

> "converged more rapidly than the MACE-MP-f5 model. This may indicate that as the representation of a given system diverges further from that captured by the foundation model, more flexibility is required to achieve an accurate fit." (Discussion, p. 8; subject is "the Ti-Al-V MACE-MP-f4 model")

> "Frozen transfer learning inevitably reduces the transferability that foundation models provide in favour of creating a model suitable for a narrow application domain. The extent of this scope-narrowing requires further investigations." (Discussion, p. 8)

> "fully leveraging the strengths of the frozen transfer learning method relies on a key assumption: that the data of interest is well-represented at the lower-level features learned by the foundation model." (Discussion, p. 8)

> "We note that the validation accuracy of MACE-MP-f5 on the virial stress components approaches that of the ACE model at 40% training data, but never surpasses it." (Ti-Al-V, p. 6)

**Cite for.**
- **Methods:** the origin of the freeze-level scheme. Our `--freeze 5` = their f5 (products + readouts trainable).
- **Intro/Background:** frozen fine-tuning of MACE-MP reaches from-scratch accuracy with 10–20% of the data.
- **Discussion:** in their own tests f5 was less accurate than f4 or f0, and f4 converged faster than f5 for data farther from MPtrj. This is the closest published support for our finding that full fine-tuning beats frozen.

**Do NOT cite for.**
- Freezing as a remedy for forgetting or for preserving transferability. They say the opposite (p. 8) and did not measure forgetting.
- The claim that f5 is their recommended or optimal setting. f4 was chosen.
- Generalization to held-out compositions. Their validation sets are random held-out configurations of the same systems.
- Medium-model behaviour beyond "similar accuracy" (Supp. Fig. S3). The main experiments use the small model.
- Learning-rate guidance for our setup. Their lr 0.01 is 100× the Batatia multihead lr.

**Comparison to our results.**
- The full > frozen ordering on seen compositions is *consistent* with their f0 ≈ f4 > f5 ordering on H2/Cu and with f4 converging faster than f5 on Ti-Al-V.
- Differences that limit the comparison:
  - small vs. medium-b3 model;
  - lr 0.01 with 1,500–2,000 epochs vs. our lr 1e-4;
  - their reference data use a different functional/code (SRP48/FHI-aims; PBE/CASTEP), while ours is PBE/VASP close to MPtrj;
  - random configuration splits vs. our composition hold-out;
  - they did not test f0 vs. f5 on held-out compositions.
- Their reading (data farther from the foundation model need more flexibility) would predict that our full-vs-frozen gap is larger for compositions poorly represented in MPtrj. That is a testable hypothesis, not something they showed for our chemistry.

---

## 3. deng2025systematic (= file deng2024overcoming_arxiv on disk)

**Summary.**
- Benchmarked M3GNet, CHGNet and MACE-MP-0 on several tasks:
  - surface energies: 147 surfaces, MACE MAE 0.032 eV/Å²;
  - point defects: 134 defects;
  - Ca/Mg solid-solution energetics;
  - Mg-ion migration barriers: about 470 paths, MACE KRA MAE 0.34 eV;
  - phonons: 229 materials; >90% have a softened maximum frequency.
- Energies and forces are consistently **underpredicted**.
- They define the **softening scale** as the slope of a linear fit of uMLIP vs. DFT forces on high-energy configurations sampled by 1000 K MD.
  - For >90% of 1,000 WBM compounds the slope is below 1 for all three models (p. 5).
- They attribute the softening to near-equilibrium bias in MPtrj-type pretraining data.
- A single scalar rescaling, which needs a single label (one structure), removes much of the systematic part:
  - on one example (mp-973966), the MACE force MAE goes from 0.176 to a corrected cMAE of 0.155 eV/Å (p. 5);
  - across the 1,000 WBM compounds the linear correction gives about 15% error reduction (p. 5, Fig. 6b).
- The actual single-label and 10-structure fine-tuning experiments use **CHGNet only**:
  - CHGNet 0.190 → 0.166 eV/Å with one structure;
  - 0.125 eV/Å with all parameters trained on 10 structures (p. 5–6).
- The MACE model tested is the version dated "2023.12.03" with 4.69 M parameters (Table 1, p. 7), not b3.
- **Correction to literature_notes.md:** the "single data point" claim *is* in the published npj full text (p. 2 and the Fig. 6 caption, p. 6). It is not only in arXiv v1.

**Verbatim quotes.**
> "Our findings suggest that a considerable fraction of uMLIP errors are highly systematic, and can therefore be efficiently corrected." (Abstract, p. 1)

> "We find that a simple linear correction derived from a single DFT reference label is sufficient to remove much of the PES softening issue in a specific chemical system of interest" (Introduction, p. 2)

> "for the majority (>90%) of the compounds, the softening scale is smaller than 1 for all 3 uMLIPs we have tested." (Results, PES softening scale, p. 5)

> "From the observed distribution, considerable error reduction (~15%) can be adequately achieved with a simple linear correction." (Data-efficient fine-tuning, p. 5)

> "showing uMLIP force errors can be greatly reduced by fine-tuning with a single data point." (Fig. 6 caption, p. 6)

**Cite for.**
- **Intro/Background:** universal potentials trained on MPtrj systematically soften the PES. This holds for MACE-MP-0 as well as M3GNet and CHGNet.
- **Discussion:** much of the zero-shot error is systematic and therefore cheaply correctable. This is their mechanism for why fine-tuning is data-efficient, and it fits our large, fast gain on seen compositions.
- **Methods:** a definition of the force "softening scale" (slope of fitted uMLIP vs. DFT forces), if we compute it.

**Do NOT cite for.**
- Claims about MACE-MP-0b3 specifically. They tested the 2023-12-03 MACE-MP-0.
- The claim that MACE was fine-tuned with one data point. Only CHGNet was.
- Softening in antiperovskites or near-equilibrium AIMD frames. Their high-energy states come from 1000 K MD on WBM/MP compounds, and their main tasks are surfaces, defects, barriers and phonons.
- Gains on held-out compositions. Their fine-tuning tests are per-material.

**Comparison to our results.**
- Our ~19% held-out gain is numerically close to their ~15% median error reduction from a single linear correction. This suggests a **testable hypothesis**: our held-out gain may be mostly a systematic (scale/softening) correction rather than composition-specific learning. That would explain why it saturates early.
- To test it, fit the force slope (fine-tuned vs. DFT) on the held-out set before and after fine-tuning. If the slope moves toward 1 and the remaining error stays roughly constant, the hypothesis holds.
- Differences that limit the comparison:
  - their metric is force MAE on 1000 K MD snapshots, per compound; ours is a mix of energy/force metrics on AIMD frames;
  - different MACE version;
  - their correction is fitted *on the target compound*, while ours transfers from other compositions.
- Present the match as a possible explanation, not as a finding.

---

## 4. kim2025forgetting (reEWC)

**Summary.**
- The base model is **SevenNet-0 (11 July 2024)**, trained on MPtrj. MACE-MP-0 is never used.
- An appendix test (Fig. 11) uses a MACE-*type* architecture reimplemented in SevenNet and pretrained on MPF.
- Fine-tuning target: Li6PS5Cl (LPSC).
  - 1,000 AIMD frames at 600 and 1000 K, split 9:1.
  - DFT settings matched to MPtrj.
  - Adam with cosine annealing and warm-up to lr 1e-4, 400 epochs.
- Methods compared:
  - Vanilla (naive);
  - layer-freezing, defined as *only the output block trainable*;
  - lower LR (one tenth);
  - Replay (a random 10% of MPtrj, alternating mini-batches);
  - EWC (diagonal Fisher, λ = 1e6);
  - reEWC (Replay + EWC, λ = 1e5).
- **Forgetting is measured as the loss on a held-out random 10% of MPtrj ("sMPtrj").** Total loss is E RMSE (eV/atom) + F RMSE (eV/Å) + 0.01 × S RMSE (kbar). Parameter drift (mean absolute distance from the pretrained weights) is used as a proxy for generalizability (p. 7).
- Results:
  - Vanilla, layer-freezing and lower LR all forget substantially. Layer-freezing also learns the target poorly (p. 7–8).
  - On 126 argyrodites and 9 non-argyrodite Li solid electrolytes (oxides, sulfides, halides, nitrides, a hydride):
    - Vanilla raises energy and force MAEs relative to SevenNet-0;
    - the forgetting-aware methods lower them and push the softening scale toward 1 (p. 10).
  - Transfer is strongest for materials sharing PS4 motifs with LPSC (p. 10–11).
  - Vanilla improves only the elements present in the fine-tuning set (p. 11).
  - Pure EWC's larger energy MAEs on some nitrides and oxides arise from "a nearly constant shift in atomic energies" while forces stay good (p. 11).
  - Targets with higher pretrained loss show more forgetting (p. 19, Fig. 13).

**Verbatim quotes** (transcribed from the PDF; page = PDF page).
> "catastrophic forgetting, which refers to the loss of knowledge from the pretrained dataset as a result of adjusting model parameters to fit a new dataset" (Sec. 1, p. 3)

> "(ii) prevention of forgetting, assessed by the maintenance of loss on the original pretrained dataset" (Sec. 2.3, p. 7)

> "The MLIP trained using the Vanilla method shows significant increases in both energy and force MAEs compared to the reference SevenNet-0 model, indicating a severe forgetting issue." (Sec. 2.4, p. 10; about the 126 argyrodite compositions not in the fine-tuning set)

> "In the layer-freezing method [22, 34, 57], only the parameters of the output block are updated, while those of the convolution layers remain fixed." (Sec. 2.2, p. 7)

> "updating only the output layer parameters is less effective for both learning the new system and preventing forgetting" (Sec. 2.3, p. 8)

> "The Vanilla-tuned MLIP shows improvement only for elements present in the fine-tuning set (Li, P, and Cl), while its performance degrades significantly for other elements" (Sec. 2.4, p. 11)

> "its relatively large energy MAEs mainly arise from a nearly constant shift in atomic energies, allowing the potential gradients to remain largely unchanged." (Sec. 2.4, p. 11; about the EWC model on nitrides/oxides)

> "materials with higher SevenNet-0 losses exhibit more severe forgetting, particularly in the Vanilla model without memory retention" (Sec. 3, p. 19)

**Cite for.**
- **Background:** an operational definition of catastrophic forgetting in universal MLIPs, namely increased loss on held-out pretraining data.
- **Background:** pretrained MLIPs soften the PES for Li solid electrolytes.
- **Discussion:** naive fine-tuning can degrade predictions for elements and materials outside the fine-tuning set. Replay/EWC-type methods are the published remedies.
- **Discussion:** transfer to unseen materials is strongest where local structural motifs are shared.
- **Discussion:** energy errors can come from near-constant atomic-energy shifts while forces stay accurate. This is relevant to separating *reference drift* from real PES errors.
- **Discussion (key precedent for our Li-family result):** Kim also uses "forgetting" for degradation on *unseen compositions of the same structural family* relative to the pretrained model under naive (Vanilla) fine-tuning (p. 10). They report that replay and EWC reduced it. Our Li-family degradation can therefore be called forgetting *in the sense of kim2025forgetting*, with replay or EWC as the named remedies.

**Do NOT cite for.**
- Any claim about MACE-MP-0 or MACE-MP-0b3 behaviour.
- Partial freezing of the kind we use. Their "layer-freezing" trains only the output block (closest to Radova's f6), not products + readouts.
- Antiperovskites. None are in their test sets (the closest are Li3N, Li halides and LLZO).
- Quantitative transfer to our case. Their same-family forgetting result comes from:
  - SevenNet-0, not MACE;
  - a single-composition fine-tuning set;
  - energy/force MAE and MD diffusivity, not reaction energies.

  Note also that Vanilla still improved argyrodite Li diffusivities (MPE/MAPE). The authors attribute this to overfitting to LPSC, not to good transfer (p. 12–13).

**Comparison to our results.**
- *Held-out set:* their argyrodite test set, with compositions unseen in fine-tuning but the same structure family, is the closest published analogue to our 15 held-out ternaries.
- *What transferred:* their finding that transfer tracks shared local motifs (PS4) parallels our setup, where the binaries stay in training.
- *Element-wise check:* their element-wise result (Vanilla improves only the elements present in the fine-tuning set) is a concrete check we could run. Do our held-out errors improve mainly on the elements and motifs most represented in the seen compositions?
- *Constant-shift diagnosis:* their EWC finding (energy MAE from a near-constant per-atom shift, forces fine) is the diagnosis to apply to our Li-family reaction energies. Check whether the Li-family *force* errors also degraded. If not, an energy-reference effect is more plausible than PES damage.
- *Same-family forgetting:* their argyrodite result (Vanilla MAEs rise on unseen same-family compositions, p. 10) is the direct precedent for calling our Li-family degradation forgetting. Replay/EWC is the remedy they tested.
- *Differences:*
  - different base model (SevenNet-0);
  - 1,000-frame single-composition fine-tuning set vs. our many-composition set;
  - their forgetting metric (sMPtrj loss) is one we did not compute.

---

## 5. mohandas2026steels

**Summary.**
- CHGNet (v0.2.0), SevenNet-0 (11 July 2024) and **MACE `mace-medium-mp0b3`**, all trained on MPtrj, were fine-tuned on a pure-Fe bcc dataset:
  - 10,400 training structures, PBE with MP-compatible settings;
  - learning rates 0.01, 1e-3 and 1e-4;
  - 50 epochs.
- **Forgetting is measured as RMSE on a random 90,000-structure (about 10%) subset of MPtrj.**
- Pretrained energy RMSEs on this subset: 0.063 (CHGNet), 0.043 (MACE) and 0.040 (SevenNet) eV/atom.
- At lr 1e-4, energy RMSE after fine-tuning (p. 6):
  - CHGNet rises to 0.111 eV/atom;
  - SevenNet rises to 0.062 eV/atom;
  - MACE naive reaches **4.63 eV/atom**;
  - MACE with multihead replay (mace 0.3.12) reaches **0.605 eV/atom**, with a force RMSE of 1.730 eV/Å.
- MACE with layer freezing ("first four layers", following Radova) stays at 4.59 eV/atom (p. 9).
- Lowering the lr reduced forgetting for CHGNet and SevenNet but **not for MACE** (p. 13).
- All fine-tuned models reproduce Fe properties well: vacancy, elastic constants, surfaces and grain boundaries (Table 1, p. 10).
- MACE-FT mispredicts solute binding energies (RMSE 0.361 eV) and interstitial site preference.
- Before fine-tuning, all foundation models underpredicted Fe-dataset energies (softening) and showed an energy offset despite MP-compatible settings (p. 6).
- The authors hedge that their strategy "is not the best suited for MACE".

**Verbatim quotes.**
> "In contrast, fine-tuned MACE exhibited catastrophic forgetting, despite a range of additional strategies such as layer freezing and data set replay. We attribute the catastrophic forgetting to architectural sensitivity." (Abstract, p. 1)

> "After fine-tuning, both naive and replay MACE models (Sect. 2.2), exhibit high RMSE values of 4.63 eV/atom and 0.605 eV/atom on the MPTRJ validation set." (Sec. 3.1, p. 6)

> "All foundational models reproduced the DFT data set poorly, under-predicting the energies for most of the structures." (Sec. 3.1, p. 6)

> "Furthermore, even though the data set was generated using the MPMetalRelaxset, there is an offset in the energies for all the foundational models." (Sec. 3.1, p. 6)

> "In contrast, for both the naive and replay strategy in MACE, lowering the learning rate does not lead to a reduction in forgetting, with the naive strategy showing the worst performance. It is possible that the training strategy used here is not the best suited for MACE" (Sec. 3.4, p. 13)

> "notable reduction in RMSE, which remained high at 4.59 eV/atom on the MPTRJ validation set" (Sec. 3.1, p. 9; subject is "For MACE, freezing layers did not lead to a")

**Cite for.**
- **Discussion:** the only paper in this cluster that fine-tunes *exactly our base model* (mace-medium-mp0b3). With naive fine-tuning on a single-family dataset it shows severe forgetting on MPtrj, which layer freezing did not fix and replay only partly fixed.
- **Discussion:** fine-tuned models can fit the target family's own properties well while losing information about chemistry absent from the fine-tuning data.
- **Background:** MACE-MP-0b3 zero-shot underpredicts energies of off-equilibrium structures, and an energy offset can exist even with MP-compatible DFT settings.

**Do NOT cite for.**
- The claim that MACE *always* forgets catastrophically. The authors suspect their training strategy.
- The claim that freezing never works for MACE. They tried one freeze setting, at their hyperparameters.
- The link to our lr = 1e-3 smoke-test collapse. Our collapse was on our *own validation set* (divergence), not forgetting on MPtrj, and they found no lr effect for MACE. **The literature_notes.md link is unsupported.**
- Antiperovskites, ionic conductors, or held-out compositions within a family.

**Comparison to our results.**
- *Shared base:* the same base model and the same naive-fine-tuning style (plus freezing) as ours, so their result is the most direct warning that our fine-tuned models may be unusable outside the antiperovskite family.
- *Differences:*
  - pure Fe (one element) vs. our multi-element ionic compounds;
  - 10,400 frames × 50 epochs;
  - lrs 1e-2 to 1e-4;
  - "first four layers" frozen (likely their f4-type setting), not necessarily our freeze 5.
- *What we can claim:* we did not measure MPtrj-subset error, so we cannot say whether we forgot in their sense.
- *Li-family degradation:* our Li-family reaction-energy degradation is inside the family. It resembles their pattern (solute binding energies degraded while Fe properties improved) only loosely, because their degradation concerns elements absent from fine-tuning.
- *Energy offset:* their pre-fine-tuning energy offset under MP-compatible settings is a useful precedent for our K_pv vs K_sv reference offset.

---

## 6. kirkpatrick2017overcoming (EWC)

**Summary.**
- The general ML definition of catastrophic forgetting: when a network is trained sequentially on task A then task B, the weights important for A are changed to fit B, and performance on A collapses.
- Elastic weight consolidation (EWC) adds a quadratic penalty λ/2 Σ F_i(θ_i − θ*_A,i)². The diagonal Fisher information F estimates each weight's importance (Eq. 3, p. 3).
- Forgetting is measured as test performance on *earlier tasks* after training on later ones:
  - permuted-MNIST test accuracy (Fig. 2, p. 4);
  - human-normalized Atari scores (Fig. 3, p. 6).
- Uniform L2 regularization protects task A but prevents learning task B (p. 4).
- Interleaving data from all tasks (multitask learning / replay) avoids forgetting but scales poorly with the number of tasks (p. 1).

**Verbatim quotes.**
> "This phenomenon, termed catastrophic forgetting [French, 1999, McCloskey and Cohen, 1989, McClelland et al., 1995, Ratcliff, 1990], occurs specifically when the network is trained sequentially on multiple tasks because the weights in the network that are important for task A are changed to meet the objectives of task B." (Sec. 1, p. 1)

> "Our approach remembers old tasks by selectively slowing down learning on the weights important for those tasks." (Abstract, p. 1)

> "By interleaving data from multiple tasks during learning, forgetting does not occur because the weights of the network can be jointly optimized for performance on all tasks." (Sec. 1, p. 1)

> "here, the performance in task A degrades much less severely, but task B cannot be learned properly as the constraint protects all weights equally, leaving little spare capacity for learning on B." (Sec. 2.1, p. 4; about L2 regularization)

**Cite for.**
- **Intro/Background:** the general definition of catastrophic forgetting, and the two classic remedies: weight-importance regularization (EWC) and interleaving/replay of old data.
- **Discussion:** the stability–plasticity trade-off. Uniformly constraining weights limits learning of the new task. This is conceptually analogous to our frozen (fewer trainable parameters) run learning the seen compositions less well than full fine-tuning.

**Do NOT cite for.**
- Anything about interatomic potentials or regression of physical quantities. The tasks are classification and RL.
- Layer freezing. EWC is a soft, weight-specific constraint, not hard freezing of blocks.
- Degradation on unseen inputs of the *same* task (our held-out compositions). Their forgetting is about previously learned tasks.

**Comparison to our results.**
- Only conceptual. Our finding that full fine-tuning beats frozen on seen data fits the plasticity side of their trade-off, since a hard uniform constraint limits learning.
- We have no measurement of the stability side (pretraining-distribution performance), so we cannot claim either trade-off outcome.
- Their analogy (Fig. 2A, L2 curve) is to uniform L2, not to freezing. State it as an analogy.

---

## 7. kovacs2023evaluation (MACE architecture evaluation)

**Summary.**
- Reviews the MACE architecture:
  - learnable element embedding (Eq. 1);
  - interaction/message construction (Eqs 2–6);
  - "product basis" from tensor powers of the atomic basis (Eq. 7) and its symmetrization (Eq. 8);
  - messages and update (Eqs 9–10);
  - per-layer readouts summed to site energies (Eqs 11–12).
- Omitting the second term of Eq. (10) in the first layer allows the **isolated-atom energies to be set and fixed** (p. 3).
- Proposes a two-phase **loss scheduler**: force-weighted for about 60% of training, then energy-weighted with the lr cut 10× (p. 4).
  - The motivation is that heterogeneous training sets can be fit well per system while the *relative* energies between systems are learned poorly, giving large absolute energy errors (p. 4).
- Benchmarks MACE on MD22, COMP6, rMD17 (50-configuration models give stable MD), amorphous carbon, HME21, the M3GNet MP dataset (E MAE 34.1 meV/atom, F MAE 60.1 meV/Å for MACE 128-2), liquid water and QM9.

**Verbatim quotes.**
> "many-body symmetric features are formed on each atom by taking the tensor product of the atomic basis, A, with itself ν times, yielding the “product basis”" (Sec. II A, p. 3)

> "This allows setting and fixing the energy of isolated atoms (i.e. those with no neighbours in their environment) [5], which is often desirable [26]." (Sec. II A, p. 3)

> "In this case, the model can accurately learn the local potential energy surface of each system individually, but it might not learn their relative energies correctly, resulting in large absolute energy errors." (Sec. II C, p. 4)

> "We show that MACE is very data efficient, and can reproduce experimental molecular vibrational spectra when trained on as few as 50 randomly selected reference configurations." (Abstract, p. 1)

**Cite for.**
- **Methods:** what the frozen and trainable blocks in `--freeze 5` are: embedding and interaction blocks vs. the product basis and readouts. This assumes the mace-torch module names map onto the paper's equations, which is our mapping, not a statement of this paper.
- **Methods:** the role of fixed isolated-atom energies (E0s) in MACE.
- **Discussion:** with heterogeneous (multi-composition) training data, relative energies between systems can be learned worse than per-system PES. This is directly relevant to reaction energies across compositions.

**Do NOT cite for.**
- Fine-tuning or freezing results. The paper predates MACE-MP and does not study fine-tuning of foundation models; it mentions transfer learning to coupled-cluster data only briefly.
- Claims about MACE-MP-0 accuracy. Its M3GNet-dataset model is a different model.

**Comparison to our results.**
- Conceptual only. Their warning about relative energies across heterogeneous systems is a mechanism for our Li-family reaction-energy degradation that does not require forgetting: fine-tuning on many compositions could fit each composition's PES while shifting inter-composition energy differences.
- They describe this for training from scratch, not fine-tuning, so it is an analogy.

---

## 8. kaur2025dataefficient (fine-tuning MACE-MP-0 for ice)

**Summary.**
- Ice polymorphs (Ih, II, VI, VIII) at revPBE-D3. Note this is a *different* functional from MPtrj's PBE.
- Protocol:
  - 500 single points from a short AIMD run: 100 for validation, nested training sets of 50, 100, 160, 200, 320 and 400.
  - MACE trained from scratch vs. **MACE-MP-0 large fine-tuned by simply continuing training** from the last checkpoint with the same hyperparameters (naive; not multihead in this version).
- Fine-tuning beats scratch on energy RMSE below 160 structures. Above 160 the two are nearly identical (p. 5).
- Force RMSE improves at all sizes: about 1 meV/Å with 50 structures, sub-meV/Å above 200.
- NPT tests at 100 K, 1 bar: fine-tuned models with 50–100 structures reach sub-kJ/mol sublimation enthalpies (errors 0.006–0.349 kJ/mol) and densities within 1% (Table I, p. 7).
- An RPA-level fine-tuned model was built from 75 RPA calculations.
- **Correction to literature_notes.md:** the paper reports *sub*-kJ/mol, not "~kJ/mol".

**Verbatim quotes.**
> "Our approach requires only a few tens of training structures to achieve sub-kJ/mol accuracy in the sublimation enthalpies and sub 1 % error in densities for polymorphs at finite temperature and pressure." (Abstract, p. 1)

> "The remaining structures are split into training sets of increasing sizes with 50, 100, 160, 200, 320 and 400 structures. The larger sets include structures from the smaller ones." (Sec. II B 1, p. 3)

> "We fine-tune the large MACE-MP-0 [47] model by continuing training from the last checkpoint and, therefore, using the same hyperparameters." (Sec. II B 2, p. 4)

> "fine-tuning improves the accuracy of the models, compared to training from scratch, for small datasets containing fewer than 160 structures." (Sec. III A, p. 5)

> "For training set sizes, beyond 160 structures we see nearly identical performance of the from scratch and fine-tuned models on the energy RMSE." (Sec. III A, p. 5)

**Cite for.**
- **Intro:** a second, independent demonstration that MACE-MP-0 fine-tuning is data-efficient (tens of structures), in a chemistry far from MPtrj and at a different level of theory.
- **Methods:** a precedent for nested training subsets in fine-tuning learning curves.
- **Discussion:** the advantage of pretraining shrinks as data grow (here, for energies, beyond about 160 structures).

**Do NOT cite for.**
- Inorganic/ionic solids, held-out compositions, or forgetting. They measured none of these.
- Multihead replay. In the version read, fine-tuning is plain continued training.
- Medium-model behaviour. They used MACE-MP-0 large.

**Comparison to our results.**
- *Design:* their nested-subset design matches ours in spirit.
- *Where the curves flatten:* their energy learning curves converge with from-scratch models beyond about 160 structures. Our seen-composition curves can be compared on *where* the curve flattens.
- *Why a one-to-one comparison fails:* they have one composition and one ensemble per model, against our many compositions; and they compare fine-tuning with from-scratch training, against our full vs. frozen fine-tuning.
- *Their test set:* it is the same polymorph at the same thermodynamic state. That is in-distribution and comparable only to our seen-composition test, not to the held-out one.

---

## 9. liu2025finetuning (fine-tuning MACE-MP-0 / 0b; preprint)

**Summary.**
- Fine-tuned MACE-MP-0 and MACE-MP-0b (medium, L = 1) with **multi-head fine-tuning**:
  - 400 MPtraj samples, weight 1;
  - the backbone is updated;
  - Adam, lr 5e-4, 200 epochs, EMA 0.99, loss ratio 1-10-100 (Sec. 5.1, p. 14).
- Systems:
  - elemental Li, Mo, Ni, Cu, Si, Ge;
  - Si (full vs. filtered dataset);
  - Fe and W dislocations;
  - NbAlMoTiZr high-entropy alloy (HEA);
  - molten LiCl (PBE-D3).
- Foundation models have 20–80% errors on elastic and defect properties.
- Fine-tuning brings lattice parameters within 0.1–2% and elastic constants typically within 10%. For bcc/fcc vacancy energetics it does not beat ACE trained from scratch (p. 4–5).
- On a messy Si dataset, fine-tuning "struggles to converge". A filtered subset fixes it (p. 5–6).
- HEA test MAE, foundation models vs. fine-tuned (Table 5, p. 10):
  - energy 58.6–63.8 → 13.8 meV/atom;
  - force 102–132 → 20 meV/Å.
- LiCl density and diffusivities improve after fine-tuning (p. 11–12).
- Foundation-model Si defect energies are underestimated by 40–60% (Table 3, p. 7), consistent with softening, although the paper does not use that word.

**Verbatim quotes.**
> "Fine-tuning on task-specific datasets enhances accuracy and, in some cases, outperforms models trained from scratch." (Abstract, p. 1)

> "The current implementation of multi-head fine-tuning, as well as the fine-tuning method that is being used in this work, allows the update of parameters of the common backbone." (Sec. 2.3, p. 3)

> "However, on smaller or simpler datasets, it may offer little advantage over training from scratch." (Sec. 3.1, p. 5)

> "Fine-tuning with the full dataset struggles to converge" (Sec. 3.2, p. 5)

> "The number of MPtraj samples used in the multi-head fine-tuning algorithm was fixed at 400, with a corresponding weight of 1." (Sec. 5.1, p. 14)

**Cite for.**
- **Intro (supporting citation only):** fine-tuning MACE-MP-0/0b improves task accuracy across metals, alloys and an ionic melt.
- **Discussion:** data quality and selection matter. Noisy or heterogeneous fine-tuning data can stall convergence.

**Do NOT cite for.**
- Fine-tuning reliably beating from-scratch training. Their wording is "in some cases" and "can sometimes match or slightly surpass".
- Forgetting, OOD compositions, or frozen fine-tuning. None were tested.
- b3 behaviour. They used MP-0 and 0b only.
- Strong claims generally. It is a non-peer-reviewed preprint.

**Comparison to our results.**
- *Setting:* medium model, lr 5e-4, multihead with a small replay set (400) vs. our single-head lr 1e-4. Nearest for model size; different protocol.
- *Ionic system:* their only ionic case is molten LiCl compared against experiment, so there is no like-for-like ionic-solid comparison.
- *Data quality:* their dataset-quality point is relevant if some of our frame sources (e.g. different POTCARs) behave like their unfiltered Si data.

---

## 10. focassio2025performance (uMLIPs on surfaces)

**Summary.**
- Zero-shot MACE (MP-0 **L = 2**, 2024-01-07), CHGNet 0.3.0 and M3GNet-DIRECT were evaluated on 1,497 MP elemental surfaces (73 elements).
- All three mostly **underestimate surface energies** (softening, citing Deng).
- Errors correlate with the slab total-energy error, which reflects distance from the bulk-dominated training data (p. 3).
- For Ni, Cu, Li, Mo, Si and Ge (Table I, p. 8), MACE fine-tuned on the Zuo et al. dataset (1,402 structures, 200 epochs):
  - surface-energy RMSE 0.351 → 0.223 J/m²;
  - bulk total-energy RMSE 0.0856 → 0.0464 eV/atom;
  - performance similar to specialized MTP/NequIP and to MACE trained from scratch (0.214 J/m²).
- Fine-tuning *worsened* Ge bulk structures and worsened surface total energies for most elements (p. 8).
- No MLIP reproduced the ordering of the lowest-energy surfaces: model errors of 0.2–0.7 J/m² against differences of 0.01–0.1 J/m² (p. 8).

**Verbatim quotes.**
> "We find that the out-of-the-box foundation models have significant shortcomings in this task, with errors correlated to the total energy of surface simulations, having an out-of-domain distance from the training dataset." (Abstract, p. 1)

> "The three UIPs mostly underestimate the surface energy with few cases of overestimation." (Sec. II B, p. 3)

> "It is noticeable how fine-tuning should be performed with care." (Sec. II D 2, p. 8)

> "After fine-tuning, MACE [FT] decreased its performance on germanium (Ge) bulk structures." (Sec. II D 2, p. 8)

> "the most important aspect is the coverage of the training dataset to the target space, composed of both chemistry and structure." (Sec. III, p. 9)

**Cite for.**
- **Intro:** uMLIPs degrade on configurations outside the MPtrj distribution, with underestimation (softening) as the dominant error sign.
- **Discussion:** fine-tuning can improve the target property while worsening a related quantity, and coverage of the target space is the key factor.
- **Discussion:** a reminder that errors larger than the energy differences that matter (here, surface ordering) make rankings unreliable. This is relevant to reaction energies.

**Do NOT cite for.**
- MACE-MP-0b3 or medium-model numbers. They used the L = 2 model.
- Ionic compounds. All systems are elemental.
- Forgetting. They did not evaluate the fine-tuned model on MPtrj.

**Comparison to our results.**
- *Overall pattern:* their pattern of large in-target gains plus mixed side effects (Ge bulk got worse) is qualitatively similar to our pattern (gains on seen compositions plus Li-family reaction-energy degradation).
- *Different "side":* their side effect is on a different structure type of the *same element*, while ours is on unseen compositions.
- *Surface-ordering point:* their observation that errors exceed relevant energy differences is a good template. Compare our reaction-energy errors with the spread of reaction energies before calling a change meaningful.

---

## 11. meredig2018can (LOCO CV)

**Summary.**
- Random k-fold CV overestimates performance for materials discovery. It assumes uniform sampling, but materials datasets are clustered, so a single relative of a test compound acts as a "lookup table" (p. 820).
- **LOCO CV, exactly as defined (p. 821):**
  1. normalize the input features;
  2. for n runs, shuffle, run k-means with k = 2…10, and for each cluster hold it out and train on the other k−1;
  3. summarize by the median and standard deviation across k.
  - Alternatively, X-means/G-means or a silhouette threshold can be used to pick a single k.
- LOCO Pearson R values are "considerably lower" than traditional CV:
  - superconductors log Tc: RF R 0.30 (LOCO) vs. 0.87 (CV);
  - steel fatigue: 0.24 vs. 0.99 (Table 2, p. 823).
- A 1NN lookup baseline is essential context.
- The difficulty of extrapolating between clusters "provides motivation for further work in transfer learning" (p. 824).
- Models are composition-feature regressors (Magpie features with RF, ridge and 1NN), not interatomic potentials.

**Verbatim quotes.**
> "Traditional machine learning (ML) metrics overestimate model performance for materials discovery." (Abstract, p. 819)

> "if a single derivative compound exists in our training set, it serves as an effective “lookup table” for predicting the performance of all of its nearby relatives." (p. 820)

> "we propose LOCO CV, a cluster-based (i.e., similarity-driven) approach to separating datasets into training and test splits." (p. 821)

> "We note that LOCO CV R values are considerably lower across these benchmarks than their traditional CV counterparts" (Table 2 caption, p. 823)

> "the general difficulty for ML to extrapolate from one cluster (or physical regime) to another provides motivation for further work in transfer learning" (p. 824)

**Cite for.**
- **Methods/Background:** why a random frame split overstates generalization, and why we hold out whole compositions. Write that our split is *in the spirit of* LOCO CV.
- **Discussion:** the "lookup table" effect, used to explain why our held-out ternaries are only partly OOD. Their binaries (and the same antiperovskite structure type) stay in training.

**Do NOT cite for.**
- The claim that our split *is* LOCO CV. Ours is one fixed, hand-chosen hold-out:
  - no k-means on normalized features;
  - no sweep over k = 2–10;
  - no median/standard deviation across folds;
  - one set (SCN) chosen after seeing zero-shot errors.
- Anything about interatomic potentials, forces or energies of configurations.

**Comparison to our results.**
- Their LOCO-vs-random gap (e.g. R 0.30 vs. 0.87) is the classic precedent for our large gap between seen and held-out errors.
- The quantities are not comparable: Pearson R of a property regressor vs. our MAE of an MLIP.
- Their "lookup table" mechanism suggests that our held-out improvement may come from shared sub-units (binary references, common anions/cations) rather than real extrapolation.

---

## 12. li2025probing (OOD generalization in materials ML)

**Summary.**
- More than 700 OOD tasks: leave-one-element / period / group / space-group / point-group / crystal-system out, on JARVIS, MP and OQMD formation energies.
- Models: RF, XGB, GMP-NN, ALIGNN and LLM-Prop, all **trained from scratch as property predictors**.
- Most heuristic OOD tasks are easy. For example, 85% of leave-one-element-out tasks give ALIGNN R² > 0.95 on MP.
- UMAP plus kernel-density analysis shows that most such test data lie *inside* the training representation domain ("statistically OOD" but "representationally ID").
- Hard tasks (H, F, O) show **systematic biases** that a linear correction can address (p. 2).
- For representationally OOD tasks, more training data or longer training gives marginal or adverse effects, against neural scaling:
  - leave-F-out MAE worsens from 10² to 10⁵ training points;
  - leave-H-out MAE rises 5-fold from 10⁴ to 10⁶ (p. 6).

**Verbatim quotes.**
> "For these challenging tasks, increasing training size or time yields limited or adverse effects, contrary to traditional neural scaling trends." (Abstract, p. 1)

> "Our findings highlight that most OOD tests reflect interpolation, not true extrapolation, leading to overestimations of generalizability and scaling benefits." (Abstract, p. 1)

> "A test set is considered statistically OOD if the statistical distribution of one or more attributes differs from the training set, whereas a test set is considered representationally OOD if the test data are outside the region of the training set when viewed from the highdimensional representation space." (p. 5)

> "neural scaling laws are found to be valid only for representationally ID generalization, while the scaling effects are marginally beneficial or even adverse for representationally OOD generalization." (p. 5)

> "Similar systematic biases, which can be addressed by simple linear corrections, have also been reported elsewhere for OOD property predictions" (p. 2)

**Cite for.**
- **Methods:** defining OOD precisely. Our held-out set is statistically OOD by composition. Whether it is representationally OOD is not established unless we check MACE descriptors.
- **Discussion:** a published precedent that adding data helps much less, or not at all, for test data outside the training representation. It frames our early-saturating held-out curve as *consistent with* this, as a hypothesis.
- **Discussion:** OOD errors can be dominated by systematic, linearly correctable bias (links to Deng).

**Do NOT cite for.**
- MLIP fine-tuning behaviour. All their models are property predictors trained from scratch on formation energy.
- The claim that our held-out compositions are "truly" or "representationally" OOD without a descriptor-space check.
- The claim that more data *hurts* our held-out set. Ours saturates; it does not degrade, apart from the Li-family reaction-energy issue, which is a different quantity.

**Comparison to our results.**
- *Shape of the curve:* our early-saturating held-out learning curve looks like their "limited" OOD scaling.
- *Why it is only qualitative:*
  - our x-axis is fine-tuning data from *other* compositions added to a pretrained model; theirs is from-scratch training-set size;
  - our metric is MLIP energy/force MAE, theirs is formation-energy MAE/R²;
  - we have not shown our held-out set is representationally OOD.
- *Suggested analysis:* if feasible, compute kernel density of the held-out frames in the MACE descriptor space of the training frames, to say which regime we are in.
- **Correction to literature_notes.md:** its sentence "Your flat held-out learning curve is a fine-tuning-scale example of the same effect" overclaims; use "consistent with". The "~5%" held-out gain cited there is out of date; it is now ~19%.

---

## 13. omee2024structure (structure-based OOD benchmark)

**Summary.**
- Eight GNN property predictors (CGCNN, SchNet, MEGNet, DimeNet++, ALIGNN, DeeperGATGNN, coGN, coNGN).
- Three MatBench datasets: dielectric, log shear modulus, and Castelli **perovskite** formation energies.
- Five OOD split types, 50 folds each:
  - LOCO via k-means on OFM features;
  - SparseX/SparseY single/cluster targets in low-density regions.
- Random splits give "artificially high" performance because datasets are redundant.
- On average all models do worse OOD than their MatBench i.i.d. baselines. Degradation relative to MatBench SOTA ranges from −0.83% to −5,568% (p. 8–9).
- A few clusters dominate the OOD MAE (p. 6–7).
- MatBench leaders (coGN/coNGN) are not the most robust OOD.

**Verbatim quotes.**
> "Traditional performance evaluation of materials property prediction models through the random splitting of the dataset frequently results in artificially high-performance assessments due to the inherent redundancy of typical material datasets." (Abstract, p. 1)

> "While enhancing the widely employed random splitting method to mitigate performance overestimation, it still incorporates all samples, especially those located in densely redundant areas. This implies that it retains a susceptibility to some degree of overestimation." (Sec. "OOD test set generation", LOCO paragraph, p. 4)

> "showed that only a few clusters are responsible for the overall MAE of each algorithm" (p. 6)

**Cite for.**
- **Methods/Background:** a second source, after Meredig, that random splits overestimate performance and that cluster/leave-out splits are the standard remedy.
- **Discussion:** OOD error is often dominated by a few hard clusters. This motivates reporting per-composition held-out errors, not only the mean, for example to separate out the Li family.
- **Discussion:** even LOCO can still overestimate.

**Do NOT cite for.**
- Interatomic potentials or fine-tuning. These are property GNNs trained from scratch.
- Antiperovskites. The "perovskites" dataset is Castelli's ABO3/perovskite formation energies.
- The best OOD model for us.

**Comparison to our results.**
- Only methodological.
- Their observation that a few clusters dominate the error matches the idea that our held-out mean may be driven by particular families (e.g. Li or SCN). Per-family breakdowns are the honest way to report this.
- Their numbers (property MAEs, percentage degradation versus MatBench) cannot be compared with ours.

---

## 14. riebesell2025framework (Matbench Discovery)

**Summary.**
- A prospective benchmark: train on MP (v2022.10.28 snapshot, which includes MPtrj), test on 215,488 unique-prototype WBM structures (substitution-generated).
- Task: predict the convex-hull distance from the *unrelaxed* structure, scored mainly by classification metrics (F1, DAF).
- Universal interatomic potentials (UIPs) beat energy-only models. In the initial release:
  - eqV2 > Orb > SevenNet > MACE > CHGNet > M3GNet;
  - MACE ("2023-12-03" MACE-MP-0 medium, *not b3*) scores F1 0.669, DAF 3.78, MAE 0.057 eV/atom, RMSE 0.101 eV/atom (Table 1, p. 838).
- Regression metrics can mislead: small errors near the 0 eV/atom hull threshold cause misclassification ("triangle of peril", p. 840).
- All models are biased toward predicting stability. The authors hypothesize this is because MP is enriched in stable materials, which pushes models to assign low energies even to high-energy arrangements (p. 840).
- They argue that retrospective clustering splits can test "artificial or unrepresentative use cases" when large data are available (p. 837).

**Verbatim quotes.**
> "Global metrics such as mean absolute error (MAE), root mean squared error (RMSE) and R2 may provide practitioners with misleading confidence regarding model reliability." (p. 837)

> "retrospective splitting strategies predicated on clustering can end up testing artificial or unrepresentative use cases" (p. 837)

> "We hypothesize that this error asymmetry arises from the MP training set’s uncharacteristically high proportion of stable materials, causing statistical models trained on it to be biased towards assigning low energies even to high-energy atomic arrangements." (p. 840)

> "we report results for the ‘2023-12-03’ version commonly called ‘MACE-MP-0 (medium)’" (Methods, p. 843)

> "even composition-only models are capable of predicting DFT formation energies with useful accuracy. However, when tasking those same models with predicting decomposition enthalpy, performance deteriorated sharply." (Methods, p. 841)

**Cite for.**
- **Intro:** uMLIP quality is usually judged on broad, MP-derived benchmarks such as convex-hull stability on WBM, not on narrow chemical families.
- **Discussion (metrics):** low MAE does not guarantee correct energy *differences*. Formation-energy accuracy does not imply decomposition-enthalpy (reaction-energy-like) accuracy. This supports reporting reaction energies alongside per-atom MAE.
- **Discussion:** an independent statement of a low-energy bias for high-energy arrangements in MP-trained models, consistent with Deng's softening.
- **Methods (caveat):** a counterpoint that clustering-based hold-outs can be unrepresentative.

**Do NOT cite for.**
- MACE-MP-0b3 leaderboard numbers. The paper reports the 2023-12-03 MP-0 medium.
- Fine-tuning, forgetting, or force accuracy.
- The claim that MACE is the best uMLIP. It ranked 4th of the UIPs in this release.

**Comparison to our results.**
- *Reaction energies:* their formation-energy vs. decomposition-enthalpy contrast (from their cited ref. 14) is the closest conceptual support for why our reaction energies can degrade while per-atom MAE improves.
- *Bias direction:* their low-energy bias for high-energy arrangements matches the sign expected from softening.
- *What is not comparable:* no numerical comparison. Their metrics are hull-distance classification on WBM, ours are MLIP errors on AIMD frames.

---

## Synthesis: what the cluster says that frames our results

- **Fine-tuning MACE-MP is expected to be data-efficient on in-distribution test data.** Typical figures:
  - about 100 configurations per application (batatia2025foundation);
  - 10–20% of a few-thousand-frame dataset (radova2025finetuning);
  - 50–160 structures for ice (kaur2025dataefficient).

  mohandas2026steels shows a fit to the target within a few epochs, but with 10,400 frames, so it is not evidence of data efficiency.

  Our large seen-composition gain *replicates* this; it is not new.
- **A mechanism exists for why it is cheap.** A large part of zero-shot uMLIP error is systematic PES softening:
  - deng2025systematic: slope < 1 for >90% of WBM compounds; a single linear correction gives about 15%;
  - focassio2025performance and mohandas2026steels: energy underprediction off-equilibrium;
  - riebesell2025framework: low-energy bias.

  Whether our zero-shot antiperovskite forces are softened is checkable (force-slope fit) and should be checked rather than assumed.
- **Hypothesis for the ~19% held-out gain and its early saturation.** These would fit if the transferable part of fine-tuning is mainly a systematic, composition-independent correction (deng2025systematic's ~15%; li2025probing's "systematic biases ... linear corrections"). The remaining held-out error would then be composition-specific and not reducible by more data from other compositions (li2025probing). This is a hypothesis to test, not a literature finding about our system.
- **Our held-out split is OOD by composition only.** Binaries and the structure type stay in training, so the meredig2018can "lookup table" effect applies and li2025probing would call the set statistically, not necessarily representationally, OOD.
  - It is "in the spirit of" LOCO CV (meredig2018can, omee2024structure), not LOCO CV: one fixed hand-chosen split, no k-means, no sweep over k.
  - riebesell2025framework warns that clustering splits can also be unrepresentative.
- **Full > frozen is consistent with the only MACE-MP freezing study.**
  - radova2025finetuning found f4 ≈ f0 > f5 on H2/Cu, and f4 converging faster than f5 for data farther from MPtrj.
  - kim2025forgetting found output-only freezing learns the target poorly (in SevenNet).
  - In kirkpatrick2017overcoming's terms, hard constraints trade plasticity for stability.

  None of these tested freeze 5 on held-out compositions, which is where our comparison adds something.
- **Freezing is not an established forgetting remedy for MACE.**
  - radova2025finetuning says freezing "inevitably reduces the transferability".
  - mohandas2026steels found freezing did not reduce MPtrj forgetting for mace-medium-mp0b3 (4.59 eV/atom).
  - kim2025forgetting found output-only freezing still forgot.

  The published remedies are replay and multihead replay (batatia2025foundation; liu2025finetuning uses 400 MPtraj samples) and EWC/reEWC (kirkpatrick2017overcoming, kim2025forgetting).
- **What "forgetting" means, and which sense applies to us.**
  - Three papers define forgetting only as degraded performance on the *pretraining distribution* or *other tasks*, which we did not measure:
    - Kirkpatrick: old-task accuracy;
    - Batatia: forgetting ratio on other tasks;
    - Mohandas: MPtrj-subset RMSE.
  - kim2025forgetting uses that sense too (sMPtrj loss), but *also* uses "forgetting" for higher energy/force MAEs, relative to the pretrained model, on unseen same-family compositions after naive fine-tuning (126 argyrodites, p. 10). It reports that replay and EWC reduce this.
  - Our Li-family reaction-energy degradation can therefore be called forgetting **in the sense of kim2025forgetting**, citing replay/EWC as untested remedies.
  - Do not claim forgetting in the Batatia/Mohandas sense without an MPtrj-subset or out-of-family evaluation.
  - Kim measured MAEs, not reaction energies, and used SevenNet-0, so it is a precedent, not a quantitative match.
- **Naive fine-tuning of our exact base model can forget badly outside the family** (mohandas2026steels: 4.63 eV/atom on MPtrj after Fe-only fine-tuning, with no lr effect for MACE). Our models should therefore not be presented as general-purpose after fine-tuning.
- **Element and motif coverage controls transfer.**
  - kim2025forgetting: naive fine-tuning improves only elements in the fine-tuning set; transfer is strongest for shared motifs such as PS4.
  - focassio2025performance: coverage of the target space is "the most important aspect".

  A per-element or per-family breakdown of held-out errors is the natural check, and it may explain why the Li family behaves differently.
- **Separate *reference drift* from PES damage with forces and with balanced reactions.**
  - A constant per-element energy shift (isolated-atom E0s: batatia2025foundation App. C.2.1, kovacs2023evaluation; Kim's "nearly constant shift in atomic energies"; Mohandas's MP-settings energy offset) cancels exactly in a stoichiometrically balanced reaction energy.
  - So reference drift can only explain our Li-family degradation if the shift is *not* a per-element constant, for example the binary reference phases being refit differently from the ternaries.
  - kovacs2023evaluation's warning about relative energies across heterogeneous systems is a mechanism of this kind.
  - If Li-family forces did not degrade, PES damage is less likely.
- **Per-atom MAE is not enough to judge energy differences.**
  - riebesell2025framework: formation-energy accuracy does not imply decomposition-enthalpy accuracy; regression metrics mislead near decision thresholds.
  - focassio2025performance: errors of 0.2–0.7 J/m² against 0.01–0.1 J/m² ordering differences.

  This justifies reporting reaction energies alongside MAE, and comparing reaction-energy errors with the spread of reaction energies.
- **Version caveat for every numeric citation.**
  - Only mohandas2026steels and batatia2025foundation use MACE-MP-0b3 (medium).
  - radova2025finetuning mostly small; kaur2025dataefficient large MP-0; liu2025finetuning MP-0/0b medium.
  - deng2025systematic and riebesell2025framework use 2023-12-03 MP-0 medium; focassio2025performance uses L = 2.
  - kim2025forgetting uses SevenNet-0, not MACE-MP.

  Phrase cross-paper numbers as *for MACE-MP-0 (version X)*.
