# Cluster C: antiperovskite domain background and DFT tooling (claims file)

Read 2026-11-29 from the full-text extracts in `pdfs/txt/` (each `[pN]` marker = PDF page N).
Page numbers below are **journal pages** where the PDF is the typeset version. Two PDFs are author
manuscripts/preprints without journal pagination (wang2020hydroxyl, yin2020synthesis): for those, "ms p. N" = PDF page N.
Supporting Information was **not** available for any paper; claims that live only in an SI are marked as such.

Quote conventions: wording is verbatim from the extract, except that (i) PDF ligatures are normalised, (ii) inline reference
numbers are dropped (e.g. Xia "0 K,118,163,195" -> "0 K"), (iii) superscript exponents lost in extraction are written "10^2",
(iv) "..." marks omissions and "[...]" marks my insertions. Where the extract was garbled, the sentence was re-read from the PDF page image (noted).

---

## Quick answers to the key questions

**Q1. Are Li3OCl / Li3OBr thermodynamically metastable vs Li2O + LiX in DFT? Sign and size?**
Yes. Every source that addresses it says the antiperovskite lies *above* the Li2O + LiX tie line at 0 K. Sign convention, explicitly:
- E(Li3OCl) − [E(Li2O) + E(LiCl)] = **+22 meV/atom** (Emly) = energy above hull.
- ΔE of the reaction Li3OCl -> Li2O + LiCl, as written = **−22 meV/atom** (decomposition is downhill).
- Fang's 13.9 / 25.8 / 39.4 / 58.8 meV/atom are "formation energies" for the formation direction (LiX + Li2O -> Li3OX), reported as positive numbers, i.e. formation is uphill by that amount. Map these onto whatever sign convention the report uses for its 42 reactions.
- Li3OCl: **22 meV/atom** (Emly 2013, PBE-PAW, 600 eV; p. 4665). **13.9 meV/atom** (Fang 2017 quoting Zhang et al. PRB 2013; p. 11047). Xia review: E_hull "only 13−22 meV per atom at 0 K" (p. 3792).
- Li3OBr: **25.8 meV/atom** (Fang 2017 quoting Zhang 2013; p. 11047). Emly states Li3OBr is likewise metastable but gives **no number** for it.
- Finite T: Xia (p. 3792) reports quasi-harmonic ΔG(Li3OCl) turns negative above ~480 K (attributed to its refs 119/26, not original to Xia).
- Li5OCl3 (another Li–O–Cl phase) decomposes to LiCl + Li2O with 136 meV/atom (Emly p. 4665) — useful as an order-of-magnitude contrast.
- Practical consequence for our report: the reference decomposition energies are tens of meV/atom, the same order as typical MLIP energy errors, so reaction-energy error is a demanding metric. (That inference is ours; Emly/Xia only supply the numbers.)

**Q2. Coverage map (what each in-cluster paper actually covers)**

| Topic in our dataset | Papers that cover it (verified in text) | Notes |
|---|---|---|
| Li3OX | zhao2012 (expt, Cl/Br), emly2013 (DFT, Cl/Br), xia2022, deng2021, binfaheem2026 (Cl/Br ML) | Li3OF/Li3OI: only in passing (Zhao proposes F–I; Deng p. 11 "Li3OI ... predicted to be thermodynamic unstable") |
| Na3OX | zhu2016 (Na3OBr, Na4OI2), sun2019 (Na3OX conductivity context), deng2021, xia2022, wang2020 (mentions Na3OI as stable endmember) | Deng pp. 11–12: Na3OCl "predicted to be thermodynamically ... metastable ... and dynamically unstable ... at 0 K", stabilised by octahedral tilts. Note wang2020 says Na3OI "is stable" — the sources disagree on Na endmember stability |
| K3OX | **zheng2021k3oi only** (K3OI; lists ICSD K3OX X = Au, Cl, Br, I, NO2, CN) | Xia and Deng do **not** cover K antiperovskites (K+ appears only in Xia's radius table) |
| Li2OHCl | wang2020hydroxyl, deng2021, xia2022 | Xia: Li2(OH)Cl E_hull 10 meV/atom (p. 3792) |
| Na2OHX | **wang2020 mentions Na2OHI** in one sentence (ms p. 22: ~10^2 higher conductivity than Na3OI, data in its SI Fig. S7) | No in-cluster paper studies Na2OHCl/Br. External: Pham et al. 2023 (amorphous Na3−xOHxCl, see gap section) |
| K2OHX | **none** | Gap search below: no prior report found |
| Na3SX / Na3SeX / Na3TeX (chalcogen on the O site) | yin2020 (Na3SI, Li3SI only; synthesis failed), guan2024 (chalcogen B-sites in its screen, e.g. Na3BH4Y, Na3AlH4Y with Y = S, Se, Te) | **No paper here studies Na3SeX or Na3TeX halides.** Deng/Xia cover M3HCh (H on the octahedral site, Ch on the A site), which is a different arrangement |
| Na3O(BH4) | sun2019 (synthesis + DFT), guan2024 (E_hull 0.084 eV/atom), xia2022, deng2021 | |
| Na2OH(BH4) | none | |
| Na3O(CN) | xia2022 (reported "nearly 30 years ago" with Na3O(NO2), its ref 98, 1990), zheng2021 (K3O(CN) in ICSD) | Guan includes CN− in its candidate list |
| NO2 / NO3 / BF4 | xia2022 & deng2021 (Na3ONO2, 3.7×10^-4 S/cm at 212 °C, Deng p. 7), fang2017 (Li3SBF4, Li3S(BF4)0.5Cl0.5), sun2019 (Na3SBF4 synthesis failed), guan2024 (BF4 in screen) | No NO3− antiperovskite in any paper here (grep of all cluster txts: Deng p. 20 (perspective) only lists NO3− as a possible substituent "may enhance the air stability"; Zheng uses KNO3 as a reagent) |
| SCN | **none as an antiperovskite**. Xia mentions SCN− only as a perovskite X-site ligand and in a radius table | Gap search below: no prior report found |
| ML potentials on antiperovskites | binfaheem2026 (MACE, Li3OCl1−xBrx), guan2024 (MTP, Na3ClSO4) | Neither uses a foundation model or fine-tuning |

---

## Per-paper notes

### binfaheem2026volcano — Bin Faheem & Li, Adv. Mater. 38, e75492 (2026)
**Verified summary.** A MACE potential (v0.3.12; hidden irreps 64x0e+64x1o+64x2e, correlation order 3, l_max = 3, 6 Å cutoff;
isolated-atom energies as references; E:F loss weights 1:100, raised to 1000 for energy at SWA epoch 400; up to 500 epochs) trained
**on its own DFT data for one chemical family, Li3OCl1−xBrx (x = 0–1)** (pp. 2, 8). Data: VASP, PAW, PBE, 600 eV, Γ-centred 3×3×3,
Gaussian smearing 0.05 eV (p. 8). Dataset built by RAG random structures (6000 picked from ~12 000) -> MD sampling 1–2000 K (24 300)
-> NPT −0.5 to 4.5 GPa (26 637) -> defect RAG step (+2000) = **28 637 structures** (p. 8). Active learning with a 4-model ensemble,
selecting 0.05 < σ_f < 0.25 eV/Å (p. 8). Random 80:10:10 split; test RMSE **1.43 meV/atom, 28.48 meV/Å** (p. 2). Separate
GB/defect/amorphous validation (1106 + 1350 + 1590 structures; p. 8) gives max RMSE **2.60 meV/atom, 56.2 meV/Å** (p. 3). Application:
LAMMPS MD of grain boundaries (>1920 atoms, 8 ns) -> "volcano" between GB amorphicity and a bottleneck Li+ flux (pp. 4–6).
Binary reference phases Li, LiBr, LiCl, Li2O are outside its training set; chemical potentials were taken from literature (p. 9).
**No foundation model, pretraining or fine-tuning is mentioned anywhere in the text**, so "trained from scratch" is a fair reading,
but it is an inference from absence.

**How it differs from ours.** (i) Single family (Li3OCl1−xBrx) vs our multi-cation (Li/Na/K), multi-anion, cluster-anion set;
(ii) bespoke model on ~28.6k frames vs fine-tuning a pretrained foundation MACE on far fewer frames; (iii) random-split test set
from the same family vs our held-out compositions; (iv) it never evaluates decomposition/reaction energies — binaries are explicitly
outside its training data; (v) reports RMSE (we report MAE — not directly comparable); (vi) its goal is MD transport at GBs, ours is
static accuracy/transfer.

**Quotes.**
- "The resulting RMSE values were 1.43 meV atom−1 for energies and 28.48 meV Å−1 for forces, indicating high model accuracy." (p. 2)
- "The final training dataset consisted of 28 637 structures." (p. 8, §4.3)
- "Chemical potentials were taken from previous work [64–68], since their direct calculation requires reference phases (Li, LiBr, LiCl, and Li2O) that lie outside the Li3OCl1−xBrx training and mainly serve to set the absolute scale for the formation energies." (p. 9, §4.6)
- "Although the present conclusions are established for the Li3OCl1-xBrx oxyhalide system, the developed methodology ... provides a general framework" (p. 7)

**Cite for.** Intro (closest prior MLIP work on antiperovskites; MACE already used for this family); Discussion (data-cost
contrast: ~28.6k bespoke frames; binaries outside training -> our reaction-energy test addresses something it did not).
**Do NOT cite for.** Fine-tuning, foundation models, Na/K/OH/cluster antiperovskites, reaction energies, MAE numbers.

### emly2013phase — Emly, Kioupakis, Van der Ven, Chem. Mater. 25, 4663–4670 (2013)
**Verified summary.** DFT (VASP, PAW, PBE, 600 eV; p. 4664) + cluster expansion/Monte Carlo. Li3OCl decomposes to LiCl + Li2O with
**22 meV/atom** (p. 4665); Li3OBr is also metastable (no number given). Li3OX is stable only if Li2O formation is kinetically
suppressed (p. 4665). Predicted a = 3.90 / 4.00 Å vs expt 3.91 / 4.02 Å (p. 4665). Cl/Br mixing energies ~5 meV/f.u., full solid
solution at and above RT (p. 4665). HSE06 gaps 6.39 / 5.84 eV (p. 4666). Frenkel energy 1.94 eV (6×6×6 cell; p. 4667). Vacancy hop
340 meV (Cl) / 375 meV (Br); interstitial-dumbbell hop 170 / 175 meV (pp. 4667–4668). Electrochemical decomposition above ~2.55 V
assuming Li2O suppression (p. 4665–4666).

**Quotes.**
- "Our first-principles analysis of phase stability predicts that antiperovskite Li3OCl (Li3OBr) is metastable relative to Li2O and LiCl (LiBr) at room temperature." (abstract, p. 4663)
- "In thermodynamic equilibrium, the antiperovskite Li3OCl phase ... will therefore decompose into a two-phase mixture of LiCl and Li2O. The change in energy per atom for this decomposition is 22 meV." (p. 4665)
- "Similar to Li3OCl, the antiperovskite Li3OBr is only stable if Li2O is kinetically prevented from forming" (p. 4665)
- "First-principles energies were calculated using density functional theory (DFT) as implemented in the Vienna Ab Initio Simulation Package (VASP), using projector augmented wave pseudopotentials within the generalized gradient approximation as parametrized by Perdew, Burke, and Ernzerhof." (p. 4664)

**Cite for.** Methods/Results (decomposition reaction Li3OCl -> Li2O + LiCl is a meaningful, small, positive PBE quantity; PBE
same functional family as ours); Discussion (MLIP reaction-energy errors vs 22 meV/atom scale).
**Do NOT cite for.** A number for Li3OBr; Na/K compounds; finite-T stability (only 0 K energies + cluster-expansion MC for Cl/Br mixing).

### zhao2012superionic — Zhao & Daemen, JACS 134, 15042–15047 (2012)
**Verified summary.** Experimental. First report of Li3OCl and Li3O(Cl,Br) (LiRAP). a = 3.91 / 4.02 Å (p. 15044).
RT σ = **0.85×10⁻³ S/cm (Li3OCl), 1.94×10⁻³ S/cm (Li3OCl0.5Br0.5)**; Ea 0.26 / 0.18 eV (p. 15045). Early samples 10⁻⁷ S/cm before
vacuum annealing (p. 15046) — strongly preparation-dependent. Melting 282 °C (Li3OCl). No DFT.
**Quotes.**
- "Here we present a novel class of solid electrolytes ... lithium-rich anti-perovskites (LiRAP) with ionic conductivity of σ > 10−3 S/cm at room temperature and activation energy of 0.2−0.3 eV." (abstract, p. 15042)
- "To the best of our knowledge, the Li3OCl anti-perovskite is reported here for the first time" (p. 15043)
- "Our measurements of ionic conductivity at room temperature derive the values of 0.85 × 10−3 S/cm for the end member Li3OCl anti-perovskite and 1.94 × 10−3 S/cm for the 50/50 mixed phase of Li3OCl0.5Br0.5 anti-perovskite, respectively. These values boost to 4.82 × 10−3 S/cm and 6.05 × 10−3 S/cm as temperature increases to T = 250 °C." (p. 15045; garbled in the txt, re-read from the PDF page image)
- "the derived ionic conductivity data are dependent on the sample preparation and measurement processes" (p. 15046)
**Cite for.** Intro (origin of the Li3OX family; conductivity motivation). **Do NOT cite for.** DFT, stability energies, "first antiperovskite conductor" (it credits earlier Li3−n(OHn)X work by Schwering et al.).

### zhu2016sodium — Zhu et al., Inorg. Chem. 55, 5993–5998 (2016)
**Verified summary.** In-situ neutron diffraction + MEM on cubic Na3OBr (Pm-3m, a = 4.5674 Å at 300 K) and layered Na4OI2 (I4/mmm)
(p. 5995). Ea from impedance: **0.680 eV (Na3OBr), 0.646 eV (Na4OI2)** (p. 5995). ~1 % Na+ vacancies (Na2O Schottky) in Na3OBr
(p. 5995). Na hops along ONa6 octahedral edges; Br not involved (pp. 5993, 5995). Modelled Na–Na migration ~0.34 eV in Na3OBr
(p. 5996) — method: **CASTEP LST/QST at the GGA level, 2×2×2 (40-atom) supercell with one Na vacancy** (p. 5997, Experimental Methods).
**Quotes.**
- "In the cubic Na3OBr antiperovskite, the nuclear density distribution maps at 500 K indicate that sodium ions hop within and among oxygen octahedra, and Br− ions are not involved." (abstract, p. 5993)
- "The activation energies for Na3OBr and Na4OI2 are 0.680(18) and 0.646(15) eV, respectively." (Fig. 2 caption, p. 5995)
- "Sodium migration simulations were performed using CASTEP software (LST/QST) at the GGA level of theory." (p. 5997)
**Cite for.** Intro (Na3OX structure/transport; experimental Na antiperovskite). **Do NOT cite for.** RT conductivity values (none given for RT), thermodynamic stability, PBE/VASP.

### sun2019rotational — Sun et al., JACS 141, 5640–5644 (2019)
**Verified summary.** Synthesised cubic Na3OBH4 (Pm-3m, a = 4.632 Å) from Na2O + NaBH4. σ = **4.4×10⁻³ S/cm at RT (300 K), 1.1×10⁻²
S/cm at 328 K, Ea 0.25 eV** (pp. 5640, 5642). "4 orders of magnitude" above Na3OX (which is 10⁻⁶–10⁻⁷ S/cm at RT; p. 5640).
CI-NEB: Na barrier 0.39 eV (Na3OBH4) vs 0.48 eV (Na3OBr); 0.55 eV with BH4 fixed; BH4 rotation barrier ~0.02 eV (p. 5643).
Na3SBH4 and Na3SBF4 syntheses **failed** (p. 5641; tolerance factors 0.76 / 0.86). DFT functional not stated in main text (SI).
**Quotes.**
- "Na3OBH4 exhibits the superionic Na conduction with ionic conductivity of 4.4 × 10−3 S cm−1 at room temperature (1.1 × 10−2 S cm−1 at 328 K) which is 4 orders of magnitude higher than that of antiperovskite Na3OX (X = Cl, Br, I)." (p. 5640)
- "We also find that the nearly free rotation (with a calculated rotation barrier of about 0.02 eV) of BH4 plays a crucial role for the lower Na migration barrier in Na3OBH4 ... Fixing BH4 during the Na migration leads to a much higher barrier (0.55 eV)." (p. 5643)
- "However, the synthesis of antiperovskite Na3SBH4 and Na3SBF4 fails and yields either starting materials or complex mixture" (p. 5641)
**Cite for.** Intro (cluster-anion Na antiperovskite exists and conducts); Discussion (anion rotation couples to cation hops -> molecular anions add rotational degrees of freedom). **Do NOT cite for.** SCN; the claim that cluster anions are hard for uMLIPs (ours); Na2OH(BH4).

### fang2017cluster — Fang & Jena, PNAS 114, 11046–11051 (2017)
**Verified summary.** Computational "super-LRAPs": Li3SAlH4, Li3OBH4, Li3SBF4, Li3S(BF4)0.5Cl0.5. Formation energy (vs binaries) of
Li3SBF4 39.4 meV/atom, Li3OBH4 58.8 meV/atom, and — quoting Zhang et al. 2013 — Li3OCl 13.9, Li3OBr 25.8 meV/atom (p. 11047).
HSE06 gaps 8.5 (Li3SBF4), 7.0 (Li3OBH4), 5.0 eV (Li3SAlH4) (p. 11048). Fixed-volume MD, 2×2×2 + 1 Li vacancy: calculated RT σ
0.14×10⁻² S/cm, Ea 0.210 eV (Li3SBF4); 1.9×10⁻² S/cm, 0.176 eV (Li3S(BF4)0.5Cl0.5) (p. 11050). Headline 10⁻² and >10⁻¹ S/cm are
these values **rescaled by the expt/calc ratio of Li3OCl** (p. 11050). Mechanism: translational + rotational quasi-rigid-unit modes of
the superhalogen (p. 11049). DFT details are in the SI (not on disk); the reference list includes PBE, VASP, Grimme-D2 and B3LYP/Gaussian,
so do not state the functional from the main text.
**Quotes.**
- "The calculated formation energy of Li3SBF4 antiperovskite for the reaction LiBF4 + Li2S → Li3SBF4 is 39.4 meV per atom, which is significantly lower than 58.8 meV per atom of the antiperovskite Li3OBH4 ... and is close to those of Li3OA ... of 13.9 and 25.8 meV per atom for A = Cl and Br, respectively (25)." (p. 11047)
- "the Li+ conductivity in the super-LRAP is triggered by the Li+ vacancy defect and is correlated to the translational and rotational modes of the superhalogen ions." (p. 11049)
- "It is known that the absolute value of the calculated conductivity will be significantly underestimated by the theoretical method here because of the fixed volume in the MD simulations" (p. 11050)
**Cite for.** Intro (cluster-anion antiperovskite design; BF4/BH4); Methods context (positive tens-of-meV formation energies vs binaries are normal for this family). **Do NOT cite for.** Measured conductivities (all computed/rescaled), SCN, Na compounds, PBE settings.

### guan2024datadriven — Guan et al., ACS AMI 16, 70665–70674 (2024)
**Verified summary.** 120 Na3BA + 120 Na3AB candidates (A monovalent: OH, ClO, CN, NO2, NH2, BH4, AlF4, BF4, BCl4, AlH4; B divalent:
SO4, SeO4 clusters **and** monoatomic chalcogens — e.g. Na3BH4Y and Na3AlH4Y with Y = S, Se, Te, and Na3NH2Te appear) (pp. 70667,
70672). Pipeline: tolerance factor -> CALYPSO PSO -> VASP **PBE + Grimme dispersion**, 520 eV, 7×7×7 -> E_hull < **0.084 eV/atom**
(chosen because synthesised **Na3OBH4 has E_hull = 0.084 eV/atom**) -> phonons -> AIMD (pp. 70666–70667). Na3BH4Y (Y = S, Se, Te)
relax to non-antiperovskite structures (p. 70667). Best: Na3BrSO4 39.05 mS/cm (computed RT), Na3ClSO4 9.38, Na3BrSeO4 2.3 mS/cm
(p. 70669). One MTP for Na3ClSO4, 3000 frames, MAE 1.46 meV/atom and 0.05 eV/Å (p. 70669). Freezing SO4 rotation "drastically
suppressed" Na diffusion (p. 70672). **No SCN.** (Minor internal inconsistency: MTP fitted for Na3ClSO4, but text concludes about Na3BrSO4.)
**Quotes.**
- "In this work, Ehull < 0.084 eV/atom is used as the criterion of thermodynamic stability, considering the successful synthesis of Na3OBH4 (Ehull = 0.084 eV/atom) in the experiment." (p. 70667)
- "In addition, Na3BH4Y (Y = S, Se, or Te) transforms into non-AP structures upon structural relaxation" (p. 70667)
- "Figure S10 shows the mean absolute errors (MAEs) in energies (1.46 meV/atom) and forces (0.05 eV/Å) for the fitted MTP of Na3ClSO4." (p. 70669)
- "the sodium diffusion is drastically suppressed in the rigid case." (p. 70672)
**Cite for.** Intro (cluster-anion Na antiperovskite screening; CN/NO2/BH4/BF4 considered); Methods context (PBE(+D) E_hull of a synthesised cluster antiperovskite is ~84 meV/atom — metastability is normal); Discussion (another bespoke, single-composition MLIP). **Do NOT cite for.** SCN, OH-site (Na2OH) compounds, Na3SX halides, plain-PBE numbers (it uses dispersion).

### wang2020hydroxyl — Wang et al., Chem. Mater. 32, 8481–8491 (2020) [PDF is a preprint; "ms p." = PDF page]
**Verified summary.** Li2OHCl: orthorhombic -> cubic transition ~311 K with >10× jump in σ (1.2×10⁻⁵ mS/cm at 37 °C -> 1.4×10⁻³ mS/cm
at 39 °C); Ea 552 meV (cubic) vs 640 meV (orthorhombic) (ms pp. 1, 8). Neutron/MEM/QENS + AIMD (VASP, PBE, PAW, 520 eV, Γ-only, NVT,
100 ps; ms p. 6). Fixing H in AIMD severely suppresses Li MSD -> paddlewheel coupling (ms pp. 19, 23). Single-phase antiperovskite only near
Li2OHCl rather than Li3OCl (ms p. 2). Mentions the Na analogue Na2OHI (ms p. 22).
**Quotes.**
- "the high lithium ion conductivity of cubic Li2OHCl is correlated to “paddlewheel” rotation of the dynamic OH− anion." (abstract, ms p. 1)
- "The Perdew-Burke-Ernzerhof (PBE) exchange-correlation functional was used in combination with the projector augmented wave (PAW) method." (ms p. 6)
- "the present system has a structural analog in the Na3OI/Na2OHI antiperovskites, where, unlike Li3OCl, the fully sodiated endmember Na3OI is stable. The ionic conductivity is about 10^2 higher at the same temperature in Na-deficient Na2OHI than in Na3OI (Figure S7)" (ms p. 22)
- "more recent work including the present study has found that a single phase of the AP structure is obtained only when the composition approaches the formula Li2OHCl." (ms p. 2)
**Cite for.** Intro (hydroxide antiperovskites, OH rotation); Discussion (OH dynamics matter -> hydroxide compositions carry a rotational degree of freedom). OK to cite as "a Na hydroxide analogue (Na2OHI) has been reported" only with the caveat that it is one sentence + SI figure. **Do NOT cite for.** K2OHX; Na2OHCl/Br data; journal page numbers from this PDF (get them from the published version).

### zheng2021k3oi — Zheng et al., JPCL 12, 7120–7126 (2021)
**Verified summary.** Synthesised cubic K3OI (a = 5.307 Å) via 5K + KNO3 + 3KI (p. 7121). Solid–solid transition ~240 °C, σ up 2
orders (217 -> 231 °C); Ea 1.13 eV (low-T) / 1.30 eV (high-T) phase (p. 7121). AIMD: no K diffusion without a K vacancy; DFT a =
5.283 Å with vacancy vs 5.433 Å without (pp. 7121–7122). K2.9Ba0.05OI: **3.5 mS/cm with Ea 0.36 eV above the transition** (high
temperature, not RT; abstract/p. 7123). ICSD bcc-anion K compounds include K3OX (X = Au, Cl, Br, I, NO2, CN) (p. 7120). OH⁻ deliberately
excluded from synthesis (p. 7121). Functional not stated in main text.
**Quotes.**
- "Out of 8699 K-ion crystal structures that are recorded in the Inorganic Crystal Structure Database (ICSD), only 9 of them are with bcc anion sublattices ... These include K3OX (X = Au, Cl, Br, I, NO2, CN)" (p. 7120)
- "A solid−solid phase transition at approximately 240 °C induces an increase in ionic conductivity by 2 orders of magnitude." (abstract, p. 7120)
- "To avoid the possible interference of hydroxide OH− in the synthesized antiperovskite ..., we did not use any hydroxide in the starting reactants" (p. 7121)
- "without the K vacancy, the K-ion diffusion in the structure disappeared" (p. 7122)
**Cite for.** Intro (K3OX exist; K3OI as K-ion electrolyte; K3O(CN) in ICSD). **Do NOT cite for.** K2OHX (it excludes OH), RT conductivity, PBE details.

### yin2020synthesis — Yin et al., Inorg. Chem. 59, 11244–11247 (2020) [PDF is an author manuscript]
**Verified summary.** In-situ synchrotron XRD + DFT/QHA on Ag3SI, Li3SI, Na3SI. Na3SI and Li3SI are **predicted unstable vs the binaries
(Na2S + NaI etc.) at low T but entropically stabilised on heating** (citing its ref 15; ms p. 1, Fig. 1); attempts to make Na3SI/Li3SI
**failed** (ms pp. 1, 3); Ag3SI forms via a shared bcc anion packing (ms p. 2). Does **not** treat Se or Te.
**Quotes.**
- "Na3SI and Li3SI are predicted to be unstable relative to metal chalcogenide and halide reagents at low temperature, but entropic contributions are expected to stabilize them upon heating" (ms p. 1)
- "Unfortunately, preliminary attempts to synthesize Na3SI and Li3SI have not been successful thus far." (ms p. 1)
- "However, in the case of Na3SI and Li3SI, formation of a bcc anion packing of binaries does not occur below the melting points of halides, which hinders the facile formation of the ternary anti-perovskites." (ms p. 3; the PDF has a typo "Na2SI")
**Cite for.** Intro/Methods (chalcohalide Na3SX are hypothetical/metastable in DFT; positive decomposition vs binaries again). **Do NOT cite for.** Na3SeX/Na3TeX, Na3SCl/Br, measured conductivity of Na3SI (none).

### xia2022antiperovskite — Xia et al., Chem. Rev. 122, 3763–3819 (2022) (keyword-searched, key passages read)
**Verified summary.** Review of Li/Na antiperovskite electrolytes. Li3OCl E_hull 13–22 meV/atom at 0 K, Li2(OH)Cl 10 meV/atom, ΔG(Li3OCl)
< 0 above ~480 K (p. 3792). Polyatomic anions NO2, CN, BH4, SO4 experimentally introduced; Na3O(NO2) and Na3O(CN) reported in 1990 (pp. 3778,
3788). Li3OCl edge-path hop 0.367 eV (p. 3784). No K antiperovskite section (K+ only in a radius table, p. 3767), no Na2OHX/K2OHX, no ML.
SCN− appears only (a) in the ionic-radius table (p. 3767), (b) as a perovskite X-site ligand (p. 3772), (c) in a halide-perovskite moisture
discussion (p. 3796) — **never as an antiperovskite composition.**
**Quotes.**
- "Nevertheless, the energy above the hull (Ehull) for Li3OCl is only 13−22 meV per atom at 0 K, which is located in the range of 0−50 meV per atom corresponding to the metastable phase of antiperovskite and perovskite structures" (p. 3792)
- "Proton-rich antiperovskite Li2(OH)Cl is also a metastable phase with the Ehull value of 10 meV per atom." (p. 3792)
- "the first polyatomic ion structure has already been reported in Na3O(NO2) and Na3O(CN) electrolytes nearly 30 years ago." (p. 3778)
- "Up to now, NO2−, CN−, BH4−, and SO42− polyatomic anions have been experimentally introduced into antiperovskite electrolytes" (p. 3788)
**Cite for.** Intro (family review; Na3O(CN) precedent); Methods context (13–22 meV/atom hull range). **Do NOT cite for.** K2OHX, SCN antiperovskites, K antiperovskites, ML.

### deng2021antiperovskite — Deng et al., InfoMat 4, e12252 (2022; online 2021) — NOT in references.bib (BibTeX below)
**Verified summary.** Review of LiRAP/NaRAP electrolytes and other battery uses. States Li3OCl/Li3OBr metastable vs LiX + Li2O (p. 11 of 23);
Li3OI predicted unstable despite t ≈ 1 (p. 11); Na3OCl metastable and dynamically unstable at 0 K, stabilised by tilts (p. 12); rough
correlation of decomposition energy with tolerance factor (p. 11, Fig. 5A); Na3ONO2 3.7×10⁻⁴ S/cm at 212 °C (p. 7); OH bond rotation in
Li2+xOH1−xCl (p. 4); Fang's Na3S(BCl4) (p. 10). No K antiperovskites, SCN, or ML (grep: 0 hits).
Caution: it says Na3OBH4 is "about five orders of magnitude" above Na3OX (p. 6), whereas the primary source (Sun 2019) says 4 — cite Sun for the number.
**Quotes.**
- "the experimentally synthesized antiperovskite Li3OCl and Li3OBr were predicted to be thermodynamically metastable at low temperature, and tend to decompose into a LiCl-Li2O or LiBr-Li2O two-phase mixture." (p. 11)
- "Similar to Li3OCl, the NaRAPs material Na3OCl was also predicted to be thermodynamically ... metastable with the same cohesive energies to Na2O + NaCl and dynamically unstable with negative phonon modes at 0 K; however, the NaRAP materials have been experimentally obtained." (pp. 11–12; the "..." is the Figure 5 caption that splits the sentence across the page break)
- "It reveals a rough correlation that larger tolerance factor of antiperovskite compound corresponds to lower decomposition energy" (p. 11)
**Cite for.** Intro (second family review); Discussion (OH rotation, Na3OCl metastability). **Do NOT cite for.** Numbers that have a primary source; K, SCN, ML.

### jain2013materials — Jain et al., APL Mater. 1, 011002 (2013)
**Verified summary.** Materials Project overview: VASP data for >33 000 compounds (p. 011002-3); reference-reaction corrections across
methods (p. 011002-4); Phase Diagram App and Reaction Calculator (p. 011002-5). **No functional/PAW/cutoff/U details.**
**Quotes.**
- "...contains computed structural, electronic, and energetic data (calculated using the Vienna Ab initio Simulation Package) for over 33 000 compounds" (p. 011002-3).
- "The Materials Project reports more accurate results over such wide chemical spaces by employing separate methodologies (including use of reported experimental data) for different classes of materials, and using a set of reference reactions to connect results from different methods." (p. 011002-4)
- "The Reaction Calculator balances reactions and computes reaction energies between any set of compounds in the database" (p. 011002-5)
**Cite for.** Generic MP citation (e.g. source of binary reference structures, MPtrj lineage). **Do NOT cite for.** PBE/520 eV/MP settings (cite MP docs or the MPtrj/CHGNet paper instead).

### singh2018highthroughput — Singh et al., Chem. Mater. 30, 6983–6991 (2018) — NOT in references.bib
**Verified summary.** HT DFT (VASP, PAW, PBE, 500 eV) of 630 metallic magnetic M3XZ antiperovskites (M = Cr–Ni, Z = C, N) (pp. 6983–6984).
>200 have E_f < 0 but only 22 new ones have ΔE_h < 50 meV/atom (p. 6985) — formation energy vs elements is not enough; hull vs
competing phases matters. Not electrolytes.
**Quotes.**
- "we find more than 200 M3XZ cubic APVs with formation energy Ef < 0. However, only 22 so far unreported compounds fulfill the more restrictive condition for thermodynamic stability ΔEh < 50 meV/atom ... This further emphasizes the need to take into account the competing phases" (p. 6985)
- "We considered the convex hull tolerance of ΔEh < 50 meV/atom by taking into account the approximate temperature effects as well as systematic errors in DFT calculations because of approximations in the exchange-correlation XC functional and numerics." (p. 6984)
**Cite for.** At most, a generic "HT DFT stability screening of antiperovskites" example. **Do NOT cite for.** Anything about electrolytes, alkali, OH, SCN.

---

## Bib entries without PDFs (metadata check only)
`kresse1996efficient` (PRB 54, 11169–11186, 1996, doi 10.1103/physrevb.54.11169), `blochl1994projector` (PRB 50, 17953–17979, 1994),
`kresse1999ultrasoft` (PRB 59, 1758–1775, 1999), `perdew1996generalized` (PRL 77, 3865–3868, 1996): authors, venue, volume, pages, DOI
all match the standard citations. `fu2023forces` (TMLR 2023, arXiv:2210.07237) also has no PDF; metadata looks right (outside this cluster).
Note: the PDFs `deng2021antiperovskite.pdf` and `singh2018highthroughput.pdf` exist but their keys are **not** in references.bib.

---

## Literature gap search (2026-11-29; WebSearch + Crossref)

Searches run: K2OHCl/K2(OH)Cl/K2OHBr antiperovskite; potassium hydroxide halide antiperovskite DFT; Na3O(SCN)/K3O(SCN)/Li3O(SCN);
pseudohalide/thiocyanate antiperovskite; arXiv thiocyanate cluster-anion antiperovskite; plus Na2OHX for context.

**(a) K2OHX (K2OHCl/Br/I): no prior report found.** No paper on a potassium hydroxide-halide antiperovskite turned up.
Nearest verified anchors (none is a K2OHX study — do not cite them *for* K2OHX):
- Gao et al., Nat. Commun. 14, 6807 (2023), doi:10.1038/s41467-023-42385-1 — K+ substituted for [Li2OH]+ clusters in (Li2OH)Cl. Crossref abstract: "we report a lattice manipulation method of replacing [Li2OH]+ clusters with potassium ions in antiperovskite solid-state electrolyte (Li2OH)0.99K0.01Cl, which leads to a remarkable increase in ionic conductivity (4.5 × 10‒3 mS cm‒1, 25 °C)."
- *Metadata only (no abstract obtainable without the ACS site; no paste-ready BibTeX given):* Zheng, Elgin, White, Wu, "Ionic Conductivities of Potassium Antiperovskites K3OX (X = Cl, Br, and I): Bottleneck Tuning vs Anion Polarizability", ACS Appl. Energy Mater. 8(16), 12217–12224 (2025), doi:10.1021/acsaem.5c01720 (Crossref-verified). Read it (PDF reportedly on Sol) before citing for anything beyond its title.
- Okada et al., Dalton Trans. 52, 9026–9031 (2023), doi:10.1039/d3dt01039b — K3HTe and K3FTe. Crossref abstract: "Unlike perovskite oxides, antiperovskites M3HCh and M3FCh (M = Li, Na; Ch = S, Se, Te) mostly retain their ideal cubic structure owing to anionic size flexibility and low-energy phonon modes that promote their ionic conductivity." (Chalcogen on the A site, not our Na3SX arrangement.)

**(b) SCN− antiperovskites: no prior report found.** Nothing on Na3O(SCN), Na3S(SCN), Na2OH(SCN), Li3O(SCN) or K3O(SCN) as an
antiperovskite. SCN− literature found is about *halide perovskites* (MAPbI3/FASnI3 doping, passivation) and LiSCN salt conduction —
not citable for SCN antiperovskites. Xia 2022 only lists SCN− in a radius table and as a perovskite ligand.
**Reproducible queries (2026-11-29), all negative:**
- `https://api.crossref.org/works?query.bibliographic=thiocyanate+antiperovskite&rows=15` — top 15 are all generic antiperovskite SI records (Xia review, K3OI, Na3OI defects, Li2OHCl, Li3SI/Na3SI, magnetic nitrides); none mention SCN.
- `...query.bibliographic=potassium+hydroxide+halide+antiperovskite` — only halide-semiconductor antiperovskites and KOH pharmacopeia entries.
- `...query.bibliographic=K2OHCl+antiperovskite` — same generic list as the SCN query.
- arXiv API `search_query=all:antiperovskite+AND+all:thiocyanate`, `all:antiperovskite+AND+all:SCN`, `all:antiperovskite+AND+all:hydroxide+AND+all:potassium` — totalResults = 0 for each.

**Recommendation:** describe K2OHX and the SCN compounds as hypothetical compositions from our own screening, without a citation;
optionally cite Gao 2023 / Zheng 2021 / Zheng 2025 for "K in antiperovskites" and Xia/Guan/Sun/Fang for "cluster anions".

**Context (Na2OHX, not requested but relevant):** Pham et al., J. Mater. Chem. A 11, 22922–22940 (2023), doi:10.1039/d3ta01373a,
"Unveiling the structure and ion dynamics of amorphous Na3−xOHxCl antiperovskite electrolytes by first-principles molecular dynamics".
Crossref abstract: "Amorphous antiperovskites show potential as solid-state electrolytes due to their versatile properties. Using first-principles molecular dynamics, we reveal the Na3−xOHxCl system's structural complexities, Na ion dynamics, H atom role, and ionic conductivity mechanisms." Amorphous, not crystalline Na2OHCl; title/abstract-level only.

**Recommended addition (cited secondarily by two of our papers, not read by me):** Zhang, Zhao, Chen, "Ab initio study of the stabilities
of and mechanism of superionic transport in lithium-rich antiperovskites", Phys. Rev. B 87, 134303 (2013), doi:10.1103/PhysRevB.87.134303
(Crossref-verified metadata; Crossref has no abstract, and the ADS and APS abstract pages could not be fetched (ADS empty, APS 403),
so **no abstract verified and no paste-ready BibTeX given**). It is the primary source of the 13.9 / 25.8 meV/atom Li3OCl/Li3OBr numbers that Fang 2017 quotes, and
Emly 2013 says it predicted the same metastability. Read it before citing it for a number.

---

## Ready BibTeX (do not paste into references.bib without checking)

```bibtex
@article{deng2021antiperovskite,
  title   = {Anti-perovskite materials for energy storage batteries},
  author  = {Deng, Zhi and Ni, Dixing and Chen, Diancheng and Bian, Ying and Li, Shuai and Wang, Zhaoxiang and Zhao, Yusheng},
  journal = {InfoMat},
  volume  = {4},
  number  = {2},
  pages   = {e12252},
  year    = {2022},
  doi     = {10.1002/inf2.12252}
}

@article{singh2018highthroughput,
  title   = {High-Throughput Screening of Magnetic Antiperovskites},
  author  = {Singh, Harish K. and Zhang, Zeying and Opahle, Ingo and Ohmer, Dominik and Yao, Yugui and Zhang, Hongbin},
  journal = {Chemistry of Materials},
  volume  = {30},
  number  = {20},
  pages   = {6983--6991},
  year    = {2018},
  doi     = {10.1021/acs.chemmater.8b01618}
}

@article{gao2023boosting,
  title   = {Boosting lithium ion conductivity of antiperovskite solid electrolyte by potassium ions substitution for cation clusters},
  author  = {Gao, Lei and Zhang, Xinyu and Zhu, Jinlong and Han, Songbai and Zhang, Hao and Wang, Liping and Zhao, Ruo and Gao, Song and Li, Shuai and Wang, Yonggang and Huang, Dubin and Zhao, Yusheng and Zou, Ruqiang},
  journal = {Nature Communications},
  volume  = {14},
  pages   = {6807},
  year    = {2023},
  doi     = {10.1038/s41467-023-42385-1}
}

@article{okada2023potassium,
  title   = {Potassium-rich antiperovskites {K$_{3}$HTe} and {K$_{3}$FTe} and their structural relation to lithium and sodium counterparts},
  author  = {Okada, Koji and Fujii, Susumu and Tassel, C{\'e}dric and Gao, Shenghan and Ubukata, Hiroki and Pan, Wenli and Yamamoto, Kentaro and Uchimoto, Yoshiharu and Kuwabara, Akihide and Kageyama, Hiroshi},
  journal = {Dalton Transactions},
  volume  = {52},
  number  = {26},
  pages   = {9026--9031},
  year    = {2023},
  doi     = {10.1039/d3dt01039b}
}

@article{pham2023amorphous,
  title   = {Unveiling the structure and ion dynamics of amorphous {Na$_{3-x}$OH$_{x}$Cl} antiperovskite electrolytes by first-principles molecular dynamics},
  author  = {Pham, Tan-Lien and Guerboub, Mohammed and Bouzid, Assil and Boero, Mauro and Massobrio, Carlo and Shin, Young-Han and Ori, Guido},
  journal = {Journal of Materials Chemistry A},
  volume  = {11},
  number  = {42},
  pages   = {22922--22940},
  year    = {2023},
  doi     = {10.1039/d3ta01373a}
}
```

---

## Corrections / caveats to existing `literature_notes.md` (not edited)
Wrong: items 1, 4, 6, 9, 10. Incomplete: 2, 3, 5, 8. Item 7 is an error in Deng itself, not in the notes.

9. **wang2020hydroxyl:** the note says it is "relevant to ... the held-out K2OHX". It is not — the paper covers Li2OHCl (and one sentence on Na2OHI); no potassium.
10. **sun2019rotational:** the note says "Neutron data show D rotation at 300 K". The paper is hedged: the D site data "may reflect the high rotation of D around B atom rather than the fixed D positions even at 300 K" (p. 5641).

1. **zhu2016sodium:** note says the ~0.34 eV model "method is not named in the main text". Wrong — Experimental Methods (p. 5997) names CASTEP LST/QST at the GGA level, 2×2×2 (40-atom) supercell.
2. **guan2024datadriven:** note gives B = SO4, SeO4 only. Incomplete — the screen also places monoatomic chalcogens (S, Se, Te) on the divalent site (Na3BH4Y, Na3AlH4Y, Na3NH2Te). Also worth adding: Na3OBH4 E_hull = 0.084 eV/atom (PBE+D).
3. **xia2022antiperovskite:** "Does NOT cover SCN−" is right for antiperovskites, but Xia does mention SCN− (radius table p. 3767; perovskite X-site ligand p. 3772). More importantly the note misses that Xia reports **Na3O(CN) and Na3O(NO2)** (pp. 3778, 3788) and the **Li3OCl E_hull 13–22 meV/atom** (p. 3792) — both directly useful.
4. **zheng2021k3oi:** "K2.9Ba0.05OI reaches 3.5 mS/cm" lacks the condition — that is above the ~240 °C transition, not RT.
5. **wang2020hydroxyl** is tagged [meta]; now read. The local PDF is a preprint, so page numbers from it are not journal pages. It does mention Na2OHI (one sentence + SI figure).
6. **yin2020synthesis** [meta] "citation for chalcogenide antiperovskites (Na3SX) ... context for Na3SeX/Na3TeX": it covers only Na3SI/Li3SI/Ag3SI, reports that Na3SI and Li3SI could **not** be synthesised, and says nothing about Se/Te.
7. **deng2021antiperovskite:** its "five orders of magnitude" for Na3OBH4 vs Na3OX conflicts with Sun 2019's "4 orders"; cite Sun.
8. **emly2013phase:** if the report gives a Li3OBr decomposition energy, Emly does not supply one (only Li3OCl 22 meV/atom); use Fang 2017 / Zhang 2013 (25.8 meV/atom, secondary) or our own PBE value.
