# Literature notes: MACE fine-tuning on antiperovskites (MAE 551 report)

Built 2026-11-25. Every entry in `references.bib` was checked against Crossref (`api.crossref.org/works/<DOI>`)
or the arXiv abstract page for authors, title, venue, year and DOI/arXiv id. The BibTeX for journal entries was
generated from `doi.org` content negotiation (Crossref). The five arXiv-only entries were written by hand, and their
authors, titles and years were then cross-checked against the DataCite BibTeX for `10.48550/arXiv.<id>`; they match.

**Basis tag** on each entry, so you know how much of the summary was actually read:
- **[abs]**: abstract (or paper text) read during this check. The summary follows it.
- **[meta]**: only the metadata was verified. The summary is title-level or standard field knowledge.
  **Read the paper before citing it for any specific claim.**

Core list: 32 papers (topics 1–5). Optional extras: 8. Methods/tooling citations: 5.

---

## 1. MLIPs and equivariant message-passing GNNs (6 core + 1 optional)

- **batatia2022mace**: Batatia, Kovács, Simm, Ortner, Csányi, *MACE: Higher Order Equivariant Message Passing
  Neural Networks for Fast and Accurate Force Fields*, NeurIPS 35 (2022), pp. 11423–11436. [meta]
  - What it shows: MACE combines ACE-style higher-order many-body messages with equivariant message passing, so two
    layers are enough for state-of-the-art accuracy.
  - Use: **Methods**. It is the architecture you fine-tune. It also defines the vocabulary for the frozen blocks
    (node embedding, interaction, product, readout).
  - Verify: https://doi.org/10.52202/068431-0830 · https://arxiv.org/abs/2206.07697
- **batzner2022nequip**: Batzner et al., *E(3)-equivariant graph neural networks for data-efficient and accurate
  interatomic potentials* (NequIP), Nat. Commun. 13, 2453 (2022). [abs]
  - What it shows: E(3)-equivariant convolutions give state-of-the-art accuracy with "remarkable data efficiency",
    outperforming other models with up to three orders of magnitude less training data.
  - Use: **Intro**, to motivate equivariant architectures and data efficiency. **Results**, as the precedent for
    plotting error against training-set size.
  - Verify: https://doi.org/10.1038/s41467-022-29939-5
- **behler2007generalized**: Behler & Parrinello, *Generalized Neural-Network Representation of High-Dimensional
  Potential-Energy Surfaces*, PRL 98, 146401 (2007). [read 2026-11-28]
  - What it shows: total energy as a sum of atomic NN energies (Eq. 2) fed by local symmetry functions (6 Å cutoff).
    Bulk Si only (LDA): test RMSE 5–6 meV/atom, forces ~0.2 eV/Å, "several orders of magnitude faster than DFT"
    (p. 146401-1). The paper does not call itself "first"; it says it "overcomes the limitations" of low-dimensional NNs.
  - Discussion hook (p. 146401-4): "A limitation of the NN is the lack of extrapolation capability to structures very
    different from the structures included in the training set."
  - Use: **Intro**, MLIP history (its support for "near-DFT accuracy at lower cost" is Si-only). Optionally **Discussion**.
  - Verify: https://doi.org/10.1103/PhysRevLett.98.146401
- **bartok2010gaussian**: Bartók, Payne, Kondor, Csányi, *Gaussian Approximation Potentials*, PRL 104, 136403
  (2010). [meta]
  - Use: **Intro**, background (kernel-based MLIPs).
  - Verify: https://doi.org/10.1103/PhysRevLett.104.136403
- **drautz2019atomic**: Drautz, *Atomic cluster expansion for accurate and transferable interatomic potentials*,
  PRB 99, 014104 (2019). [read 2026-11-28]
  - What it shows: atomic energy as a complete body-ordered expansion (Eqs. 2, 12). The "atomic base"
    A_iv = Σ_j φ_v(r_ji) is "the projection of the basis functions on the atomic density" (Eqs. 17–18, p. 014104-3).
    The energy is a polynomial in A (Eq. 19), so a product of K bond functions gives a (K+1)-body term at a cost that
    scales linearly with the number of neighbours. φ_v = √(4π) R_nl Y_lm (Eq. 20); rotation-invariant coupled basis
    B(K) (Eqs. 28–34). Behler–Parrinello symmetry functions are a special case (Sec. III C).
  - Use: **Methods**, to explain MACE's A-basis and product block. The claim that MACE generalises ACE is made in
    batatia2022mace, not here, so cite both.
  - Verify: https://doi.org/10.1103/PhysRevB.99.014104
- **unke2021machine**: Unke et al., *Machine Learning Force Fields*, Chem. Rev. 121, 10142–10186 (2021). [meta]
  - Use: **Intro**, the one general review to cite for MLIPs.
  - Verify: https://doi.org/10.1021/acs.chemrev.0c01111
- *Optional:* **kovacs2023evaluation**: Kovács, Batatia, Arany, Csányi, *Evaluation of the MACE force field
  architecture*, J. Chem. Phys. 159, 044118 (2023). [meta]
  - Use: if you need a second MACE reference covering hyperparameters and benchmarks.
  - Verify: https://doi.org/10.1063/5.0155322

## 2. Universal / foundation potentials (7 core + 1 optional)

- **batatia2025foundation**: Batatia et al., *A foundation model for atomistic materials chemistry* (MACE-MP-0),
  J. Chem. Phys. 163, 184110 (2025). arXiv:2401.00096. [abs + text checked]
  - What it shows:
    - The abstract says the model runs stable MD across chemistry and "can be fine-tuned on just a handful of
      application-specific data points to reach ab initio accuracy."
    - The text (arXiv v3, Sec. 3) introduces **multi-head replay fine-tuning**, which keeps a subset of the
      foundation training data in the loss to prevent catastrophic forgetting.
    - Methods: "The MACE-MP-0b3 model was trained on the MPtrj dataset". Unless stated otherwise, all results in
      the paper use b3.
  - Use: **Methods**, as the source of your exact pretrained model (b3, medium). **Intro**, for the "few data
    points" claim that your study tests quantitatively. **Discussion**, to name multihead replay as the untested
    alternative to naive or frozen fine-tuning.
  - Cite the JCP version and give the arXiv id in a note.
  - Verify: https://doi.org/10.1063/5.0297006 · https://arxiv.org/abs/2401.00096
- **deng2023chgnet**: Deng et al., *CHGNet as a pretrained universal neural network potential…*, Nat. Mach.
  Intell. 5, 1031–1041 (2023). [meta]
  - What it shows: CHGNet is a universal potential, and the paper introduces the **MPtrj** dataset, which
    MACE-MP-0 was trained on.
  - Use: **Methods**, to explain where MACE-MP's pretraining data and DFT settings (MP-compatible PBE/PBE+U, MP
    POTCARs) come from. This is relevant to your K_pv vs K_sv POTCAR caveat. **Intro**, as one uMLIP.
  - Verify: https://doi.org/10.1038/s42256-023-00716-3
- **chen2022universal**: Chen & Ong, *A universal graph deep learning interatomic potential for the periodic
  table* (M3GNet), Nat. Comput. Sci. 2, 718–728 (2022). [meta]
  - Use: **Intro**, as the first widely used uMLIP.
  - Verify: https://doi.org/10.1038/s43588-022-00349-3
- **park2024scalable**: Park, Kim, Hwang, Han, *Scalable Parallel Algorithm for Graph Neural Network Interatomic
  Potentials in MD Simulations* (SevenNet), JCTC 20, 4857–4868 (2024). [meta]
  - Use: **Intro**, one-line mention of the SevenNet family. Mohandas 2026 fine-tunes SevenNet-O.
  - Verify: https://doi.org/10.1021/acs.jctc.4c00190
- **yang2024mattersim**: Yang et al., *MatterSim…*, arXiv:2405.04967 (2024). [meta; arXiv only, no journal ref
  listed]
  - Use: **Intro**, list of uMLIPs.
  - Verify: https://arxiv.org/abs/2405.04967
- **neumann2024orb**: Neumann et al., *Orb: A Fast, Scalable Neural Network Potential*, arXiv:2410.22570
  (2024). [meta; arXiv only]
  - Use: **Intro**, list of uMLIPs.
  - Verify: https://arxiv.org/abs/2410.22570
- **riebesell2025framework**: Riebesell et al., *A framework to evaluate machine learning crystal stability
  predictions* (Matbench Discovery), Nat. Mach. Intell. 7, 836–847 (2025). [meta]
  - What it shows: the standard leaderboard for uMLIPs. It is a prospective benchmark of stability prediction.
  - Use: **Intro**, to show that uMLIP quality is usually judged on broad benchmarks, not on narrow chemical
    families like yours. Note that there is an Author Correction (10.1038/s42256-025-01117-4).
  - Verify: https://doi.org/10.1038/s42256-025-01055-1
- *Optional:* **jain2013materials**: Jain et al., *Commentary: The Materials Project: A materials genome approach to
  accelerating materials innovation*, APL Mater. 1, 011002 (2013). [read 2026-11-28]
  - What it shows: MP overview; VASP calculations for >33 000 compounds (p. 011002-3); different methods joined via
    reference reactions (p. 011002-4). **It gives NO functional, PAW, cutoff or U details.**
  - Use: generic MP citation only. **Do not cite for DFT settings**; see "MP DFT settings" under Methods / tooling.
  - Verify: https://doi.org/10.1063/1.4812323

## 3. Fine-tuning foundation potentials (6 core + 2 optional)

- **deng2025systematic**: Deng et al., *Systematic softening in universal machine learning interatomic
  potentials*, npj Comput. Mater. 11, 9 (2025). [abs]
  - What it shows:
    - M3GNet, CHGNet and MACE-MP-0 systematically **underpredict energies and forces**. The softened PES curvature
      is traced to near-equilibrium bias in the pretraining data.
    - The errors are "highly systematic, and can therefore be efficiently corrected".
    - **Caveat:** the "fine-tuning with a single additional data point" claim is in the **arXiv v1** abstract
      (titled *Overcoming systematic softening… by fine-tuning*). It is not in the published npj abstract.
      Attribute it to `deng2024overcoming_arxiv`, or check the npj full text first.
  - Use: **Intro**, as the motivation for fine-tuning at all. **Results**, to check whether your zero-shot forces
    are underpredicted (the slope of F_pred against F_DFT is below 1). If they are, the large in-distribution
    gain at ~100 frames is consistent with correcting a systematic error, and the small held-out gain suggests the
    remaining error is composition-specific.
  - Verify: https://doi.org/10.1038/s41524-024-01500-6 · https://arxiv.org/abs/2405.07105
- **radova2025finetuning**: Radova, Stark, Allen, Maurer, Bartók, *Fine-tuning foundation models of materials
  interatomic potentials with frozen transfer learning*, npj Comput. Mater. 11, 237 (2025). [abs + text checked]
  - What it shows:
    - Fine-tuning MACE-MP with **partially frozen weights** on H₂/Cu surface reactions and Ti-Al-V alloys. Using
      10–20% of the data (hundreds of frames), it reaches accuracy similar to from-scratch models trained on
      thousands.
    - Freeze settings: f6 trains only the readouts; f5 also unfreezes the products; f4 also unfreezes the
      interactions; f0 trains everything.
    - On H₂/Cu, f4 was chosen. f0 and f4 gave similar validation errors, and the main advantage of freezing was
      fewer trainable parameters. f6 was the only setting that underperformed from-scratch training at low data.
      **f5, your setting, was not their chosen configuration.**
    - The main experiments use MACE-MP-0 **small**.
  - Use: this is the **closest methodological precedent**. Cite it in **Methods** as the origin of the freeze
    scheme, and in **Results** when comparing frozen against full.
  - Your freeze 5 matches their f5. In the installed mace-torch, `--freeze 5` freezes `node_embedding` and
    `interactions` and leaves `products` and `readouts` trainable (`mace/tools/scripts_utils.py`, `get_params_options`).
  - Differences to state: medium-b3 instead of small; one antiperovskite family; held-out *compositions*, not
    held-out configurations.
  - Verify: https://doi.org/10.1038/s41524-025-01727-x · https://arxiv.org/abs/2502.15582
- **kaur2025dataefficient**: Kaur et al., *Data-efficient fine-tuning of foundational models for first-principles
  quality sublimation enthalpies*, Faraday Discuss. 256, 120–138 (2025). [abs]
  - What it shows: a data-efficient protocol for fine-tuning MACE-MP-0 on molecular crystals, reaching ~kJ/mol
    sublimation enthalpies.
  - Use: **Intro/Results**, as another "small-data fine-tuning works" data point for MACE-MP-0 in a different
    chemistry.
  - Verify: https://doi.org/10.1039/d4fd00107a
- **kim2025forgetting**: Kim et al., *An efficient forgetting-aware fine-tuning framework for pretrained universal
  machine-learning interatomic potentials* (reEWC), npj Comput. Mater. 12, 26 (published online Dec 2025;
  arXiv:2506.15223). [abs]
  - What it shows:
    - Naive fine-tuning causes catastrophic forgetting. Experience replay combined with EWC (reEWC) improves
      accuracy on the **Li₆PS₅Cl solid electrolyte**, fixes PES softening and overestimated Li diffusivity, and
      keeps transferability to other sulfide, oxide, nitride and halide electrolytes.
    - The abstract does not name the base uMLIP (the authors are SevenNet developers). Check the paper before
      naming it.
  - Use: **Discussion**. It is the closest solid-electrolyte analogue to your held-out test, and it shows that
    replay or regularisation is what others use to keep transfer.
  - Verify: https://doi.org/10.1038/s41524-025-01895-w · https://arxiv.org/abs/2506.15223
- **mohandas2026steels**: Mohandas, Echeverri Restrepo, Sluiter, *Fine-Tuning Universal Machine-Learned
  Interatomic Potentials for Applications in the Science of Steels*, J. Phase Equilib. Diffus. (2026, online
  22 Jan 2026; volume and pages not yet assigned in Crossref). [abs]
  - What it shows: fine-tuning CHGNet, SevenNet-O and MACE on Fe-only bcc data. At lr = 1e-4, CHGNet and SevenNet
    showed only minor forgetting on an MP subset. **MACE showed catastrophic forgetting even with layer freezing
    and replay**, which the authors attribute to architectural sensitivity.
  - Use: **Discussion**, as a direct caution for MACE fine-tuning. It also fits your own lr = 1e-3 smoke-test
    collapse (NOTES.md). It motivates evaluating the pretrained model's behaviour outside the family, if time
    allows.
  - Verify: https://doi.org/10.1007/s11669-025-01225-z
- **kirkpatrick2017overcoming**: Kirkpatrick et al., *Overcoming catastrophic forgetting in neural networks*
  (EWC), PNAS 114, 3521–3526 (2017). [meta]
  - Use: **Intro/Discussion**, the general ML reference for "catastrophic forgetting", which suits a course on
    applied ML.
  - Verify: https://doi.org/10.1073/pnas.1611835114
- *Optional:* **smith2019approaching**: Smith et al., ANI-1ccx transfer learning, Nat. Commun. 10, 2903 (2019).
  [meta]
  - Use: the classic precedent for pretraining then fine-tuning a potential with frozen layers on a small,
    higher-quality dataset.
  - Verify: https://doi.org/10.1038/s41467-019-10827-4
- *Optional:* **liu2025finetuning**: Liu, Zeng, Wang, Zhao, *A Study on the Fine-Tuning Performance of U-MLIPs*,
  arXiv:2506.07401 (2025). [abs; preprint, no journal ref]
  - What it shows: fine-tuning MACE-MP-0 and 0b improves accuracy, sometimes beyond from-scratch models, and
    converges faster. Dataset selection matters.
  - Use: a supporting citation only.
  - Verify: https://arxiv.org/abs/2506.07401

## 4. Antiperovskite solid electrolytes (8 core + 3 optional)

- **zhao2012superionic**: Zhao & Daemen, *Superionic Conductivity in Lithium-Rich Anti-Perovskites*, JACS 134,
  15042–15047 (2012). [read 2026-11-28]
  - What it shows: first report of Li₃OCl, Li₃OBr and Li₃O(Cl,Br) ("the Li3OCl anti-perovskite is reported here for
    the first time", p. 15043); a = 3.91 / 4.02 Å (p. 15044). RT σ = 0.85×10⁻³ (Li₃OCl) and 1.94×10⁻³ S/cm (50/50
    mixed), Ea 0.26 / 0.18 eV (p. 15045). Strongly preparation-dependent: ~10⁻⁷ S/cm before vacuum annealing (p. 15046).
    It credits earlier Li₃₋ₙ(OH)ₙX work (Schwering 2003), so call it the first LiRAP report, not the first
    antiperovskite conductor.
  - Use: **Intro**, first citation for the Li₃OX family.
  - Verify: https://doi.org/10.1021/ja305709z
- **emly2013phase**: Emly, Kioupakis, Van der Ven, Chem. Mater. 25, 4663–4670 (2013). **Local PDF.** [abs]
  - What it shows: a first-principles study finding that Li₃OCl and Li₃OBr are **metastable relative to Li₂O + LiX**
    at room temperature. It also identifies a low-barrier interstitial-dumbbell hop and a >5 eV gap.
  - Use: **Methods/Results**. It shows that decomposition reaction energies (antiperovskite → binaries) are
    physically meaningful, small quantities. That is why reaction-energy error matters more than raw energy MAE.
    Li₃OX is also one of your held-out compositions.
  - Verify: https://doi.org/10.1021/cm4016222
- **xia2022antiperovskite**: Xia et al., *Antiperovskite Electrolytes for Solid-State Batteries*, Chem. Rev. 122,
  3763–3819 (2022). [read 2026-11-28, keyword-searched]
  - What it shows: review of materials "mainly constructed from Li (or Na), O, and Cl (or Br)" (p. 3763). Covers
    mechanisms (Li₃OCl edge-path hop 0.367 eV vs 1.021 eV inter-octahedral, p. 3784; Frenkel energy 1.94 eV, p. 3785),
    rotating polyatomic anions (Na₃O(BH₄) 4.4×10⁻³ S/cm, p. 3778; paddle-wheel "kicks", p. 3788, with the caveat that
    antiperovskites "may not follow the 'paddlewheel mechanism'"), and Li₂(OH)Cl (localized OH⁻ rotation from AIMD,
    p. 3783; H "can always point toward a vacancy", p. 3805).
  - **Does NOT cover:** K antiperovskite electrolytes, Na/K hydroxides (K₂OHX), SCN⁻ antiperovskites, or any ML/MLIP
    work (its modelling is DFT/AIMD/MD only).
  - Use: **Intro**, family review for Li/Na. **Discussion**, rotational degrees of freedom of polyatomic and OH⁻
    anions (linking that to MLIP transfer is our argument, not Xia's).
  - Verify: https://doi.org/10.1021/acs.chemrev.1c00594
- **zhu2016sodium**: Zhu et al., *Sodium Ion Transport Mechanisms in Antiperovskite Electrolytes Na₃OBr and
  Na₄OI₂: An in Situ Neutron Diffraction Study*, Inorg. Chem. 55, 5993–5998 (2016). [read 2026-11-28]
  - What it shows: neutron diffraction (MEM) on cubic Na₃OBr (Pm-3m, a = 4.5674 Å, p. 5995) and layered Na₄OI₂. Na⁺
    hops via vacancies along ONa₆ octahedral edges; "Br− ions are not involved" (p. 5993). Measured Ea 0.680 / 0.646 eV
    (p. 5995); modelled Na–Na migration energy ~0.34 eV (p. 5996; the model method is not named in the main text).
  - Use: **Intro**, experimental structure/mechanism citation for Na₃OX.
  - Verify: https://doi.org/10.1021/acs.inorgchem.6b00444
- **fang2017cluster**: Fang & Jena, *Li-rich antiperovskite superionic conductors based on cluster ions*, PNAS 114,
  11046–11051 (2017). [read 2026-11-28]
  - What it shows: computational Li₃SAlH₄, Li₃OBH₄, Li₃SBF₄ and Li₃S(BF₄)₀.₅Cl₀.₅ (references: Li₃OCl, Li₃OBr).
    Fixed-volume AIMD (2×2×2 + 1 Li vacancy, 550–1000 K) gives 0.14×10⁻² and 1.9×10⁻² S/cm (p. 11050); the 10⁻² to
    >10⁻¹ S/cm figures are these values rescaled ~12× by the Li₃OCl expt/calc ratio. Conduction is tied to
    translational **and** rotational modes of the superhalogen ions plus channel size (p. 11049). **No SCN⁻.** DFT
    settings are in the SI, which is not on disk.
  - Use: **Intro/Methods**, rotating cluster anions reshape the Li⁺ energy surface.
  - Verify: https://doi.org/10.1073/pnas.1704086114
- **sun2019rotational**: Sun et al. (11 authors), *Rotational Cluster Anion Enabling Superionic Conductivity in
  Sodium-Rich Antiperovskite Na₃OBH₄*, JACS 141, 5640–5644 (2019). [read 2026-11-28]
  - What it shows: synthesized Na₃OBH₄, 4.4×10⁻³ S/cm at RT (p. 5640). BH₄ rotation barrier ~0.02 eV; Na migration
    barrier 0.39 eV with BH₄ free vs 0.55 eV with BH₄ fixed (p. 5643). Neutron data show D rotation at 300 K (p. 5641).
  - Use: **Intro/Discussion**, anion rotation couples to cation hops. SCN⁻ is not in this paper; the argument that
    molecular anions are the hard case for a uMLIP is ours.
  - Verify: https://doi.org/10.1021/jacs.9b01746
- **wang2020hydroxyl**: Wang et al., *Dynamics of Hydroxyl Anions Promotes Lithium Ion Conduction in
  Antiperovskite Li₂OHCl*, Chem. Mater. 32, 8481–8491 (2020). [meta]
  - Use: **Intro**, the hydroxide-antiperovskite (M₂OHX) citation. It is relevant to your Na₂OHX training frames
    and the held-out K₂OHX.
  - Verify: https://doi.org/10.1021/acs.chemmater.0c02602
- **binfaheem2026volcano**: Bin Faheem & Li, *Machine-Learning-Potential-Driven Volcano Relationship in Grain
  Boundary Amorphicity and Ionic Transport of Antiperovskite Solid Electrolytes*, Adv. Mater. 38, e75492 (2026).
  [read 2026-11-28] **Closest prior work.**
  - What it shows: MACE v0.3.12 (64x0e+64x1o+64x2e, correlation order 3, 6 Å) trained on its own data with isolated-atom
    E0s. **No foundation model or fine-tuning is mentioned**, so "from scratch" is our inference. 4-model ensemble
    active learning (0.05 < σ_f < 0.25 eV/Å); 28 637 PBE frames (600 eV, p. 8); Li₃OCl₁₋ₓBrₓ only. Test RMSE
    1.43 meV/atom and 28.48 meV/Å (p. 2); grain-boundary/defect/amorphous set up to 2.60 meV/atom and 56.2 meV/Å
    (p. 3). Binary reference phases (Li, LiBr, LiCl, Li₂O) "lie outside the Li3OCl1-xBrx training" (p. 9).
  - Use: **Intro/Discussion**, precedent and accuracy benchmark: a bespoke single-family MACE used ~29k frames, while
    our fine-tune reaches ~5 meV/Å on seen compositions with ≤3632 frames. State the metric difference (their RMSE vs
    our MAE) and that the test sets differ.
  - Code: GitHub abdsim/Li3OClBr-MACE-Active-Learning-MLIP.
  - Verify: https://doi.org/10.1002/adma.75492
- *Optional:* **guan2024datadriven**: Guan et al., *Data-Driven Theoretical Design of Anion Cluster-Based Sodium
  Antiperovskite Superionic Conductors*, ACS AMI 16, 70665–70674 (2024). [read 2026-11-28]
  - What it shows: 240 Na₃BA/Na₃AB candidates (B = SO₄, SeO₄; A = OH, ClO, CN, NO₂, NH₂, BH₄, AlF₄, BF₄, BCl₄, AlH₄;
    **no SCN**) screened by tolerance factor, CALYPSO structure search, E_hull, phonons and AIMD. One system-specific
    MTP (Na₃ClSO₄, 3000 frames, MAE 1.46 meV/atom and 0.05 eV/Å, p. 70669). Freezing SO₄ rotation "drastically
    suppressed" Na diffusion (p. 70672).
  - Use: **Intro**, screening precedent and another bespoke-MLIP example.
  - Verify: https://doi.org/10.1021/acsami.4c16856
- *Optional:* **zheng2021k3oi**: Zheng et al., *Antiperovskite K₃OI for K-Ion Solid State Electrolyte*, JPCL 12,
  7120–7126 (2021). [read 2026-11-28]
  - What it shows: synthesized K₃OI; a solid–solid transition at ~240 °C raises σ by 10² (p. 7120); AIMD shows no K
    diffusion without a K vacancy (p. 7122); K₂.₉Ba₀.₀₅OI reaches 3.5 mS/cm. ICSD lists K₃OX with X = Au, Cl, Br, I,
    NO₂, CN (p. 7120). OH⁻ was deliberately excluded (p. 7121).
  - Use: citation for K₃OX. **Not a source for K₂OHX.**
  - Verify: https://doi.org/10.1021/acs.jpclett.1c01807
- *Optional:* **yin2020synthesis**: Yin et al., *Synthesis of Antiperovskite Solid Electrolytes: Comparing Li₃SI,
  Na₃SI, and Ag₃SI*, Inorg. Chem. 59, 11244–11247 (2020). [meta]
  - Use: the citation for chalcogenide antiperovskites (Na₃SX). It gives context for the held-out Na₃SeX/Na₃TeX.
  - Verify: https://doi.org/10.1021/acs.inorgchem.0c01705

- *Optional:* **deng2021antiperovskite** (key not yet in references.bib): Deng, Ni, Chen, Bian, Li, Wang, Zhao,
  *Anti-perovskite materials for energy storage batteries*, InfoMat 4, e12252 (2022; online 2021),
  doi:10.1002/inf2.12252. [abs + keyword-searched 2026-11-28]
  - What it shows: review of Li/Na-rich antiperovskites (LiRAP/NaRAP) as electrolytes, interphases, thin films and
    cathodes. Covers Li hydroxides (Li2OHCl, Li5(OH)3Cl2, ...) and notes that MD shows "a fast rotation of the O H bond"
    aids Frenkel defects and correlated Li+ transport; OH rotation also seen by NMR. **No K antiperovskites, no SCN-,
    no ML.**
  - Use: **Intro**, a second family review alongside xia2022antiperovskite; **Discussion**, OH- rotation (Li case).
  - Verify: https://doi.org/10.1002/inf2.12252
- *Not recommended:* **singh2018highthroughput** (not in bib): Singh et al., *High-Throughput Screening of Magnetic
  Antiperovskites*, Chem. Mater. 30, 6983–6991 (2018), doi:10.1021/acs.chemmater.8b01618. [abs 2026-11-28]
  - What it shows: high-throughput DFT stability screen of 630 metallic magnetic M3XZ antiperovskites
    (M = Cr–Ni, Z = C, N). Not electrolytes; no SCN-/OH-/K chemistry.
  - Use: only as a generic "high-throughput DFT on antiperovskites" example, if at all.
  - Verify: https://doi.org/10.1021/acs.chemmater.8b01618

## 5. OOD / compositional generalization and learning curves (5 core + 1 optional)

- **meredig2018can**: Meredig et al. (12 authors), *Can machine learning identify the next high-temperature
  superconductor? Examining extrapolation performance for materials discovery*, Mol. Syst. Des. Eng. 3, 819–825
  (2018). [read 2026-11-28]
  - What it shows: "Traditional machine learning (ML) metrics overestimate model performance for materials discovery"
    (p. 819). LOCO CV (p. 821): normalize composition features, run k-means with k = 2–10, hold out each cluster and
    train on the rest, report median/stdev over k. LOCO R is "considerably lower" than standard CV (Table 2, p. 823);
    extrapolation difficulty "provides motivation for further work in transfer learning" (p. 824).
  - Use: **Methods/Background**, motivation for the held-out-composition split. Ours is one fixed split, so write "in
    the spirit of LOCO CV", not "LOCO CV".
  - Verify: https://doi.org/10.1039/C8ME00012C
- **li2025probing**: Li et al., *Probing out-of-distribution generalization in machine learning for materials*,
  Commun. Mater. 6, 9 (2025). [abs]
  - What it shows: most heuristic OOD tests (unseen chemistry or symmetry) are really interpolation in
    representation space. On the truly out-of-domain tasks, more training data or longer training gives "limited or
    adverse" gains.
  - Use: **Discussion**, as a strong parallel to your ~5% held-out gain: more fine-tuning data mostly helps where
    the test data are already covered. **Methods**, to support defining OOD precisely (unseen ternary compositions,
    not unseen elements).
  - Verify: https://doi.org/10.1038/s43246-024-00731-w
- **omee2024structure**: Omee et al., *Structure-based out-of-distribution (OOD) materials property prediction: a
  benchmark study*, npj Comput. Mater. 10, 144 (2024). [abs]
  - What it shows: random splits give artificially high performance; GNNs degrade on five categories of OOD split.
  - Use: **Methods**, as a second citation that ID test errors overestimate OOD performance.
  - Verify: https://doi.org/10.1038/s41524-024-01316-4
- **frey2023neural**: Frey et al., *Neural scaling of deep chemical models*, Nat. Mach. Intell. 5, 1297–1305
  (2023). [abs]
  - What it shows: empirical neural scaling with data and model size. The data-scaling exponent for equivariant GNN
    interatomic potentials is 0.26.
  - Use: **Results**, to justify fitting or plotting error against N on log–log axes and discussing the slope.
  - Verify: https://doi.org/10.1038/s42256-023-00740-3
- **fu2023forces**: Fu et al., *Forces are not Enough: Benchmark and Critical Evaluation for Machine Learning Force
  Fields with Molecular Simulations*, TMLR (2023), arXiv:2210.07237. [abs]
  - What it shows: low force error does not guarantee good MD observables or stability.
  - Use: **Limitations**. Your metrics are static errors; say that MD-level validation (diffusivity, stability) is
    future work.
  - Verify: https://arxiv.org/abs/2210.07237
- *Optional:* **focassio2025performance**: Focassio, Freitas, Schleder, *Performance Assessment of Universal MLIPs:
  Challenges and Directions for Materials' Surfaces*, ACS AMI 17, 13111–13121 (2025, online 2024). [meta]
  - Use: another example of uMLIPs degrading outside the MPtrj distribution.
  - Verify: https://doi.org/10.1021/acsami.4c03815

## Methods / tooling citations (not counted above)

| Key | Reference | Verify |
|---|---|---|
| kresse1996efficient | VASP (Kresse & Furthmüller), PRB 54, 11169 (1996) | https://doi.org/10.1103/PhysRevB.54.11169 |
| blochl1994projector | PAW method (Blöchl), PRB 50, 17953 (1994) | https://doi.org/10.1103/PhysRevB.50.17953 |
| kresse1999ultrasoft | PAW in VASP (Kresse & Joubert), PRB 59, 1758 (1999) | https://doi.org/10.1103/PhysRevB.59.1758 |
| perdew1996generalized | PBE (Perdew, Burke, Ernzerhof), PRL 77, 3865 (1996) | https://doi.org/10.1103/PhysRevLett.77.3865 |
| larsen2017atomic | ASE (Hjorth Larsen et al.), J. Phys.: Condens. Matter 29, 273002 (2017) | https://doi.org/10.1088/1361-648X/aa680e |

`deng2024overcoming_arxiv` is in the bib only so that the arXiv-v1 "single data point" claim can be attributed
correctly.

**MP DFT settings** (for Methods; checked 2026-11-28 on docs.materialsproject.org, GGA/GGA+U pages): VASP, PBE GGA
(GGA+U only for oxides/fluorides containing V, Cr, Mn, Fe, Co, Ni, W, Mo), PAW_PBE POTCARs via pymatgen MPRelaxSet,
ENCUT 520 eV, 1000 k-points per reciprocal atom, spin-polarized. So for our antiperovskites (no U elements) MP = plain
PBE at 520 eV, matching our DFT except the K POTCAR (K_pv vs K_sv). Cite Jain et al., PRB 84, 045115 (2011),
doi:10.1103/PhysRevB.84.045115, and Jain et al., Comput. Mater. Sci. 50, 2295 (2011), doi:10.1016/j.commatsci.2011.02.023
(**not yet in references.bib**; add only if Methods compares settings). The MOF page
(.../mof-methodology/calculation-parameters/dft-parameters) lists the same 520 eV / PAW PBE but applies to MOFs only.

---

## Local PDFs (read-only; nothing in those folders was modified)

| File | Identity | Relevance |
|---|---|---|
| `Antiperovskites/5b7f4b90-….pdf` | Emly, Kioupakis, Van der Ven, Chem. Mater. 25, 4663 (2013), doi:10.1021/cm4016222 | **High**. Li₃OX metastability against Li₂O + LiX supports the reaction-energy metric. In bib as `emly2013phase`. |
| `Antiperovskites/7360658c-….pdf` | Turrell et al., Mater. Adv. 3, 8995 (2022), doi:10.1039/d2ma00971d. RF-sputtered thin films containing a Li₃OCl-type phase; contrasts it with Li₂OHCl | Low–medium. Only useful for one sentence on how hard Li₃OCl is to synthesise and how easily it hydrates to Li₂OHCl. Not in bib. |
| `Antiperovskites/7570e001-….pdf` | Yang, Han, DeVita, Lee, Kim, Front. Chem. 8, 562549 (2020), doi:10.3389/fchem.2020.562549. Mechanochemical Li₃OCl/LiCl composite as a passivation layer | Low. Experimental synthesis. Not in bib. |
| `Antiperovskites/fb08d3e4-….pdf` | Serejo, Pereira, Mouta, Rego, PCCP 23, 6964 (2021), doi:10.1039/d1cp00593f. Sluggish anion transport gives Li₃OCl kinetic stability (force-field modelling) | Low–medium. Can pair with Emly to say "thermodynamically metastable but kinetically persistent". Not in bib. |
| `Perovskite DFT…/references/Biswas2026_JCIM_66_1353_Perovs-IAP.pdf` | Biswas, Desai, Bidna, Mannodi-Kanakkithodi, J. Chem. Inf. Model. 66, 1353–1370 (2026), doi:10.1021/acs.jcim.5c01611. M3GNet IAP trained on ~12k halide-perovskite structures | Medium-low. It covers halide *perovskites*, not antiperovskites, and trains from scratch. It could be cited as a contrasting "train a family-specific GNN potential" approach. Not in bib, but citable (its DOI is above); only the PDF itself is a subscription copy and should not be redistributed. |
| `Perovskite DFT…/references/Desai2025_MLST_6_045061_PU_synthesizability.pdf` | Desai, Ahn, Strachan, Mannodi-Kanakkithodi, Mach. Learn.: Sci. Technol. 6, 045061 (2025), doi:10.1088/2632-2153/ae2381. PU-learning synthesizability for perovskites | Not relevant to this report. |

---

## Gaps & positioning (honest)

Several studies already show that fine-tuning MACE-MP-0 with hundreds of frames reaches near-DFT accuracy:
`batatia2025foundation`, `kaur2025dataefficient` and `radova2025finetuning`. `radova2025finetuning` found frozen (f4)
and full (f0) fine-tuning similar in accuracy on held-out configurations of H₂/Cu, using MACE-MP-0 small. So the
headline "~100 frames gives a large in-distribution gain" **replicates** known results; it is not new.

What this report adds is narrow:
1. **Paired learning curves across three conditions** (zero-shot, full fine-tuning, `--freeze 5`) on identical
   nested subsets with seeds, using MACE-MP-0b3 *medium* on an ionic-conductor family not studied in those papers.
   The `--freeze 5` setting (embedding and interactions frozen) and its comparison with full fine-tuning on a
   held-out-composition split were not tested by Radova et al.
2. An explicit **in-distribution vs held-out-composition** contrast. The roughly 5% gain on held-out compositions,
   against large ID gains, measures how little fine-tuning transfers *within* one structural family. Prior
   fine-tuning papers mostly evaluate on held-out *configurations* of the same systems.
3. **Reaction-energy errors** alongside force and energy MAE.

Limitations to state plainly:
- It is a small, single-family, single-DFT-setup study.
- "Held out" means unseen ternary compositions, not unseen elements, because binary references with the same
  elements stay in training.
- The SCN held-out set was chosen *after* seeing zero-shot errors but *before* any fine-tuning.
- Several held-out cubic cells (Li₃OX, Na₃SeX, Na₃TeX) have symmetry-zero forces, so they test energy–volume only.
- The K POTCAR (K_pv) differs from MPtrj (K_sv).
- There is no multihead/replay or EWC baseline (`batatia2025foundation`, `kim2025forgetting`), and no check of
  forgetting outside the family (`mohandas2026steels`).
- There is no MD-level validation (`fu2023forces`).

A second hook: `li2025probing` found that more training data gives limited or adverse gains on truly
out-of-domain tasks. Your flat held-out learning curve is a fine-tuning-scale example of the same effect.

A useful discussion hook: check whether the zero-shot errors show `deng2025systematic`-style softening. If they do,
it would explain why a little data fixes ID errors (the error is systematic) while held-out compositions barely
improve (the error is composition-specific).

**Citation gap found 2026-11-28 (full-text review):** none of xia2022antiperovskite, fang2017cluster,
sun2019rotational, guan2024datadriven, zheng2021k3oi or binfaheem2026volcano mentions SCN- antiperovskites or K2OHX.
The main.tex Intro todo cites xia2022antiperovskite next to K2OHX, which Xia does not cover. Find a primary source for
K2OHX / SCN antiperovskites (e.g. via the research repo that produced the DFT data) or describe them without a citation.
**Resolved 2026-11-28 (searched Sol ~/perovskite-dft-repo + web):** K2OHX and the SCN family have no literature
source. They are the lab's own hypothetical candidates: SCN combinations come from its tolerance-factor screen
(csv_export/Single_APs_Initial_Combinations.csv, Full_List_of_APs.csv; "No entry" in ICSD/MP; an earlier CHGNet check
gave Li3O(SCN) a high E_hull); K2OH(Cl,Br,I) were added as candidates on 2026-09-14 (vasp_work/2026-09-14/k2oh_*).
So write them as "hypothetical compositions from our screening", not cite them. Nearest citable anchors:
Gao et al., Nat. Commun. 14, 6807 (2023) (K+ substituted into (Li2OH)Cl; cited in the lab's Li2OHCl Batteries manuscript);
fang2017cluster / guan2024datadriven / sun2019rotational for cluster anions; zheng2021k3oi + Zheng et al. ACS AEM 2025
(K3OX, doi:10.1021/acsaem.5c01720, PDF on Sol ~/perovskite-dft-repo/ce25f8d7-....pdf) for K antiperovskites.

## Unverified / excluded

- **Excluded, not read:** Du et al., ACS Mater. Lett. 7, 3403 (2025), doi:10.1021/acsmaterialslett.5c00336 (uMLIP
  assessment for solid electrolytes).
  - The metadata was verified, but the abstract could not be read.
  - A preprint, arXiv:2502.09970, has overlapping authors but is **not confirmed** to be the same work.
  - Worth reading: it is directly relevant if it covers antiperovskites.
- **Excluded, not read:**
  - Hajibabaei & Kim, JPCL 12, 8115 (2021), doi:10.1021/acs.jpclett.1c01605
  - Lin, Zhang, Dong, ACS AMI 17, 32400 (2025), doi:10.1021/acsami.5c04026 (ML-driven AIMD in antiperovskites)
  - Guo, Gui, Wang, ACS Mater. Lett. 8, 1891 (2026), doi:10.1021/acsmaterialslett.6c00134
  - Hänseroth et al., JPCL 17, 3152 (2026), doi:10.1021/acs.jpclett.5c03801
  - Wong & Yang, JCTC 22, 6820 (2026), doi:10.1021/acs.jctc.6c00425 (bias in uMLIPs and fine-tuning)

  All of these DOIs resolve in Crossref, but they were left out because no abstract was read.
- **Base model in Kim 2025 (reEWC)** is not confirmed (the abstract doesn't name it).
- **Mohandas 2026** has no volume or pages in Crossref yet. Cite it by DOI.
- **MACE NeurIPS pages** (11423–11436) come from the Crossref record for the NeurIPS DOI. The proceedings page
  itself did not show page numbers.
- Entries tagged **[meta]**: the bibliographic data is verified, but the one-line summaries come from titles and
  standard field knowledge. Check them against the paper before making specific numerical claims.
