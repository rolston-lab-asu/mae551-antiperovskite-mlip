# Claims file A: MLIP methods and architectures

Written 2026-11-29 for the MAE 551 report (MACE-MP-0b3-medium fine-tuning on antiperovskites).
The source text is `report/literature/pdfs/txt/<key>.txt`. The MACE equations were transcribed from the rendered PDF
pages (pp. 2–5 and 17), not from the txt, because the txt garbles subscripts and superscripts.

## Header: what was read, and caveats

**Coverage.**
- **Read in full (main text):** batatia2022mace (plus appendix A.1–A.5), batzner2022nequip (main text up to
  Discussion), behler2007generalized, bartok2010gaussian (letter + SI), smith2019approaching, frey2023neural (main
  text + Methods up to the GNN section), chen2022universal (preprint main text through the materials-discovery
  section), deng2023chgnet (main text + Methods; SI not read).
- **Read in full except the appendices:** drautz2019atomic. Sections I–VI were read. I saw only the opening of
  Appendix A. Appendices B and C were not read.
- **Targeted reads (relevant sections only, not cover to cover):**
  - unke2021machine: abstract, Introduction, Sec. 3.3–3.6 data/splitting/production, Sec. 5.1–5.2 locality and
    transferability.
  - larsen2017atomic: abstract, Sec. 1–2, the calculator and EOS sections, Sec. 6.1–6.2 headers.
  - neumann2024orb: main text Sec. 1–3.5.
  - park2024scalable: Sec. 1–2, the parallel benchmarks (skimmed), Sec. 5.1.
  - yang2024mattersim: abstract, Sec. 1–2.1, Sec. 2.4–3, SI S1, S14.1, S15.3.
- **No paper was missing or unreadable.** The MACE txt is readable, but its equations are garbled. Use the
  transcriptions below, which were taken from the PDF images.

**Version mismatches. Read this before quoting.** Several local PDFs are not the version of record in
`references.bib`. Page markers below are written as `[pN]`, meaning page N of the local PDF/txt, and the version is
named. Where the local copy *is* the version of record, printed journal pages are used instead (Behler: p146401-x;
Drautz: p014104-x). Quotes may differ slightly from the version of record. Where possible, cite by Eq., Section,
Figure or Table number rather than by page.

**Quote conventions.** In-text citation markers (reference numbers) are omitted from quotes. "..." marks other
omissions.

| key | local text | bib version |
|---|---|---|
| batatia2022mace | arXiv:2206.07697v2 (NeurIPS camera-ready layout, 26 Jan 2023) | NeurIPS 35 (2022) |
| bartok2010gaussian | arXiv:0910.1019v3 (+ SI) | PRL 104, 136403 |
| unke2021machine | arXiv:2010.07067v2 | Chem. Rev. 121, 10142 |
| chen2022universal | Research Square preprint (rs-1348213/v1) | Nat. Comput. Sci. 2, 718 |
| park2024scalable | arXiv:2402.03789v1 | JCTC 20, 4857 |
| larsen2017atomic | WRAP accepted manuscript ("Page N of 59" numbering; some pages are figure-only) | J. Phys.: Condens. Matter 29, 273002 |
| yang2024mattersim | arXiv:2405.04967v2 | arXiv (same) |
| neumann2024orb | arXiv:2410.22570v1 | arXiv (same) |
| others | version of record | same |

**Default MACE-MP model sizes:** **not stated anywhere in this cluster.** The only MACE-MP mention is in
yang2024mattersim, SI [p37]: "For MACE-MP-0, the large version of the model ... is used" for its benchmark
comparison. That gives no channel or L settings. The sizes have to come from `batatia2025foundation`, which belongs to
another cluster and which I did not verify. The settings in batatia2022mace App. A.5 (2 layers, 256 channels,
l_max = 3, 5 Å) are **molecular-benchmark settings from 2022**. Do not present them as MACE-MP-0b3-medium settings.

---

## 1. batatia2022mace: MACE (Batatia, Kovács, Simm, Ortner, Csányi, NeurIPS 2022)

**Summary.**
- **Architecture.** MACE is an equivariant message-passing neural network (MPNN) interatomic potential whose
  messages have higher body order. It builds them as symmetrised tensor products of a 2-body "A" basis, following
  ACE, so a message is (ν+1)-body. The cost of the product is avoided by evaluating it on nodes, not edges.
- **Fewer layers.** Four-body messages (ν = 3) cut the number of message-passing layers needed to converge from up
  to five (NequIP/BOTNet) to two (Fig. 1, 3BPA). All later experiments use two layers.
- **Learning curves (aspirin, rMD17, Fig. 2).** Raising ν changes the learning-curve slope: s = −0.33, −0.51, −0.64
  for ν = 1, 2, 3 at L = 0. At ν = 3, raising L only shifts the curve; the slope stays ≈ −0.63 to −0.64.
- **Benchmarks (molecules only).** All benchmarks are small organic molecules (rMD17, 3BPA, AcAc).
  - On 3BPA (train at 300 K, test up to 1200 K), MACE L = 2 has force RMSEs of 8.8 / 21.8 / 62.0 meV/Å at
    300 / 600 / 1200 K, against 10.8 / 26.4 / 76.2 for NequIP (nequip code) (Table 2). Latencies on an A100 are
    24.3 ms (L = 2) and 10.5 ms (L = 0), against ≈ 101–103 ms for NequIP/BOTNet.
  - On rMD17 with 1000 configurations, the aspirin force MAE is 6.6 meV/Å (Table 1).
  - With only 50 configurations, MACE beat NequIP for most molecules.
- **Future work.** The paper names condensed phases and solids as future work.

**Exact equations (Methods).** The notation follows the printed PDF. Superscript (t) is the layer (message-passing
iteration) index, t = 1…T.

- **Eq. (1), node state:** σ_i^{(t)} = (r_i, z_i, h_i^{(t)})
  - r_i ∈ ℝ³ is the position of atom i.
  - z_i is its chemical element.
  - h_i^{(t)} are its learnable features at layer t.
- **Eq. (2), generic message:** m_i^{(t)} = ⊕_{j∈N(i)} M_t(σ_i^{(t)}, σ_j^{(t)})
  - M_t is a learnable message function.
  - ⊕ is a learnable, permutation-invariant pooling over the neighbours N(i), for example a sum.
  - N(i) is the set of atoms within the cutoff of i (Sec. 2.1: "edges connect nodes if the corresponding atoms are
    within a given distance of each other").
- **Eq. (3), generic update:** h_i^{(t+1)} = U_t(σ_i^{(t)}, m_i^{(t)}), where U_t is a learnable update function.
- **Eq. (4), generic readout:** E_i = Σ_{t=1}^{T} R_t(σ_i^{(t)})
  - R_t are learnable readout functions.
  - E_i is "the site energy of atom i".
- **Eq. (6), equivariance:** h^{(t)}_{i,kLM}(Q·(r_1,…,r_N)) = Σ_{M′} D^L_{M′M}(Q) h^{(t)}_{i,kLM′}(r_1,…,r_N)
  - Q ∈ O(3) is a rotation or reflection.
  - D^L(Q) ∈ ℝ^{(2L+1)×(2L+1)} is a Wigner D-matrix.
  - k is the channel index. L is the irrep order (L = 0 is an invariant scalar) and M ∈ {−L,…,L}.
- **Eq. (7), body-order expansion of the message:**
  m_i^{(t)} = Σ_j u_1(σ_i^{(t)}; σ_j^{(t)}) + Σ_{j_1,j_2} u_2(σ_i^{(t)}; σ_{j_1}^{(t)}, σ_{j_2}^{(t)}) + ⋯ +
  Σ_{j_1,…,j_ν} u_ν(σ_i^{(t)}; σ_{j_1}^{(t)},…,σ_{j_ν}^{(t)})
  - The u are learnable.
  - **ν is "the maximum correlation order, the body order minus 1"**, so a message is (ν+1)-body with respect to the
    states.
  - The sums are unrestricted, so self-interaction (j_1 = j_2) is included. This is what gives the cheap tensor-product
    structure.
- **Eq. (8), A-basis (2-body, equivariant):**
  A^{(t)}_{i,k l_3 m_3} = Σ_{l_1m_1,l_2m_2} C^{l_3m_3}_{l_1m_1,l_2m_2} Σ_{j∈N(i)} R^{(t)}_{k l_1 l_2 l_3}(r_{ji})
  Y^{m_1}_{l_1}(r̂_{ji}) Σ_{k̃} W^{(t)}_{k k̃ l_2} h^{(t)}_{j,k̃ l_2 m_2}
  - C^{l_3m_3}_{l_1m_1,l_2m_2} are standard Clebsch–Gordan coefficients.
  - r_{ji} is the scalar interatomic distance and r̂_{ji} the unit vector.
  - Y^{m_1}_{l_1} are spherical harmonics.
  - R^{(t)}_{k l_1 l_2 l_3} is a learnable radial basis: Bessel radial features times a smooth polynomial cutoff, fed
    to an MLP.
  - W^{(t)}_{k k̃ l_2} are learnable weights that embed the neighbour features h_j (channel mixing k̃ → k).
  - Plain-language meaning: for each neighbour j, take a learned radial function of the distance, times an angular
    function of the bond direction, times neighbour j's (mixed) features; couple them equivariantly with
    Clebsch–Gordan coefficients; and sum over neighbours. The result is a 2-body, permutation-invariant density that
    keeps "full directional information".
- **Eq. (9), first-layer simplification:** A^{(1)}_{i,k l_1 m_1} = Σ_{j∈N(i)} R^{(1)}_{k l_1}(r_{ji})
  Y^{m_1}_{l_1}(r̂_{ji}) W^{(1)}_{k z_j}
  - In layer 1, h_j is just the (invariant) chemical element z_j, so W^{(1)}_{k z_j} acts as a learnable element
    embedding.
- **Eq. (10), B-basis (product, correlation order ν):**
  B^{(t)}_{i,η_ν kLM} = Σ_{**lm**} C^{LM}_{η_ν,**lm**} Π_{ξ=1}^{ν} Σ_{k̃} w^{(t)}_{k k̃ l_ξ} A^{(t)}_{i,k̃ l_ξ m_ξ},
  with **lm** = (l_1m_1,…,l_νm_ν)
  - The product of ν copies of the A-basis gives the (ν+1)-body features.
  - C^{LM}_{η_ν,**lm**} are generalised Clebsch–Gordan coefficients, products of ordinary ones (App. A.3.2, Eq. 14).
    They make B L-equivariant, are "very sparse" and are pre-computed.
  - w^{(t)}_{k k̃ l_ξ} mix the A channels.
  - η_ν "enumerates all possible couplings of l_1,…,l_ν features that yield the selected equivariance specified by
    the L index".
  - "The B^{(t)}_i-features are constructed up to some maximum ν." The expensive sums over triplets and quadruplets
    "are thus circumvented and absorbed into (9) and (8)".
- **Eq. (11), message:** m^{(t)}_{i,kLM} = Σ_ν Σ_{η_ν} W^{(t)}_{z_i kL,η_ν} B^{(t)}_{i,η_ν kLM}
  - W^{(t)}_{z_i kL,η_ν} is a learnable weight that depends on the element z_i of the receiving atom and on the
    message symmetry L.
  - The message is therefore a linear combination of product-basis features of every correlation order up to ν.
- **Eq. (12), update (linear + residual):**
  h^{(t+1)}_{i,kLM} = U^{kL}_t(σ_i^{(t)}, m_i^{(t)}) = Σ_{k̃} W^{(t)}_{kL,k̃} m_{i,k̃LM} + Σ_{k̃} W^{(t)}_{z_i kL,k̃} h^{(t)}_{i,k̃LM}
  - This is "a linear function of the message and the residual connection".
  - The residual weight depends on z_i. (The printed m here carries no (t) superscript.)
- **Eq. (13), readout (hierarchical site energy):**
  E_i = E_i^{(0)} + E_i^{(1)} + … + E_i^{(T)}, where
  E_i^{(t)} = R_t(h_i^{(t)}) = Σ_{k̃} W^{(t)}_{readout,k̃} h^{(t)}_{i,k̃00} if t < T, and
  MLP^{(t)}_{readout}({h^{(t)}_{i,k00}}_k) if t = T.
  - Only the invariant (L = 0, M = 0) features h_{i,k00} are read out, so E_i^{(t)} is invariant.
  - The readout is linear in every layer except the last, which uses a one-layer MLP, "to maintain body ordering".
- **Eq. (15) (App. A.5.1), loss used for the paper's benchmarks:**
  𝓛 = (λ_E/B) Σ_b^B (Ê_b − E_b)² + (λ_F/(3BN)) Σ_{i=1}^{B·N} Σ_{α=1}^{3} (−∂Ê/∂r_{i,α} − F_{i,α})²
  - Forces are the negative gradient of the predicted energy.
  - λ_E = 1 and λ_F = 1000 here.
  - The printed text says "B denotes the number of batches, N the number of atoms in the batch".

**Notes for the Methods writer. These cannot be skipped.**
1. **The paper never writes the total energy E = Σ_i E_i as an equation.** Eqs. (4) and (13) define the *site*
   energy E_i as a sum over layers. For the atom sum, cite behler2007generalized Eq. (2), batzner2022nequip Eq. (2)
   or park2024scalable Eq. (1). For forces as −∇E, cite batzner2022nequip Eq. (3) or MACE's own loss Eq. (15). A
   safe Methods sentence is: "E = Σ_i E_i with E_i = Σ_t E_i^{(t)} (Batatia et al. Eq. 13; atom-sum as in Behler &
   Parrinello Eq. 2)".
2. **There is an inconsistency in the printed equations.** Eq. (4) sums t = 1…T, while Eq. (13) writes
   E_i^{(0)} + … + E_i^{(T)} and defines only the cases t < T and t = T. The paper never defines E_i^{(0)}. Do **not**
   describe it as the isolated-atom reference energy E0 on this paper's authority; that comes from the mace code and
   MACE-MP. App. A.5 only mentions "a per-atom shift via the average per-atom energy over all the training set".
3. **Symbol overloading.** L is the message/feature symmetry order (L = 0 invariant). l_max (= 3 in App. A.5) is the
   highest order of the spherical expansion of the A-features. "MACE (L = 0/1/2)" in the tables refers to the message
   L.
4. **Hyperparameters in App. A.5.1 are for the molecular benchmarks only.** They are: 2 layers; 256 uncoupled
   channels; l_max = 3; 8 Bessel functions; polynomial envelope p = 5; radial MLP [64, 64, 64, 1024] with SiLU;
   readout MLP with 16 hidden units; 5 Å cutoff; AMSGrad; lr 0.01; batch 5; EMA 0.99; weight decay 5e-7 on the
   Eq. 10/11 weights.

**Verbatim quotes.**
- [p1, Abstract] "we show that using four-body messages reduces the required number of message passing iterations to
  just two, resulting in a fast and highly parallelizable model".
- [p5, Sec. 4] "Under mild conditions on the two-body bases A_i^(t), the higher order features B^(t)_{i,ηνkLM} can
  be interpreted as a complete basis of many-body interactions [17], which can be computed at a cost comparable to
  pairwise interactions."
- [p7, Sec. 5.2] "MACE uses a continuous species embedding and when constructing the higher order features in (10), it
  does not include the species dimension k in the tensor product resulting in O(1) scaling of the model with the number
  of chemical elements S."
- [p10, Sec. 6] "Future development should concentrate on testing MACE on larger systems, including condensed phases
  and solids."

**Cite for.**
- **Methods:**
  - The MACE architecture and the equations above.
  - ν as correlation order, with ν = 3 giving 4-body messages.
  - Two message-passing layers.
  - Linear update with residual (Eq. 12).
  - Invariant-only, layer-wise readout (Eq. 13).
  - O(1) scaling of parameters with the number of elements, which is relevant because the dataset spans Li/Na/K, O,
    H, halides, chalcogens, S/C/N/B.
- **Background:** higher body order lets fewer layers suffice. MACE generalises ACE-type descriptors into a
  message-passing framework (Sec. 3, "Multi-ACE Framework").
- **Background:** learning-curve slope depends on correlation order (Fig. 2). This is a precedent for log–log error
  vs N plots.

**Do NOT cite for.**
- **The names "node embedding / interaction block / product block / readout block"** as the paper's vocabulary.
  None of these terms appears in the paper. They are mace-code module names, so cite the code/docs (or
  batatia2025foundation if it uses them) for the frozen-block naming.
- **Accuracy on crystals, ionic solids or antiperovskites.** Every benchmark here is a small organic molecule, and the
  paper lists solids as future work (Sec. 6).
- **Anything about MACE-MP, foundation models, fine-tuning, or freezing layers.** None of these appear in the paper.
- **"Equivariance does not matter."** Fig. 2 shows it shifts the curves, and the paper says both routes improve
  2-body models.
- **The MACE-MP-0b3-medium hyperparameters, or E0 handling.** See notes 2 and 4.

---

## 2. batzner2022nequip: NequIP (Batzner et al., Nat. Commun. 13, 2453, 2022)

**Summary.**
- **Model.**
  - NequIP is an E(3)-equivariant message-passing interatomic potential.
  - Its features are direct sums of O(3) irreps (rotation order l, parity p).
  - Its convolutions are tensor products of neighbour features with filters R(r)Y^l(r̂). The radial MLP uses Bessel
    basis × polynomial envelope (p = 6).
  - The total energy is a sum of atomic energies, and forces are −∇E (Eqs. 2–3).
- **Benchmarks.**
  - MD-17 and revised MD-17 with 1000 configurations: NequIP l = 3 reaches an aspirin force MAE of 8.2 meV/Å on
    rMD17 (Table 2).
  - Water/ice, trained on 133 structures: beats DeepMD trained on 133,500 on force RMSE (Table 3).
  - Formate on Cu: average force MAE 38.4 meV/Å.
  - Amorphous Li4P2O7.
  - LiPS superionic conductor: force MAE 97.8 / 25.8 / 7.7 / 4.7 meV/Å at 10 / 100 / 1000 / 2500 training
    structures (Table 4). The Li diffusivity from NequIP MD is 1.25 × 10⁻⁵ cm²/s, against 1.37 × 10⁻⁵ from AIMD.
- **Learning curves (bulk water, Fig. 5).** Equivariant l ≥ 1 models have a steeper log–log learning-curve slope than
  l = 0. Going beyond l = 1 only shifts the curve.

**Verbatim quotes.**
- [p1, Abstract] "NequIP outperforms existing models with up to three orders of magnitude fewer training data,
  challenging the widely held belief that deep neural networks require massive training sets."
- [p3, Eqs. 2–3 context] "this total potential energy is obtained as a sum of atomic potential energies. Forces are
  then obtained as the gradients of this predicted total potential energy with respect to the atomic positions
  (thereby guaranteeing energy conservation)".
- [p7, Data efficiency] "the energies and force components together give a total of M(3N + 1) labels".
- [p8] "To our surprise, we observe that the equivariant NequIP networks break this pattern. Instead they follow a
  log-log slope with larger magnitude, meaning that they learn faster as new data become available."

**Cite for.**
- **Intro/Background:** equivariant GNN potentials are data-efficient. Precedent for small-data training (10–2500
  structures, including a Li superionic conductor).
- **Methods:** E = Σ_i E_i and F_i = −∇_i E (Eqs. 2–3). Learning-curve power law ε ∝ aN^b (p7), as a precedent for
  plotting error against N on log–log axes. M(3N+1) labels per dataset, which explains why force errors converge
  with few frames.

**Do NOT cite for.**
- **Fine-tuning, pretraining or foundation models.** All models here are trained from scratch.
- **"Equivariance always changes the slope."** batatia2022mace Fig. 2 finds that at ν = 3, increasing L only
  shifts the curve. Present the two findings as different results, not as consensus.
- **MACE-specific claims.**
- **The "three orders of magnitude" figure as a general rule.** It is specifically the water/ice comparison: 133 vs
  133,500 structures.

---

## 3. behler2007generalized: Behler & Parrinello (PRL 98, 146401, 2007)

**Summary.**
- **Method.**
  - The total energy is written as a sum of atomic energies, E = Σ_i E_i (Eq. 2). Each E_i comes from an
    atomic-subnet NN with weights shared across atoms of the same type.
  - The inputs are rotation- and translation-invariant radial (Eq. 4) and angular (Eq. 5) symmetry functions within
    a 6 Å cosine cutoff (Eq. 3).
- **Application: bulk silicon (DFT-LDA, 64-atom cells).**
  - About 9000 DFT energies: 8200 for training, 800 for testing.
  - Training RMSE 4–5 meV/atom, test RMSE 5–6 meV. Force RMSE about 0.2 eV/Å.
  - The NN reproduces the E–V curves of Si phases, the RDF of liquid Si at 3000 K, and metadynamics energies.
  - It is about 5 orders of magnitude faster than DFT for 64 atoms.

**Verbatim quotes.**
- [p146401-2, Eq. 2] "The main idea is to represent the total energy E of the system as a sum of atomic contributions
  E_i, an approach that is typically also used in empirical potentials".
- [p146401-4] "A limitation of the NN is the lack of extrapolation capability to structures very different from the
  structures included in the training set."
- [p146401-4] "The accuracy of the NN is limited only by that of the training data."
- [p146401-1, Abstract] "several orders of magnitude faster than DFT".

**Cite for.**
- **Intro:** the origin of high-dimensional NN potentials.
- **Methods:** the atom-sum E = Σ E_i. Cite it together with batatia2022mace, because MACE does not write the sum
  explicitly.
- **Discussion:** limited extrapolation to structures unlike the training set. This motivates the held-out
  composition test.

**Do NOT cite for.**
- **"First MLIP."** The paper does not claim this. It says it "overcomes the limitations" of low-dimensional NNs.
- **Multicomponent systems.** It is Si only. It calls the multicomponent extension "straightforward" but does not do
  it.
- **Long-range electrostatics.** It explicitly says these are "not included".
- **General accuracy claims beyond Si.**

---

## 4. bartok2010gaussian: GAP (Bartók, Payne, Kondor, Csányi, PRL 104, 136403, 2010)

Local text: arXiv v3. Page numbers are arXiv pages.

**Summary.**
- **Method.**
  - The energy is a sum of local atomic energies within r_cut (Eq. 1).
  - Each neighbourhood is represented by a 4D-bispectrum of the smoothed local atomic density (Eqs. 2–5).
  - The atomic energy is fitted with sparse Gaussian-process regression to DFT total energies and forces (Eqs.
    6–8), using 300 sparse configurations.
- **Systems.** Bulk C (diamond), Si, Ge, Fe, and preliminary GaN. GaN adds a fixed-charge Ewald term.
- **Accuracy.**
  - Energy RMS errors below 1 meV/atom for C, Si and Ge.
  - Elastic constants and phonons close to DFT.
  - Diamond thermal expansion agrees with experiment.
  - Graphite→diamond and vacancy migration paths are well reproduced.
- **Cost.** 0.01 s/atom/timestep, about 20,000 times faster than CASTEP for 216 atoms.

**Verbatim quotes.**
- [p1, Abstract] "The models do not have a ﬁxed functional form and hence are capable of modeling complex potential
  energy landscapes. They are systematically improvable with more data."
- [p2] "if the total energy of a system is written as a sum of atomic energies ... good approximations of E can be
  obtained by restricting the set of atoms over which the index j runs to some ﬁxed neighborhood of atom i, i.e.,
  r_ij < r_cut. In fact, we take Eq. (1) with this restriction as the deﬁning feature of an interatomic potential."
- [p4] "Preliminary data for GaN, presented in the SI, shows that the extension to multi-component and charged systems
  is straightforward by augmenting the local energy with a simple Coulomb term using ﬁxed charges."

**Cite for.**
- **Intro:** kernel/GP-based MLIPs, and systematic improvability with data.
- **Methods/Background:** locality (cutoff) as the defining assumption of an interatomic potential.

**Do NOT cite for.**
- **Neural networks, message passing or equivariant features.**
- **Ionic or multicomponent materials in general.** GaN is "preliminary", in the SI.
- **Data-efficiency numbers.**

---

## 5. drautz2019atomic: ACE (Drautz, PRB 99, 014104, 2019)

**Summary.**
- **The expansion.**
  - The atomic energy is expanded in a complete, hierarchical body-ordered basis built from products of
    single-bond basis functions φ_v (Eqs. 8–12).
  - Reordering the sums defines the "atomic base" A_iv = Σ_j φ_v(r_ji), the projection of the basis on the atomic
    density (Eqs. 17–18).
  - E_i is then a polynomial in A_iv (Eq. 19), so the cost scales linearly with the number of neighbours, whatever
    the body order.
- **Basis choice.** φ_v = √(4π) R_nl(r) Y_lm(r̂) (Eq. 20). The rotation-invariant products B^(K) are given in
  Eqs. 28–34.
- **Relation to other descriptors.** Behler–Parrinello symmetry functions, SOAP/bispectrum, SNAP and MTP are
  expressed within ACE (Sec. III).
- **Application: Cu.**
  - Training data: about 55,289 DFT clusters and periodic structures (PBE and LDA).
  - The linear ACE reproduces 2–4-atom clusters to about 1 meV.
  - A nonlinear Finnis–Sinclair-like ACE (Eq. 53) with K_max = 3 reaches an RMSE of about 1–3 meV/atom, comparable
    to a Behler–Parrinello NN.

**Verbatim quotes.**
- [p014104-3, Sec. II B] "I deﬁne the atomic base as the projection of the basis functions on the atomic density
  A_iv = ⟨ρ_i|φ_v⟩ = Σ_j φ_v(r_ji)".
- [p014104-3] "This means that the time required for the evaluation of the energy scales linearly with the number of
  neighbors independent of the order of the expansion."
- [p014104-3] "the cluster expansion coefﬁcient J_ν^(K) contributes to the potential V^(K+1)". This is the K-bond
  product → (K+1)-body term relation.
- [p014104-11, Sec. V B] "The differences in reference data and training strategies used by different authors make it
  hard to compare the performance of different potentials by the RMSE alone".

**Cite for.**
- **Methods/Background:** the origin of MACE's A-basis (Eq. 8 ≈ ACE atomic base) and product basis (Eq. 10 ≈ ACE
  B^(K)). Linear scaling with neighbours regardless of body order. Completeness of the body-ordered expansion. Cite
  together with batatia2022mace, which makes the MACE–ACE link explicitly.
- **Discussion:** RMSE comparisons across different datasets are unreliable. This is useful when comparing our errors
  to literature numbers.

**Do NOT cite for.**
- **Message passing, equivariant features, or MACE itself.**
- **Neural-network ACE.** It is suggested only as future work.
- **Multicomponent accuracy.** The multicomponent formalism is given in App. A, but the application is elemental Cu
  only.
- **Forces in training.** Training was "only energies".

---

## 6. unke2021machine: Machine Learning Force Fields (Unke et al., Chem. Rev. 121, 10142, 2021)

Local text: arXiv v2. Page numbers are arXiv pages. This was a targeted read.

**Summary.**
- **Scope.** A broad review of ML force fields: the concepts (kernels, NNs, descriptors, message passing), a
  best-practices guide (data sampling, splitting, normalisation, training, validation), the chemical insights gained,
  and open challenges (locality, transferability, long-range interactions).
- **Focus.** Mostly molecules. Materials are treated in less depth.

**Verbatim quotes.**
- [p1, Abstract] "Such universal ML approximations are in principle only limited by the quality and quantity of the
  reference data used to train them."
- [p32, Sec. 3.3] "Because their extrapolation capabilities are limited, ML methods only give reliable predictions in
  regions where training data is present."
- [p37, Sec. 3.6] "They are only reliable when the test set is representative of the new data encountered during
  production tasks, i.e. when they are drawn from the same distribution. When a model has to extrapolate, it might
  give unreliable predictions, even when its performance on the test set is satisfactory."
- [p34, Sec. 3.4] "This mean energy should be calculated only from the structures in the training set."

**Cite for.**
- **Intro:** the general MLIP review citation.
- **Methods:**
  - Random test splits measure in-distribution error only, which motivates the held-out-composition split
    (Sec. 3.6 quote).
  - Correlated MD frames inflate test scores (Sec. 3.4, "data leakage"). This is relevant if any of our frames come
    from MD trajectories.
  - Energy normalisation (shifts) must use the training set only.
- **Discussion:** the locality/transferability rationale (Sec. 5.2: local models "can be applied to systems of
  different size and composition" if trained properly).

**Do NOT cite for.**
- **Foundation models, MACE, or fine-tuning/freezing.** It predates them, and no transfer-learning discussion was
  found in the sections read.
- **Quantitative benchmark numbers for solids.**
- **Any claim about uMLIPs.**

---

## 7. smith2019approaching: ANI-1ccx transfer learning (Smith et al., Nat. Commun. 10, 2903, 2019)

**Summary.**
- **Method.**
  - The ANI-1x networks are pretrained on about 5 M (5.2 M after torsion additions) DFT (ωB97X/6-31G*)
    conformations of CHNO molecules.
  - They are then retrained on about 500k CCSD(T)*/CBS conformations selected by active learning. During
    retraining, **65,280 of 325,248 parameters are held fixed, i.e. 2 of the 4 hidden layers**.
  - Each potential is an 8-network ensemble.
- **Results.**
  - Transfer learning (ANI-1ccx) beats training only on the CC data (ANI-1ccx-R): GDB-10to13 conformer-energy RMSD is
    about 23% worse without transfer.
  - The DFT-only ANI-1x has a 36% higher RMSD than ANI-1ccx.
  - It approaches CCSD(T)/CBS on the HC7/11 and ISOL6 reaction and isomerization energies and on torsion profiles
    (median MAD 0.23 kcal/mol).
  - Retraining takes about 30 min, against about 4 h for pretraining one model.

**Verbatim quotes.**
- [p2] "In transfer learning, one begins with a model trained on data from one task and then retrains the model on
  data from a different, but related task, often yielding high-accuracy predictions even when data are sparsely
  available."
- [p6, Methods] "We then retrain each ANI-1x model to the CCSD(T)*/CBS data with 65,280 of the 325,248 optimizable
  neural network parameters held constant for each ANI model in the ensemble."
- [p6–7, Methods] "The ANI models trained in this work contain four hidden layers; we leave two hidden layers to be
  optimized during the transfer learning process, while the other two layers are left ﬁxed to reduce the number of
  optimizable parameters during the training process and thus avoid overﬁtting to the smaller CCSD(T)*/CBS data set."
- [p5, Discussion] "Comparisons between transfer learning and naive training to only the small data set of
  highquality QM calculations show that transfer learning is a superior approach."

**Cite for.**
- **Intro/Background:** the precedent for pretrain-then-retrain of an NN potential with some layers frozen. The
  stated motivation for freezing is to reduce optimizable parameters and avoid overfitting a smaller dataset, which
  is the exact rationale behind our partially frozen variant.
- **Discussion:** transfer learning beats training from scratch on the small high-level dataset.

**Do NOT cite for.**
- **"Frozen fine-tuning beats full fine-tuning."** The paper never compares frozen against full retraining. It
  compares transfer learning against from scratch, and against Δ-learning.
- **Which layers were frozen.** The text does not say which 2 of the 4 were fixed.
- **"Small dataset" in our sense.** Here "small" means about 500k configurations, two to four orders of magnitude
  more than our 25–3,632 frames.
- **Changing the level of theory in our setting.** Ours is PBE→PBE, while theirs is DFT→CCSD(T).
- **Materials or solids.** It is CHNO molecules only.

---

## 8. larsen2017atomic: ASE (Hjorth Larsen et al., J. Phys.: Condens. Matter 29, 273002, 2017)

Local text: accepted manuscript. Pages are "Page N of 59". This was a targeted read.

**Summary.**
- **What ASE is.** A Python library for setting up, running and analysing atomistic simulations.
- **Core design.** The core is the `Atoms` object plus a uniform "calculator" interface to DFT codes (including VASP,
  Table 1) and interatomic potentials.
- **Modules built on top.** I/O (`ase.io` read/write), structure optimisation (BFGS, FIRE, etc.; Sec. 6.2),
  MD (Sec. 6.1, including NVT and NpT), constraints and filters (including unit-cell optimisation), NEB, EOS
  fitting and a database.
- **Units.** ASE uses eV and Å.

**Verbatim quotes.**
- [Page 2 of 59, Abstract] "Calculations of energy, forces, stresses and other quantities are performed through
  interfaces to many external electronic structure codes or force ﬁelds using a uniform interface."
- [Page 4 of 59, Sec. 2] "ASE uses eV and Å as units."
- [Page 6 of 59, Sec. 2.2] "A calculator is a black box that can take atomic numbers and positions from the atoms and
  calculate the energy and forces, and possibly other properties such as the stress tensor."

**Cite for.**
- **Methods:** the software used to read and write structures and DFT data, attach MACE as a calculator, and run
  relaxations, EOS fits or MD, if the pipeline uses ASE.

**Do NOT cite for.**
- **The extxyz format specifics, the MACE calculator, or VASP parsing details.** None of these were found in the text
  read. The I/O-format section is partly lost in extraction because of figure-only pages.
- **Any ML or MLIP claim.** It only mentions Amp as a project built on ASE.

---

## 9. frey2023neural: Neural scaling of deep chemical models (Frey et al., Nat. Mach. Intell. 5, 1297, 2023)

**Summary.**
- **What was scaled.** Model size and dataset size for two kinds of model:
  - ChemGPT language models: up to more than 1 B parameters, up to 10 M molecules.
  - GNN force fields (SchNet, PaiNN, Allegro, SpookyNet): up to 10⁵ ANI-1x molecular geometries, about 4.5 M
    force labels.
- **Scaling law.** Loss follows L(R) = αR^{−β} (Eq. 1), with R = parameters, data or compute.
- **Reported exponents.**
  - The abstract reports β = 0.17 for the language models. In the main text this is the *model-size* exponent for the
    largest dataset.
  - The abstract reports β = 0.26 for equivariant GNN interatomic potentials. The model and condition behind 0.26 are
    only in SI Table 1, which **I did not see**.
- **Equivariant vs invariant.** Equivariant GNNs (PaiNN, Allegro) have larger data-scaling exponents than invariant
  SchNet.
- **Training setup.** GNN scaling runs used **force-only training (α_E = 0) with an L1 loss**. Validation used
  unseen geometries of *seen* species.
- **Hyperparameter search.** Training-performance estimation (TPE) predicts the converged loss from about 20% of the
  training budget.

**Verbatim quotes.**
- [p1, Abstract] "a scaling exponent of 0.26 for equivariant graph neural network interatomic potentials."
- [p4] "not only do the equivariant GNNs achieve better performance for a given data budget but also they exhibit
  larger β scaling parameter values, meaning that the loss improves more quickly with increasing amounts of training
  data."
- [p4] "In these experiments, the validation set is constructed from unseen geometries and seen species (chemical
  species are the same in the training and validation sets). Repeating these experiments with a hold-out set of unseen
  chemical species will reveal whether the same trend holds".
- [p6, Methods] "Force-only training (α_E = 0 in equation (5)) was used for neural-scaling experiments".

**Cite for.**
- **Methods/Results:** fitting error ∝ N^{−β} on log–log axes. Note the sign convention: the log–log slope is −β.
- **Discussion:** equivariant GNN potentials scale better with data.
- **Discussion:** the p4 quote states that held-out-species generalisation was untested. That is a direct hook for
  our seen vs held-out composition split.

**Do NOT cite for.**
- **"0.26 is the exponent for MACE" or "for fine-tuning".** It comes from training from scratch on small organic
  molecules, with force-only L1 loss, on PaiNN/Allegro-type models.
- **β as an energy-error exponent.** Training was force-only.
- **The value 0.17 as a data exponent.** In the main text it is a model-size exponent for ChemGPT.
- **The exact model behind 0.26.** It is in the SI, which was not checked.

---

## 10. chen2022universal: M3GNet (Chen & Ong, Nat. Comput. Sci. 2, 718, 2022)

Local text: Research Square preprint. Page numbers are preprint pages.

**Summary.**
- **Architecture.** M3GNet is a materials graph network with explicit three-body (angle) interactions in the bond
  update (Eqs. 1–3), plus bond, atom and state graph convolutions. Forces and stresses come from
  auto-differentiation of the energy.
- **Training data ("MPF.2021.2.8").** Drawn from Materials Project relaxation trajectories (PBE / PBE+U): 187,687
  ionic steps of 62,783 compounds, 89 elements. Split 90/5/5.
- **Test accuracy.** MAEs of 0.035 eV/atom, 0.072 eV/Å and 0.41 GPa.
- **Applications.**
  - Phonon-DOS centre MAE 44.2 cm⁻¹.
  - Relaxations.
  - Screening 31 M hypothetical structures, which gives about 1.8 M candidates with E_hull < 0.001 eV/atom.
    Of the top 1000 any-chemistry candidates checked by DFT, 999 had E_hull < 0.001 eV/atom.
- **Training targets.** Training on energies only failed to give useful forces and stresses. Energy + force + stress
  training halved the stress error compared with energy + force.

**Verbatim quotes.**
- [p4] "Nevertheless, no work has demonstrated a universally applicable IAP across the periodic table and for all
  crystal types."
- [p3, Abstract] "existing IAPs are either ﬁtted to narrow chemistries or too inaccurate for general applications."
- [p12] "Our results suggest that it is critical to include all three properties (energy, force, and stress) in the
  model training to obtain a practical IAP."
- [p9] "Incorporating multiple elements in ML-IAPs results in a combinatorial explosion in number of regression
  coeﬃcients and corresponding data requirements. ... In contrast, the M3GNet architecture represents the elemental
  information for each atom (node) as a learnable embedding vector."

**Cite for.**
- **Intro:** an early universal IAP across the periodic table, trained on Materials Project relaxation data.
- **Background:** the move from narrow-chemistry potentials to universal ones.
- **Methods:** a justification for training on stresses (if our loss includes stress).

**Do NOT cite for.**
- **"First widely used uMLIP."** The paper can only support that it claims to be the first universal IAP across the
  periodic table. "Widely used" is not in the paper.
- **MPtrj.** M3GNet used MPF.2021.2.8. MPtrj is the CHGNet dataset.
- **Fine-tuning.** Not covered in the sections read.
- **Equivariance.** M3GNet is invariant.

---

## 11. deng2023chgnet: CHGNet and MPtrj (Deng et al., Nat. Mach. Intell. 5, 1031, 2023)

**Summary.**
- **Architecture.** CHGNet is a GNN interatomic potential with an atom graph (5 Å cutoff) and a bond graph (3 Å) for
  angles. It has 400,438 parameters.
- **Training data: the MPtrj dataset**, built from the September 2022 Materials Project.
  - 1,580,395 structures, 49,295,660 force components, 14,223,555 stress components and 7,944,833 magmoms.
  - About 146k materials, 89 elements.
  - "GGA or GGA+U", with the MP GGA/GGA+U mixing compatibility correction.
  - Filtered for settings consistency and deduplicated.
  - Split 8:1:1 *by material*.
- **Magmom head.** Magnetic moments are predicted from intermediate features as a proxy for charge state.
- **Test accuracy.** MAEs of 30 meV/atom, 77 meV/Å, 0.348 GPa and 0.032 μB with magmom training.
- **Applications.**
  - LixMnO2 charge-informed MD.
  - The LixFePO4 phase diagram. This includes **fine-tuning on Li–Fe–P–O MP structures, which cut the test error
    from 23 to 15 meV/atom**.
  - Li diffusion in garnets. This was a zero-shot test of the pretrained model: CHGNet reproduces the jump in Li
    diffusivity when Li3La3Te2O12 is slightly Li-stuffed, with activation energies in agreement with DFT
    (Fig. 6).

**Verbatim quotes.**
- [p2] "This effort resulted in a comprehensive Materials Project Trajectory (MPtrj) Dataset with 1,580,395 atom
  configurations, 1,580,395 energies, 7,944,833 magmoms, 49,295,660 forces and 14,223,555 stresses. To ensure the
  consistency of energies within the MPtrj Dataset, we applied the GGA/GGA + U mixing compatibility correction".
- [p2] "Most recently, GNN-based MLIPs trained on the periodic table (for example, M3GNet) have demonstrated the
  possibility of universal interatomic potentials that may not require chemistry-specific training for each new
  application".
- [p7] "As CHGNet is already generalized to broad chemistry during pretraining, it can also serve as a data-efficient
  and highly robust model for high-precision simulations when augmented with fine-tuning to specific chemistries".
- [p7, Methods] "Training, validation and test sets of the MPtrj dataset were randomly selected based on the 145,923
  compounds (based on the mp-id)."

**Cite for.**
- **Methods:** the origin and size of MPtrj, the pretraining set of the MACE-MP family. Cite batatia2025foundation
  for the fact that MACE-MP used MPtrj.
- **Intro:** CHGNet as one uMLIP, and fine-tuning of a pretrained uMLIP to a chemical space (LixFePO4, 23 → 15
  meV/atom).
- **Methods:** splitting by material, not by frame, as a precedent for our composition-level held-out split.

**Do NOT cite for.**
- **MP POTCAR choices (K_pv vs K_sv).** POTCARs are not mentioned anywhere in the paper.
- **"MPtrj is PBE computed with VASP".** The data section says only "GGA or GGA+U". The PBE/VASP statement in the
  paper's DFT Methods is about the authors' own new calculations. Instead, cite neumann2024orb p5: MPtraj and
  Alexandria "both use PBE ... Hubbard U ... the same DFT software implementation (VASP)". Better still, cite a
  Materials Project source.
- **Equivariance.** CHGNet is invariant.
- **Any details of the fine-tuning protocol.** They are in the SI, which was not read.

---

## 12. neumann2024orb: Orb (Neumann et al., arXiv:2410.22570, 2024)

**Summary.**
- **Architecture.** Orb is a family of universal potentials built on a Graph Network Simulator backbone with
  attention-weighted, cutoff-gated messages. It is **not equivariant by construction**: it learns invariances from
  data.
- **Non-conservative forces.** Forces and stress come from separate MLP heads, not from −∇E. Net-force and net-torque
  corrections are applied.
- **Training.**
  1. Pretrain as a denoising-diffusion model on ground-state structures.
  2. Fine-tune on energies, forces and stresses from MPtraj + Alexandria (PBE, PBE+U, VASP), using a stoichiometric
     linear reference energy.
- **Results.**
  - Upon release, Orb topped Matbench Discovery (F1 0.880 for the MPtraj+Alex model).
  - It is 3–6× faster than MACE at large system sizes on an A100.
  - Diffusion pretraining improves force/energy validation errors by 17–70% (Fig. 2).

**Verbatim quotes.**
- [p3, Sec. 2.2] "At inference time, our model requires a single forward pass to produce E, fi and σ, as we do not
  implement our forcefield as a conservative vector field."
- [p5, Sec. 2.3.3] "for finetuning a UIP, data quality and consistency is of critical importance. Here, we follow
  previous work in combining MPtraj ... with Alexandria, as both use PBE exchange-correlation functionals; Hubbard U
  corrections for transition metal oxides; no additional dispersion correction; and the same DFT software
  implementation (VASP) for geometry optimization."
- [p11, Sec. 3.4] "In contrast, conservative models like MACE automatically generate force predictions that have zero
  net force and (for non-periodic systems) zero net torque".

**Cite for.**
- **Intro:** one of the list of uMLIPs.
- **Methods/Discussion:** MPtrj is PBE/PBE+U computed with VASP (p5), and fine-tuning data must be consistent with
  the pretraining level of theory. Both support the requirement that our PBE frames match the pretraining
  functional.
- **Background:** contrast with conservative MACE (p11).

**Do NOT cite for.**
- **"Orb is equivariant / conservative".** It is neither.
- **Comparable fine-tuning experiments.** "Finetuning" in Orb means the supervised stage after diffusion
  pretraining, not adaptation to a narrow chemistry. The MD17 per-molecule fine-tunes are the closest case.
- **Matbench numbers as current.** They are "accurate as of ... 2024-10-14", and the paper itself notes that
  OMAT24 models outperform Orb-v2.

---

## 13. park2024scalable: SevenNet (Park, Kim, Hwang, Han, JCTC 20, 4857, 2024)

Local text: arXiv v1. Page numbers are arXiv pages.

**Summary.**
- **Parallelisation.** A spatial-decomposition scheme for message-passing GNN potentials that limits communication
  to the original cutoff r_c by exchanging node features and gradients. It is implemented on top of NequIP and
  interfaced with LAMMPS as SevenNet.
- **Parallel efficiency.**
  - The abstract claims "over 80% parallel efficiency in weak-scaling scenarios". The body text gives 0.67–0.83 at
    32 GPUs for the 2-layer models.
  - Strong scaling is near-ideal only when the GPUs are fully used.
- **SevenNet-0, a pretrained general-purpose model.**
  - Trained on the **M3GNet (MPF) dataset**, split 90/5/5 by material.
  - Five interaction blocks; 128 l=0, 64 l=1 and 32 l=2 features; r_c = 5 Å; 0.84 M parameters, against 16.24 M for
    GNoME.
  - Test MAEs of 24 meV/atom, 0.067 eV/Å and 0.65 GPa.
  - Used for a melt-quench of amorphous Si3N4 with more than 100,000 atoms.

**Verbatim quotes.**
- [p5, Sec. 2, Eqs. 1–2] "the potential energy (E) is expressed as a sum of individual atomic energies, and the
  atomic forces are given by the negative gradients of the energy".
- [p4] "the message-passing process employed by the GNN-IPs extends the receptive field significantly beyond rc used
  in constructing the atomic graph. ... reaching up to rc multiplied by the number of message-passing steps."
- [p19, Sec. 5] "These can also be used as pre-trained models for fine-tuning with a small number of DFT
  calculations."

**Cite for.**
- **Intro:** SevenNet as a NequIP-based uMLIP family.
- **Methods:** E = Σ E_i, F = −∇E (Eqs. 1–2). The receptive field grows as (number of layers) × r_c, which is
  relevant to MACE's 2 layers × cutoff.

**Do NOT cite for.**
- **SevenNet trained on MPtrj, or SevenNet-O / later variants.** This arXiv v1 describes SevenNet-0 trained on MPF.
  Check the JCTC version before citing details.
- **Fine-tuning results.** The paper only mentions that a fine-tuning interface exists.
- **Accuracy on ionic conductors.**

---

## 14. yang2024mattersim: MatterSim (Yang et al., arXiv:2405.04967, 2024)

**Summary.**
- **What it is.** A universal potential trained by active learning on about 17 M structures (as of release), sampled
  across the periodic table at 0–5000 K and 0–1000 GPa, labelled with PBE / PBE+U under MP settings.
- **Backbones.** Two:
  - M3GNet (invariant) for zero-shot MD.
  - Graphormer (182 M parameters) for Matbench Discovery and property prediction.
- **Claimed accuracy.** Up to a 10× error reduction over earlier uMLIPs on off-equilibrium (MPF-TP / Random-TP) sets.
  Energy MAE 36 meV/atom on MPF-TP.
- **Fine-tuning.**
  - Liquid water at rev-PBE0-D3: fine-tuning on **30 configurations matches a model trained from scratch on 900**,
    i.e. 1/30 of the data, the "97%" reduction.
  - Setup (SI S14.1): the head is **re-initialised**, with LR 2e-3 for the head and 1e-4 for the backbone. Nothing is
    frozen.
  - Fine-tuned Graphormer beats specialised models on 6 Matbench property tasks.
- **Stated limits.** Semi-local, bulk-only data, PBE level.

**Verbatim quotes.**
- [p1, Abstract] "The model can be fine-tuned for atomistic simulations at a desired level of theory or for direct
  structure-to-property predictions, achieving high data efficiency with a reduction in data requirements by up to
  97%."
- [p15] "with only 30 configurations sampled from an ab initio molecular dynamics (AIMD) trajectory with rev-PBE0-D3
  level of theory, MatterSim can be efficiently fine-tuned and the resultant model ... reaches the same performance as
  the model trained from scratch with all 900 configurations".
- [p65, SI S14.1] "Before the finetuning process, we first reset the initial parameters of the predictive head while
  retaining those of the backbone. ... we adopted an aggressive learning rate of 2 × 10−3 to the head but a relatively
  lower learning rate of 1 × 10−4 to the backbone."
- [p17, Discussion] "the current model is trained only on homogeneous bulk systems, without explicit inclusion of
  surface and interface data".

**Cite for.**
- **Intro:** a uMLIP family. Fine-tuning a pretrained uMLIP gives large data savings.
- **Discussion:** an alternative partial-adaptation strategy, differential learning rates with head reset, set
  against hard freezing.

**Do NOT cite for.**
- **Freezing layers.** Nothing was frozen in the water fine-tune. The only "frozen" mention is training the
  Graphormer stress head after the energy/force parameters were frozen in pretraining (SI p26).
- **"97%" as a general result.** It is one liquid-water case, in which the level of theory also changes
  (PBE → revPBE0-D3).
- **MACE-MP model sizes.** The SI only says the "large version" of MACE-MP-0 was benchmarked.
- **MatterSim being equivariant.** The M3GNet backbone is invariant. Graphormer has "explicit equivariant features"
  added, per p5.

---

## Cross-check of existing literature_notes.md claims (this cluster)

| key | notes claim | verdict |
|---|---|---|
| batatia2022mace | "defines the vocabulary for the frozen blocks (node embedding, interaction, product, readout)" | **Unsupported.** None of those block names appear in the paper. They are mace-code module names. |
| batatia2022mace | "two layers are enough for state-of-the-art accuracy" | Supported (Abstract, Sec. 5.1), but on molecular benchmarks only. |
| batzner2022nequip | "up to three orders of magnitude less training data" | Supported (Abstract). The specific case is water/ice, 133 vs 133,500. |
| behler2007generalized | test RMSE 5–6 meV/atom, forces about 0.2 eV/Å, 6 Å cutoff, extrapolation quote | Supported. The paper writes the test RMSE as "5–6 meV" without "/atom" in that sentence. |
| drautz2019atomic | Eqs. 17–20, 28–34, BP as special case, linear scaling | Supported. More precisely, BP G1/G2 expand in B^(1) and G3/G4 are "closely related to B^(2)". |
| deng2023chgnet | MPtrj DFT settings "(MP-compatible PBE/PBE+U, MP POTCARs)", relevant to K_pv vs K_sv | **Partly unsupported.** POTCARs are never mentioned. The data section says "GGA or GGA+U" with compatibility correction. Use neumann2024orb p5 for PBE/VASP. |
| chen2022universal | "the first widely used uMLIP" | **Unsupported as worded.** The paper supports only being the first universal IAP across the periodic table. |
| frey2023neural | "data-scaling exponent for equivariant GNN interatomic potentials is 0.26" | **Partly supported.** The abstract gives 0.26. The model and condition are in the SI (unchecked). It is force-only L1 on small molecules, trained from scratch. |
| smith2019approaching | "pretraining then fine-tuning a potential with frozen layers on a small, higher-quality dataset" | Supported, with a qualifier: "small" means about 500k configurations. The paper does not compare frozen vs full retraining. |
| park2024scalable | "Mohandas 2026 fine-tunes SevenNet-O" | Not checkable here. This paper describes SevenNet-0 (MPF-trained) only. |
