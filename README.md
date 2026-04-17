# Neuron-sim

A GPU-accelerated biophysical brain simulator built with PyTorch. Implements Blue Brain Project (BBP) / Hay 2011 gold-standard mechanisms across 9 brain regions, 30 populations, and ~2,275 neurons with ~189,100 compartments running on a single consumer GPU.

The aim is **1:1 mechanistic fidelity to published biophysics**, not scale. Every ion channel, synapse type, and circuit motif matches a cited reference — not a reduced or educational approximation.

---

## What it simulates

| Region | Populations | Cells |
|---|---|---|
| Prefrontal cortex | L2/3, L4, L5 pyr + PV, SST, VIP | 350 |
| Sensory cortex | L2/3, L4, L5 pyr + PV, SST, VIP | 350 |
| Entorhinal cortex | L2 stellate | 80 |
| Hippocampus | CA3, CA1 (+ basket), DG (+ basket) | 475 |
| Thalamus | relay + reticular | 180 |
| Basal ganglia | D1/D2 MSN, GPi, STN | 250 |
| Amygdala | pyramidal + interneuron | 110 |
| Cerebellum | Purkinje, granule, DCN | 480 |

**Connectivity** — topographic (Gaussian σ=0.3), tract-specific conduction delays from real white matter distances (Jbabdi 2015, Catani 2012), pathway-specific short-term plasticity (mossy fiber facilitating, Schaffer depressing, corticostriatal facilitating, thalamocortical depressing).

**Circuits wired** — cortical canonical microcircuit (L4→L2/3→L5, PV soma-targeting, SST dendrite-targeting, VIP→SST disinhibition), hippocampal trisynaptic loop (EC→DG→CA3→CA1→EC), basal ganglia direct + indirect + hyperdirect pathways, cerebellar parallel/climbing fiber, gap junctions between PV interneurons, uncinate PFC↔amygdala, fornix PFC↔CA1, perforant path EC↔hippocampus.

---

## Biophysics — what's actually implemented

### Ion channels (18)
All kinetic equations are voltage-clamped to the published BBP `.mod` files (or equivalent):

| Col | Channel | Reference |
|---|---|---|
| 0 | NaTs (transient Na, Nav1.2/1.6) | Hay 2011, BBP NaTs2_t |
| 1 | NaTs2 (AIS variant) | Hay 2011 |
| 2 | NaP (persistent Na, Nav1.6 window current) | BBP Nap_Et2 (Magistretti & Alonso 1999) |
| 3 | SKv3.1 (fast delayed rectifier) | BBP SKv3_1 |
| 4 | K_Pst (Kv2.1-like persistent) | BBP K_Pst |
| 5 | K_Tst (Kv4.2/4.3 A-type somatic) | BBP K_Tst |
| 6 | SK (KCa2, Ca-activated) | BBP SK_E2 (τ=6 ms) |
| 7 | Im (Kv7.2/7.3, M-current, ACh-suppressed) | BBP Im |
| 8 | Kv2.1 (delayed rectifier, slow inactivation) | Hoffman 1997 |
| 9 | BK (KCa1.1, Ca+V-activated) | Womack 2002 |
| 10 | CaHVA (Cav1/Cav2 L+P/Q combined) | BBP Ca_HVA |
| 11 | CaLVA (Cav3.1/3.2 T-type) | BBP Ca_LVA |
| 12 | Ih (HCN1/2) | Kole 2006 |
| 13 | g_pas (passive leak) | — |
| 14 | Kir2.1 (MSN down state) | Ishihara 1996, Bhatt 2005 |
| 15 | GIRK (Kir3, GABA_B-activated K) | Luscher & Slesinger 2010 |
| 16 | Kv1 (axonal delayed rectifier) | Goldberg 2008 |
| 17 | Kv4d (dendritic A-type) | Migliore 1999 |

Kinetic equations use the exponential-Euler method with a precomputed `1/(α+β)` time constant (`m' = (m_inf - m)/τ_m`), integrated with Q10 temperature correction (QT ≈ 3.2 at 34°C).

### Synaptic receptors (6)
- **AMPA** — τ=2 ms decay, 0.75 nS quantal (+ 10% mGluR co-activation)
- **NMDA** — τ=100 ms (Wang 2002, persistent activity), Mg²⁺ block per Jahr-Stevens 1990: `1/(1 + exp(-0.062V)/3.57)`, 1.5 nS quantal (+ 10% mGluR)
- **GABA_A** — τ=6 ms, E_rev = -80 mV, 1.3 nS quantal
- **GABA_B** — τ=200 ms, acts through GIRK (no separate K⁺ channel; GABA_B receptors do not conduct)
- **mGluR1/5** — τ=500 ms, IP3 → ER Ca²⁺ release (10% of ionotropic conductance)
- **Short-term plasticity** — Tsodyks & Markram 1997, pathway-specific U/τ_d/τ_f from BBP, emit-time-stamped so delays >1 step are correct

### Plasticity
- **Trace-based pair STDP** (Gerstner & Kistler 2002) — pre/post exponential traces on every neuron (τ+=16.8 ms, τ−=33.7 ms) with per-spike increments. Weight update runs every 4 steps (0.1 ms) to amortize cost; traces continue to decay per-step for accuracy.
- **Dopamine eligibility trace** — slow eligibility trace modulated by DA for basal ganglia pathways.
- **Calcium-based plasticity** (Graupner & Brunel 2012, BBP standard) — reads Ca at the **synapse's actual target compartment**, not soma. LTP when Ca > θ_p (1.2× rest), LTD when θ_d < Ca < θ_p.
- **Structural plasticity** — prunes weights < 0.1, forms new synapses between co-active pairs every 100 ms.

### Morphologies
13 real NeuroMorpho.org reconstructed morphologies (SWC format), d-lambda compartmentalized with length/area preserved on subsample:
- `hay2011_swc.js` — Hay 2011 L5b thick-tufted pyramidal
- `pv_basket.swc` — Sjostrom L5 PV basket
- `ca3_pyr.swc` — Turner CA3 pyramidal (n400)
- `ca1_pyr.swc` — Amaral CA1 pyramidal (c12861)
- `dg_granule.swc` — Vuksic DG granule
- `msn.swc` — Lai striatal MSN
- `purkinje.swc` — Dusart Purkinje
- `l23_pyr.swc`, `l23_interneuron.swc`, `l4_stellate.swc` — Markram cortical
- `amyg_pyr_morph.swc` — Michaelson BLA pyramidal
- 6 algorithmic morphologies (thal_relay, thal_retic, gpi, stn, dcn, ec_stellate)

### Neuromodulation
Four systems with exponential decay: dopamine (τ=500 ms), serotonin (τ=1000 ms), norepinephrine (τ=300 ms), acetylcholine (τ=600 ms). Modulate STDP learning rate (DA), GABA gain (5-HT), background excitability (NE), thalamic relay (ACh).

### Astrocytes
One per brain region, tracks [Ca²⁺], releases gliotransmitter (glutamate and ATP/adenosine) on firing-rate threshold.

---

## Numerical solver

**Hines solver on GPU** — batched across neurons with the same tree topology. Forward elimination and back-substitution by depth level using scatter_add ops. One level = one kernel launch. For 2,275 neurons on 16 batched groups, this is ~30 launches per integration step.

Integration: implicit Crank-Nicolson-like with `c_over_dt + g_total + axial_diag` as diagonal, `c_over_dt*V + I_ext + I_stim + I_rev` as RHS. DT = 0.025 ms (NEURON standard). V clamped to [-100, +60] mV post-solve.

---

## Running

```bash
pip install torch
python3 brain_sim.py
```

Default `main()` runs 5 epochs × 4 patterns × 100 ms training (sensory cortex patterns, dopamine-modulated STDP), then tests pattern completion with 50% partial cues over 200 ms.

Current wall-clock: ~150 s per 50 ms of simulation time (~3000× slower than realtime) on RTX 5080. The bottleneck is the per-level Python loop in the Hines solver — a future CUDA kernel or `torch.compile` pass should give 10-30× speedup.

---

## Repository layout

```
brain_sim.py          # main simulator (2500 lines)
REVIEW.md             # detailed bug review and fix rationale
DEVELOPMENT.md        # design notes, calibration log, known issues
*.swc                 # real neuron morphologies from NeuroMorpho.org
hay2011_swc.js        # Hay 2011 L5b morphology (JS array format)
*.html                # standalone interactive visualizations
```

---

## Known limitations (see REVIEW.md for full detail)

**Correctness-tier issues — all resolved** (5 CRITICAL, 8 HIGH, 5 MEDIUM fixed in 2026-04-17 review pass). Summary:
- ~~I_ext accumulated every step, driving PV cells into depol block~~ → split `I_stim` (persistent) from `I_ext` (per-step transient).
- ~~GIRK conductance triple-counted~~ → single path through `g_k_girk` with GABA_B activation factor.
- ~~NaP used wrong formula (was always-on at rest)~~ → BBP `Nap_Et2` sigmoid canonical.
- ~~Calcium plasticity read soma Ca for all synapses~~ → reads at each synapse's target compartment.
- ~~STP timing under delays used latest pre spike~~ → uses actual emit time reconstructed from delay.
- ~~STDP "last-spike" truncation missed all-pair interactions~~ → trace-based pair model.

**Remaining tuning (empirical):**
- Firing rate calibration is an ongoing process; 22/30 populations are currently in their literature-defined physiological ranges with `bg_rate` + `_bg_overrides` as baseline. Remaining 8 are borderline or silent (ec, amyg_in) and need cell-type channel density adjustment rather than bg tuning.
- Run-to-run variance is ±10-20% due to stochastic Poisson background.

**Performance (not correctness):**
- Hines solver uses a Python loop over depth levels (~30 kernel launches per step per group × 16 groups = ~480 launches per dt). A proper batched CUDA kernel would reduce this to ~60 launches per dt.
- STDP weight update is coarsened to every 4 steps (0.1 ms) to amortize per-learner gather cost; traces decay per-step to maintain accuracy.

---

## References

Core biophysics:
- Hay et al. 2011 — *Models of Neocortical Layer 5b Pyramidal Cells Capturing a Wide Range of Dendritic and Perisomatic Active Properties* — L5b channel densities, NaP/NaTs kinetics.
- Markram et al. 2015 — *Reconstruction and Simulation of Neocortical Microcircuitry* (BBP) — cell-type channel densities, STP parameters, canonical microcircuit wiring.
- Ramaswamy & Markram 2015 — L2/3 and L4 channel densities.

Cell-type specifics:
- Hu et al. 2014, Goldberg et al. 2008 — PV+ fast-spiking interneurons
- Urban-Ciecko & Barth 2016 — SST+ Martinotti (dendrite-targeting)
- Prönneke et al. 2015, He et al. 2016 — VIP+ disinhibitory
- Magee 1998 — CA1 Ih gradient (soma→distal 16×)
- Schmidt-Hieber 2004 — DG granule
- McCormick 1992, Destexhe 1998 — thalamic relay/reticular
- Wolf 2005, Gruber 2003 — MSN Kir2.1 down state
- Gillies & Willshaw 2006, Terman 2002 — STN pacemaking
- Raman 1999, De Schutter 1994 — Purkinje
- D'Angelo 2001 — cerebellar granule
- Pastoll 2013, Giocomo 2007 — EC stellate grid cells

Synaptic/plastic:
- Tsodyks & Markram 1997 — STP model
- Jahr & Stevens 1990 — NMDA Mg block
- Wang 2002 — NMDA τ=100 ms for working memory
- Dobrunz & Stevens 1997 — Schaffer STP parameters
- Salin et al. 1996 — mossy fiber facilitation
- Kreitzer & Regehr 2000 — parallel fiber depression
- Graupner & Brunel 2012 — calcium-based plasticity

Circuit:
- Douglas & Martin 2004 — cortical canonical microcircuit
- Albin et al. 1989 — basal ganglia direct/indirect pathways
- Pfeffer et al. 2013, He et al. 2016 — VIP disinhibition
- Jbabdi et al. 2015, Catani 2012 — human DTI tractography (tract distances)

---

## License

Research / educational use. Citations required for published derivatives.
