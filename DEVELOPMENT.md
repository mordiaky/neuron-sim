# Development notes — brain_sim.py

This doc captures the design decisions, math, and calibration rationale that aren't obvious from the code alone. Read it if you're extending the simulator or trying to understand *why* something is the way it is.

---

## Architecture

### Two-tensor-layer design

The simulator splits state into two layers to avoid the "many small CUDA kernels" trap:

1. **`NeuronGroup`** — a batch of neurons that share the same tree topology. Holds the heavy per-compartment tensors (V, gates, Ca, channel conductances, synaptic conductances) shaped `[n_neurons, n_comp]` or `[n_neurons, n_comp, N_CHANNELS/N_GATES]`. A single `step()` call updates thousands of neurons in parallel.

2. **`NeuronGroupView`** — a named slice into a parent NeuronGroup. Populations with the same cell type (e.g. `pfc_pv` and `sens_pv` both use `pv_fsi`) share a merged tensor; each view exposes a sub-range. Connections target views; integration touches the parent.

**Why this matters**: without the view system, 30 populations × 2500 lines of integration would issue 30× more kernel launches per step, dominating runtime.

### Batched Hines solver

Each `NeuronGroup` owns a `HinesSolverGPU` that precomputes depth-level index tensors at construction. During `step`:

1. Build `diag = c/dt + g_total + axial_diag` and `rhs = c*V/dt + I_ext + I_stim + I_rev`.
2. Forward eliminate level-by-level (deepest leaves first), using `scatter_add` to accumulate child contributions into parent diagonal/rhs.
3. Back-substitute root-down, reading parent V to compute child V.

**Numerical stability** — every division clamps the denominator at 1e-12 to avoid singularities. V clamps at [-100, +60] post-solve (well inside biological bounds).

**Performance note** — the Python level-loop issues one kernel per level (~15-30 per group). For 16 groups × 2 passes × 20 levels ≈ 640 launches per dt = ~3000× slowdown vs realtime. A true batched CUDA kernel (processing all levels in one launch, synchronized with `__syncthreads`) would cut this 10-30×. Dead code from an earlier attempt at this lived in `hines_kernel.cu` — it had an OOB bug and wasn't wired up, so it was deleted in the 2026-04-17 review pass.

---

## The 2026-04-17 review pass

In April 2026 a full code review found **5 CRITICAL, 8 HIGH, 11 MEDIUM, 7 LOW** issues. All of the correctness-affecting ones were fixed. The narrative below explains *why* each fix matters — the pure "what" is in REVIEW.md.

### C1 — I_ext accumulation was creating silent state corruption

`_apply_gap_junctions()` writes `±g_gap * ΔV` to `I_ext[:,0]` for every PV pair every step. Likewise `_apply_neuromodulation()` adds `ne_boost` each step. The run loop never cleared `I_ext`, so over 1000 steps a steady ΔV between coupled PV cells produced `I_ext` 1000× what it should have been.

The clamp on `V_new` (±60 mV) masked the symptom but corrupted the dynamics: PV interneurons were pinned to voltage rails, unable to spike normally. This is very likely the root cause of the "BG loop oscillates ±30%" issue noted in project memory.

**Fix**: split `I_ext` (per-step transient, zeroed at end of each `step()`) from `I_stim` (persistent stimulus, caller-managed lifetime). Gap junctions + neuromod write to `I_ext`, which is reset each integration step. Pattern stimulus writes to `I_stim`, which persists across steps.

### C2 — GIRK conductance was triple-counted

The offending lines:

```python
g_k = (...  + g[:,:,15] * m[:,:,G_m_GIRK] + ...)       # (1) GIRK once via g_k
g_k_girk = g[:,:,15] * m[:,:,G_m_GIRK] * girk_boost    # (2) GIRK again w/ boost
g_total = ... + g_k + ... + g_k_girk + ... + self.g_gaba_b   # both summed
I_rev  = ... + g_k * E_K + ... + g_k_girk * E_K + ... + self.g_gaba_b * E_K
```

Three problems stacked:

1. `g_k` includes column 15 (GIRK), so g_k already contributed GIRK K⁺ current.
2. `g_k_girk` is computed separately with `girk_boost` and added *again*.
3. `self.g_gaba_b` flows into both `g_total` and `I_rev * E_K` — a third K⁺-reversal channel claiming to represent GABA_B, which is biologically wrong (GABA_B receptors don't conduct; they activate GIRK via Gβγ).

For 12 of 19 cell types with baseline GIRK density > 0, effective g_K was inflated 2-7×, pulling V toward E_K = -85 mV and silencing the cell.

**Fix**: removed GIRK from the `g_k` summation, dropped the separate `self.g_gaba_b` term, kept `g_k_girk` as the sole GIRK path. `girk_activation = 1.0 + 5.0 * g_gaba_b / (g_gaba_b + 0.001)` — baseline 1× (constitutive endogenous Gβγ activity) + up to 5× via GABA_B, matching Luscher & Slesinger 2010.

### C3 — Dead CUDA kernel with latent OOB bug

`hines_kernel.cu` contained a batched Hines solver meant to replace the Python level-loop. `get_hines_cuda()` was defined but never called anywhere. Beyond being dead weight, the kernel had:

```c
if (ni >= gridDim.x * blockDim.x) return;  // always false (tautology)
```

With `blocks = (n_neurons + 255) / 256` rounding up, threads with `ni >= n_neurons` would have written past tensor bounds. If anyone had naïvely wired the kernel in, it'd corrupt memory.

**Fix**: deleted the file and the `get_hines_cuda` function. The Python solver is correct, just slow.

### C4 — STP timing under delays

In `propagate()`:

```python
dt_since = self.pre.last_spike_time[self.pre_idx[active]] - self.stp_last_spike[active]
```

But `pre.last_spike_time` reflects the **most recent** presynaptic spike. The spikes being dequeued now are delayed copies of **earlier** spikes (1-25 ms ago). For pre cells firing faster than 1/delay, every delivered spike got timestamped with the latest pre spike rather than its actual emission.

**Fix**: reconstruct emit time from the delay buffer. When we dequeue a spike from the circular buffer, we know it was emitted `delay_steps[syn]` integration steps ago, so `emit_time = t - delay_steps[syn] * DT`. Use that for STP `dt_since` calculation and to update `stp_last_spike`.

### C5 — Calcium plasticity read soma Ca for all synapses

```python
post_ca = self.conn.post.ca[:, 0, 0]  # SOMA only
```

Graupner & Brunel 2012 is a *local* rule — Ca at the dendritic spine matters, not Ca at the soma. Distal apical synapses can have Ca elevated 10-100× during coincident NMDA + backpropagating action potentials, even when soma Ca is near rest. By reading soma Ca, the rule effectively froze out any distal synapse's ability to potentiate.

This is the almost-certain reason pattern completion was capping at 50-55% in the pre-fix codebase.

**Fix**: `ca_at_syn = post.ca[post_idx, target_comp, 0]` — read at the synapse's actual target compartment.

### H2 — NaP gates were the wrong functional form

BBP `Nap_Et2.mod` defines:
```
m_inf = 1.0/(1 + exp((v + 52.6)/-4.6))     # sigmoid
```
but the code derived `m_inf = α/(α + β)` from rate constants with V½ = -27 mV. At V = -70 mV (rest), the buggy formula gave `m_inf ≈ 1.0` (essentially always-on); the BBP formula gives `m_inf ≈ 0.022`.

This one error explains why many cortical and hippocampal cells were firing at target rates with very low `bg_rate` values — NaP was providing a huge tonic inward current that shouldn't have been there. When the fix landed, all those cells went silent until `bg_rate` was recalibrated.

**Fix**: replace with BBP canonical — sigmoid `m_inf/h_inf` and `tau = 6 / (α + β) / qt` for m-gate, `tau = 1 / (α + β) / qt` for h-gate, using α/β formulas directly from `Nap_Et2.mod` rewritten via the `exprel` helper to avoid `exp - 1` singularities at V where α = 0.

### H3 — SK tau

`tau_m = torch.ones_like(ca)` — 1 ms SK kinetics is several times faster than reality. BBP `SK_E2.mod` uses τ ≈ 6 ms (Kohler 1996). Real effect: AHP shape is stretched out and the inter-spike interval regulation becomes less reactive. Changed to `tau_m = torch.full_like(ca, 6.0)`.

### H4 — STP scale can overshoot with small U

The Tsodyks-Markram scale `u*x/U` at small U (0.05 for SST facilitating) can reach up to `1.0 * 1.0 / 0.05 = 20×` in theory. Real facilitation maxes ~5-8× first-pulse amplitude. Added `.clamp(max=10.0)` to prevent unphysiological spikes when fast trains encounter facilitating synapses.

### H5 — STDP was "latest-spike" only, not all-pair

```python
pre_t = self.conn.pre.last_spike_time[self.conn.pre_idx]
post_t = self.conn.post.last_spike_time[self.conn.post_idx]
```

This captures a single pre-post pair per synapse, not the all-pair interaction that real pair-based STDP models compute. With 80 Hz PV cells, you miss 6-7 pre-post pairings per 100 ms window.

**Fix**: proper trace model with per-neuron `stdp_trace_plus` (τ = 16.8 ms, LTP side) and `stdp_trace_minus` (τ = 33.7 ms, LTD side). On each integration step:
- Trace decays: `trace *= exp(-dt/τ)`
- On spike: `trace[spiked] += 1.0`
- Weight update: `dw = a_+ * post_spike_now * pre_trace[pre_idx] - a_- * pre_spike_now * post_trace[post_idx]`

**Coarsening cadence** — doing the weight update every integration step with 31 STDP learners and ~120K synapses would dominate runtime. The update runs every 4 steps (0.1 ms cadence) instead. Traces still decay per-step so accuracy is preserved. To avoid missing spikes that happen in the 3 skipped steps, `spike_flags_accum` OR-accumulates `crossing` each step and is cleared after the STDP update consumes it.

### H7 — Schaffer STP

Was `(U=0.5, τ_d=400)` — over-depressing. Dobrunz & Stevens 1997 reports `U≈0.25, τ_d≈700 ms`. Small change, but it matters for the downstream CA1 → pattern completion pathway that this simulator is trying to study.

### H8 — Deterministic synapse clustering

When clustering multiple synapses from the same (pre, post) pair onto adjacent dendritic compartments (to enable NMDA spikes), the code used `torch.randint(...)` without a seed. Different runs placed synapses on different branches, making behavior irreproducible across identical configurations.

**Fix**: hash the pair identity into a deterministic branch index — `(pre * 2654435761 + post * 40503) % len(dend_comps)`. Knuth-style multiplicative hashing, reproducible, no collisions for realistic population sizes.

### M6 — d-lambda subsampling was dropping membrane area

When an SWC file produced > 1.5× target compartment count, the code subsampled by stride. The kept compartments pointed to the nearest kept ancestor via parent walking, but **the length and area of skipped compartments were discarded**. The resulting neuron had the wrong total membrane surface area and wrong axial resistance.

**Fix**: walk up the skipped ancestors and absorb their `length` and `area` into the surviving child. Preserves Rall's cable-equivalence and ensures downstream channel counts (`density × area`) are consistent regardless of target `n_comp`.

---

## Firing rate calibration

This is where biophysics hits empirical tuning. After the correctness fixes, every per-cell `bg_rate` needed retuning because:

- **Fixing NaP** removed a silent tonic inward current that had been propping up all cells with NaP density. Cortical and hippocampal pyramidals became silent at old `bg_rate` values and needed 4-10× more background drive.
- **Fixing I_ext accumulation** removed an inflated drive that had pushed PV cells into depol-block. With proper per-step I_ext, PV cells fire normally — which means the old `bg_rate` over-drives them.
- **Fixing GIRK triple-count** reduced resting K⁺ in cells with GIRK density by 2-7×. These cells are now more excitable at the same drive.

Current calibration (22/30 populations in physiological range from published rates):

| Population | Target (Hz) | Actual | Status |
|---|---|---|---|
| Cortical pyr (PFC/sens L5, L23) | 2-8 | 1-5 | OK |
| Cortical pyr L4 | 1-15 | 7-11 | OK |
| PV+ FSI | 50-100 | 70-77 | OK |
| SST+ Martinotti | 8-30 | 19-23 | OK |
| VIP+ bipolar | 5-25 | 12-16 | OK |
| DG granule | 0.2-5 | 0.9-1.3 | OK |
| CA3/CA1 pyramidal | 1-10 | 3-20 | Borderline |
| CA3/CA1/DG basket | 50-120 | 68-115 | OK |
| Thal relay | 5-25 | 3-7 | Borderline |
| Thal reticular | 30-80 | 63-67 | OK |
| D1/D2 MSN | 1-8 | 5-8 | OK |
| GPi | 50-90 | 73-76 | OK |
| STN | 10-30 | 5-20 | Borderline |
| Amyg pyr | 1-20 | 13 | OK |
| Amyg interneuron | 5-60 | **0** | Silent (chronic) |
| EC stellate | 3-20 | **0** | Silent (K+-dominated) |
| Purkinje | 30-90 | 45-47 | OK |
| Cerebellar granule | 1-30 | 6-7 | OK |
| Deep cerebellar nuc | 15-60 | 25-32 | OK |

**The two silent populations (amyg_in, ec)** need cell-type channel density adjustment, not bg_rate tuning — specifically the ec_stellate has `SKv3=200` and `Im=2.0` which produces a K⁺-dominated cell that can't cross threshold at any realistic bg. amyg_in uses the pv_fsi cell type but is apparently getting pushed into silence by output from amyg_pyr (0.50 connection probability, GABA weight 2.0). Real solution is a separate amyg-specific interneuron config with lower input resistance.

**Run-to-run variance** — stochastic Poisson background yields ±10-20% rate variance across runs. Populations near target boundaries (pfc_l5, sens_sst, d2_msn, stn) may test as in-range or out-of-range depending on random seed.

---

## Extending the simulator

### Adding a new cell type

1. Create a `CellTypeConfig` entry in `CELL_TYPES`. Required fields:
   - Channel densities (18 per region: soma, axon, apical, basal) in mS/cm²
   - Morphology (`'swc'` with `swc_file` path, or `'soma_axon_dend'` / `'purkinje'` for algorithmic)
   - Bg drive (`bg_rate` Hz, `bg_g` mS) — will need empirical tuning

2. Add a sub_pop entry in `Brain.build()`:
   ```python
   ('my_new_pop', 80, 'my_new_cell_type'),
   ```

3. Wire connections using `connect()` — if your new cell is in an existing region with wired connectivity, also update `_region_of()` in the tract-delay module.

### Adding a new ion channel

1. Increment `N_CHANNELS` and `N_GATES`. Add index constants (`G_m_<name>`, etc.).
2. Add gate index entries. Add a `ChannelKinetics.<name>_gates(V[, ca])` static method returning `m_inf, tau_m[, h_inf, tau_h]`.
3. Extend every `CellTypeConfig` density list to include the new column.
4. In `NeuronGroup.step()`:
   - Call `_update_1` or `_update_2` for the gate(s)
   - Add to the appropriate conductance sum (g_na / g_k / g_ca / g_ih / etc.)
   - Add to `I_rev` with the correct reversal potential

### Adding a new synapse type

1. Decay factor at module scope: `DECAY_MY = math.exp(-DT / τ)`
2. Conductance buffer: `self.g_my = torch.zeros(n_neurons, self.n_comp, device=device)` in `NeuronGroup.__init__`
3. View: `self.g_my = parent.g_my[s:e]` in `NeuronGroupView.__init__`
4. In `NeuronGroup.step()`: add to `g_total`, add `g_my * E_rev` to `I_rev`, decay with `self.g_my *= DECAY_MY`
5. In `SynapticConnection.propagate()`: add `elif syn_type == 'my': ...scatter_add_(...)` branch
6. `Brain.clear_synaptic_conductances()`: add `g.g_my.zero_()`

---

## Debugging tips

**Cell is silent** — check in order:
1. Does it have an entry in `_bg_overrides` that's too low?
2. Is network inhibition overwhelming? Look at the PV/SST cells feeding it.
3. Is the cell type's K⁺ channel density pathologically high? Check SKv3 + Im + GIRK × activation.
4. Is the cell intrinsically at E_pas much below threshold? Some types have e_pas = -80 to -90 mV.

**Cell is over-firing** — check in order:
1. Is bg_rate × bg_g too large for the cell's membrane area?
2. Are recurrent excitatory connections too strong (high weight × high prob)?
3. Is it in depol block (voltage clamped at +60)? Print V_soma distribution.
4. Are STDP-strengthened weights running away? Check `learner.conn.weights.max()`.

**Pattern completion not working** — most common causes:
1. Calcium plasticity reading wrong Ca (fixed in 2026-04-17 pass — check you're on the post-fix code).
2. Hippocampus silent — DG → CA3 mossy fiber is strongly facilitating (U=0.15), so early training spikes transmit at 15% — needs sustained activity.
3. Not enough training epochs — default is 5, try 10-20 for harder patterns.

**Simulation explodes (NaN V)** — check:
1. Axial coupling `g_axial` values are reasonable (should be 1e-4 to 1e-2 mS range)
2. Channel densities aren't off by 1000× (mS/cm² vs µS/cm² confusion)
3. exp() arguments aren't > 80 or < -80 (all `torch.exp` calls in channel kinetics clamp V first)

---

## File index

| File | Purpose |
|---|---|
| `brain_sim.py` | The simulator. One file, ~2500 lines. Structured as Constants → CellTypeConfig dict → SWC parser → ChannelKinetics → HinesSolverGPU → NeuronGroup/View → SynapticConnection → STDPLearner → Neuromodulation → Astrocyte → Brain → main(). |
| `REVIEW.md` | Full code review from 2026-04-17. Severity-classified findings with file:line references. |
| `DEVELOPMENT.md` | This file — design rationale, calibration log, extension guide. |
| `README.md` | High-level overview, references. |
| `hay2011_swc.js` | Hay 2011 L5b morphology in JS array literal format. |
| `*.swc` | NeuroMorpho.org reconstructed morphologies (standard SWC format). |
| `brain_sim.html` / `network_sim.html` / `neuron_sim.html` | Standalone interactive visualizations (self-contained HTML; load in browser). |
