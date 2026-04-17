# Code Review — brain_sim.py + hines_kernel.cu

Date: 2026-04-16
Scope: Full review of `brain_sim.py` (2503 lines) and `hines_kernel.cu` (118 lines).
Standard: 1:1 biophysical accuracy vs. published BBP/Hay 2011 / Markram et al. references.

Severity legend: **CRITICAL** (wrong physics / silent corruption), **HIGH** (significant deviation from cited reference), **MEDIUM** (correctness bug, bounded effect), **LOW** (efficiency / style).

---

## CRITICAL

### C1 — `I_ext` accumulates without per-step reset (gap junction & neuromod blow-up)
**File:** brain_sim.py:976, 2154–2155, 2174, 2189, 1087
**Evidence:** `NeuronGroup.I_ext` is allocated at init, set in 6 places, but `run()` never zeros it. Each step:
- `_apply_gap_junctions()` adds `±g_gap*ΔV` to `I_ext[:,0]` for every PV pair
- `_apply_neuromodulation()` adds `ne_boost` and ACh boost to `I_ext[:,0]`
- `step()` reads `I_ext` into RHS — but never clears it

Over 1000 steps (25 ms), a steady ΔV between coupled PV cells produces an `I_ext` 1000× the per-step contribution. The voltage clamp `V_new.clamp(-100, +60)` masks the symptom but corrupts the dynamics: PV interneurons effectively get unbounded depolarizing/hyperpolarizing drive.

**Fix:** at top of `run()` step loop, zero `I_ext` for every group BEFORE applying gap junctions / neuromod. Stimulus injection (`present_pattern`, `test_recall`) needs a separate persistent channel (e.g., a `tonic_drive` tensor that is preserved, while `I_ext` is per-step transient).

---

### C2 — GIRK conductance is triple-counted
**File:** brain_sim.py:1061, 1077, 1079, 1081–1083

```python
g_k = (... + g[:,:,15] * m[:,:,G_m_GIRK] + ...)  # line 1061 — GIRK once
g_k_girk = g[:,:,15] * m[:,:,G_m_GIRK] * girk_boost  # line 1077 — GIRK again with boost
g_total = ... + g_k + ... + g_k_girk + ... + self.g_gaba_b  # both summed
I_rev = ... + g_k_girk * E_K + ... + self.g_gaba_b * E_K
```

GIRK column 15 is added:
1. Inside `g_k` (no boost) → flows into `g_total` and `g_k * E_K` in `I_rev`
2. As `g_k_girk` (with boost) → flows into `g_total` and `g_k_girk * E_K` in `I_rev`
3. `self.g_gaba_b * E_K` is *also* added to `I_rev` while `self.g_gaba_b` is added to `g_total` — this is a third K+-reversal channel for GABA_B that the comment on line 1074–1075 says is supposed to act *only* via GIRK boost.

Net effect: GIRK is over-counted by ~`(1 + boost) + (g_gaba_b mass)`. With `girk_boost` saturating at 6× and non-zero baseline GIRK in 12/19 cell types, every cell with GIRK has effective `g_K` inflated 2–7×. This shifts resting potential toward E_K (-85 mV) and silences cells.

**Fix:** Remove GIRK (column 15) from the `g_k` sum on line 1053–1063. Either keep `g_k_girk` separate OR drop the separate `self.g_gaba_b` term and let GABA_B act exclusively through GIRK.

---

### C3 — CUDA Hines kernel is dead code, AND has out-of-bounds bug
**Files:** brain_sim.py:21–31, hines_kernel.cu:11–113

`get_hines_cuda()` is defined but **never called** anywhere. The 118-line CUDA kernel is unreachable. The Python solver (HinesSolverGPU.solve) uses pure PyTorch scatter_add via a Python loop over depth levels — the very inefficiency the CUDA kernel was written to fix.

Worse, if the kernel were wired in:
- **hines_kernel.cu:22** `if (ni >= gridDim.x * blockDim.x) return;` is always false (tautology). Should be `if (ni >= n_neurons) return;`. With `blocks = (n_neurons + 255) / 256` rounding up, threads with `ni >= n_neurons` would write past tensor bounds → memory corruption.
- **hines_kernel.cu:14, 30** `g[ci]` is a single shared coupling vector `[n_comp]`, but the Python solver passes `self.g_axial` shaped `[n_neurons, n_comp]` (per-neuron axial coupling, scaled differently per cell type in heterogeneous batches). Even if called, the kernel would use the wrong indexing.

**Fix:** Either wire up the kernel correctly (fix the bound check, switch `g` to `[n_neurons, n_comp]` with `ni*n_comp + ci` indexing, and call it from `HinesSolverGPU.solve`) — or delete the file.

---

### C4 — STP timing uses *latest* presynaptic spike, not the delivered spike
**File:** brain_sim.py:1412, 1425

```python
dt_since = self.pre.last_spike_time[self.pre_idx[active]] - self.stp_last_spike[active]
...
self.stp_last_spike[active] = self.pre.last_spike_time[self.pre_idx[active]]
```

When propagate() runs, `pre.last_spike_time` reflects the most recent presynaptic spike — but the spikes being delivered NOW are delayed copies of *earlier* spikes (1–25 ms ago for cortico-cortical). For pre cells that fire faster than 1/delay, every delivered spike is timestamped with the latest pre spike rather than its actual emission time.

Effect: STP recovery (`exp(-dt_since/tau_d)`) is computed against wrong `dt`. Facilitating synapses (mossy fiber U=0.15, tau_f=1000) get under-facilitated; depressing synapses recover too fast.

**Fix:** Stamp each enqueued spike with its emission time (extend `_spike_queue` to a dict/tensor of `(syn_idx, emit_time)`), then dequeue with that timestamp.

---

### C5 — Calcium-based plasticity samples soma Ca for all synapses
**File:** brain_sim.py:1505–1506

```python
post_ca = self.conn.post.ca[:, 0, 0]  # SOMA Ca only
ca_at_syn = post_ca[self.conn.post_idx]
```

Graupner & Brunel 2012 calcium plasticity is *local* — Ca at the dendritic spine where the synapse lives, driven by NMDA influx and BPAPs. Using soma Ca undercounts dendritic Ca elevation by 1–2 orders of magnitude. Distal apical synapses (perforant path → CA1, SST→pyr distal) effectively never see `theta_p`, so LTP cannot occur at those synapses.

This is the most likely root cause of the "pattern completion 50–55%" issue noted in the project memory.

**Fix:** index Ca by `post.ca[post_idx, target_comp[active], 0]` to read at the actual synapse compartment.

---

## HIGH

### H1 — `clear_synaptic_conductances` does not clear `I_ext`
**File:** brain_sim.py:2314–2321

`test_recall` calls `clear_synaptic_conductances()` between trials, but I_ext (which has been accumulating gap-junction/neuromod current since simulation start — see C1) is never reset. Trial N starts with garbage state from trials 1..N-1. Once C1 is fixed, this becomes moot.

### H2 — NaP m_inf and h_inf use rate-constant form instead of BBP sigmoid
**File:** brain_sim.py:587–594

BBP `Nap_Et2.mod` defines `m_inf = 1/(1+exp((v+52.6)/-4.6))` directly (sigmoid with V½=-52.6, k=4.6) and a tau formula. The code derives m_inf from rate constants α/(α+β) with V½=-27, producing far steeper activation. At V=-50 the code gives m_inf≈0.98 vs. BBP's 0.64. Persistent Na is over-active near rest, increasing baseline excitability and potentially explaining tendency toward depolarization block in small interneuron populations.

**Fix:** Replace with sigmoid m_inf and tau formulas from `Nap_Et2.mod`.

### H3 — SK channel τ fixed at 1 ms (BBP uses ~6 ms)
**File:** brain_sim.py:660 — `tau_m = torch.ones_like(ca)`

Real SK kinetics are slower (`tau_skca` 6–15 ms in BBP `SK_E2.mod`). Tau=1 ms makes SK track Ca instantly, which over-shapes the AHP and shortens inter-spike intervals. Affects cortical pyramidal AHP and dopamine cell pacemaking.

### H4 — Per-pair STP scale divides by tiny U
**File:** brain_sim.py:1421 — `stp_scale = u_eff * x_eff / self.stp_u`

For SST facilitating synapses with `U=0.03`, peak `stp_scale` can reach `1.0 * 1.0 / 0.03 = 33×`. Combined with already-high SST→pyr weights, this can produce GABA spikes 30× larger than intended. The Tsodyks-Markram "release scale" is normally `u*x` directly (proportional to release probability) — the `/U` normalization is a tuning artifact, not from the model.

**Fix:** drop the `/self.stp_u` normalization; tune base `weight` instead.

### H5 — STDP uses only most-recent pre and post spike
**File:** brain_sim.py:1468–1470

`pre_t` and `post_t` are last-spike times only. Real STDP (and BBP implementations) use all-to-all or nearest-neighbor pairs across spike trains. With high-firing PV at 80 Hz, you miss 6–7 pre-post pairs per 100 ms; LTP/LTD windows are mostly invisible.

**Fix:** Maintain pre/post spike traces (`x_pre = x_pre*exp(-dt/tau_+) + δ_pre_spike`) and compute `dw = a_+ * x_pre * δ_post - a_- * x_post * δ_pre` per timestep. Standard pair-based STDP, O(synapses) per step.

### H6 — Hines per-level Python loop is the actual bottleneck
**File:** brain_sim.py:828–844 (HinesSolverGPU.solve)

For trees with depth ~20–30, this issues 60+ kernel launches per group per timestep (forward + back). With ~16 groups, that's ~1000 launches per dt. The dead CUDA kernel was meant to fix this but isn't used. After fixing C3, this becomes ~32 launches per step.

### H7 — Hippocampal Schaffer collateral STP is over-depressing
**File:** brain_sim.py:1880–1881 — `stp=(0.5, 400.0, 50.0)`

Dobrunz & Stevens 1997 gives U≈0.25, tau_d≈700 ms for CA3→CA1 Schaffer. The code uses U=0.5 (twice as depressing) and τ_d=400 (twice as fast recovery). Combined with C5 (no local Ca for plasticity), Schaffer LTP is doubly compromised.

### H8 — Spike clustering by random branch chooses NEW branch per syn pair
**File:** brain_sim.py:1296–1320

The intent (cluster co-active synapses on adjacent compartments to enable NMDA spikes) is correct, but `seed_comp = dend_comps[torch.randint(...)]` is called with `torch.randint` inside a Python loop without a fixed seed — different runs produce different topologies. For reproducibility (verifying biophysical results across runs), need a deterministic seed per pair.

---

## MEDIUM

### M1 — Volume factor uses `area * 1e3` — units inconsistency
**File:** brain_sim.py:971
```python
self.vol_factor = 1.0 / (2.0 * 96485.0 * depth_shell * per_areas.clamp(min=1e-20) * 1e3)
```
Faraday F=96485 C/mol. Standard form: `i_Ca / (2 F Vol)` where Vol = depth*area in cm³. The `* 1e3` factor converts mol → mmol (so concentration ends up in mM). Looks correct but worth a comment explaining the unit chain `(uA / (C/mol * cm * cm² * 1e3 mmol/mol)) = mM/ms` — verify dimensionally.

### M2 — `present_pattern` overwrites neuromod-applied I_ext
**File:** brain_sim.py:2055
`group.I_ext.zero_()` wipes anything already added by `_apply_neuromodulation()` for that step. Once C1 is fixed, this is desired behavior, but currently it also wipes accumulated noise — masking the C1 bug for the stimulated group but not others.

### M3 — Astrocyte gliotransmitter writes to soma only
**File:** brain_sim.py:1622–1624
`self.group.g_ampa[:, 0] += 0.01e-3` — writes only to compartment 0 (soma). Real astrocytes release glutamate at tripartite synapses throughout the dendritic tree. Single-compartment write is a simplification not flagged in code.

### M4 — Structural plasticity expansion does not resize STDP eligibility for non-dopamine rules
**File:** brain_sim.py:1485–1489 (only the `dopamine` branch resizes)
After `structural_plasticity_step()` adds synapses, eligibility is shorter than weights. Currently masked because `dw = torch.zeros_like(weights)` rebuilds each step, but if any rule is added later that accumulates in eligibility, it'll desync.

### M5 — `parse_swc_js` regex is brittle
**File:** brain_sim.py:373–386
Single regex with greedy DOTALL match; any malformed comma/whitespace will silently drop points. Fine for the canonical Hay 2011 file but no validation that all SWC rows parsed.

### M6 — d-lambda subsampling breaks electrotonic length
**File:** brain_sim.py:495–507
When `len(compartments) > target_ncomp * 1.5`, the code subsamples by index and rewires parents to nearest kept ancestor. This skips compartments without summing their lengths/areas into the survivor, so the resulting neuron has the wrong total membrane area and wrong axial resistance for branch sections.

**Fix:** Either don't subsample (let n_comp grow), or merge skipped compartments' length/area into the next kept one along the path.

### M7 — `nats_gates` uses `mvhalf=-32` — Hay 2011 NaTs2_t ✓ but BBP NaTs uses `-38`
**File:** brain_sim.py:575–576
Both variants exist in literature. Code matches Hay 2011 NaTs2_t (V½=-32). Document which variant is canonical for this sim.

### M8 — STN/GPi loop oscillation noted in memory; cause likely H4 + C1
The ±30% run-to-run variation in BG firing rate (project memory) is consistent with C1 (accumulated I_ext biasing GPi over runs) and H4 (over-large STP scale on STN→GPi creates step-function-like input).

### M9 — Empty `_soma_boost` dict
**File:** brain_sim.py:2224–2227
Both entries are `0.0`; the conditional adds zero. Dead code or a tuning hook that was reverted — remove or document.

### M10 — `_init_gates` doesn't initialize Kv1 h gate properly
**File:** brain_sim.py:1012–1013
Initializes both `G_m_Kv1` and `G_h_Kv1`. ✓ OK on re-read. (Keeping this slot to note: every channel with gates ≥1 is correctly initialized.)

### M11 — `c_over_dt = self.cap / DT` precomputed at init
**File:** brain_sim.py:967
Means changing DT after construction silently breaks the integration. Either recompute on `step` or assert DT is constant.

---

## LOW

### L1 — Unique-slot loop in `enqueue_spikes` is O(unique_slots) Python iter
**File:** brain_sim.py:1378–1382
For high-rate pre cells with broad delay distributions, this can launch dozens of small kernels per step. Replace with `torch.bincount` / `index_put_(accumulate=True)`.

### L2 — `parse_swc_standard` reads file line-by-line in Python
**File:** brain_sim.py:389–403
Fine for one-shot init; not a runtime concern.

### L3 — `Brain.save()` writes per-group state with f-string keys
**File:** brain_sim.py:2371–2381
Names from `self.neuron_groups` include views; saved tensors are CPU clones of view slices, not the merged underlying tensors. Restoring would be tricky. Document save format.

### L4 — `mglur` decay (500 ms) is generous
**File:** brain_sim.py:99
mGluR1/5 IP3 cascades are slower (~1–3 s for full Ca transient), but 500 ms is within range for the IP3R activation phase.

### L5 — `Brain.__init__` uses `device='cuda'` string default
Auto-falls back to CPU if no CUDA, but build prints "GPU: ..." inside cuda branch only — fine.

### L6 — `compute_tract_delay` jitter is 10% Gaussian, can produce negative delays
**File:** brain_sim.py:1225, 1331
Clamped to `min=0.5 ms` after sampling. Fine but documents physiological jitter as ±10% which is probably tighter than reality (±20–30% is more typical for myelinated tracts).

### L7 — Comment typo: "Bhatt et al." attribution appears 13× in literature comments — looks like a templated placeholder. Verify each citation against the actual paper before publication.

---

## Summary table

| ID  | Severity | One-line                                              | Lines               |
|-----|----------|-------------------------------------------------------|---------------------|
| C1  | CRITICAL | `I_ext` never cleared per step (gap junc/neuromod)    | 976, 2154, 2174     |
| C2  | CRITICAL | GIRK conductance triple-counted                       | 1061, 1077, 1083    |
| C3  | CRITICAL | CUDA kernel never called + OOB bug if it were         | 21–31, .cu:22       |
| C4  | CRITICAL | STP uses latest pre spike, not delivered spike        | 1412, 1425          |
| C5  | CRITICAL | Calcium plasticity reads soma Ca for all synapses     | 1505                |
| H1  | HIGH     | `clear_synaptic_conductances` doesn't clear I_ext     | 2314                |
| H2  | HIGH     | NaP gates use wrong form (rate const vs BBP sigmoid)  | 587–594             |
| H3  | HIGH     | SK τ=1 ms (BBP=6 ms)                                  | 660                 |
| H4  | HIGH     | STP scale `/U` over-amplifies facilitating synapses   | 1421                |
| H5  | HIGH     | STDP uses only most-recent spike pair                 | 1468                |
| H6  | HIGH     | Hines per-level Python loop = many small kernels      | 828                 |
| H7  | HIGH     | Schaffer STP over-depressing vs Dobrunz 1997          | 1881                |
| H8  | HIGH     | Synapse clustering non-deterministic                  | 1296–1320           |
| M1  | MEDIUM   | vol_factor unit chain undocumented                    | 971                 |
| M2  | MEDIUM   | `present_pattern` wipes neuromod I_ext                | 2055                |
| M3  | MEDIUM   | Astrocyte writes to soma only                         | 1622                |
| M4  | MEDIUM   | STDP eligibility resize only on dopamine branch       | 1485                |
| M5  | MEDIUM   | parse_swc_js regex brittle                            | 373                 |
| M6  | MEDIUM   | d-lambda subsampling drops length/area                | 495                 |
| M7  | MEDIUM   | NaTs V½=-32 vs -38 — document variant                 | 575                 |
| M8  | MEDIUM   | BG oscillation likely caused by C1 + H4               | (analysis)          |
| M9  | MEDIUM   | `_soma_boost` dict is no-op                           | 2224                |
| M11 | MEDIUM   | `c_over_dt` precomputed; DT change breaks silently    | 967                 |
| L1  | LOW      | Inefficient unique-slot loop                          | 1378                |
| L4  | LOW      | mGluR decay 500 ms (within range, document)           | 99                  |
| L6  | LOW      | Tract jitter 10% — possibly under-spec                | 1225                |

---

## Recommended fix order

1. **C1** first (single line in `run()` step loop). This will likely change firing rates everywhere — recalibrate `_bg_overrides` after.
2. **C2** (delete GIRK from `g_k` sum). Will lower g_K in 12/19 cell types — expect firing rates to rise; recalibrate.
3. **C5** (index Ca by target_comp). Pattern completion should jump well above 55%.
4. **C4** (timestamp queued spikes). STP becomes correct under delays.
5. **H4** (drop `/U` in stp_scale). Re-tune base weights after.
6. **C3** (delete or wire up kernel). Performance, not correctness — defer if not blocking.
7. Then HIGH-tier biophysics (H2, H3, H5, H7).
8. MEDIUM/LOW as time permits.

The hippocampal silence and BG oscillation noted in your memory are downstream of C1, C2, C5 — fixing those should resolve both without per-population tuning.
