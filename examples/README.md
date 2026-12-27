# pyPTE examples

Each example builds a system whose directed connectivity is known in advance,
runs pyPTE on it, and **asserts** that the result matches the ground truth. They
are written to be run, not just read: if an assertion fails, the claim it makes
is no longer true.

```bash
uv sync --group examples
uv run python -m examples.two_node_coupling
```

Pass `--quick` to any of them for a faster, lower-resolution run. Figures are
written to `examples/figures/`. The docs build runs every example except
`tvb_connectome` in quick mode and fails if an assertion does; the numbers
below are from full runs.

Signal-to-noise ratios below are in-band, as power, after the band-pass
filter. `kuramoto_network`, `neural_mass_network` and `tvb_connectome` add
their noise inside the dynamics and none on the measurement, so no such ratio
applies to them.

## Suggested order

### 1. `two_node_coupling.py` — does it recover direction at all?

One oscillator drives another with a fixed lag; both carry the same noise
(SNR about 70), are band-passed to the rhythm and analysed with time reversal
and `binning="locking"`. Sweeps coupling strength and lag, confirming dPTE rises
above 0.5 in the driving direction (0.71 at full coupling), falls below in
reverse, and sits at 0.5 when the two are independent. It grows with the lag,
from 0.54 at 2 samples to about 0.8 near a full cycle.

The fourth panel is the counterweight and the most important part: two
**independent** oscillators differing only in signal-to-noise ratio. Plain
dPTE climbs to 0.78 at an eight-fold noise gap (SNR 190 against 3), because
the noisier channel is less predictable from its own past and the cleaner one
appears to drive it. The time-reversal-differenced dPTE stays at 0.49.

### 2. `significance_testing.py` — what fixes that

Opens up `surrogate_test` rather than just using it. Three band-passed
channels: A really drives C, with equal noise (SNR 190), while B is
independent but eight times noisier (SNR 3). In the raw matrix both A→B
(0.72 on average) and A→C (0.85) look like findings. Against its own null
the artefact is rejected in 8 of 10 realisations, but not in the one the
figure shows; time reversal rejects it in all ten and confirms A→C in all
ten.

Also draws the Benjamini-Hochberg cutoff, so the correction is visible rather
than implied.

Note a practical constraint it demonstrates: with `n` surrogates no p-value can
fall below `1 / (n + 1)`, so too few surrogates makes every pair uncallable
regardless of effect size.

### 3. `kuramoto_network.py` — recovering a known graph

Delayed Kuramoto oscillators in two topologies: a directed ring, and two
symmetrically-wired groups joined by one-way bridges, each over 20 noise
realisations. Scored with AUC, which needs no threshold, because the recovered
matrix is dense while the truth is sparse.

- The ring is recovered in every realisation: AUC 0.95 ± 0.03, lowest 0.88.
- The two groups score 0.84 ± 0.10, as low as 0.59, and 4 of 20 realisations
  fall below 0.75. Bridges are reported the right way round (AUC 0.97 against
  their reverse), but a bridge's input spreads through its synchronised group,
  so the indirect A → B pairs compete with it (0.67 ± 0.18).
- Symmetrically coupled pairs do not sit at 0.5. Their natural frequencies
  differ, and that gives each pair a direction: 0.11 from 0.5 on average,
  against 0.19 for a bridge. Averaging a pair's two orientations always gives
  exactly 0.5, which is how an earlier version of this example missed it.

A single realisation would have given 1.00 for the two groups (seed 1) or 0.59.

### 4. `neural_mass_network.py` — how much data, and what more of it buys

Jansen-Rit cortical columns producing a genuine alpha rhythm (verified at
~11 Hz with essentially all power in the 8–13 Hz band), coupled with a
transmission delay.

Eight columns in a directed ring, five realisations, 15 to 200 s, band-passed
and scored with `result.directed`. Each realisation goes from finding nothing
to finding every edge, the right way round, somewhere between 15 and 60 s; the
two- and three-hop paths become significant with them, so precision is 0.5 at
15 s and a third from then on. Those paths are not errors — information
genuinely flows that way — but they are not edges of the network, and no
recording length separates the two.

### 5. `epoched_analysis.py` — the pipeline you would actually run

Two conditions, 40 epochs of 8 s each, group statistics, both corrections.
Sweeping the epoch count shows how much data the direction needs: 5 epochs
(40 s) find none of the three edges, 10 find one, and 20 or more find all
three. Epochs let you compare conditions; they do not get more out of the
data than one recording of the same total length.

It also quantifies the central limitation. In a chain `a → b → c → d` where only
one-hop links exist, 10 samples per hop, SNR about 70 at `a` falling to about
40 at `d`:

| separation | mean dPTE | real edge? |
|---|---:|---|
| 1 hop | 0.576 | **yes** |
| 2 hops | 0.625 | no |
| 3 hops | **0.659** | no |

dPTE rises with path length at this per-hop lag, so ranking pairs by it
returns close to the inverse of the true network. pyPTE recovers the flow,
not the wiring.

### 6. `breakdown_map.py` — where the direction breaks

Delayed Kuramoto pairs coupled A → B, with measurement noise, swept one
condition at a time: an SNR gap between independent channels, equal SNR on
both, a noisier driver, instantaneous mixing, and coupling back from B. Plain
dPTE reads 0.56 between independent channels at SNR 17 and 8, and a coupling
backwards once its driver drops to SNR 4; time reversal cancels the gap and keeps the true
sign down to a driver SNR of 2. Equal low SNR fades the coupling towards 0.5
without reversing it, mixing alone makes no time-reversed direction, and
equal coupling both ways reads 0.5.

### 7. `tvb_connectome.py` — the same question on real anatomy

Everything above builds its own ground truth. This one uses The Virtual Brain's
bundled 76-region connectome, derived from tract-tracing rather than diffusion
imaging, so the directionality is genuine anatomy: 268 of its 1,560 edges exist
in one direction only, while tract lengths are correctly symmetric.

The result is largely negative, which is why it is worth running. Band-passed
and time-reversed, dPTE sees which regions connect (|dPTE − 0.5| separates
one-way tracts from unconnected pairs at **AUC 0.78**) but not which way: its
sign scores **0.53**. At 27% density nearly every region pair is also joined by
short indirect paths — the same limitation as example 5, at whole-brain scale.
Plain dPTE scores 0.39, below chance, because regions receiving more input
oscillate more cleanly and read as drivers. TVB stores its weights as
`[to, from]`, so the example scores dPTE against their transpose.

It also runs into an arithmetic wall: 2,850 channel pairs put the strictest FDR
threshold below `2e-5`, while `N` surrogates cannot yield a p-value below
`1 / (N + 1)`, so nothing survives edgewise testing at a practical surrogate
count. Use `cluster_permutation` at this scale.

Needs the optional TVB group, which is kept separate because `tvb-data` is a
~50 MB download:

```bash
uv sync --group examples --group tvb
uv run python -m examples.tvb_connectome
```

Note that TVB's `JansenRit` diverges to NaN on this connectome at default
coupling, so the example uses `Generic2dOscillator`.

## Shared code

- `models/kuramoto.py` — delayed Kuramoto oscillators with arbitrary directed
  coupling, plus topology builders: `ring_with_shortcut`, `two_groups`,
  `global_coupling` (mean-field) and `local_coupling` (nearest-neighbour). The
  symmetric variants are negative controls only with `freq_spread=0`: detuned
  oscillators read as directed even when the coupling is symmetric.
- `models/neural_mass_model.py` — coupled Jansen-Rit columns, integrated with
  stochastic Heun and a delay ring buffer.
- `utils/plotting.py` — shared figure style and a connectivity-matrix helper
  that puts row 0 at the top, since plotting defaults would flip a connectivity
  matrix top to bottom.

Both models use their own Euler-Maruyama/Heun integrators rather than an SDE
library. `sdeint` cannot integrate delay equations at all — its `f(y, t)` has no
access to history — and the delay is what makes coupling directional.

## Removed examples

The previous `kuramoto_global.py`, `kuramoto_local.py`, `mne_demo.py` and
`utils/stats.py` were deleted rather than repaired. None of them ran: they used
the pre-2024 axis convention, called `DataFrame.as_matrix()` (removed in pandas
1.0), or imported a module that has never been importable on Python 3.

Their ideas survive elsewhere. The global/local coupling distinction is now
`global_coupling` and `local_coupling` in `models/kuramoto.py`; the condition
contrast that `utils/stats.py` attempted is now `pyPTE.group_contrast`, without
the inverted Bonferroni correction and flipped significance mask it carried.
