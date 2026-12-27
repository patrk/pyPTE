# Direct or indirect? (experimental)

dPTE compares two channels at a time, so in a chain `a → b → c` it also finds
`a → c`, and at short lags ranks it above the real edges. `conditional_PTE`
asks the question a bivariate measure cannot: once `b`'s past is known, does
`a` still say anything about where `c`'s phase goes next?

$$PTE_{X \to Y \mid Z} = I(Y_{t+\delta} ; X_t \mid Y_t, Z_t)$$

For every ordered pair it conditions on each other channel in turn and keeps
the smallest value, so the pair is judged against whichever channel explains
it best.

```python
from pyPTE import conditional_PTE

result = conditional_PTE(signal, seed=0)  # band-passed, channels x samples
result.transfer  # bits beyond chance, conditioned; small for indirect pairs
result.unconditioned  # the same without conditioning, for comparison
result.conditioned_on  # which channel did the screening
```

## How it was checked

Delayed Kuramoto oscillators with measurement noise, band-passed to 8–12 Hz,
in-band SNR 17 unless stated, 20 recordings per row, default settings. The
table gives how often a direct edge's conditional transfer ranks above each
kind of non-edge (AUC), with plain unconditioned transfer for comparison:

| network | vs indirect | vs reverse edges | vs unrelated channels |
|---|---|---|---|
| chain `a → b → c` plus two unrelated channels, 120 s | **1.00** (0.97) | 0.99 (1.00) | 1.00 (1.00) |
| the same, 32 s | **0.99** (0.89) | 0.95 (0.99) | 0.98 (1.00) |
| chain, source `a` at SNR 4 | **1.00** (0.82) | 0.98 (0.86) | 1.00 (1.00) |
| chain, middle node `b` at SNR 4 | **0.06** (0.29) | 0.89 (0.90) | 0.98 (1.00) |
| common driver, `a → b` 10 samples and `a → c` 22 samples late | **1.00** (0.99) | 1.00 (1.00) | 1.00 (1.00) |

In every chain recording the indirect pair `a → c` was screened by `b`, and
in every common-driver recording the spurious `b → c` by `a`: in the
common-driver network its transfer fell from 49 to 12 millibits, against 34
for the real edges.

The row that fails matters most. **A noisy middle node cannot screen**: when
`b` is observed at SNR 4, its phase says too little about the rhythm passing
through it, conditioning on it leaves most of `a → c` in place, and the edges
that touch `b` weaken too, so the indirect pair outranks them. In real data
the channel in the middle is often the weakest one. Conditional transfer can
show that a pair is indirect; a pair that keeps its transfer is not thereby
shown to be direct.

Earlier, with fixed conditioners, 8, 12 or 16 bins, lags of 4, 10 or 16
samples and two coupling strengths, the direct edges of a chain ranked above
its indirect pair in every recording of every combination, and above their
own reverse at AUC 0.92 to 1.00.

**A ring of six**, each node driving the next, 10 recordings per setting.
Time-reversed dPTE already finds the ring well here, but ranks an edge above
the two-hop pair that skips a node only at AUC 0.87–0.90. Conditional transfer
raised that to 0.99–1.00 at 12 bins and 0.95–1.00 at 8, though at 8 bins and
strong coupling its ranking of edges above all non-edges was no better than
dPTE's (0.97, worst recording 0.90).

**The chain from `epoched_analysis.py`**, where every channel is a 90% delayed
copy of the one before plus noise, so all four carry nearly the same rhythm.
Time-reversed dPTE ranks the network exactly backwards there (AUC 0.00 for
one-hop pairs above longer ones). Conditional transfer improved that to 0.70
at 12 bins and 0.77 at 16: better, not solved. When channels are near-copies,
a noisy middle channel cannot screen the ends from each other.

## What it does not do

- **No significance.** The bias floor comes from shuffling the source within
  each conditioning state, which keeps the counts the plug-in bias depends on
  but ignores autocorrelation. Pairs with no flow averaged 2 to 4 millibits
  at 120 s, but single values reached 25, and at 32 s the average was 14 and
  single values reached 55. Compare a pair's conditional transfer with its
  unconditioned value and with other pairs in the same recording, not with 0,
  and decide significance with the tests in
  [Running a real analysis](analysis.md) first.
- **No time reversal.** Nothing in it cancels an SNR gap or instantaneous
  mixing the way time reversal does for dPTE. A noisy source was harmless
  above; a noisy middle node was not; mixing has not been tested.
- **One conditioning channel at a time.** A pair joined by two parallel
  indirect paths keeps its transfer, since neither path alone explains it.
- **Few bins.** Conditioning adds a fourth variable to the histogram, so the
  default is `(2n)^(1/4)` bins held between 8 and 16: 15 at 30,000 samples
  and 11 at 8,000. That rule is a heuristic, checked at those two lengths
  only, and it gives fewer bins than `binning="locking"` would choose for
  dPTE. The conditional direction held at lags of 4 to 16 samples with 8 to
  16 bins, but it has not been mapped the way bivariate dPTE has. At 32 s
  the no-flow floor was several times its 120 s value.
- **Cost.** Each of the `m (m − 1)` pairs is conditioned on `m − 2` channels,
  each with its own permutations, so the cost grows with the cube of the
  channel count: on 120 s at 250 Hz, about 0.5 s for 4 channels, 5 s for 8
  and 45 s for 16. Pass only the channels whose edges you want to
  check.
- **Phase oscillators only.** Nothing here has been checked on neural-mass
  models or real recordings. Treat it as a way to ask which of the edges you
  already trust are direct, and report it as exploratory.
