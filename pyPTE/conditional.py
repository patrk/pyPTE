"""Conditional phase transfer entropy: is a connection direct?

dPTE is bivariate, so a chain ``a -> b -> c`` also shows ``a -> c``. Conditioning
on ``b`` asks whether ``a`` still says anything about ``c``'s future once ``b``'s
past is known, I(c_future ; a | c, b). For a chain it should not.

Experimental. It has been checked on simulated ground truth only, and where it
works is set out in the guide's section on direct connections.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from pyPTE.core.pyPTE import DelayRule, _entropy, prepare_phase


@dataclass(frozen=True)
class ConditionalResult:
    """Conditional transfer for every ordered channel pair.

    Attributes
    ----------
    transfer : numpy.ndarray
        m x m conditional transfer in bits beyond chance, ``transfer[i, j]``
        from ``i`` to ``j``: the smallest value over every single other channel
        conditioned on. It falls towards the no-flow floor when another channel
        accounts for the flow, as for the indirect pairs of a chain. That floor
        is above 0 and depends on the bins and the recording length (see
        `conditional_PTE`), so compare values within one analysis, not across
        analyses. NaN on the diagonal.
    conditioned_on : numpy.ndarray
        m x m index of the channel that gave that smallest value, -1 on the
        diagonal and for two-channel input, where nothing can be conditioned on
    unconditioned : numpy.ndarray
        m x m transfer in bits beyond chance with no conditioning, estimated
        with the same bins and floor, for comparison
    n_bins : int
        phase bins used
    delay : int
        analysis delay in samples
    """

    transfer: npt.NDArray[np.float64]
    conditioned_on: npt.NDArray[np.int64]
    unconditioned: npt.NDArray[np.float64]
    n_bins: int
    delay: int


def conditional_bincount(n_samples: int) -> int:
    """Bins for the four-way states conditional PTE counts.

    Conditioning on one channel adds a fourth variable to the joint state, so
    the histogram has n_bins ** 4 cells. (2 n) ** (1/4), held between 8 and 16,
    is a heuristic, checked in simulation at 30,000 samples (15 bins) and
    8,000 (11 bins).
    """
    return int(np.clip(np.floor((2 * n_samples) ** 0.25), 8, 16))


def _effective(
    ypr: npt.NDArray[np.int64],
    base: npt.NDArray[np.int64],
    x: npt.NDArray[np.int64],
    n_bins: int,
    n_digits: int,
    n_permutations: int,
    rng: np.random.Generator,
) -> float:
    """I(ypr ; x | base) in bits, less its mean under a stratified permutation.

    ``base`` packs ``n_digits`` phase codes: the target's past, and the
    conditioning channel's if there is one. The source is shuffled among
    samples that share the same ``base`` state, which keeps the counts of
    (base, x) and of (ypr, base) exactly and breaks only the link with the
    target's future. The plug-in bias depends on those counts, so most of it
    cancels. The shuffle ignores autocorrelation, which clumps samples within a
    state, so with no flow the remainder still sits above 0 (see
    `conditional_PTE`).

    Of the four entropies in I(ypr ; x | base), only H(ypr, base, x) changes
    under the shuffle, so the difference reduces to that one term.
    """
    n = ypr.size
    prefix = (ypr * n_bins**n_digits + base) * n_bins
    observed = _entropy(prefix + x, n)
    # sort once by state; a random fraction added to each sample's state rank
    # then sorts the samples into a random order within each state
    order = np.argsort(base, kind="stable")
    sorted_x = x[order]
    rank = np.cumsum(np.r_[0, np.diff(base[order]) != 0]).astype(float)
    null = 0.0
    permuted = np.empty_like(x)
    for _ in range(n_permutations):
        permuted[order] = sorted_x[np.argsort(rank + rng.random(n))]
        null += _entropy(prefix + permuted, n)
    return null / n_permutations - observed


def conditional_PTE(
    time_series: npt.ArrayLike,
    *,
    n_bins: int | None = None,
    delay: DelayRule = "zero-crossing",
    n_permutations: int = 10,
    seed: int | None = None,
) -> ConditionalResult:
    """Conditional transfer, to tell direct connections from indirect ones.

    For every ordered pair ``(i, j)`` it conditions on each other channel
    ``z`` in turn, I(j_future ; i | j, z), and keeps the smallest. If some
    channel carries everything ``i`` says about ``j``, as the middle node of a
    chain does, that minimum falls to about 0, while a direct connection keeps
    its transfer. Each value has its estimation bias removed with a stratified
    permutation of the source (see ``ConditionalResult.transfer``).

    Experimental. In simulated delayed phase-oscillator chains and common
    drivers it ranked direct connections above indirect ones in nearly every
    recording. It fails when the middle node of a chain is the noisy one: its
    phase then says too little to screen the ends, and the indirect pair
    outranks the real edges. On a chain whose channels are near-identical
    noisy copies of one rhythm it improved the ranking only partly. It
    conditions on one channel at a time, so a pair joined by two parallel
    indirect paths keeps its transfer. Use it to rank,
    and to ask which of the edges a significance test found are direct; it
    reports no significance itself: the permutation ignores autocorrelation,
    and no-flow pairs sit above 0, by a few millibits on average at 120 s
    but up to 25 for single pairs, and more on shorter recordings.
    Compare a pair's conditional transfer with its unconditioned one and with
    other pairs in the same recording, not with 0.

    Band-pass first, as for PTE. Cost grows with the cube of the channel
    count.

    Parameters
    ----------
    time_series : numpy.ndarray
        m x n array, channels by samples
    n_bins : int, optional
        phase bins; by default `conditional_bincount` of the sample count.
        This is fewer than ``binning="locking"`` would choose, so the few-bins
        warning PTE gives is not raised here; in simulation the conditional
        direction held at lags of 4 to 16 samples with 8 to 16 bins.
    delay : {"zero-crossing", "phase-increment"} or int
        as for PTE
    n_permutations : int
        permutations averaged for each bias floor
    seed : int, optional
        seeds the permutations

    Returns
    -------
    ConditionalResult
    """
    data = np.asarray(time_series, dtype=float)
    if data.ndim != 2:
        raise ValueError(
            f"time_series must be 2-d (channels x samples), got {data.ndim}-d"
        )
    m, n = data.shape
    if m < 2:
        raise ValueError(f"need at least 2 channels, got {m}")
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be at least 1, got {n_permutations}")
    if n_bins is None:
        n_bins = conditional_bincount(n)
    if n_bins < 2:
        raise ValueError(f"n_bins must be at least 2, got {n_bins}")

    with warnings.catch_warnings():
        # the few-bins warning concerns bivariate dPTE; see n_bins above
        warnings.simplefilter("ignore", RuntimeWarning)
        d_phase, analysis_delay, n_bins = prepare_phase(
            data, binning=n_bins, delay=delay
        )

    rng = np.random.default_rng(seed)
    future = d_phase[:, analysis_delay:].astype(np.int64)
    past = d_phase[:, :-analysis_delay].astype(np.int64)

    transfer = np.full((m, m), np.nan)
    unconditioned = np.full((m, m), np.nan)
    conditioned_on = np.full((m, m), -1, dtype=np.int64)
    for j in range(m):
        for i in range(m):
            if i == j:
                continue
            unconditioned[i, j] = _effective(
                future[j], past[j], past[i], n_bins, 1, n_permutations, rng
            )
            best, best_z = unconditioned[i, j], -1
            for z in range(m):
                if z in (i, j):
                    continue
                value = _effective(
                    future[j],
                    past[j] * n_bins + past[z],
                    past[i],
                    n_bins,
                    2,
                    n_permutations,
                    rng,
                )
                if best_z == -1 or value < best:
                    best, best_z = value, z
            transfer[i, j] = best
            conditioned_on[i, j] = best_z
    return ConditionalResult(
        transfer=transfer,
        conditioned_on=conditioned_on,
        unconditioned=unconditioned,
        n_bins=n_bins,
        delay=analysis_delay,
    )
