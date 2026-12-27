"""
Where does the direction break?
===============================

Delayed Kuramoto oscillators coupled one way, A -> B, observed with
measurement noise, band-passed to 8-12 Hz and analysed with
``binning="locking"``, plain and time-reversal-differenced. Each cell is one
condition over many independent realisations; the panels sweep one thing at
a time:

a. independent pairs, the second channel ever noisier;
b. a real coupling, both channels equally noisy, ever noisier;
c. a real coupling whose driver is the noisier channel;
d. instantaneous mixing of the two channels, a stand-in for volume conduction;
e. coupling back from B to A, up to equal strength both ways.

Signal-to-noise ratios are in band, as power, after the filter. The coupling
lag is 12 samples at 250 Hz, about half a cycle, and the phases diffuse at
0.4 rad per square-root second with no frequency difference between the
oscillators, so that only the coupling can give a direction.

Run with::

    uv run python -m examples.breakdown_map [--quick]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

from examples.models.kuramoto import simulate
from examples.utils import style
from examples.utils.plotting import FIGURES, save, use_house_style
from pyPTE import PTE

FS = 250.0
LAG = 12
STRENGTH = 4.0
ALPHA = butter(4, [8.0, 12.0], btype="band", fs=FS, output="sos")
# a unit-power-0.5 rhythm in white noise of sd 1.0 leaves an in-band SNR of
# about 17.4 after the 8-12 Hz filter; SNR scales with 1 / sd**2
SD_AT_17 = 1.0


def noise_sd(snr: float) -> float:
    return SD_AT_17 * np.sqrt(17.4 / snr)


def cell(
    n_pairs: int,
    n_samples: int,
    *,
    seed: int,
    snr_a: float,
    snr_b: float,
    forward: float = 1.0,
    back: float = 0.0,
    mix: float = 0.0,
) -> np.ndarray:
    """dPTE[A -> B] of ``n_pairs`` independent pairs, plain and time-reversed.

    The pairs are simulated together as one block-diagonal network, which is
    the same as simulating them one by one and much faster. Returns
    n_pairs x 2.
    """
    coupling = np.zeros((2 * n_pairs, 2 * n_pairs))
    for k in range(n_pairs):
        coupling[2 * k, 2 * k + 1] = STRENGTH * forward
        coupling[2 * k + 1, 2 * k] = STRENGTH * back
    phases = simulate(
        coupling,
        n_samples=n_samples,
        fs=FS,
        delay=LAG / FS,
        freq_spread=0.0,
        noise=0.4,
        seed=seed,
    )
    rng = np.random.default_rng(seed + 1)
    out = np.empty((n_pairs, 2))
    for k in range(n_pairs):
        a, b = phases[2 * k], phases[2 * k + 1]
        a, b = a + mix * b, b + mix * a
        a = a / a.std() * np.sqrt(0.5) + noise_sd(snr_a) * rng.standard_normal(a.size)
        b = b / b.std() * np.sqrt(0.5) + noise_sd(snr_b) * rng.standard_normal(b.size)
        pair = sosfiltfilt(ALPHA, np.vstack([a, b]), axis=1)
        for column, reverse in enumerate((False, True)):
            dPTE, _ = PTE(pair, binning="locking", time_reversal=reverse)
            out[k, column] = dPTE[0, 1]
    return out


def sweep(values, make, *, n_pairs: int, n_samples: int) -> np.ndarray:
    """One cell per value; returns values x n_pairs x 2."""
    return np.array(
        [
            cell(n_pairs, n_samples, seed=1000 * i + 7, **make(v))
            for i, v in enumerate(values)
        ]
    )


def _panel(ax, x, data, *, letter, title, xlabel, log=False):
    for column, color, label in (
        (0, style.AMBER, "plain"),
        (1, style.BLUE, "time-reversed"),
    ):
        mean, sd = data[:, :, column].mean(1), data[:, :, column].std(1)
        ax.plot(x, mean, "o-", color=color, lw=1.5, ms=4, label=label)
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.15, lw=0)
    ax.axhline(0.5, ls="--", lw=0.8, color=style.QUIET)
    if log:
        ax.set_xscale("log")
        ax.set_xticks(x, [f"{v:g}" for v in x])
        ax.minorticks_off()
    ax.set(xlabel=xlabel, ylabel=r"dPTE (A $\rightarrow$ B)", ylim=(0.15, 0.95))
    style.panel(ax, letter, title)


def main(quick: bool = False) -> None:
    use_house_style()
    n_pairs = 6 if quick else 20
    n_samples = 15000 if quick else 30000  # 60 s or 120 s
    kw = {"n_pairs": n_pairs, "n_samples": n_samples}
    # how far a mean of n_pairs may sit from 0.5 by chance alone
    tolerance = 0.07 if quick else 0.04

    gaps = np.array([17.0, 8.0, 4.0, 2.0])
    levels = np.array([64.0, 17.0, 8.0, 4.0, 2.0])
    mixes = np.array([0.0, 0.2, 0.4, 0.8])
    backs = np.array([0.0, 0.5, 0.75, 1.0])

    print("independent pairs, unequal SNR ...")
    gap = sweep(gaps, lambda s: {"snr_a": 17, "snr_b": s, "forward": 0.0}, **kw)
    print("coupled, equal SNR ...")
    level = sweep(levels, lambda s: {"snr_a": s, "snr_b": s}, **kw)
    print("coupled, noisier driver ...")
    driver = sweep(gaps, lambda s: {"snr_a": s, "snr_b": 70}, **kw)
    print("instantaneous mixing ...")
    mixed = sweep(mixes, lambda m: {"snr_a": 17, "snr_b": 17, "mix": m}, **kw)
    mixed_null = sweep(
        mixes, lambda m: {"snr_a": 17, "snr_b": 4, "forward": 0.0, "mix": m}, **kw
    )
    print("coupling in both directions ...")
    both = sweep(backs, lambda r: {"snr_a": 17, "snr_b": 17, "back": r}, **kw)

    fig, axes = plt.subplots(2, 3, figsize=(style.WIDTH, 5.0), constrained_layout=True)
    _panel(
        axes[0, 0],
        gaps,
        gap,
        letter="a",
        title="no coupling, B noisier",
        xlabel="SNR of B (A at 17)",
        log=True,
    )
    axes[0, 0].invert_xaxis()
    _panel(
        axes[0, 1],
        levels,
        level,
        letter="b",
        title=r"A $\rightarrow$ B, equal SNR",
        xlabel="SNR of both",
        log=True,
    )
    axes[0, 1].invert_xaxis()
    _panel(
        axes[0, 2],
        gaps,
        driver,
        letter="c",
        title=r"A $\rightarrow$ B, A noisier",
        xlabel="SNR of A (B at 70)",
        log=True,
    )
    axes[0, 2].invert_xaxis()
    _panel(
        axes[1, 0],
        mixes,
        mixed,
        letter="d",
        title=r"A $\rightarrow$ B, mixed",
        xlabel="share of each channel in the other",
    )
    for column, color in ((0, style.AMBER), (1, style.BLUE)):
        axes[1, 0].plot(
            mixes, mixed_null[:, :, column].mean(1), "s:", color=color, lw=1, ms=3
        )
    axes[1, 0].text(
        0.02, 0.2, "dotted: no coupling, SNR 17 and 4", color=style.QUIET, fontsize=7
    )
    _panel(
        axes[1, 1],
        backs,
        both,
        letter="e",
        title=r"A $\rightleftarrows$ B",
        xlabel=r"strength B $\rightarrow$ A, relative to A $\rightarrow$ B",
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 2].axis("off")
    axes[1, 2].legend(handles, labels, loc="center left", title="dPTE, mean ± sd")
    save(fig, FIGURES / "breakdown_map.png")

    def row(label, values, data, fmt="{:g}"):
        cells = "  ".join(
            f"{fmt.format(v)}: {p:.2f}/{r:.2f}"
            for v, (p, r) in zip(values, data.mean(1), strict=True)
        )
        print(f"  {label:26s} {cells}")

    print("\nmean dPTE[A -> B], plain/time-reversed")
    row("no coupling, SNR of B", gaps, gap)
    row("A -> B, SNR of both", levels, level)
    row("A -> B, SNR of driver A", gaps, driver)
    row("A -> B, mixing", mixes, mixed)
    row("no coupling, mixing", mixes, mixed_null)
    row("A <-> B, strength back", backs, both)
    flipped = (driver[-1, :, 0] < 0.5).mean()
    print(f"  driver at SNR 2: plain points B -> A in {flipped:.0%} of pairs")

    # a: the gap alone makes a direction, and time reversal removes it
    assert gap[-1, :, 0].mean() > 0.7, "an SNR gap should fake a direction"
    assert np.all(np.abs(gap[:, :, 1].mean(1) - 0.5) < tolerance), (
        "time reversal should cancel an SNR gap between independent channels"
    )
    # b: a real coupling fades as both channels get noisier, but keeps its sign
    assert level[1, :, 1].mean() > 0.6, "equal SNR 17 should show the coupling"
    assert level[-1, :, 1].mean() < level[0, :, 1].mean() - 0.1, (
        "the effect should shrink with SNR"
    )
    # c: a noisy driver turns plain dPTE backwards; time reversal holds the sign
    assert driver[-1, :, 0].mean() < 0.4, "plain dPTE should flip at driver SNR 2"
    assert (driver[:, :, 1].mean(1) > 0.52).all(), "time reversal should keep A -> B"
    # d: mixing does not reverse a real coupling, and alone makes no direction
    assert (mixed[:, :, 1].mean(1) > 0.55).all(), "mixed coupling should survive"
    assert np.all(np.abs(mixed_null[:, :, 1].mean(1) - 0.5) < tolerance), (
        "mixing alone should give no time-reversed direction"
    )
    # e: coupling back cancels the direction smoothly
    assert both[0, :, 1].mean() > both[1, :, 1].mean() > both[-1, :, 1].mean()
    assert abs(both[-1, :, 1].mean() - 0.5) < tolerance, "balanced coupling reads ~0.5"

    print(
        "\nverified: time reversal removes the directions an SNR gap or mixing"
        "\n          makes, and keeps a real one's sign even when the driver is"
        "\n          noisier. What it cannot restore is power: at equal in-band"
        "\n          SNR of 2 the coupling is barely above 0.5, and coupling back"
        "\n          at equal strength leaves nothing to find."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="fewer pairs, shorter")
    main(**vars(parser.parse_args()))
