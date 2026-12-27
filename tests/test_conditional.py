"""Conditional PTE: a chain's indirect pair loses its transfer, direct edges keep it."""

import numpy as np
import pytest

from pyPTE import conditional_PTE
from pyPTE.conditional import conditional_bincount
from tests.signals import band_pass, oscillator, phase_chain


@pytest.fixture(scope="module")
def chain():
    """a -> b -> c plus an unrelated d, in-band SNR about 17, 120 s.

    The unrelated channel gives each pair two candidates to condition on, so
    the minimum has to pick the right one.
    """
    rng = np.random.default_rng(3)
    n = 30000
    unrelated = band_pass((oscillator(rng, n) + rng.standard_normal(n))[np.newaxis])
    return conditional_PTE(np.vstack([phase_chain(rng, n), unrelated]), seed=0)


def test_conditioning_on_the_middle_node_removes_the_indirect_pair(chain):
    a, b, c = 0, 1, 2
    assert chain.unconditioned[a, c] > 0.03, "a -> c should show without conditioning"
    assert chain.conditioned_on[a, c] == b, "b should be what screens a from c"
    assert chain.transfer[a, c] < chain.unconditioned[a, c] / 3


def test_direct_edges_keep_their_transfer(chain):
    a, b, c = 0, 1, 2
    indirect = chain.transfer[a, c]
    # the narrowest over seeds 0-9 was 1.5x
    assert chain.transfer[a, b] > 1.3 * indirect
    assert chain.transfer[b, c] > 1.3 * indirect


def test_direct_edges_outrank_their_reverse(chain):
    assert chain.transfer[0, 1] > chain.transfer[1, 0]
    assert chain.transfer[1, 2] > chain.transfer[2, 1]


def test_shape_diagonal_and_settings(chain):
    assert chain.transfer.shape == chain.unconditioned.shape == (4, 4)
    assert np.isnan(np.diag(chain.transfer)).all()
    assert (np.diag(chain.conditioned_on) == -1).all()
    assert chain.n_bins == conditional_bincount(30000)
    assert chain.delay > 0


def test_independent_channels_sit_near_zero():
    rng = np.random.default_rng(5)
    n = 30000
    signal = band_pass(
        np.vstack([oscillator(rng, n) + rng.standard_normal(n) for _ in range(3)])
    )
    result = conditional_PTE(signal, seed=0)
    off = ~np.eye(3, dtype=bool)
    # the permutation floor ignores autocorrelation, so no-flow pairs sit
    # above 0, conditioned ones more so (5 to 20 millibits at 120 s)
    assert np.abs(result.transfer[off]).max() < 0.03
    assert np.abs(result.unconditioned[off]).max() < 0.015


def test_two_channels_have_nothing_to_condition_on():
    signal = phase_chain(np.random.default_rng(1), 8000, strength=[4.0])
    result = conditional_PTE(signal, seed=0)
    off = ~np.eye(2, dtype=bool)
    assert (result.conditioned_on == -1).all()
    np.testing.assert_array_equal(result.transfer[off], result.unconditioned[off])


def test_seed_makes_it_reproducible():
    signal = phase_chain(np.random.default_rng(2), 6000)
    first = conditional_PTE(signal, seed=4, n_permutations=3)
    second = conditional_PTE(signal, seed=4, n_permutations=3)
    np.testing.assert_array_equal(first.transfer, second.transfer)


def test_bincount_rule():
    assert conditional_bincount(30000) == 15
    assert conditional_bincount(8000) == 11
    assert conditional_bincount(100) == 8
    assert conditional_bincount(10**7) == 16


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_permutations": 0}, "n_permutations"),
        ({"n_bins": 1}, "n_bins"),
    ],
)
def test_rejects_bad_settings(kwargs, message):
    signal = phase_chain(np.random.default_rng(0), 2000)
    with pytest.raises(ValueError, match=message):
        conditional_PTE(signal, **kwargs)


def test_rejects_bad_shapes():
    with pytest.raises(ValueError, match="2-d"):
        conditional_PTE(np.zeros(100))
    with pytest.raises(ValueError, match="at least 2 channels"):
        conditional_PTE(np.zeros((1, 100)))
