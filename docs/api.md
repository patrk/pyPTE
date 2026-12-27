# API reference

## Estimation

```{eval-rst}
.. autofunction:: pyPTE.PTE
.. autofunction:: pyPTE.PTE_segments
.. autofunction:: pyPTE.core.pyPTE.reversal_differenced_dPTE
.. autofunction:: pyPTE.core.pyPTE.reverse_phase
.. autofunction:: pyPTE.core.pyPTE.compute_segments
.. autofunction:: pyPTE.core.pyPTE.prepare_phase
.. autofunction:: pyPTE.core.pyPTE.compute_dPTE_rawPTE
.. autofunction:: pyPTE.core.pyPTE.locking_bincount
.. autofunction:: pyPTE.core.pyPTE.get_bincount_auto
```

## Direct connections (experimental)

```{eval-rst}
.. autofunction:: pyPTE.conditional_PTE
.. autofunction:: pyPTE.conditional.conditional_bincount
```

## Significance

```{eval-rst}
.. autofunction:: pyPTE.surrogate_test
.. autofunction:: pyPTE.surrogates_needed
.. autofunction:: pyPTE.group_test
.. autofunction:: pyPTE.group_contrast
.. autofunction:: pyPTE.cluster_permutation
.. autofunction:: pyPTE.benjamini_hochberg
```

## Results

```{eval-rst}
.. autoclass:: pyPTE.SignificanceResult
.. autoclass:: pyPTE.GroupResult
.. autoclass:: pyPTE.ClusterResult
.. autoclass:: pyPTE.ConditionalResult
```

## Adapters

`PTE_from_mne` and `PTE_from_dataframe` return labelled `pandas.DataFrame`
results; `PTE_from_epochs` returns one matrix per epoch, ready for the group tests.

```{eval-rst}
.. autofunction:: pyPTE.adapters.mne_adapter.PTE_from_mne
.. autofunction:: pyPTE.adapters.mne_adapter.PTE_from_epochs
.. autofunction:: pyPTE.adapters.mne_adapter.interpolate_mne
.. autofunction:: pyPTE.adapters.pandas_adapter.PTE_from_dataframe
.. autofunction:: pyPTE.core.handle_multi.multi_process
```
