# CHANGELOG

<!-- version list -->

## v1.16.0 (2026-12-27)

### Continuous Integration

- Bump pypi-publish to v1.14.3 and refresh vulnerable dev dependencies
  ([#124](https://github.com/patrk/pyPTE/pull/124),
  [`fa9f9ca`](https://github.com/patrk/pyPTE/commit/fa9f9ca8f6d22b4c47862edf0eecc1f4b506a5e7))

### Documentation

- Map where dPTE's direction breaks, condition by condition (#85)
  ([#122](https://github.com/patrk/pyPTE/pull/122),
  [`bd3f961`](https://github.com/patrk/pyPTE/commit/bd3f96169c90123e872a9056620f505b69c3c489))

- State in-band SNR and re-run the method tables at realistic SNR (#109)
  ([#121](https://github.com/patrk/pyPTE/pull/121),
  [`30f5b8f`](https://github.com/patrk/pyPTE/commit/30f5b8f490d2747564c90572e075a7d10fb2679c))

### Features

- Experimental conditional PTE to tell direct from indirect connections (#87)
  ([#123](https://github.com/patrk/pyPTE/pull/123),
  [`921c670`](https://github.com/patrk/pyPTE/commit/921c6707a16fc02c6162647a3e50d1b38d37a9c2))


## v1.15.0 (2026-10-25)

### Documentation

- **tutorial**: Epochs compare conditions, they do not beat one recording (#108)
  ([#119](https://github.com/patrk/pyPTE/pull/119),
  [`6f8708a`](https://github.com/patrk/pyPTE/commit/6f8708a5bc5128ac17d2c9f79256ef320046ba67))

### Features

- **stats**: Opt-in centre_on_null for surrogate_test (#111)
  ([#120](https://github.com/patrk/pyPTE/pull/120),
  [`49a27be`](https://github.com/patrk/pyPTE/commit/49a27bef3ef017c1bb848388a6e2ce70c9a4ca42))


## v1.14.3 (2026-10-24)

### Bug Fixes

- **examples**: Score the Kuramoto networks over 20 realisations (#107)
  ([#118](https://github.com/patrk/pyPTE/pull/118),
  [`358be1d`](https://github.com/patrk/pyPTE/commit/358be1dde3f4a5a60e4660ca1816775c3d10691c))


## v1.14.2 (2026-10-24)

### Bug Fixes

- **examples**: Score TVB against its connectome the right way round (#106)
  ([#117](https://github.com/patrk/pyPTE/pull/117),
  [`1b8e557`](https://github.com/patrk/pyPTE/commit/1b8e55758420a50423c0f6ada426fec6b26f0628))


## v1.14.1 (2026-10-24)

### Bug Fixes

- **examples**: Show coupling through the lag, not an SNR gap (#105)
  ([#116](https://github.com/patrk/pyPTE/pull/116),
  [`e6216d6`](https://github.com/patrk/pyPTE/commit/e6216d6bfee1c11430d587089e43f6f599c7f3ec))


## v1.14.0 (2026-10-24)

### Documentation

- Quickstart that shows the coupling, not the noise gap (#104)
  ([#115](https://github.com/patrk/pyPTE/pull/115),
  [`a45ef4c`](https://github.com/patrk/pyPTE/commit/a45ef4c996a79eb7401d068d2fed85e7283ef71b))

### Features

- **stats**: Mark significant pairs once, from driver to target (#103)
  ([#114](https://github.com/patrk/pyPTE/pull/114),
  [`3cc0bca`](https://github.com/patrk/pyPTE/commit/3cc0bca5a97c0968ce00c6c6cda7735347381672))


## v1.13.0 (2026-10-24)

### Features

- **core**: Size phase bins by how tightly channels lock (#110)
  ([#113](https://github.com/patrk/pyPTE/pull/113),
  [`c1504a4`](https://github.com/patrk/pyPTE/commit/c1504a452123e852521041dd90e6fe6fae7f0dc4))


## v1.12.1 (2026-10-24)

### Bug Fixes

- **stats**: Keep every pair of channels apart in surrogate shifts (#102)
  ([#112](https://github.com/patrk/pyPTE/pull/112),
  [`de6da48`](https://github.com/patrk/pyPTE/commit/de6da48683adcdb8d1b1ad67d9a7940c8df809f8))


## v1.12.0 (2026-10-20)

### Features

- Warn when too few phase bins make direction unreliable
  ([#101](https://github.com/patrk/pyPTE/pull/101),
  [`011ef47`](https://github.com/patrk/pyPTE/commit/011ef475ef4ee152fd39f132d057ad12d10c9312))


## v1.11.0 (2026-10-20)

### Features

- Time-reversal-differenced dPTE and a segment test for direction
  ([#100](https://github.com/patrk/pyPTE/pull/100),
  [`bbc5a26`](https://github.com/patrk/pyPTE/commit/bbc5a2684fc16f70478638410ed1f803e01a9d71))


## v1.10.0 (2026-10-20)

### Features

- **stats**: Time-reversal check for surrogate_test ([#98](https://github.com/patrk/pyPTE/pull/98),
  [`5871e6c`](https://github.com/patrk/pyPTE/commit/5871e6c14a5ac1a355601e8de331dca5b000c053))


## v1.9.0 (2026-10-20)

### Documentation

- Make pyPTE citable and point package metadata at the docs site
  ([#94](https://github.com/patrk/pyPTE/pull/94),
  [`20b01e5`](https://github.com/patrk/pyPTE/commit/20b01e5c8d1d1d472778bc16d4c1fa499f395880))

### Features

- **stats**: Effective PTE from the surrogate null ([#96](https://github.com/patrk/pyPTE/pull/96),
  [`d2bf4ce`](https://github.com/patrk/pyPTE/commit/d2bf4ce8997364c87e3da27a8c29be581c60a11a))


## v1.8.0 (2026-10-19)

### Bug Fixes

- Reject a delay as long as the recording; strict typing and stronger CI
  ([#81](https://github.com/patrk/pyPTE/pull/81),
  [`2fdc2e4`](https://github.com/patrk/pyPTE/commit/2fdc2e40929c95ec8d115ff90050a1728782e52c))

### Features

- N_jobs for surrogate_test, and PTE_from_epochs for MNE Epochs
  ([#81](https://github.com/patrk/pyPTE/pull/81),
  [`2fdc2e4`](https://github.com/patrk/pyPTE/commit/2fdc2e40929c95ec8d115ff90050a1728782e52c))

- Opt-in edge trimming; surrogates and group tests treat each pair once
  ([#81](https://github.com/patrk/pyPTE/pull/81),
  [`2fdc2e4`](https://github.com/patrk/pyPTE/commit/2fdc2e40929c95ec8d115ff90050a1728782e52c))


## v1.7.0 (2026-10-19)

### Bug Fixes

- Reject a delay as long as the recording; strict typing and stronger CI
  ([#80](https://github.com/patrk/pyPTE/pull/80),
  [`3f0cae7`](https://github.com/patrk/pyPTE/commit/3f0cae77d9ec7125c70b5a33314b26d65b986ca2))

### Features

- Opt-in edge trimming; surrogates and group tests treat each pair once
  ([#80](https://github.com/patrk/pyPTE/pull/80),
  [`3f0cae7`](https://github.com/patrk/pyPTE/commit/3f0cae77d9ec7125c70b5a33314b26d65b986ca2))


## v1.6.1 (2026-10-19)

### Bug Fixes

- Reject a delay as long as the recording; strict typing and stronger CI
  ([#79](https://github.com/patrk/pyPTE/pull/79),
  [`e8f73b5`](https://github.com/patrk/pyPTE/commit/e8f73b546a597009d880b45e5e99261edeb0e6b4))

### Documentation

- Build the API reference without pandas installed ([#77](https://github.com/patrk/pyPTE/pull/77),
  [`38e99ef`](https://github.com/patrk/pyPTE/commit/38e99ef80e330b1ff1adeb5e8d1558ab42a64603))

- Examples gallery, cached TVB page, slimmer tutorial code
  ([#78](https://github.com/patrk/pyPTE/pull/78),
  [`5c1f9e6`](https://github.com/patrk/pyPTE/commit/5c1f9e677a8c961d0363435e7b540b9b458ea8fe))

- Sphinx site with an executed tutorial, deployed to GitHub Pages
  ([#76](https://github.com/patrk/pyPTE/pull/76),
  [`5786827`](https://github.com/patrk/pyPTE/commit/57868273d9d882a0d2beeb71e12e20d8ad1b945f))


## v1.6.0 (2026-10-14)

### Bug Fixes

- **stats**: Respect alpha in ClusterResult.n_significant_clusters
  ([#73](https://github.com/patrk/pyPTE/pull/73),
  [`da23f47`](https://github.com/patrk/pyPTE/commit/da23f4737046d741c94911f0c86d38ebaf42e80b))

- **stats**: Respect alpha in ClusterResult.n_significant_clusters (#57)
  ([#73](https://github.com/patrk/pyPTE/pull/73),
  [`da23f47`](https://github.com/patrk/pyPTE/commit/da23f4737046d741c94911f0c86d38ebaf42e80b))

### Code Style

- Apply ruff format to tests/test_group_stats.py ([#73](https://github.com/patrk/pyPTE/pull/73),
  [`da23f47`](https://github.com/patrk/pyPTE/commit/da23f4737046d741c94911f0c86d38ebaf42e80b))

### Features

- Exact surrogate power, stats fixes and raw-PTE bias tools
  ([#75](https://github.com/patrk/pyPTE/pull/75),
  [`e73aef1`](https://github.com/patrk/pyPTE/commit/e73aef13431959bab39a6b802ccd2a3cd03aa80e))


## v1.5.1 (2026-10-14)

### Bug Fixes

- **binning**: Use bin 0 and accept explicit n_bins (#59)
  ([#74](https://github.com/patrk/pyPTE/pull/74),
  [`e91e0af`](https://github.com/patrk/pyPTE/commit/e91e0afaede0a9df8e9828f5d79aa526b39171a7))


## v1.5.0 (2026-08-01)

### Features

- Expose binning and delay as parameters ([#54](https://github.com/patrk/pyPTE/pull/54),
  [`5f41837`](https://github.com/patrk/pyPTE/commit/5f418377cbe3844ea21b8f056819fd6bc2a1f83d))


## v1.4.0 (2026-08-01)

### Documentation

- Rewrite the README as a usage guide ([#53](https://github.com/patrk/pyPTE/pull/53),
  [`ea9fb4e`](https://github.com/patrk/pyPTE/commit/ea9fb4e578978988d64e1994b772dd381ffd4d16))

- Rewrite the README as a usage guide ([#52](https://github.com/patrk/pyPTE/pull/52),
  [`89dd380`](https://github.com/patrk/pyPTE/commit/89dd380262b9e8059cc6b236b301a55d1944b7fa))

### Features

- Add a TVB connectome example and rewrite the README
  ([#53](https://github.com/patrk/pyPTE/pull/53),
  [`ea9fb4e`](https://github.com/patrk/pyPTE/commit/ea9fb4e578978988d64e1994b772dd381ffd4d16))


## v1.3.0 (2026-08-01)

### Features

- Add cluster-based permutation and an epoched example
  ([#51](https://github.com/patrk/pyPTE/pull/51),
  [`7ef6190`](https://github.com/patrk/pyPTE/commit/7ef619061a785d67916554d67881120d401110b6))


## v1.2.0 (2026-08-01)

### Bug Fixes

- Use --frozen so releases do not break CI ([#50](https://github.com/patrk/pyPTE/pull/50),
  [`07d6b38`](https://github.com/patrk/pyPTE/commit/07d6b380f06370a771aef70ef89472b62066ed4e))

### Features

- Add a validated Jansen-Rit model and recording-length example
  ([#50](https://github.com/patrk/pyPTE/pull/50),
  [`07d6b38`](https://github.com/patrk/pyPTE/commit/07d6b380f06370a771aef70ef89472b62066ed4e))

- Add group-level statistics for epoched and multi-subject data
  ([#50](https://github.com/patrk/pyPTE/pull/50),
  [`07d6b38`](https://github.com/patrk/pyPTE/commit/07d6b380f06370a771aef70ef89472b62066ed4e))

- Visualise what the surrogate test does ([#50](https://github.com/patrk/pyPTE/pull/50),
  [`07d6b38`](https://github.com/patrk/pyPTE/commit/07d6b380f06370a771aef70ef89472b62066ed4e))


## v1.1.0 (2026-08-01)

### Bug Fixes

- Use --frozen so releases do not break CI ([#49](https://github.com/patrk/pyPTE/pull/49),
  [`6658f93`](https://github.com/patrk/pyPTE/commit/6658f93dd9c5caf4af5099ca556c0ddf5c4bb7f0))

### Features

- Add surrogate significance testing ([#48](https://github.com/patrk/pyPTE/pull/48),
  [`566252c`](https://github.com/patrk/pyPTE/commit/566252c75285edeee6b7b162a424eb6e39f059fb))

- Replace the examples with verified demonstrations ([#48](https://github.com/patrk/pyPTE/pull/48),
  [`566252c`](https://github.com/patrk/pyPTE/commit/566252c75285edeee6b7b162a424eb6e39f059fb))

- Replace the examples with verified demonstrations ([#47](https://github.com/patrk/pyPTE/pull/47),
  [`cf67fff`](https://github.com/patrk/pyPTE/commit/cf67fff6772eaf18417e8022bc04b87c65106f04))


## v1.0.1 (2026-08-01)

### Bug Fixes

- Repair the mne and pandas adapters ([#46](https://github.com/patrk/pyPTE/pull/46),
  [`38893e4`](https://github.com/patrk/pyPTE/commit/38893e44795a9d1c94a004465fc03a79fe9f91b9))


## v1.0.0 (2026-08-01)

### Bug Fixes

- (crucial) swapped dimensions in PTE calculation
  ([`3ca8e9b`](https://github.com/patrk/pyPTE/commit/3ca8e9b0fa8e173a7b6bf31b0a78e45ef0e4a2ed))

- (crucial) swapped dimensions in PTE calculation ([#28](https://github.com/patrk/pyPTE/pull/28),
  [`eeb59fc`](https://github.com/patrk/pyPTE/commit/eeb59fc96d586aac389028f32687487bd754b964))

- Actions pipeline ([#18](https://github.com/patrk/pyPTE/pull/18),
  [`aac8222`](https://github.com/patrk/pyPTE/commit/aac8222868b7b46573e338d366cdda66ecb63ec2))

- Adjust zero-crossing detection: shift by 1, include all data points
  ([#19](https://github.com/patrk/pyPTE/pull/19),
  [`4f9d2b4`](https://github.com/patrk/pyPTE/commit/4f9d2b4dbc26c843ea7a51c1c1e92921e60b74c4))

- Configure semantic release ([#36](https://github.com/patrk/pyPTE/pull/36),
  [`b48b919`](https://github.com/patrk/pyPTE/commit/b48b9193a92cbe3863ec91e6aad00c5ca1c69ed0))

- Get_phase swapped dimensions, get_phase wrongly expected the time_series of shape (n_samples,
  m_channels) instead of (m_channels, n_samples) ([#26](https://github.com/patrk/pyPTE/pull/26),
  [`4bf6b5e`](https://github.com/patrk/pyPTE/commit/4bf6b5e83c48c12b302750d2095297b4772e8a56))

- Pin setup-uv to an existing tag ([#44](https://github.com/patrk/pyPTE/pull/44),
  [`c87b4da`](https://github.com/patrk/pyPTE/commit/c87b4da8d1de66c33e68bf66fb0de17e41f1cb68))

- Predictions calculation using n_samples instead of m_channels
  ([`3ca8e9b`](https://github.com/patrk/pyPTE/commit/3ca8e9b0fa8e173a7b6bf31b0a78e45ef0e4a2ed))

- Repair the release pipeline and publish to PyPI ([#43](https://github.com/patrk/pyPTE/pull/43),
  [`c070342`](https://github.com/patrk/pyPTE/commit/c070342185afe8c0682cb02267648b5425bf2840))

- Restore joint histogram counting in compute_PTE ([#40](https://github.com/patrk/pyPTE/pull/40),
  [`b79dd1a`](https://github.com/patrk/pyPTE/commit/b79dd1a5e53ffb9fc78c87935ee767e177618c30))

- Swapped axes of time series and phase array ([#27](https://github.com/patrk/pyPTE/pull/27),
  [`e018213`](https://github.com/patrk/pyPTE/commit/e018213c473bc2ef873f7b4759b50e467c70c464))

### Chores

- Configure semantic release ([#37](https://github.com/patrk/pyPTE/pull/37),
  [`fb248f6`](https://github.com/patrk/pyPTE/commit/fb248f6c7b8465fc74c8c5a86747a028184901fa))

- Configure semantic release ([#36](https://github.com/patrk/pyPTE/pull/36),
  [`b48b919`](https://github.com/patrk/pyPTE/commit/b48b9193a92cbe3863ec91e6aad00c5ca1c69ed0))

- Migrate to uv and PEP 621 packaging ([#42](https://github.com/patrk/pyPTE/pull/42),
  [`60ad760`](https://github.com/patrk/pyPTE/commit/60ad760109df2d144fb1f450724672d041635206))

- Pipeline ([#31](https://github.com/patrk/pyPTE/pull/31),
  [`cee888a`](https://github.com/patrk/pyPTE/commit/cee888a6768a46244b900d8eafd1dc388a8f70ba))

- Pipeline adjustments ([#31](https://github.com/patrk/pyPTE/pull/31),
  [`cee888a`](https://github.com/patrk/pyPTE/commit/cee888a6768a46244b900d8eafd1dc388a8f70ba))

- Pipeline adjustments ([#30](https://github.com/patrk/pyPTE/pull/30),
  [`605ab33`](https://github.com/patrk/pyPTE/commit/605ab33762f71176b7f031e66776f4c684b3eb8f))

- Release pipeline ([#34](https://github.com/patrk/pyPTE/pull/34),
  [`8c3dabc`](https://github.com/patrk/pyPTE/commit/8c3dabce6a7f54f701dae740acc535058f1ca882))

- Update main.yml
  ([`e7ddbb2`](https://github.com/patrk/pyPTE/commit/e7ddbb2049aa653e64a4ca3578f7a66e9c50f258))

### Features

- Add new tests, type hinting, resolve issues ([#17](https://github.com/patrk/pyPTE/pull/17),
  [`945ce2e`](https://github.com/patrk/pyPTE/commit/945ce2e7d3d11bde238965211d5d7f41a4f433cf))

- Breaking changes due to essential bug fixes
  ([`068c92a`](https://github.com/patrk/pyPTE/commit/068c92a524baf2d8441e527dacdce12b31b25beb))

- Breaking changes due to essential bug fixes ([#36](https://github.com/patrk/pyPTE/pull/36),
  [`b48b919`](https://github.com/patrk/pyPTE/commit/b48b9193a92cbe3863ec91e6aad00c5ca1c69ed0))

- Breaking changes due to essential bug fixes ([#34](https://github.com/patrk/pyPTE/pull/34),
  [`8c3dabc`](https://github.com/patrk/pyPTE/commit/8c3dabce6a7f54f701dae740acc535058f1ca882))

- Breaking changes due to essential bug fixes ([#33](https://github.com/patrk/pyPTE/pull/33),
  [`39786b3`](https://github.com/patrk/pyPTE/commit/39786b341c5fd55f6eac3c0a8e9b5416a54088f3))

- Export PTE at the package root ([#45](https://github.com/patrk/pyPTE/pull/45),
  [`aceadf1`](https://github.com/patrk/pyPTE/commit/aceadf1c5e53f4fe288646862a7c4038cf36d32f))

### Performance Improvements

- Compute entropies via bincount over packed states ([#41](https://github.com/patrk/pyPTE/pull/41),
  [`b973511`](https://github.com/patrk/pyPTE/commit/b97351124b81c121e477ae79838a1ba1e231660b))


## v0.1.0 (2024-04-03)

- Initial Release
