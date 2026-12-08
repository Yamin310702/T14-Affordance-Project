# Compact experiment results

These files are byte-for-byte copies of the selected original run records and numerical count arrays. `SOURCE_MAP.json` records their original locations and SHA-256 hashes. File relocation does not change scores or historical source identities.

- E19: canonical/paraphrase comparison, partial and full inputs.
- E20–E24: development, confirmation and separate validation records.
- E24_cost: matched T4 timing records.
- E25: query-head comparison.
- E26: synthetic noise and point-removal results.
- E27/E28: completed negative development findings. Confirmation did not run.
- `historical/`: register covering earlier E01–E18 work with its distinct setups.

Array layouts differ by experiment. Most `paired_counts.npz` arrays use object × class × [TP, FP, FN]. E19 uses object × condition × class × [TP, FP, FN]. Read the matching source code. Rates in original JSONs are usually fractions; report CSV column names state when values are percentages.

Full per-point predictions, original logs and older source copies remain in the original full-evidence release. Do not change the archived numbers, remove negative results or treat reused development as fresh confirmation.
