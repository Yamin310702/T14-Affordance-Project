# E24 locked official validation

The primary partial-view evaluation passed the three E24 requirements.
The fixed epoch-10 ensemble and background offset 0.5 improved mIoU18 by
0.4635 pp, reduced background FPR by 1.1689 pp, and limited recall loss to
0.7252 pp. Both directional intervals cleared zero, and the full recall
interval stayed within the 2 pp allowance. The full-shape control's mIoU
change was uncertain, so it did not pass the joint criterion.

These are exploratory reused official-validation results. Both baselines
match the verified E19 per-object count fingerprints. No additional tuning
or inference was performed in verification.

The archive ending in 211420-409376.zip is complete; the earlier one is
an unchanged partial snapshot. The ZIPs are preserved under source_zips,
and the complete one is extracted under evidence.
See the [full report](../../../output/e24/E24_Official_Results.md),
[analysis](ANALYSIS.json), and [verification](VERIFICATION.json).
