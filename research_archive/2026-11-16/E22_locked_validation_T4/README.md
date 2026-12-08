# E22 locked T4 official validation

Both splits completed, and their canonical baselines match E19 exactly.
On primary partial views, the locked epoch-5 adapter changed 18-action
mIoU by +0.2282 pp (paired 95% interval −0.1592 to +0.7406) and reduced
background FPR by 2.6692 pp. The full-shape control also reduced FPR, with
a lower, uncertain mIoU point estimate. Neither met the joint criterion.
This is exploratory reused validation.

The later snapshot ending in 193021-786900.zip includes both splits; the
earlier snapshot is an unchanged subset. Both are preserved in source_zips.
See [the full report](../../../output/e22/E22_Full_Validation_Results.md),
[analysis](ANALYSIS.json), and [verification](VERIFICATION.json).
