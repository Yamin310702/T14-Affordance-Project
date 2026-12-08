# E22: completed Colab T4 evidence

The epoch-5 residual adapter met the joint interval criterion on the reserved
350-object official-training confirmation split. mIoU18 increased by 1.1134
pp (paired 95% interval +0.0373 to +1.9661 pp); background FPR decreased
by 2.7937 pp (−3.3257 to −2.2740 pp). Foreground recall dropped 1.8185 pp.
The original checkpoint may have seen these objects. No official validation
was run.

See [the verified results report](../../../output/e22/E22_T4_Results.md),
[analysis](ANALYSIS.json) and [verification](VERIFICATION.json).
The three original exports are preserved under source_zips; the final complete
export is the one ending in 223543-704259.zip. Evidence is from one run,
with the final snapshot extracted under evidence.
