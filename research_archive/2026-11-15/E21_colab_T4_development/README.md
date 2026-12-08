# E21 Colab T4 development evidence

Verified on 2026-11-15. All three phases completed. Global b=0.5 won selection;
action-specific candidates did not improve selection mIoU. Locked confirmation
mIoU18: 49.5181% → 49.5529%, change 95% interval −0.7498 to +0.6071 pp.
Background-point FPR: 26.8051% → 18.2667%. Recall: 90.4204% → 84.8255%.
The strong joint interval criterion was not met. No E21 full validation ran.

These 600/200/300 disjoint official-training subsets exclude all 400 E20
development IDs. The checkpoint may have trained on the selected objects.
They are not unseen-object model tests. Do not retune using confirmation.

The four original ZIPs are retained in source_zips. The 212356 and 212342 ZIPs
are identical in content; earlier exports are partial snapshots of this one run.
The latest complete evidence is extracted under evidence. Uploaded code was
compared to prepared local source; reanalysis used reviewed local code.

See [full analysis](../../../output/e21/E21_T4_Results_Analysis.md),
[verification](VERIFICATION.json), and [analysis data](ANALYSIS.json).

## Post-hoc error diagnosis

See [error review](../../../output/e21/diagnostics/E21_ERROR_REVIEW.md). Detailed spatial analysis uses fitting objects only; confirmation is used only for accounting of the fixed E21 rule. No model inference, fitting, threshold changes or validation were performed.
