# Run the E23 technique comparison

Open [the notebook](T14_E23_Technique_Comparison_T4.ipynb) in Google Colab,
select **T4 GPU**, and upload [the 214 MB input ZIP](T14-E23-comparison-assets.zip)
to `/content` through the Files panel. Keep the original ZIP name.
No Drive mount or earlier backup is needed. Allow about 23 GB of free runtime
disk space. Frozen features are extracted once and reused across the 18 fits;
the job includes 216,000 adapter updates.

1. Run notebook sections 1–6. All six methods must pass the T4 smoke checks.
2. Train all methods and export the training evidence.
3. Run development, export the leaderboard, and record the locked winner.
   If none qualifies, stop here. Do not rework the protocol after seeing scores.
4. Run locked confirmation and export the final evidence. If interrupted, keep
   the runtime and export whatever evidence remains. A reset can erase
   `/content`; full training does not currently resume from a partial epoch.
5. Share the last evidence ZIP for verification.

All recipes reuse OpenAD and the same small residual adapter. The four
paper-inspired variants test one change apiece: contrastive text anchors,
action-conditioned view context, E22 teacher distillation, or prompt
variation. They are not reproductions of published models. The other two
recipes reproduce the E22-style objective and the E23 split objective under
the same new training budget, with frozen canonical OpenAD as a baseline.

The development leaderboard identifies the best qualifying **candidate**.
Confirmation tests that candidate and the matched E22-style comparator.
Success requires higher mIoU and lower background-point false-positive rate
with paired intervals clearing zero; the stronger practical rule also checks
the size of the gains, recall, and agreement across seeds. Confirming the
winner does not mean every other method was compared on the confirmation set.
See the protocol in the notebook for the exact rules.

This compares fresh adapter-fit partitions within official training. The
original OpenAD checkpoint may have seen these objects. No official-validation
scores are used. The original T4 run is complete; see the [verified results](E23_T4_Results.md).
