# Run the locked E24 official validation

1. Open [the E24 validation notebook](T14_E24_Locked_Validation_T4.ipynb)
   in Colab and select **T4 GPU**.
2. Upload [T14-E24-official-validation-assets.zip](T14-E24-official-validation-assets.zip)
   (254 MB) through the Files panel into `/content`. This replaces the two
   recall-study ZIPs for this run; no Drive mount or training inputs are needed.
3. Run sections 1–7 to set up the pinned environment, verify the exact locks,
   and complete both two-object T4 smoke checks. Stop and export the logs if
   a check fails.
4. Run section 8 for the primary partial-view comparison and download its
   evidence immediately after it completes.
5. Run section 9 for the separate full-shape control, then section 10 to
   download the complete evidence ZIP. Share the final export for verification.

The candidate is fixed at the epoch-10 three-seed E23 E22-style ensemble
and background offset 0.5. There is no training, checkpoint or offset
selection. Canonical OpenAD is the reference; the unshifted ensemble is a
secondary control. Each comparison uses the same point-feature pass.

The full run must follow its matching T4 smoke in the same run directory.
The notebook preserves all phase outputs. Rerunning initialization starts a
different run rather than resuming the old one. Save exports before a
runtime reset, because `/content` is temporary.

A joint success requires the paired mIoU interval above zero, background FPR
interval below zero, and foreground recall point-estimate loss no larger
than 2 percentage points. Also inspect the full recall interval: if its
lower bound is above −2 points, the data give stronger support for the
guardrail. Report all metrics, including any regressions.

Partial views are the primary evaluation. The full-shape control uses the
same partial-trained backbone and cannot replace the primary result.
The baseline per-object count fingerprint should reproduce E19. If it does
not, investigate before making historical comparisons.

The official validation set was examined in earlier studies, so report
this as exploratory reused-validation evidence. Do not tune the offset
after viewing it. The T4 experiment is complete. The [verified result report](E24_Official_Results.md)
records all three targets passing on partial views and an uncertain full-shape
mIoU change. This guide retains the original run procedure.
