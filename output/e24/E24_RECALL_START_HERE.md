# Run the E24 recall guardrail

E23's winner improved mIoU and reduced background false positives, but recall
fell 7.93 percentage points. This follow-up tests whether the same frozen
adapter family can recover foreground points while retaining both gains.

1. Open [the locked-protocol notebook](T14_E24_Recall_Guardrail_T4.ipynb) in
   Colab and select **T4 GPU**.
2. Upload [development assets (43 MB)](T14-E24-recall-development-assets.zip)
   into `/content` using the Files panel. No Drive mount is needed. Use these
   recall ZIPs, not earlier assets for the separate experimental draft.
3. Run setup, the two-object T4 smoke check and development. There is no
   retraining. The frozen E23 ensembles at epochs 2, 5 and 10 each get the
   same eight fixed background offsets. The notebook saves a leaderboard and
   picks the highest-mIoU candidate with lower background false positives and
   at most a 2-point foreground recall drop, versus unchanged canonical OpenAD.
4. Download the development evidence. If the notebook prints
   **No candidate met the development guardrail**, stop.
5. If a candidate qualifies, upload
   [confirmation assets (70 MB)](T14-E24-recall-confirmation-assets.zip), run
   confirmation and download the final evidence. Do not choose a new
   checkpoint or offset using confirmation.

The development set reuses the 400 E23 development objects. The confirmation
set has 800 separate objects excluded from all E20–E23 experiments and from
official validation. It has only one positive lift object. The objects come
from official training, so the frozen OpenAD checkpoint may have trained on
them. This run tests the adapter selection on fresh objects; it does not
establish independent generalization.

The final record reports the two directional mIoU/FPR intervals, whether the
recall loss estimate is within 2 points, and whether the entire recall interval
also stays within the limit. A candidate can satisfy the point-estimate limit
while uncertainty still permits a larger loss.

See the [fixed protocol](../../colab/e24/recall/E24_PROTOCOL.md).
The T4 confirmation completed with all three targets met. See the
[verified result report](E24_Recall_Results.md). This guide retains the
original run procedure; E24 has not run on official validation.
