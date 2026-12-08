# Run E21 with your teammate

E21 tests action-specific thresholds on frozen OpenAD. We are testing whether
localization improves while false alarms decrease. No E21 T4 result exists yet.

1. Open Google Colab and use **File → Upload notebook** to open
   `T14_E21_Action_Thresholds_T4.ipynb`.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run notebook sections 1–4 in order. These set up Python, show the readable
   experiment code and stage the pinned model source. No Conda activation,
   notebook restart, Google Drive mount or Mac/Windows path changes are needed.
4. Upload **T14-E21-assets.zip** through the left Files panel into `/content`.
   It is about 125 MB. Keep the filename. Do not upload the 1.64 GB backup or
   the old E20 ZIP. The section 5 cell watches and verifies the upload; it does
   not start the upload itself.
5. Run sections 5–7: input checks, helper functions and a two-object GPU smoke
   check. Stop and preserve the full error if any check fails.
6. Run section 8 to fit on 600 objects, then section 9 to select and lock on
   200 different objects. Download the evidence when prompted.
7. If baseline wins, stop: no candidate met both goals on selection. Otherwise
   run section 10 for locked confirmation on 300 different objects. Never
   adjust settings using the confirmation scores.
8. Download the final evidence ZIP and share it with the analysis partner,
   together with the notebook containing outputs. Section 11 can export
   evidence after a failure too, once the export function has been defined.

**Runner:** execute cells, preserve logs, share the final evidence.
**Analysis partner:** verify hashes/locks, compare mIoU, false alarms, recall,
paired confidence intervals and per-action changes, and report limitations.

These are training-subset development results, potentially seen during
checkpoint training. Do not compare their absolute mIoU directly with the
E19/E20 validation score. Only report a strong joint confirmation signal if
both specified confidence-interval conditions pass. A global-comparator win
does not establish an action-specific advantage.

Each teammate has a separate runtime and must upload the inputs to their own
runtime. If sharing the ZIP through Drive, download it first and upload it to
Colab Files; this notebook itself does not connect Drive. `/content` is temporary.
If Colab's GPU quota is exhausted, save available evidence and resume when a
T4 is available; do not replace the experiment with CPU or a mock GPU.
