**Full-validation result now available:** both runs completed at the fixed T4-selected b=0.75. Partial mIoU gain is small and uncertain; full-shape mIoU decreases. False positives fall in both, but the joint validation criterion is not met. Read output/e20/E20_Full_Validation_Results.md. The development record and reproduction instructions below are retained.

# E20 status and next run

T4 calibration and confirmation are complete and verified. The setting is locked at b=0.75. On 200 official-training confirmation objects, 18-action mIoU is 48.19% → 49.32%, and background-point FPR is 32.12% → 20.11%. These are training-only development results; these development numbers are not full-validation results. Read output/e20/E20_T4_Results_Analysis.md for intervals, recall losses, provenance and limits.

To reproduce the completed validation, open output/e20/T14_E20_Locked_Validation_T4.ipynb in Colab. Select T4 and run top to bottom. Use the existing T14-E19-assets.zip (253 MB) or extracted /content/T14-work-backup folder. The E20 training ZIP does not contain validation inputs. Exact T4 development records and the unchanged development code are included as readable cells and hash-checked. No calibration or validation scalar sweep is performed: only b=0 and locked b=0.75 are evaluated on identical new canonical features.

Run smoke checks, then full partial views and export evidence, then full shapes and export evidence. Keep the same partial-trained checkpoint. The notebook saves margins, labels, foreground slots, object offsets/IDs, paired counts, per-action metrics, primary intervals and provenance. Export caches can be tens of MB. Save outside /content before disconnecting. Do not tune b against validation. Reused validation remains exploratory; preserve regressions and uncertainty.

Seven unit tests and limited three-object CPU implementation checks passed. The preflight checks themselves are implementation evidence; the subsequent full T4 evidence is analyzed separately. The original E20 development code and E19 findings are unchanged. No Git push was performed.
