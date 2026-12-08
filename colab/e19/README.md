# E19 on Google Colab T4

Open `output/colab/T14_E19_Prompt_Strategies_T4.ipynb` in Colab. This is a separate study from the E01–E18 reproduction notebook. All helper files are visible in ordinary `%%writefile` cells; there is no encoded code bundle.

1. Select **Runtime → Change runtime type → T4 GPU**. This notebook cannot override Colab's GPU quota.
2. Run the setup cells in order. They reuse `/content/t14-miniforge/envs/t14-openad` if it exists; they do not mix this Python with the Colab kernel.
3. Upload the smaller **T14-E19-assets.zip** (253 MB; preferred), or the existing **T14-work-backup.zip** to `/content`, or reuse the already extracted `/content/T14-work-backup` folder. The upload cell waits automatically for completion and verifies the checksum.
4. Only `partial_view_val_data.pkl`, `full_shape_val_data.pkl`, and `best_model_openad_pn2_partial.t7` are needed. The input hashes are verified before loading them.
5. Run the numerical tests and the real T4 native-forward check. Stop at an error and preserve the full traceback and logs.
6. Run partial/full smoke checks on three matched objects. These are implementation checks, not benchmark results.
7. Run the full partial-view experiment and download its evidence ZIP before proceeding to the full-shape control. Download the final evidence ZIP too. Both complete evaluations use the partial-trained checkpoint.
8. Share the notebook with outputs, latest evidence ZIP, run date, GPU name, completed task IDs, errors, and deviations with the analysis partner.

The frozen strategies are A: canonical label names, B: first fixed paraphrase, C: mean of three full 19-class probability maps then argmax. The fixed prompt file and original point-feature function match the existing E19 protocol. No training, threshold tuning, class-specific adjustment, or prompt selection is introduced.

The separate CUDA runner adds explicit T4 validation, float32 CLIP/point features, disabled TF32, CUDA seed handling, and GPU/precision metadata. `runner_adaptations.patch` records changes from the CPU/MPS runner. The notebook also saves the archive-source hashes, OpenAD float32 patch, environment, inputs, prompts, output counts, CSVs, and object manifests. Cross-device results are not guaranteed to match bit for bit.

Analyze 18-action macro IoU and per-action false alarms together. C-minus-A is the primary contrast, B-minus-A secondary. A positive false-alarm delta means more alarms. Each full run uses 2,000 whole-object paired bootstrap resamples. The v2 label audit requires full-shape absence without a contradictory partial-view positive. It marks contradictions unknown and excludes those object/action pairs only from alarm denominators, identically for every condition and both splits. All localization inputs remain. See PROTOCOL_LABEL_AUDIT_V2.md for the disclosed amendment prompted by the failed original full run. Data were examined in older studies: the analysis remains exploratory, not untouched held-out confirmation.

Each new notebook run uses a fresh timestamped folder. A completed task can be skipped in the same workspace only when its settings and hashes match. Failed or incomplete tasks are not overwritten. The runner saves final count arrays at completion and has no object-level interruption recovery. Use a new workspace for a clean retry and retain failed-run evidence. All `/content` files can be lost when Colab replaces the runtime; download evidence outside the runtime before disconnecting.

The initial runner does not export raw per-point probability maps, AUC, or qualitative point-cloud figures. Do not claim those results. CPU checks and notebook validation are recorded in `LOCAL_VERIFICATION.json`; they do not establish T4 execution or an E19 accuracy improvement.

The original E01–E18 notebooks and original E19 CPU/MPS files are not modified. This work has not been pushed to Git.
