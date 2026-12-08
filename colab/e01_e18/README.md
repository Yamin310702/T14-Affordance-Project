# E01–E18: Mac-to-Colab T4 reproduction

This is a staged CUDA replay of the completed historical experiments, **not E19**. No T4 execution has been performed by the assistant. The CUDA adaptations require real T4 validation; local CPU checks are explicitly separated.

## Before opening the notebook

Select **Runtime → Change runtime type → T4 GPU**, reconnect, and run the hardware check first. A runtime change may replace the machine and remove local `/content` files. The notebook stops if `nvidia-smi` or CUDA is unavailable or the detected GPU is not a T4. Do not mock `pynvml`, install an NVIDIA driver via pip, or accept CPU fallback for CUDA tasks.

The earlier missing `libnvidia-ml.so.1` error means Gorilla could not initialize the NVIDIA driver library in that process. It does not establish whether a T4 is physically attached. The real GPU preflight resolves that before imports or experiments.

## External files needed

Upload the **same files from the Mac** to a folder such as `MyDrive/T14-assets/`, retaining this structure:

```
T14-assets/
  data/
    partial_view_val_data.pkl
    full_shape_val_data.pkl
    partial_view_train_data.pkl
  checkpoints/
    best_model_openad_pn2_partial.t7
    best_model_openad_pn2_estimation.t7
```

These files are not in Git. The preparation notebook compares their sizes and SHA-256 hashes with `assets_expected.json` before any pickle/checkpoint loading. The partial training pickle (about 2.5 GB) is required for E15/E16 calibration. Alternatively obtain the files through the official OpenAD data/checkpoint links, but they must match the Mac identities for this comparison. Do not use untrusted pickle/checkpoint files.

Sources: [OpenAD data and checkpoint instructions](https://github.com/Fsoft-AIC/Open-Vocabulary-Affordance-Detection-in-3D-Point-Clouds#2-data), [unofficial Espresso source](https://github.com/LHC0312/espresso-3d-reimplementation).

## What is preserved and changed

- Archived dataset loader, class order, query texts, object selection rules, threshold rules and metric formulas remain the starting point.
- New scripts/models are staged under a fresh workspace. No historical results or source files are overwritten.
- Mac paths are changed to staged OpenAD paths. MPS calls become explicit CUDA calls. Mac-only E04 is labeled **E04_cuda_analogue**, not a literal MPS rerun.
- Espresso's two CUDA BF16 autocast blocks are disabled for a float32 comparison. OpenAD CLIP is also explicitly float32 on CUDA; TF32 is disabled. The archived pure-PyTorch PartField adaptations are retained rather than silently returning to a different native extension implementation.
- E07's four recorded HF model revisions are used in a dedicated offline cache. Its local `main` aliases are bound to those recorded commits, and the alias manifest is saved. No remote branch is modified.
- E15/E16 use the **new CUDA calibration predictions**, never Mac heatmaps. E18 uses the original fixed prior-object exclusion manifests.
- Installation uses Python 3.10, PyTorch 2.5.1/cu121 and torchvision 0.20.1; supporting packages and their installed versions are saved. This differs from the Mac software stack, so drift is a software-and-device reproduction difference, not an isolated causal estimate of GPU effects.

The staged scripts retain some historical prose. The wrapper's `task_reports/*.json`, `paths.json`, patch and source hashes define the new execution/device provenance. Do not cite stale historical report prose as a new finding.

## Experiment mapping and fidelity

| IDs | New execution | Limitation |
| --- | --- | --- |
| E01 partial/full | Released PN2 checkpoints, held-out query names, batch 16, 19-class point-weighted metrics | Exact original E01 code provenance was incomplete. This is an audited baseline adaptation, not a promised exact recreation. Full baseline uses the archived released estimation checkpoint identity. |
| E02 | Known sample-452 Vase failure: raw points, labels, scores and region table | Original selected-failure stdout and exact configuration for every other historical figure are incomplete. Only the identified Vase case is replayed. |
| E03 | CPU sample-452 check | Remains CPU even in a T4 runtime. |
| E04 | Explicit CUDA sample-452 analogue | Cannot reproduce Apple's MPS backend on T4. |
| E05 | All partial views, batch 1, confusion matrix and region diagnostics | Core 19-class metric reproduced; output schema differs from the old analysis runner. |
| E06 | Random-weight/synthetic-text CUDA engineering check | Not pretrained accuracy. |
| E07–E16 | Archived unofficial Espresso scripts, adapted paths/device/precision, same selection and metric code | Not official Affogato results. Compare saved manifests/coordinates before score maps. |
| E17 | Same query-vocabulary comparison, partial/full, batch 4 | Vocabulary sensitivity, not proof of new-action generalization. |
| E18 | Same frozen five-prompt transfer with prior-object exclusions | Exploratory validation, not a fresh test set. |

Timers in the baseline adapter include input handling, metric collection and CPU transfer; they are not comparable to the historical one-forward Mac latency. CUDA allocated-memory counters are not Apple unified-memory measurements. Do not rank those raw memory or latency numbers together.

## Notebook operation

The self-contained notebook embeds these helper files, installs a separate environment at `/content/t14-miniforge` if needed, creates `t14-replay`, stages a pinned GitHub source commit, and verifies real CUDA/Gorilla imports. It records exact pip versions. The Mac archive and checkpoints stay separate.

Run OpenAD smoke checks before full evaluations. Download the pinned Espresso cache only before starting E06–E16; it can consume several GB. Run E06, then E07/E08 before the longer prompt studies. Run the remaining cells in dependency order. Stop at the first error and inspect the corresponding log; the wrapper rejects a zero exit code if a legacy script saved `status: failed`.

No automatic batch-size reduction, precision change, sample dropping, prompt selection or threshold adjustment is performed. An OOM is a recorded failure, not permission to change the protocol silently. Use a new workspace for a clean retry; already-completed tasks in the current workspace can be skipped safely. All inputs and model-cache manifests must be valid before claiming reproduction.

## Files to send back for analysis

Save the whole workspace's `logs/`, `task_reports/`, `results/`, `replay/pilot/` result subfolders, `staging_manifest.json`, `adaptations.patch`, `asset_verification.json`, GPU/environment records, and pinned HF manifest. The notebook offers a ZIP export that excludes the large external datasets, checkpoints, model cache, and duplicate source checkout.

The reports distinguish execution errors, object-manifest mismatches, score-map differences and metric changes. A numeric difference does not automatically mean a bug. Exact stochastic PointNet++ results can differ across devices and PyTorch versions; investigate shared input identity, query order and metric definitions first.

## Local verification

Six utility tests pass. All staged runner sources parse. The OpenAD adapter completed the known sample-452 CPU check using the archived source and the Mac checkpoint: 19-class mIoU 0.0059621711, agreeing with the historical single-sample value to displayed precision. This is **not** a T4 execution claim. See `LOCAL_VERIFICATION.json`.
