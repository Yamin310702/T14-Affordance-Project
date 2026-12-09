# Team 07 / T14 code submission and reproduction

Repository: https://github.com/Yamin310702/T14-Affordance-Project

The release tag `cse-project-final-2026-12-09` pins the earlier compact source snapshot. The submitted code ZIP contains `GIT_COMMIT.txt` with its exact current source commit, which is authoritative for this ZIP. Earlier notebooks deliberately stage base commit `1a34447e9f20ade796f180f24b0559ffcd76b2fe` for unchanged archived OpenAD source, then write their visible experiment helpers. That base commit alone does not contain E20–E28.

## What this package can reproduce without model inputs

From the extracted code ZIP/repository root:

```bash
python -m pip install numpy matplotlib
python submission/verify_report_metrics.py
python final_report/tools/build_report_assets.py
```

This verifies E19 and E24 metrics and all E27/E28 core development tables from saved per-object TP/FP/FN arrays. The plotting script regenerates the report's vector charts, PNGs and LaTeX tables from the included CSVs. No GPU or checkpoints are needed for these analysis steps. The original prediction-array audit is retained in the verification records; large per-point predictions are in the full report-data release asset.

## Research environment and model reruns

Recorded modern research hardware: Tesla T4, Python 3.10, PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, NumPy 1.26.4, float32. CLIP commit: `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`. Match the original NVIDIA package pins in each run's `pip-freeze.txt`; do not install the full historical freeze blindly because some entries contain environment-local URLs. The Colab notebooks install the required environment and enforce core identities.

Baseline: [OpenAD official source](https://github.com/Fsoft-AIC/Open-Vocabulary-Affordance-Detection-in-3D-Point-Clouds), using the released `best_model_openad_pn2_partial.t7`. Expected SHA-256:

```
cbcfe9ff70448d97a7047f1ade817645a9be29dd2782fba57776792a8210f2ae
```

Download the original data and released checkpoints from the upstream project's Data Preparation/Pretrained Models instructions and respect their terms. Full files include `partial_view_train_data.pkl`, `full_shape_train_data.pkl`, `partial_view_val_data.pkl` and `full_shape_val_data.pkl`. Exact per-file hashes and shapes are in `colab/**/assets*.json`, validation manifests and original run records. Subset object IDs are preserved in each experiment's `split_manifest.json` or equivalent subset manifest. Training uses official-training objects; primary validation uses 2,285 objects, four views each.

Original E03–E05 adapted OpenAD source commit: `b082265ed085455a3fdc80b0d8d95dc51351e7b4`; E01 did not record a source commit. Modern source files and the float32 patch are hashed in `staging_manifest.json` and run identities. Do not call these an untouched official-paper reproduction.

### Model-run entry points

Use the readable self-contained Colab notebooks in `notebooks/`, preserving cell order. They stage source, verify data/checkpoint hashes, run smoke, then the research stages. Input asset ZIPs are external prerequisites and are deliberately excluded from this graded source ZIP. Several packers require original verified previous-stage checkpoints/records as well as upstream data. They are provenance-locked historical workflows, not a universal one-command installer.

The runner commands below assume an already staged, matching OpenAD checkout and exact prepared inputs. Set the paths for your own machine. Do not rewrite original historical JSON to make a mismatched run pass.

```bash
# E24 fixed official-validation comparison, no new training:
python colab/e24/recall/official_validation/run_official.py --help

# E27 matched continuation study:
python colab/e27_noise/run_e27.py --stage smoke --device cuda --assets /path/to/T14-E27-noise-assets --repo /path/to/OpenAD --run /path/to/new-run
# Then stages train, development, and confirmation ONLY if the locked gate qualifies.

# E28 three-arm study (fixed runner for NEW runs):
python colab/e28_background/run_e28.py --stage smoke --device cuda --assets /path/to/T14-E27-noise-assets --repo /path/to/OpenAD --run /path/to/new-run
# Then train and development. Existing results have no winner; do not run confirmation.
```

`--help` and each notebook provide their exact stage flags and asset layout. The original frozen E28 runner in the full archive has a finalization indentation bug. The current `colab/e28_background/run_e28.py` fixes it. The archived original, failed run record and `recover_development.py` preserve the evaluated identities; recovery verified predictions/counts/metrics without retraining. Do not replace a past run's identity with the fixed runner's hash.

E24 reuses three original E23 E22-style epoch-10 heads (seeds 20261115/16/17). Each head has 66,112 parameters. Train only the residual head on frozen features, using weighted CE and AdamW lr .001, weight decay .0001, 1,200 objects, four-view batches, ten epochs. E27/E28 start from those original heads and add ten epochs, AdamW lr .0003, with all three arms matched in E28. The original ten epochs remain part of cumulative training cost. All loss/selection/corruption details are in the protocols.

## Report figure/table map

- Table00 / original proposal: E19 `results/E19/` count arrays and run records; verified by `verify_report_metrics.py`.
- Tables01/02 and E24 paired-interval figure: `results/E24_official/` partial/full count arrays and verified analysis JSON.
- Table03: separate E20–E24 confirmation records. Never pool or rank their absolute scores across different subsets.
- Table04 / ablation: E24 baseline, unshifted and offset-.5 count arrays; saved table CSV.
- Table05 / cost: E24 T4 benchmark worker latency CSVs and verified aggregate. One shared backbone, 100 objects x4 views x3 repetitions. GPU inference segment excludes loading/preprocessing/transfers.
- Table06: E25 confirmation records/counts, parameter-matched query/residual comparison.
- Table07 / robustness chart: E26 per-condition counts, retained-index checks and verification JSON.
- Tables08/09 / E28 trade-off: E27/E28 development count arrays and all-candidate tables, verified by `verify_report_metrics.py`.
- Architecture: `final_report/tools/build_report_assets.py`, drawn from the implemented E24 forward path.
- Qualitative cases: included E24 case PNGs and `E24_Figure_Verification.json`; geometry rendering script is `final_report/tools/build_e24_qualitative.py` and needs external dataset/predictions. See the exact command below. Cases are selected extremes, not representative samples.

## Submission limits and remaining files

This code ZIP excludes model weights, raw dataset PKLs, environments and downloaded caches. A repository link is optional and does not replace the graded ZIP. No report PDF, slide PDF or video was created by the Git packaging task. Prepare and submit those separately as required by the professor. Do not report E27/E28 confirmation, full-shape gains, unseen-data generalization or a teacher benefit as established results.

### Reassemble and run the primary E24 comparison

Our three trained heads and the exact E24 lock are a separate release asset, `T14_E24_Trained_Heads_and_Lock.zip`. They are **outside this code ZIP**. Download from the same final-research release. The upstream dataset and released OpenAD checkpoint must be downloaded separately into a folder with `data/` and `checkpoints/` subdirectories.

These commands reconstruct the exact validated model-source patch and inference input layout. They refuse changed identities and existing output folders. Run in the recorded research environment on T4:

```bash
python submission/prepare_e24_inference_assets.py \
  --upstream-root /path/to/upstream-inputs \
  --head-lock-zip /path/to/T14_E24_Trained_Heads_and_Lock.zip \
  --output /path/to/e24-assets \
  --model-output /path/to/e24-openad-source

python colab/e24/recall/official_validation/run_official.py \
  --assets /path/to/e24-assets --repo /path/to/e24-openad-source \
  --split partial --device cuda --smoke --output /path/to/new-e24-run/smoke_partial

python colab/e24/recall/official_validation/run_official.py \
  --assets /path/to/e24-assets --repo /path/to/e24-openad-source \
  --split partial --device cuda --output /path/to/new-e24-run/partial

python colab/e24/recall/official_validation/run_official.py \
  --assets /path/to/e24-assets --repo /path/to/e24-openad-source \
  --split full --device cuda --smoke --output /path/to/new-e24-run/smoke_full

python colab/e24/recall/official_validation/run_official.py \
  --assets /path/to/e24-assets --repo /path/to/e24-openad-source \
  --split full --device cuda --output /path/to/new-e24-run/full
```

The input preparer was checked against the original local data, three head weights/locks and every expected staged-model file hash. This packaging task did not run new T4 inference. GPU/core-package guards remain active. The main runner writes per-point predictions, per-object counts, per-action tables, paired intervals and the baseline comparison in each new output folder.

## Compact layout

Original numerical records now live under `results/`. Their byte hashes and old locations are in `results/SOURCE_MAP.json`. The baseline source needed by the E24 preparer is in `baseline/openad/`. Full original logs, historical source snapshots and large predictions remain in the earlier `final-research-2026-12-09` release. No historical source or score identity was rewritten during relocation.

## Reproduce the qualitative examples (report Figures 3 and 5)

The supplied report uses the original E24 case panels. Figure 3 uses cases 01
and 04; appendix Figure 5 uses cases 01–04. Their ordering, labels, colors,
camera, deterministic selection and metric calculations come from the included
`final_report/tools/build_e24_qualitative.py`. This is the original renderer
with explicit command-line paths replacing local-machine paths. It does not
train, select a new method, or run the model. Dataset and prediction hashes
are checked before use. The report's LaTeX source is not required to regenerate
these source panels.

Inputs excluded from this code ZIP:

1. Download `partial_view_val_data.pkl` using the official OpenAD data links
   above. The exact required hash is in
   `colab/e24/recall/official_validation/official_assets.json`.
2. Download `Team07_T14_CVPR_Report_Data_20261209.zip` from
   https://github.com/Yamin310702/T14-Affordance-Project/releases/tag/final-research-2026-12-09
   and extract it. The required folder inside that archive is
   `05_original_evidence/research_archive/2026-11-21/E24_official_T4/evidence/partial/`,
   containing `run.json` and `predictions.npz` together. For example, search the extracted folder with
   `find /path/to/extracted-report-data -name predictions.npz`; choose the E24
   official-validation partial run, not another experiment. Its 2,285 object
   IDs, predictions hash and input identities must match the original record.

From this extracted code ZIP's root, run:

```bash
python -m pip install numpy matplotlib
python final_report/tools/build_e24_qualitative.py \
  --data /path/to/partial_view_val_data.pkl \
  --evidence /path/to/original-E24-official-partial-run \
  --output /path/to/new-E24-qualitative-figures
```

Expected output: `E24_Case_01.png` through `E24_Case_04.png`,
`E24_Official_Ablation.png`, the ablation/9,140-view diagnostic CSVs, and
`E24_Figure_Verification.json`. Compare the verification's `selected_cases`
against `final_report/figures/E24_existing/E24_Figure_Verification.json`.
The four included case PNGs can also be inspected without downloading inputs.

The four other summary figure commands remain:
`python final_report/tools/build_report_assets.py` (paired intervals,
coordinate-noise curves, E28 trade-off and architecture). Report Tables 1–4
are the E19, official partial/full, E24 ablation and cost tables generated by
that script. Appendix Tables 5–9 correspond to the included official-results,
separate-confirmation, E25, E26 and matched E27/E28 CSVs. All original numerical
CSV files are included; the report may combine them for its typeset layout.
