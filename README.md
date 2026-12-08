# T14: 3D Affordance Prediction

CSE 59358-01, 3D Machine Intelligence, Fall 2026.
Team 07: Yamin Myat Aung and Hakon Maelum.

We study localization accuracy, background false alarms and foreground recall using frozen OpenAD features.

## Start here

- [Project webpage](https://yamin310702.github.io/T14-Affordance-Project/): research overview, figures, main results and report PDF.

- [Report materials](final_report/README.md): tables, figures, CVPR template and experiment summary.
- [Run and reproduce](submission/README.md): CPU analysis and the main E24 inference workflow.
- [Compact downloads](https://github.com/Yamin310702/T14-Affordance-Project/releases/tag/cse-project-final-2026-12-09): project code, report data and separately packaged trained heads.

## Project folders

| Folder | Contents |
|---|---|
| `docs/` | Public GitHub Pages website and report PDF |
| `baseline/` | Archived OpenAD source needed for the validated inference setup |
| `colab/` | Experiment code, protocols, configurations and tests |
| `notebooks/` | Readable Colab notebooks |
| `results/` | Compact numerical records, per-object counts and subset identities |
| `final_report/` | Report guide, CSV/LaTeX tables, figures and camera-ready scaffold |
| `submission/` | Reproduction and packaging scripts |

## Main result

E24 uses three small residual heads on frozen OpenAD/CLIP features and subtracts 0.5 from the `none` logit. The matched primary comparison covers 2,285 objects and 9,140 partial views.

| Metric | Canonical | E24 |
|---|---:|---:|
| 18-action mIoU | 40.29% | 40.75% |
| Background-point FPR | 28.61% | 27.44% |
| Any-foreground recall | 86.72% | 85.99% |

The paired mIoU change is +0.46 percentage points, with a 95% interval of +0.13 to +0.98. Background FPR decreases by 1.17 points. Recall decreases by 0.73 points, within the predefined 2-point allowance. These are modest exploratory results on reused validation data. Full-shape improvement and general noise robustness remain unestablished.

E19 answers the original prompt question. E25–E28 retain negative findings. E27/E28 did not produce a qualifying development candidate and did not run confirmation. The complete [E01–E28 register](final_report/guide/Experiment_Register_E01_E28.csv) separates the historical pilots and later studies.

## Quick use

```bash
git clone --depth 1 https://github.com/Yamin310702/T14-Affordance-Project.git
cd T14-Affordance-Project
python -m pip install numpy matplotlib
python submission/verify_report_metrics.py
python final_report/tools/build_report_assets.py
```

These analysis commands use saved counts and tables. They do not train models or need a GPU. Research inference needs the exact data, checkpoint, source patch and environment described in the reproduction guide.

## Archive and submission

The [original full-evidence download](https://github.com/Yamin310702/T14-Affordance-Project/releases/tag/final-research-2026-12-09) preserves historical logs, raw predictions and source snapshots. The current tree keeps a smaller working set. Published experiment records and numerical values have not been rewritten.

The report template is an authoring scaffold. Submit the completed report PDF, slide PDF, video and `team07_T14_final_code.zip` on e-Class. GitHub does not submit them automatically.

Baseline: [OpenAD](https://arxiv.org/abs/2303.02401), using [3D AffordanceNet](https://arxiv.org/abs/2103.16397). This project is a reduced course study, not an untouched benchmark reproduction.
