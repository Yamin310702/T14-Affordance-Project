# Team 07 — T14 3D Affordance Prediction

Final research materials for CSE 59358-01, 3D Machine Intelligence, Fall 2026.
Team: Yamin Myat Aung and Hakon Maelum.

## Professor and reviewer entry points

- **[Final-report materials and result index](final_report/README.md)** — verified tables, figures, experiment register E01–E28 and camera-ready CVPR authoring scaffold.
- **[Complete downloads](https://github.com/Yamin310702/T14-Affordance-Project/releases/tag/final-research-2026-12-09)** — full report-data ZIP, graded code ZIP and checksums.
- **[Code submission and reproduction guide](submission/README.md)** — environment, data/checkpoint requirements, exact source identities and commands.
- **[Submission status](final_report/SUBMISSION_STATUS.json)** — distinguishes research materials from the four finished submission files.

The report-data bundle is authoring material, **not a finished report PDF**. The PowerPoint presentation is a separate saved deck. The required report PDF, slide PDF and recorded video must be exported/prepared and submitted separately on e-Class. This GitHub upload does not submit anything to e-Class.

## Main result and scope

The supported primary method is E24: three residual heads on frozen OpenAD PN2/CLIP features, with a fixed subtraction of 0.5 from the `none` logit. On the same 2,285 reused official-validation objects (9,140 partial views):

| Metric | Canonical OpenAD | E24 | Change, percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| 18-action mIoU | 40.2893% | 40.7528% | +0.4635 | +0.1288 to +0.9787 |
| Background-point FPR | 28.6069% | 27.4380% | -1.1689 | -1.3713 to -0.9696 |
| Any-foreground recall | 86.7200% | 85.9947% | -0.7252 | -0.8640 to -0.5980 |

The improvement is modest and exploratory because official validation was reused. Recall decreased within the prespecified 2-point allowance. Full-shape mIoU improvement, unseen-geometry generalization and coordinate-noise robustness are not established. See [the verified E24 report](output/e24/E24_Official_Results.md).

## Research sequence

- **E01–E18:** adapted baselines, diagnostic and prompt/threshold pilots. Some use unofficial Espresso with Affogato-pretrained weights. Their settings and metrics differ from modern OpenAD evaluation.
- **E19:** answers the submitted proposal. One paraphrase and three-map averaging reduced partial-view mIoU to 16.09% and 16.52%, versus canonical 40.29%. This supports the original prediction of no reliable positive average prompt-ensemble gain. Lower alarms accompanied severe foreground suppression.
- **E20–E24:** calibration and small-head adaptation. E24 balances localization, annotated-background false positives and recall.
- **E25:** a parameter-matched query head did not improve over fixed E24. This is a local adaptation, not a full LM-AD reproduction.
- **E26:** synthetic point removal and coordinate-noise stress exposed limits. Lower FPR under severe noise partly reflects missed foreground.
- **E27:** six T4 fits, completed development, no qualifying noise-trained candidate. Confirmation did not run.
- **E28:** nine T4 fits. Background protection lowered FPR relative to noise-only training at identical epoch/offset, but no candidate passed all clean/noisy/recall guards. Teacher benefit remains unconfirmed. E28 reused E27 development adaptively. The finalization bug and verified recovery are preserved transparently.

Different studies use different confirmation groups. Pair every method with its own baseline. Do not interpret their absolute scores as one improvement curve. The pretrained backbone may have seen official-training objects reserved from adapter fitting.

## Repository layout

| Path | Contents |
|---|---|
| `final_report/` | Report tables, figures, authoring guide, CVPR scaffold and evidence map |
| `colab/` | Experiment runners, losses, protocols, asset identities and tests |
| `output/e19/` through `output/e28_background/` | Verified analyses and readable Colab notebooks |
| `research_archive/` | Original records, compact per-object counts, logs and historical source snapshots |
| `submission/` | Professor code-ZIP packaging and reproduction instructions |
| `pilot/` | Historical exploratory runners and results |

Large datasets, checkpoints, environments, cached feature tensors and duplicate ZIPs stay out of Git. Large per-point result arrays and cached scores are available in the full report-data **release asset**. Compact counts retained in Git support recomputing reported metrics without downloading the input datasets.

## Clone

```bash
git clone https://github.com/Yamin310702/T14-Affordance-Project.git
cd T14-Affordance-Project
```

For existing clones, commit or save your own changes before pulling. Read [submission/README.md](submission/README.md) before attempting model reruns. Do not replace original archived identities to bypass a source/environment mismatch.

## Sources

- [OpenAD paper](https://arxiv.org/abs/2303.02401), [official source](https://github.com/Fsoft-AIC/Open-Vocabulary-Affordance-Detection-in-3D-Point-Clouds).
- [3D AffordanceNet](https://arxiv.org/abs/2103.16397), [PointNet++](https://arxiv.org/abs/1706.02413), [CLIP](https://arxiv.org/abs/2103.00020).
- [Official CVPR author kit](https://github.com/cvpr-org/author-kit), used as course-report formatting.

Original source attribution and historical records remain intact. This is a reduced course study, not an untouched benchmark-paper reproduction. No new research inference or training was run during this GitHub packaging task.
