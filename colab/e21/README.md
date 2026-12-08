# E21: action-specific conservative rejection

Status: T4 development completed and verified on 2026-11-15. Global b=0.5 won selection; the action-specific candidates did not improve selection mIoU. Confirmation mIoU changed 49.5181% → 49.5529% (95% change interval −0.7498 to +0.6071 pp); background FPR changed 26.8051% → 18.2667%. The strong joint criterion was not met. No E21 full validation was run. See [the complete result analysis](../../output/e21/E21_T4_Results_Analysis.md). The preparation and engineering checks below describe the original notebook handoff.
E19/E20 records are unchanged. Read [PROTOCOL.md](PROTOCOL.md) before inference.

## Files to share

- `output/e21/T14_E21_Action_Thresholds_T4.ipynb`: upload to Google Colab.
- `output/e21/T14-E21-assets.zip`: 124,614,537 bytes (about 125 MB); upload to
  Colab's Files panel at `/content`, keeping the filename unchanged.
- `output/e21/E21_START_HERE.md`: short teammate instructions.

The notebook has visible `%%writefile` cells, isolated Python 3.10, real T4
checks, fixed source/CLIP/checkpoint identities, input hashes, a small smoke
check, three separately locked phases and downloadable evidence. It uses
`/content` only. Mac and Windows users follow the same Colab steps. Sharing a
notebook does not share uploaded files, runtime, GPU quota or outputs.

The notebook fetches the previously pinned public project commit for archived
OpenAD model source. E21 helpers are embedded in the notebook, so E21 does not
need to be pushed to GitHub to run. It downloads CLIP weights on first use.

## What is new

Use 600 fitting / 200 selection / 300 confirmation official-training objects,
all disjoint and excluding all 400 E20 development objects. Selection follows
available-pool category proportions after guaranteeing 18-action coverage;
this is not purely random sampling. Exact IDs and category/support counts are
inside the asset manifest. The checkpoint can have trained on these objects.

Four regularization strengths produce action-specific vectors on fitting data.
The penalty shrinks toward zero. A fixed minimum of 20 GT-positive and 20
baseline-predicted fitting objects prevents fitting rare-action thresholds.
The new subset has fewer than 20 positives for lift, layable, pushable, pull,
listen, wear, press, cut and stab; these stay at zero in action-specific vectors.
Other actions can also be ineligible if baseline-predicted support is low.
Confirmation includes as few as one positive object for an action; interpret
per-action changes and bootstrap uncertainty cautiously.

Compare all four vectors plus a fit-only global comparator and baseline on
selection. Lock the joint-gain winner, or baseline if none qualifies. Never
retune on confirmation. Confirmation checks 2,000 paired object-bootstrap
intervals and reports recall and alarm metrics. If global wins, that is not
evidence that action-specific calibration is better. The conservative rule
cannot switch or add an action, but may remove valid points.

## Verification

Eight tests cover zero-threshold ties, invalid thresholds, no added/switched
actions, class-dependent trade-offs, rare-action fallback, independent class
counts, joint candidate selection, lock mismatches, and a synthetic three-phase
handoff. The handoff test mocks inference and is not a GPU result.

A two-object real-model CPU smoke check is an engineering check only. No E21
thresholds were fitted from it and no T4 result is claimed. The notebook repeats
the smoke check on T4 before the complete phases. See LOCAL_VERIFICATION.json.

## Local asset regeneration

Only the preparer needs the original training data; the teammate uses the ZIP.
Run `prepare_assets.py` with explicit `--data`, `--checkpoint`, `--e20-manifest`
and a new `--output` folder named `T14-E21-assets`. It verifies the source hashes
against E20, excludes old development IDs, writes selected inputs and hashes,
and builds the ZIP. It performs no model inference. Run `build_notebook.py`
after updating the input identities. Existing experiment output folders are
never overwritten by the experiment runners.

This is a separate exploratory extension of the proposal's joint goal, not
proof of improvement. Future full validation must use the exact frozen vector
and same stack. Previously examined validation remains exploratory; an
independent dataset is needed for stronger external generalization claims.
