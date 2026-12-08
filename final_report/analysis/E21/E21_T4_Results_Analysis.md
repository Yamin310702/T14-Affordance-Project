# E21 T4 development results

Verified from user-supplied Colab evidence on 2026-11-15. All three planned
phases completed. The global comparator b=0.5 won selection; the action-specific
candidates did not improve selection mIoU. On locked confirmation, false alarms
decreased but mIoU improvement was uncertain. **The strong joint criterion was
not met.** This is a completed experiment with a negative/uncertain research
outcome, not a setup or execution failure.

## Locked confirmation: 300 objects / 1,200 partial views

| Metric | Canonical baseline | Locked global b=0.5 | Change (percentage points) |
| --- | ---: | ---: | ---: |
| 18-action mIoU (primary) | 49.5181% | 49.5529% | +0.0347 |
| Background-point false-positive rate | 26.8051% | 18.2667% | −8.5383 |
| Any-foreground recall | 90.4204% | 84.8255% | −5.5948 |
| Macro action-negative-object any-point alarm rate | 1.3407% | 1.1601% | −0.1806 |
| Macro action-negative-object FP point fraction | 0.1086% | 0.0879% | −0.0207 |
| 19-class mIoU (secondary) | 50.3263% | 50.5202% | +0.1938 |

Paired whole-object bootstrap, 2,000 resamples, fixed seed:

- 18-action mIoU change: **95% interval −0.7498 to +0.6071 pp**.
- Background-point FPR change: **95% interval −9.5414 to −7.5345 pp**.

The alarm reduction is supported within this confirmation subset. The mIoU
interval crosses zero and includes both loss and improvement. A tiny positive
point estimate does not establish a reliable mIoU improvement, nor does it
establish equivalence or preservation of mIoU. Recall fell: rejecting weak
predictions removed valid foreground points as well as false positives.

## What selection chose

The fitting phase used 600 objects / 2,400 views. It fitted four action-specific
vectors with the predefined regularization strengths and a global comparator.
Rare actions remained at zero when fitting support was below the fixed minimum.
Candidates were then compared on 200 separate objects / 800 views:

| Selection candidate | mIoU18 | Background FPR |
| --- | ---: | ---: |
| Baseline | 52.4665% | 25.6431% |
| Fit-only global b=0.5 | **53.3421%** | **15.7298%** |
| Action-specific lambda=0 | 52.3227% | 22.9657% |
| Action-specific lambda=0.002 | 52.3227% | 22.9657% |
| Action-specific lambda=0.01 | 52.3227% | 22.9657% |
| Action-specific lambda=0.05 | 52.3987% | 23.3966% |

All tested action-specific vectors lowered alarms but slightly lowered mIoU on
selection. Only the global comparator met the selection joint-gain rule; its
exact 18-entry vector was frozen at 0.5 before confirmation. Three identical
action-specific score rows reflect identical fitted vectors, not three
independent replications. The global selection mIoU gain was +0.8756 pp; its
confirmation gain was +0.0347 pp on a different population.

The confirmation record contains the global result twice because the locked
winner and the predefined secondary global comparator are the same method.
These are identical predictions and are not independent runs. The unused
action-specific candidates were not evaluated on confirmation, consistent with
the protocol; do not infer unmeasured confirmation performance for them.

## Interpretation and limits

The proposed joint goal of higher mIoU with fewer false alarms remains
unachieved under the predefined interval criterion. E21 does not establish an
action-specific calibration advantage. Like E20, it shows that conservative
rejection reduces alarms while sacrificing some foreground recall. It cannot
repair wrong foreground action rankings.

Illustrative confirmation changes under the global winner include listen
+4.49 pp, layable +2.09 pp and grasp +1.72 pp, versus openable −5.94 pp, move
−2.66 pp and press −1.26 pp. These are descriptive class changes, not independently
confirmed per-action effects; some classes have very few positive objects.
They must not be used to hand-adjust this experiment's locked thresholds.

All 1,100 E21 objects came from official training, were disjoint across phases,
and excluded all 400 E20 development objects. The original training-source
hashes and train/validation disjointness match the prepared manifest. The
checkpoint may already have trained on these objects. These are calibration
and confirmation partitions, not unseen-object model tests. The 49.55% score
must not be compared directly with E19's 40.29% validation score or E20's other
development populations. **No E21 full official validation was run.**

The annotation audit found 3 contradictory object/action pairs in fitting,
1 in selection and 2 in confirmation. All were retained for localization and
excluded only from eligible negative-object alarm denominators, using the
unchanged label-audit-v2 rule. The audited negative masks exactly match the
saved caches.

## Verification and files to keep

Latest complete archive:
`T14-E21-20261114-211300-evidence-212356.zip`.
The `212342` archive contains exactly the same files and contents. `212207`
contains fitting/selection only, and `212048` contains fitting only. Earlier
snapshots are unchanged subsets of the latest evidence, not separate trials.

Verification checked prepared helper hashes, the archived model source and
float32 patch, checkpoint and all input identities, exact phase object IDs,
E20 exclusions, cached ground-truth arrays against trusted local inputs,
annotation audits, and fitting/selection/confirmation hash links. The recorded
stack is Tesla T4, PyTorch 2.5.1+cu121, NumPy 1.26.4 and the pinned CLIP commit.
All fitted vectors, candidate metrics, per-object counts, alarm monotonicity,
locked winner and paired bootstrap intervals were recomputed using reviewed
local code. Analysis performed no new model inference or validation tuning.

- [Verification record](E21_T4_Verification.json)
- [Machine-readable analysis](E21_T4_Analysis.json)
- [Per-action results](E21_Per_Action.csv)
- [Reproducible analysis script](analyze_e21_results.py)

Preserve E21 as a completed negative/uncertain result. Do not change the locked
vector or use confirmation to select another method. Further work aimed at
improving mIoU should investigate foreground ranking/localization errors in a
separately specified study, rather than treating this rejection-only result as
a confirmed success or launching repeated threshold sweeps on examined data.
