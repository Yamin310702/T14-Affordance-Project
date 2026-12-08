# E20: canonical-query background-margin calibration

Prepared before E20 inference or development scores are examined. E19 is complete and unchanged. This is a new exploratory method motivated by its localization/alarm tradeoff, not a revision of E19 results.

## Method and hypothesis

Keep canonical label-aligned action names, `none`, released PN2 partial checkpoint, preprocessing and learned cosine logit scale fixed. For each point cache the strongest foreground class and its logit margin above `none`. Add a single nonnegative scalar b to the `none` logit; predict the strongest foreground class when its margin is at least b, otherwise predict `none`. At b=0 the prediction must exactly match the unchanged 19-way argmax (foreground class slots precede `none`, so ties stay foreground).

Candidate b values, fixed before inference: [0, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2]. Positive b can only replace foreground predictions with `none`; it never changes one foreground action into another. Consequently negative-object action alarms and background-point false positives cannot increase on identical cached inputs. Localization improvement is not guaranteed: the method may remove correct points as well as false positives, and cannot repair incorrect foreground rankings.

Question: can one development-selected scalar increase global 18-action mIoU while decreasing background-point FPR relative to b=0? Also report 19-class mIoU, foreground recall, per-action IoU, negative-object any-point alarms and negative-object FP point fractions. Background-point FPR and action-negative-object alarms are different measures.

## Development selection and lock

Select 200 calibration objects and 200 separate confirmation objects from the official training split using deterministic label/category-only selection, seed 20261115. First cover all 18 observed actions with a greedy coverage rule, ties by a SHA-256 ID rank; fill remaining slots in a round-robin category balance. Select confirmation objects from the remaining IDs with the same rule. Retain all selected views. Reject duplicates, differing class slots, or any overlap with validation IDs. Record original data hashes and exact category/object manifests. Selected training objects may belong to checkpoint training; this is not an unseen-object model test.

On calibration only, choose the candidate with highest 18-action pooled mIoU among those strictly exceeding b=0 mIoU and strictly reducing background-point FPR. Break ties toward the smallest b. If no candidate qualifies, lock b=0 and report no feasible joint gain. Never search or retune on confirmation or validation results.

Run the locked b and b=0 on confirmation objects on the same device/software stack. Bootstrap whole paired objects 2,000 times. A strong joint signal requires a 95% interval for mIoU difference entirely above zero and a background-point FPR-difference interval entirely below zero. Report point estimates and intervals even if that criterion fails; do not convert uncertain improvements into success claims. Action-negative alarms should be nonincreasing under the prediction rule and are checked separately.

## Validation and limits

Only after the training-only decision is locked, compare against canonical b=0 on all official validation partial views; full-shape control uses the same partial-trained checkpoint and locked b. This validation has already been examined in prior studies, and E20 was designed after E19, so any reported result remains exploratory reused validation. Do not claim new held-out confirmation from it. Independent evaluation data would be needed for a stronger external generalization claim.

Use one geometry extraction per object and shape-ID-derived sampling seed, then reuse the same cached margins for every candidate. Save labels, best foreground slots, margins, object offsets, input/checkpoint/code hashes, candidate table, locked setting and uncertainty. No prompt changes, learned weights, independent resampling per candidate or class-specific bias enter this initial experiment. Use the same full/partial label-audit v2 rule for action-negative objects; conflicts remain in localization but are excluded only from alarm denominators.

The first local CPU run is a feasibility screen, not a Colab T4 result. Calibrating on CPU and validating on CUDA is not accepted as a same-stack experiment; regenerate calibration and confirmation on T4 before a T4 validation claim.
