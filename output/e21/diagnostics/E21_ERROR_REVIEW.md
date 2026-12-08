# Why rejection did not deliver the joint improvement

This review uses the completed E21 predictions. It performs no new inference,
training, threshold search or validation. Detailed spatial diagnosis and example
selection use only the **600 fitting objects / 2,400 partial views**. Confirmation
appears only in an error-accounting table for the already locked global b=0.5.
All counts are benchmark-label disagreements, not judgments that an action is
physically impossible on an object.

## 1. What rejection actually removed

Across the 300 confirmation objects / 1,200 views:

| Point outcome | Baseline | After b=0.5 | Interpretation |
| --- | ---: | ---: | --- |
| Action predicted on annotated background | 281,652 | 191,936 | Removed 89,716 background false positives. |
| Wrong action on annotated foreground | 237,815 | 225,330 | Removed only 12,485 wrong-action predictions. |
| Correct foreground action | 1,034,271 | 968,045 | Lost 66,226 correct predictions. |
| Foreground predicted as `none` | 134,772 | 213,483 | Increased by 78,711 points. |

Rejection left **94.75% of wrong-action predictions unchanged**. A deleted wrong
action becomes a foreground miss; it does not become the correct action. It
removes a false positive for the predicted class while the ground-truth class
still has a false negative. Deleting a correct action adds a false negative.
These opposing effects explain why fewer alarms need not increase mIoU.
Point counts weight common classes heavily; the research endpoint is macro
18-action IoU. These counts explain the mechanism, not a substitute metric or
a decomposition that adds linearly to macro mIoU.

![Confirmation point outcomes](confirmation_error_budget.png)

The chart divides by **all 2,457,600 confirmation points**. Its background-error
percentage is therefore different from background-point FPR, whose denominator
is only annotated-background points. Existing E21 mIoU changed 49.5181% →
49.5529%, with a 95% change interval of −0.7498 to +0.6071 percentage points.
That result remains uncertain; this review does not change the conclusion.

## 2. Are the mistakes isolated spatial noise?

For every fitting view, inspect the 16 spatial nearest neighbors of each point,
excluding itself. Ask whether the majority of their **baseline predictions**
matches that point's annotation. This is a fixed descriptive probe, not a tuned
or validated new prediction method. Lowest class index breaks a vote tie.

| Baseline point group | Points | Neighbor majority matches annotation |
| --- | ---: | ---: |
| Background false alarms | 590,628 | 18,649 (3.16%) |
| Wrong foreground action | 471,798 | 20,961 (4.44%) |
| Missed foreground | 329,947 | 14,148 (4.29%) |

Only a small fraction of the errors have a locally correct predicted majority.
For context, the same majority would disagree with the annotation on 31,370
currently correct action points and 33,583 currently correct background points.
This warns against treating simple neighbor voting as a reliable main fix.
It does **not** rule out a learned, boundary-aware geometric method, nor does
it estimate the mIoU of such a method.

Among wrong-action points, 62.14% have at least 90% of neighboring annotations
matching their own annotation. Many errors therefore occur within annotated
regions, not only at annotation boundaries. Annotation geometry is used only
to describe errors, never as an inference input.

## 3. Which foreground actions are confused?

The largest fitting-set directional confusions are:

| Annotated action | Baseline prediction | Points |
| --- | --- | ---: |
| move | support | 142,923 |
| support | move | 118,757 |
| move | sittable | 44,534 |
| support | sittable | 36,871 |
| contain | wrap_grasp | 26,582 |
| wrap_grasp | pourable | 15,672 |

The two directions of move/support confusion account for **55.46% of fitting
wrong-action points**. This is a pooled point-count observation; it does not
establish that fixing only these common actions will maximize macro mIoU.
Rare actions require their own support-aware reporting.

## 4. Six visual cases

Each row of panels uses identical points and camera: ground truth, baseline,
locked rejection, baseline error types, and removed predictions. In the last
panel, green is a removed background false positive, blue is a removed wrong
action, gold is a lost correct action, and gray is unchanged. In the label
panels colors denote actions; in error panels colors denote error types.

Cases are the two highest-error fitting views per family, with different objects
and categories within a family and six unique objects overall. They deliberately
illustrate large failures, not randomly selected or typical cases. Dataset
annotations can encode only one class per point even when several actions are
physically plausible. Review the semantics with the teammate; do not automatically
change annotations or exclude cases after inspecting model predictions.

### A. Action prediction extends into annotated background

The action exists elsewhere in the same view. This is an operational definition
of spillover, not proof that every such point is a purely geometric error.

![Table spillover](case_01_region_spillover.png)
![Clock spillover](case_02_region_spillover.png)

### B. Coherent regions receive a different foreground action

The vase example has 1,436 of 2,048 points assigned the wrong foreground action.
Its label map is effectively unchanged by rejection: a foreground-versus-none
threshold cannot choose the correct alternative foreground action.

![Vase wrong action](case_03_wrong_action.png)
![Bottle wrong action](case_04_wrong_action.png)

### C. Correct regions disappear after rejection

The table view loses 753 correctly labeled points and the chair loses 694.
Gold in the last panel makes the cost of conservative rejection visible.

![Table correct predictions removed](case_05_correct_region_removed.png)
![Chair correct predictions removed](case_06_correct_region_removed.png)

## 5. Decision for the next study

**Prioritize a method that can change foreground rankings while retaining local
geometry and context.** The evidence gives limited support to further rejection
sweeps or simple neighbor voting as the main route to the joint goal. This is
a diagnosis-based recommendation, not evidence that a replacement will work.

A manageable proposed E22 is a small residual adapter on frozen OpenAD point
features, trained to improve point–text alignment while keeping the original
canonical text queries and backbone frozen. Unlike a threshold, it could promote
an alternative action. This adds supervised training and must be described as a
separate extension beyond E19/E20/E21's frozen decision-rule studies. It does not
establish unseen-action generalization.

Before implementation, specify a training/development/confirmation protocol,
rare-action support checks, fixed training budget, and a baseline comparison on
identical points. Keep new development/confirmation objects separate from the
1,500 E20/E21 development objects already examined. Training can reuse examined
training objects if disclosed; new confirmation must not. Select only on new
development data, then freeze the adapter and any alarm-control setting before
confirmation. Learned correction can add false alarms: their reduction must be
measured, not assumed. Do not fit from or retune on the existing confirmation
or official validation results. No E22 model has been trained in this review.

## Files and reproducibility

- `error_diagnosis.json`: exact budgets, probe counts, chosen cases and hashes.
- `fitting_view_errors.csv`: all 2,400 fitting views and their diagnostics.
- `foreground_confusions.csv`: every nonzero directional action confusion.
- `phase_error_budgets.csv`: all three phase budgets, baseline and locked.
- `analyze_errors.py`: reproduces the audit and figures using reviewed local
  inputs and verified prediction caches. Use the project Python 3.10 environment.

This is post-hoc exploratory diagnosis. It identifies failure patterns, not the
unique cause of each error. Partial geometry, annotation conventions, point
features and point–text alignment can all contribute. No E21 result was changed.
