# E21: regularized action-specific conservative rejection

Specified before E21 inference. E19/E20 results and files remain unchanged.

## Question and scope

Can action-specific rejection improve pooled 18-action mIoU while reducing
background-point FPR relative to canonical OpenAD? Keep canonical queries,
`none`, checkpoint, float32 features and object-seeded geometry unchanged.
For the baseline-winning foreground action c and its margin above `none`,
retain c iff margin >= b[c]; otherwise predict `none`. All thresholds are
nonnegative. This cannot introduce or switch a foreground prediction on the
same cached points. It cannot repair wrong foreground rankings. Improvement
in localization is a hypothesis, not a guaranteed property.

## Fresh training-only partitions

Exclude all 400 official-training objects used for E20 development, using its
recorded manifest. Also reject any official train/validation ID overlap.
Select 600 fitting, 200 selection and 300 confirmation objects, disjoint by
shape ID. Select using annotations/categories only: deterministic SHA ranking
(seed 20261115 and E21 phase tag), greedy coverage of all 18 actions, then fill
by greatest deficit against the remaining pool's natural category proportions.
Retain all partial views and matching full labels. Record category proportions,
per-action positive-object support and source/input hashes. Label coverage
slightly alters natural proportions; disclose rather than claim random sampling.
Checkpoint training may already include these objects: fresh calibration
partitions are not unseen-object tests of the pretrained model.

## Fitting and selection, fixed in advance

Grid: [0, .025, .05, .1, .2, .3, .5, .75, 1, 1.5, 2]. For each action choose
the grid threshold maximizing its fitting IoU minus lambda*(b/2)^2; ties choose
the smaller threshold. Four lambdas: [0, .002, .01, .05]. An action needs at
least 20 GT-positive fitting objects and 20 objects with any baseline prediction
of that action; otherwise its threshold is exactly zero. Penalization shrinks
toward zero, not toward settings chosen from examined validation.

Also fit a global scalar comparator on the same fitting cache, with the E20
joint-gain selection rule. These five fixed candidates plus b=0 are evaluated
on the separate selection subset. Choose maximum pooled 18-action mIoU among
candidates strictly improving mIoU AND strictly reducing background-point FPR
versus b=0 (tolerance 1e-12). Break ties by lower mean threshold, then candidate
name. If none qualifies, lock baseline and stop. If global wins, report global;
do not claim action-specific calibration won. Save every candidate and score.

## Lock, confirmation and decision

Hash the completed fitting and selection records, exact vector, source code,
model source tree, protocol, checkpoint, dataset manifest and software stack.
Confirmation verifies this chain before inference and evaluates only baseline,
the locked candidate, and the fit-only global comparator (secondary; never
switch the primary after seeing confirmation). No tuning on confirmation.
Paired whole-object bootstrap, 2000 samples, seed 20261115. Primary joint
criterion: 95% interval of mIoU18 change entirely above zero AND interval of
background FPR change entirely below zero. Also report foreground recall,
19-class mIoU, per-action TP/FP/FN/IoU, negative-object any-point alarms and FP
point fractions. Verify predictions never add/switch an action and alarms never
increase. Use unchanged E19 label-audit-v2 negative-pair exclusions; keep all
labels/objects for localization. Export failures and negative findings.

T4 is required for the main run; no CPU fallback or NVML mock. CPU tests and
explicit smoke runs are engineering checks, not experimental results. This
notebook stops after training-only confirmation. A subsequent full validation
must use the frozen vector and same stack, with no retuning. Previously examined
official validation remains exploratory. Independent evaluation data is needed
for a stronger external generalization claim.
