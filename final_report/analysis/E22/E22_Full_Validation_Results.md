# E22 locked official-validation results

**The locked epoch-5 adapter reduced background false positives on both
input types, but neither met the prespecified joint improvement criterion.**
The primary partial-view mIoU gain was small and uncertain. The full-shape
control had a lower mIoU point estimate, also with an interval crossing zero.

The two T4 exports are snapshots of one run. The later archive ending in
`193021-786900.zip` contains both splits; the earlier archive is an unchanged
subset ending after partial views. Each split evaluated 2,285 objects. The
primary run used 9,140 partial views; the secondary control used 2,285 full
shapes. Both used identical point inputs within each comparison and the same
released partial-trained backbone. Full shapes do not substitute for the
primary result.

| Split and metric | Canonical OpenAD | Locked epoch 5 | Change (pp) | Paired 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: |
| Partial: mIoU18 | 40.2893% | 40.5176% | +0.2282 | −0.1592 to +0.7406 |
| Partial: background-point FPR | 28.6069% | 25.9377% | −2.6692 | −2.8728 to −2.4737 |
| Partial: foreground recall | 86.7200% | 84.9752% | −1.7448 | — |
| Full control: mIoU18 | 35.0469% | 34.5333% | −0.5135 | −1.0927 to +0.1292 |
| Full control: background-point FPR | 28.0882% | 25.5815% | −2.5067 | −2.7283 to −2.2704 |
| Full control: foreground recall | 75.3569% | 72.6476% | −2.7093 | — |

The paired intervals use 2,000 whole-object bootstrap resamples. The
background FPR interval clears zero in the intended direction on each split.
Both mIoU intervals cross zero, so these data establish neither reliable
improvement nor equivalence. Recall decreased at the applied operating point.
A secondary metric, macro action-negative-object any-point alarm rate, moved
from 2.5228% to 2.3536% on partial views and 1.9981% to 1.8786% on full
shapes. The corresponding false-positive point fraction fell slightly on
partial views and rose slightly on full shapes. No interval-based claim is
made for those secondary outcomes.

On partial views, the adapter corrected 111,312 previously wrong foreground
action labels and introduced 151,913 new wrong-action points. Some previously
wrong points instead became foreground misses; the total count of wrong
foreground action labels changed from 1,951,134 to 1,943,535. The adapter
removed 252,141 background false positives and added 38,452, a net reduction
of 213,689. Partial-view action IoUs moved in different directions: 11 improved
and 7 declined. Examples include layable (+6.69 pp, 18 positive objects),
press (+3.10 pp), pourable (−5.16 pp), and contain (−3.83 pp); these
class-level differences are descriptive.

The verification matched the exact epoch-5 weight hash and stage records from
the verified E22 confirmation, the full T4 package inventory, pinned source
and input identities, and saved ground truth and negative-object masks.
Both canonical per-object count fingerprints match E19 exactly.
The same 14 contradictory object–action pairs were excluded only from the
negative-object alarm denominators. Scores, transitions, per-object counts,
and intervals were recomputed from saved predictions without running model
inference or executing uploaded code.

The [350-object E22 confirmation finding](E22_T4_Results.md) is unchanged.
The official-validation experiment does not establish that the joint gain
carried over. This validation set was previously examined; report this as
exploratory reused-validation evidence. Preserve the original result and
locked checkpoint rather than retuning on these scores. An independent
evaluation would provide a stronger generalization test.

[Analysis JSON](E22_Validation_Analysis.json) ·
[Verification record](E22_Validation_Verification.json) ·
[Recomputation script](analyze_e22_validation.py)
