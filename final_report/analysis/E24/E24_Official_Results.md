# E24 official validation results

**The locked E24 method passed all three prespecified targets on the primary
partial-view evaluation:** higher 18-action mIoU, lower background-point
false-positive rate, and foreground recall loss within 2 percentage points
(pp). The mIoU gain is modest. The full-shape control did not establish an
mIoU improvement.

## Primary partial-view evaluation

All 2,285 official-validation objects and 9,140 views were evaluated with
the fixed three-seed epoch-10 ensemble and background offset 0.5. Both
conditions used identical point features and canonical action names.

| Metric | Canonical OpenAD | Locked E24 | Change (pp) | Paired 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: |
| 18-action mIoU | 40.2893% | 40.7528% | +0.4635 | +0.1288 to +0.9787 |
| Background-point FPR | 28.6069% | 27.4380% | −1.1689 | −1.3713 to −0.9696 |
| Any-foreground recall | 86.7200% | 85.9947% | −0.7252 | −0.8640 to −0.5980 |

Both primary intervals clear zero in the desired directions. Recall fell
slightly; its full interval stays above −2 pp. The E24 protocol requires
directional mIoU/FPR gains with those intervals and a recall loss of at most
2 pp. Those requirements pass. This is not a claim of zero recall loss or
large improvements.

The secondary macro negative-object any-point alarm rate changed from
2.5228% to 2.2770%; its mean FP point fraction changed from 0.22579% to
0.21770%. These alarm metrics have different denominators from background
FPR and are reported without separate interval-based claims.

Ten action IoUs improved and eight declined. Layable had the largest gain
(+6.06 pp, 18 positive objects); contain fell 1.56 pp and pull fell 2.11 pp.
The macro metric weights all actions equally, so rare classes can contribute
substantially to the aggregate. Per-class changes remain descriptive.

## Separate full-shape control

The same partial-trained backbone, adapters, prompts and offset were used
on 2,285 full shapes.

| Metric | Canonical OpenAD | Locked E24 | Change (pp) | Paired 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: |
| 18-action mIoU | 35.0469% | 35.1240% | +0.0771 | −0.4465 to +0.8043 |
| Background-point FPR | 28.0882% | 27.2630% | −0.8252 | −1.0828 to −0.5458 |
| Any-foreground recall | 75.3569% | 74.6652% | −0.6917 | −0.8913 to −0.4944 |

The full-shape mIoU interval crosses zero. Background FPR and the recall
guardrail pass, but the joint criterion does not. The primary partial-view
finding must not be generalized to both input types.

## Why the offset matters

On these same partial views, the unshifted epoch-10 ensemble had 40.6339%
mIoU and 18.1935% background FPR, with recall of only 78.5744% compared with
the baseline's 86.7200%. The fixed 0.5 offset restores action predictions
that would otherwise be rejected. It gives up much of the alarm suppression
to recover recall, while still improving mIoU and background FPR relative
to canonical OpenAD. The offset was selected on development before either
official-validation comparison.

Relative to canonical on partial views, E24 corrected 128,342 previously
wrong foreground labels and introduced 126,943 new wrong-action points.
Some errors became foreground misses. Total wrong-action points decreased
from 1,951,134 to 1,897,334. The model removed 181,422 background false
positives and added 87,841, a net reduction of 93,581. It also lost 206,270
correct action labels through misses or relabeling. These pooled counts
describe mechanisms; they are not a decomposition of macro mIoU.

## Scope and research claim

The settings were frozen after the separate E24 adapter-confirmation
experiment. This official validation was previously examined during earlier
studies. Report the outcome as **exploratory reused-validation evidence**,
not independent confirmation of unseen-data generalization. The paired
object-bootstrap intervals condition on the fitted ensemble; they do not
capture arbitrary training seeds or the entire history of method selection.

Intervals use 2,000 whole-object paired draws, seed 20261117, and the
prespecified fixed 18-action denominator with zero IoU for an empty class
union. Both canonical per-object count fingerprints reproduce E19 exactly.

A defensible project statement is:

> On reused official partial-view validation, the fixed E24 method increased
> 18-action mIoU by 0.46 percentage points, reduced background false-positive
> rate by 1.17 points, and limited foreground recall loss to 0.73 points.
> Paired intervals supported both directional improvements and the 2-point
> recall allowance. The full-shape control did not establish an mIoU gain.

Keep the ensemble and offset fixed for reporting. Independent labeled
evaluation would be the next stronger generalization test.

## Verified evidence

The final archive ends in `211420-409376.zip` and contains both splits.
The earlier archive is an unchanged subset ending after partial views.
The source/input identities, E24 and E23 lock chains, three adapter weight
hashes, complete T4 package inventory and smoke records were verified.
Cached labels matched the trusted local dataset inputs. The same 14
contradictory object/action pairs were excluded only from negative-object
alarm denominators. Per-action tables, all per-object counts, point
transitions, primary intervals and recall guardrails were recomputed from
saved predictions. Analysis performed no new inference or tuning.

[Recomputed analysis](E24_Official_Analysis.json) ·
[Verification](E24_Official_Verification.json) ·
[Recomputation script](analyze_official.py)
