# E24 recall guardrail confirmation

Epoch 10 with background offset 0.5 passed the joint primary interval rule
and the 2 pp recall guardrail on 800 confirmation objects. Versus canonical
OpenAD, mIoU increased 3.1817 pp, background FPR decreased 1.1117 pp, and
foreground recall fell 0.4989 pp. The full recall interval stayed above
−2 pp. These official-training objects are fresh to adapter selection but
may have been seen by pretrained OpenAD; one lift-positive object remains
a notable class-support limit. No E24 official validation has run.

The latest complete archive ends in 203012-684378.zip. Both snapshots are
retained in source_zips and the later one is extracted under evidence.
See the [full report](../../../output/e24/E24_Recall_Results.md),
[analysis](ANALYSIS.json), and [verification](VERIFICATION.json).
