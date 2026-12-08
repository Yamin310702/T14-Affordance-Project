# E19 label-audit amendment (v2)

The first full Colab partial-view attempt stopped at the predeclared partial/full contradiction guard. This is a data-eligibility issue, not an out-of-memory error or a completed hypothesis result. The original failure and original E19 protocol must be retained.

A label-only audit of the SHA-verified input files found 14 object/action pairs across 14 of 2,285 objects where an action has partial-view annotated points but no full-shape annotated points. Class orders match and full-shape IDs are unique. The affected actions are support (8), openable (4), pull (1), and wrap_grasp (1). This establishes annotation-presence contradictions; it does not identify whether sampling, annotation generation, or another upstream process caused them.

For v2, classify these pairs as unknown for the negative-object test. Retain every object, view, point label, frozen prompt, model score and IoU count. Exclude only these pairs from negative-object alarm denominators, identically for A/B/C and both partial/full inputs. Full-shape absence remains necessary for eligibility; absence in a partial view never independently establishes a negative. No contradictory positive is silently counted as a false alarm.

This is a disclosed amendment to the original negative-object eligibility protocol, prompted by the failed audit. It uses annotations only, not model scores, and introduces no threshold or prompt selection. The primary localization experiment is unchanged. Reused validation remains exploratory. Report the amendment, counts, per-action denominators, and any sensitivity limitations with final results.

The runner now audits both label sources before inference, saves label_audit.json and annotation_conflicts.csv, records E19_label_audit_v2 and the audit helper's hash, and uses the same eligibility mask in point-fraction alarms, any-point alarms and paired uncertainty. Conflicting pairs are explicitly tagged in per_object_action.csv. Both dataset hashes are recorded for both input conditions.

Never overwrite the failed original output or mix old and v2 tasks. Start a new results workspace, rerun smoke checks and both complete conditions under v2, and keep the same model checkpoint and fixed prompts. torch.load(..., weights_only=True) is used for the released state dictionary after local compatibility verification; this removes the unrelated PyTorch future-default warning.
