# Changes

## 1.2.3 — 2026-12-23

- Add the protocol of the independent test set in `independent_test/protocol/`: the Spanish file that was fixed before the evaluation (`PREREGISTRO_V3.md`), an English translation made after it (`PROTOCOL_V3_EN.md`), and the SHA-256 list of the fixed files (`FREEZE_V3.sha256`). No result changed.

## 1.2.2 — 2026-12-13

- Add `data/independent_test_family_taxonomy.csv`: the 34 groups of the independent test set with their WL/NW type, source, and number of selected domains, next to the family lists of the other three sets. The domains are still not included.
- Update the table generators in `paper/tools/` to the layout of the revised paper: bold headings, the three chosen detectors marked and shaded, full-width tables, and the right citation for LA_Bin07. No value changed.

## 1.2.1 — 2026-12-12

- Correct the C6 − C4 row of `supplementary/key_pairs.tex`. Release 1.1.0 promised router-seed intervals for this table, but it shipped an older copy with the mean-router interval [+0.006, +0.020], marked clear. With one of the five routers drawn in each bootstrap replicate, as in the paper, the interval is [−0.003, +0.053], not clear (`extension/results/revision_router_seed_intervals.csv`). `paper/tools/build_tables.py` already wrote this value; no result changed.

## 1.2.0 — 2026-12-12

- Add the results of the independent test set (34 family groups, evaluated once with a protocol fixed in advance) in `independent_test/`. The domains are not included.
- Add the exploratory check without the three gozi groups of the earlier test set (`extension/scripts/exploratory_gozi_sensitivity.py`, `extension/results/exploratory/`).
- Correct the Jev row of `supplementary/decision_trial.tex`: AUC 0.991 and flip rate 3.8% for the option order that C8 uses.

Validation: 14/14 frozen-file hashes match; the gozi check gives the same output from a clean copy of the release.

## 1.1.0 — 2026-10-23

- Add the doubtful-only random control, held-out test cue AUC, router-seed intervals, and overlap-removal results requested in the tutor review.
- Preserve all original expert and decision-model outputs, thresholds, and 14 frozen protocol files.
- Make the overlap analysis portable with the exact membership index and source-corpus hash.
- Let the tutor-review script run individual checks through its command-line interface.
- Use updated router intervals in the supplementary F1 matrix, key pairs, and clear-win counts.
- Generate family composition directly from the released taxonomy CSVs.
- Pin the saved-output analysis environment and include checksums for the release files.

Validation: 28 unit tests pass; 14/14 frozen-file hashes match; a clean release copy reproduces the paper tables from the supplied CSVs.
