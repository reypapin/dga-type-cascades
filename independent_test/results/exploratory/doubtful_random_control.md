# Doubtful-only random control on test v3 (EXPLORATORY, not preregistered for test v3)

Control from the tutor review of 2026-10-23 (extension/scripts/revision_tutor.py), applied without change to the saved
predictions of the single run. Logit keeps its confident domains; each doubtful domain goes at random to ModernBERT
(share 0.3975, the share C6 used) or to DomURLs-BERT. 5 seeds, paired bootstrap 1000 replicates, seed 7.
Reported whatever it showed (decision taken before the run).

- Doubtful domains: 41,926 of 105,683.
- C6: F1 0.8466, FPR 0.0343, WL recall 0.3236.
- C3: F1 0.7830, FPR 0.0318, WL recall 0.3248.

| Control seed | Control F1 | Control FPR | Control WL recall | Ref | Ref - control F1 | 95% CI | Clear |
|---|---:|---:|---:|---|---:|---|---|
| 7 | 0.8266 | 0.0333 | 0.2720 | C6 | +0.0201 | [+0.0055, +0.0410] | yes |
| 7 | 0.8266 | 0.0333 | 0.2720 | C3 | -0.0435 | [-0.0891, -0.0112] | yes |
| 17 | 0.8275 | 0.0332 | 0.2687 | C6 | +0.0192 | [+0.0050, +0.0395] | yes |
| 17 | 0.8275 | 0.0332 | 0.2687 | C3 | -0.0444 | [-0.0905, -0.0112] | yes |
| 29 | 0.8272 | 0.0342 | 0.2701 | C6 | +0.0194 | [+0.0053, +0.0395] | yes |
| 29 | 0.8272 | 0.0342 | 0.2701 | C3 | -0.0442 | [-0.0905, -0.0103] | yes |
| 43 | 0.8263 | 0.0335 | 0.2760 | C6 | +0.0203 | [+0.0057, +0.0412] | yes |
| 43 | 0.8263 | 0.0335 | 0.2760 | C3 | -0.0433 | [-0.0878, -0.0104] | yes |
| 61 | 0.8284 | 0.0339 | 0.2725 | C6 | +0.0183 | [+0.0046, +0.0369] | yes |
| 61 | 0.8284 | 0.0339 | 0.2725 | C3 | -0.0453 | [-0.0930, -0.0111] | yes |
| mean5 | 0.8272 | 0.0336 | 0.2719 | C6 | +0.0194 | [+0.0053, +0.0397] | yes |
| mean5 | 0.8272 | 0.0336 | 0.2719 | C3 | -0.0442 | [-0.0903, -0.0109] | yes |
