# Protocol v3: new test with families never used before

> **Translation note (not part of the protocol).** This is an English translation, made on 2026-12-23, after the evaluation.
> The protocol that was fixed before the evaluation is the Spanish file `PREREGISTRO_V3.md`
> (SHA-256 `a4db78b516ffbf33598cbfacc8e15745db83e16f9b443833c92692dad769ea81`, the first line of `FREEZE_V3.sha256`).
> If the two files differ, the Spanish file is the valid one.
> Names: "test v3" is the independent test set of the paper, "the final test of v2" is the earlier test set,
> "gate1" is the development set, and "CACIC" is our earlier conference study.

> **Correction (2026-12-25, not part of the protocol).** The "Code test" item says that the three notebooks ran on the
> first 64 rows of test v3. This is true for the notebooks that run the detectors and d1-3B. The notebook that measures
> the times used a random sample (seed 7) of 64 other domains. The code test therefore used 128 domains, the same ones
> in both sessions. The frozen Spanish file keeps the original text, and no result changes.

Date: 2026-12-11. It is frozen with SHA-256 in `test_v3/protocol/FREEZE_V3.sha256` before any detector is run on the full test v3 set.

## Reason

The reviewers of IEEE LATAM (submission 11332) ask for an evaluation on DGA families never used before, with the protocol fixed before seeing results. The final test of v2 was already used in CACIC, and its errors guided the design of C3 and of C5 to C10, so the paper presents it as a re-evaluation. Test v3 is the independent test. The two tests are reported separately and are never merged.

## What is known about test v3 before running it

- No detector or system was run on test v3 before this protocol.
- To describe the families, we computed, for each group, the share of domains where the dictionary rule of C6 gives a coverage ≥ 0.40 (`test_v3/checks/verify_test_v3_domains.txt`). The rule uses no models and no detection labels, but this number anticipates to which expert C6 sends the doubtful domains.
- Code test (2026-12-11): the three notebooks ran twice, in two new sessions, on the first 64 rows of test v3 on a T4, with identical outputs. These outputs were checked only for format, latency, and range of the probabilities (`test_v3/colab_smoke/`). Jev answered 5 of these domains to check the API (`test_v3/checks/jev_smoke/`). The analysis of this protocol was not run on these outputs.

## Data

Built with `test_v3/scripts/build_test_v3_domains.py` and verified with `test_v3/checks/verify_test_v3_domains.py`. File `test_v3/data/test_v3_domains.csv`, SHA-256 `651727a826df938ab00ab5aec97965acdf029b084c6a00c211d1bed4a7b032ff`: 105,683 domains, 4261 WL in 3 groups, 51,422 NW in 31 groups, and 50,000 benign.

**Sources.** DRIFT (Lee et al., DSN 2026; DGArchive 2017–2025, CC BY-NC-SA 3.0) and the DGArchive API (2026-12-11) for MetaStealer v2 and v3, which are not in DRIFT. We checked the full DGArchive list (164 families, 2026-12-11) and the Malpedia catalog (`test_v3/checks/alias_check_malpedia.csv`).

**Groups.** The unit is the group: the names of one lineage form one group. This joins g01 and recjs (a single generator: they share 390 labels), m0yv and m0yvtdd, orchard and orchardgenesis, alien and errorfather (both derive from the Cerberus code, according to Malpedia), and metastealerv2 and metastealerv3 (same malware, same word style). MetaStealer v1 uses random letters and stays as a separate NW group.

- WL (3): chaes (261); g01_recjs (2000); metastealer_wl (2000).
- NW (31): abcbot (648); alien_errorfather (2000); allasenha (2000); amadey (336); carnavalheist (2000); coffeeloader (487); coper (2000); copperstealer (2000); darkshell (898); darkwatchman (2000); flashback (2000); flubot (2000); ftcode (2000); gazavat (2000); ghostweaver (2000); grandoreiro (2000); gspy (245); kingminer (2000); lechiket (300); m0yv (2000); mekotio (2000); metastealer_nw (2000); mintsloader (2000); n3cr0m0rph (2000); orchard (2000); phorpiex (1048); prometei (2000); pseudomanuscrypt (2000); tinyfluff (2000); vo1d (2000); zeroaccess (1460).

**Excluded families.** Aliases or variants of families already used: runforestrun, ud5, vobfus, sinowal, shadowpad, mydoomtid, mirainomi, and ares. Unsuitable data: teleru (benign DGA), toxicpanda (13 labels), feodo (uncertain lineage), slotsoftrobot (gambling software), ud7 (decoy DGA), and ud9 (based on Mirai). Fewer than 200 domains: misfox, kfos, vipersoftx, xagent, chir, hesperbot, and others. We did not download runster, tuxbot, botking, or mltbackdoor (NW, 2025–2026). The lists of registered DGAs (VexTrio, Double Helix) are not malware and are not included.

**Filters** (exact match, lowercase, without `www.`). We remove every domain present in `train_1M.csv`, in `train_wl.csv` (training data of the model of [15]), in `legit.gz`, in gate1, in router_train, or in the final test of v2. We remove the DGA domains present in Tranco 8PNVV or JZ2VY, and those that appear in more than one group (there were 0).

**Sampling** (seed 7). In each group, we take one random domain per leftmost label, because several families repeat the same label with different TLDs. We then take up to 2000 labels. A group is included if it has at least 200.

**Benign.** 50,000 random domains (seed 7) from the Tranco list 8PNVV (created 2026-12-10, 30 days, top 1M), without the excluded domains.

**Warning.** In chaes and g01_recjs, the DGA label is a subdomain of a dynamic DNS service (for example, `howqct.servebbs.com`). The dictionary rule looks at the longest label, which is often the name of the service. The rule is frozen and is not changed, but the paper must say this when it reads those groups.

## Systems

The 13 systems of the paper, with the same frozen configuration (`extension/config/frozen_v2.json` and `extension/config/posthoc_jev.json`); nothing is chosen on test v3.

| Paper | System | Internal name in v2 |
|---|---|---|
| Logit, ModernBERT, DomURLs_BERT | single detectors, threshold 0.5 | Always* |
| C1 | average of the three scores | EnsembleMean |
| C2 | cascade Logit → DomURLs-BERT, t = 0.80 | CascadeLogitDomURLs_t0.80 |
| C3 | cascade Logit → ModernBERT, t = 0.80 | Diag_CascadeLogitModernBERT_t0.80 |
| C4 | CACIC router, 5 seeds | Router |
| C5 | router with a false-positive cost (fp_weight = 2), 5 seeds | C1_fpr_router |
| C6 | type cascade with the dictionary rule, τ = 0.40 | C2_type_cascade_rule |
| C7 | type cascade with d1-3B, τ_dm = 0.35 | C3_type_cascade_dm |
| C8 | type cascade with Jev, τ_jev = 0.25 | C3_type_cascade_jev |
| C9 | d1-3B as judge of the doubtful domains, θ = 0.10 | C4_judge_dm |
| C10 | Jev as judge of the doubtful domains, θ_jev = 0.30 | C4_judge_jev |

- The routers are retrained with `router_train` and seeds 7, 17, 29, 43, and 61, with the same code as v2; with seed 7 they give the same routes on gate1 as the saved files that notebook 3 uses (`test_v3/checks/router_joblib_vs_retrain.py`).
- Hugging Face models fixed by commit: Reynier/dga-logit `c028283`, Reynier/modernbert-dga-detector `d7e99db`, Reynier/dga-domurlsbert `e3069ab` (base bert-base-uncased `86b5e09`), LiquidAI/d1-3B `051bcc4` in float16. Jev: `typesafe/jev-1.14` through OpenRouter. The same typed questions and the same order of options as in v2.
- C8 and C10 were added after seeing the test of v2; here they are evaluated with values fixed before test v3.
- **Extra:** the ModernBERT specialized in WL of [15] (Reynier/moe-wordlist-dga-models, `models/modernbert-wordlist-expert`, commit `8ac9589`), threshold 0.5, as a single detector outside every cascade. It is descriptive and answers reviewer 1.
- Random controls matched by route for C2, C5, C6, and C7 (5 seeds), with the route shares measured on test v3, as in CACIC and v2.

**Reproduction checked (2026-12-11).** On today's Colab T4, 1000 domains of gate1 give the same outputs as in July: Logit identical, ModernBERT and DomURLs-BERT with a maximum difference of 1.3e-5 and no change of decision. On 150 doubtful domains, d1-3B differs by at most 0.008 and changes 1 decision with θ = 0.10 (`test_v3/checks/repro_gate1_colab_2026-12-11.txt`).

## Metrics

- Global F1, precision, recall, and FPR; recall on WL and on NW; recall per group; macro recall (mean over the groups: all, WL, and NW); mean latency per domain, with the batch time as in v2; precision adjusted to 1:100.
- Recall at FPR 0.1% and 1% with thresholds chosen on gate1 (the lowest threshold whose FPR on gate1 does not exceed the target). The score is the p_DGA of the chosen expert (C2 to C8) or the mean of the three (C1). C5 uses its frozen thresholds per seed. C9, C10, and the model of [15] do not have a single score with development values and are not reported here.
- C4 and C5 are reported as the mean of their 5 seeds.

## Preregistered comparisons

Paired bootstrap, 1000 replicates, seed 7, 95% percentile interval. A difference is clear if its interval does not contain 0. There are no margins.

| Id | Comparison | Resampling |
|---|---|---|
| P1 | F1 of C6 minus C3 | two stages: DGA groups and benign domains |
| P2 | FPR of C6 minus C3 | benign domains |
| P3 | NW macro recall of C6 minus C3 | the 31 NW groups |
| P4 | recall of C6 minus C3 in each WL group (3 intervals) | domains of the group |
| P5 | F1 of C6 minus C2 | two stages |
| P6 | F1 of C6 minus each single detector | two stages |
| P7 | F1 of C6 and of C7 minus each seed of its random control | two stages |

Descriptive: all pairs of the 13 systems and the model of [15] in F1; the doubtful domains where ModernBERT and DomURLs-BERT disagree; the Pareto front of the 13 systems (higher F1, lower FPR, lower latency).

## How the results are read

- The paper says that C6 exceeds C3 in F1 only if P1 is clear and positive. If P1 is not clear, it reports the difference with its interval, without claiming an improvement.
- P2 decides whether the FPR of C6 differs from that of C3.
- With 3 WL groups, no general claim is made about WL families. Each WL result is read group by group (P4).
- The route of C6 or of C7 adds more than chance only if the 5 intervals of P7 are clear and positive.
- If no comparison is clear, the paper reports the front without claiming improvements.
- The comparison between the test of v2 and test v3 is descriptive.

## End-to-end latency

Notebook 3, descriptive, without tests: 1000 random domains of test v3 (seed 7), batches of 1, 16, and 128, three warm-up batches, and 5 repeats, on a T4. The full path of each system is measured: Logit, dictionary rule (C6), features and router (C4 and C5, seed 7), d1-3B (C7 and C9), and the experts on the routed domains. The mean and the standard deviation over repeats are reported, and the time per stage. Jev (C8 and C10) is an API, and its latency, measured in the Jev run, is not compared with the T4.

## Execution

1. Notebook 1 (experts and model of [15]) on a Colab T4. It also writes the list of doubtful domains (Logit confidence < 0.80).
2. Notebook 2 (d1-3B on the doubtful domains) on a Colab T4, and Jev from the PC with `test_v3/scripts/run_jev_v3.py`.
3. Notebook 3 (latency) on a Colab T4.
4. `test_v3/scripts/run_test_v3.py` runs only once: it first verifies the SHA-256 values of `FREEZE_V3.sha256` and the SHA-256 of the data, and it refuses to run if its summary already exists.

The analysis was tested before on gate1 (`--dry-run`): it reproduces exactly the 156 metric rows of the v2 rehearsal and the development values of C8 and C10. It was also tested with fake predictions on the domains of test v3 (`--fake`). Every change made after this protocol is reported in the paper as a deviation.
