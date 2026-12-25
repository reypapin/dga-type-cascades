# Independent test set: results

The revised paper evaluates the thirteen fixed systems on an **independent test set**. The analysis files
call it "test v3". It has 34 DGA family groups that no detector saw in training and that no step of the
design used: 3 wordlist (WL) groups with 4,261 domains and 31 non-wordlist (NW) groups with 51,422 domains.
It also has 50,000 benign names, a random sample of a Tranco list created in December 2026.
The systems, thresholds, metrics, and seven comparisons (P1 to P7) were fixed in a written protocol before
the evaluation, and the set was evaluated once. Analyses added after this run are in `results/exploratory/`
and are exploratory.

The protocol is in `protocol/`. `PREREGISTRO_V3.md` (in Spanish) is the file that was fixed before the evaluation,
and `PROTOCOL_V3_EN.md` is an English translation made after it. `FREEZE_V3.sha256` lists the SHA-256 hashes of the
31 fixed files, with the paths of the working project. This repository holds 21 of them. The other ten are the domain
list, the Tranco list, and the scripts and notebooks of this test. To check the protocol:
`cd independent_test/protocol && head -1 FREEZE_V3.sha256 | sha256sum -c`.

**Correction (2026-12-25).** The protocol says that the code test used the first 64 domains of the set. It used 128:
those 64, and a random sample of 64 others to test the time measurements. The frozen file keeps the original text,
and no result changes.

**The domain names and the per-domain predictions are not included.** The DGA domains come from DGArchive,
directly and through the release of Lee et al. used in the paper. This folder holds only aggregate results,
so they cannot be recomputed from this repository. The 34 groups, with their WL/NW type, source, and
number of domains, are listed in `data/independent_test_family_taxonomy.csv`.

| File | Content |
|---|---|
| `results/test_v3_summary.md` | F1, precision, recall, FPR, WL, NW and macro recall, and time per domain of every system; P1 to P7; recall at fixed FPR |
| `results/test_v3_system_metrics.csv` | counts and metrics per system, router seed, and family group |
| `results/test_v3_recall_per_group.csv` | recall of every system on each of the 34 groups |
| `results/test_v3_macro_recall.csv` | macro recall over all, WL, and NW groups |
| `results/test_v3_preregistered_comparisons.csv` | the seven comparisons P1 to P7, with paired bootstrap intervals |
| `results/test_v3_all_pairs.csv` | paired F1 intervals for all 91 pairs of the 14 systems (the 13 systems and the WL detector) |
| `results/test_v3_fixed_fpr.csv` | recall and reached FPR at targets of 0.1% and 1%, with thresholds set on the development set |
| `results/test_v3_latency_summary.csv`, `.md` | end-to-end time per domain on a T4 GPU, batches of 1, 16, and 128 domains, five repeats |
| `results/test_v3_disagreement.csv` | doubtful domains on which ModernBERT and DomURLs_BERT disagree, and how many each system got right |
| `results/exploratory/doubtful_random_control.csv`, `.md` | random control that keeps the Logit step and chooses the expert of each doubtful domain at random |
| `results/exploratory/c6_vs_domurls.md` | C6 against DomURLs_BERT alone, with the FPR interval |
| `results/exploratory/groups_c6_vs_domurls.md` | recall of C6 and DomURLs_BERT per group, and where C6 loses domains |

Names in the files: `WL_ModernBERT_15` is the WL detector of our earlier journal paper, run alone.
Names that contain `_random_control` are random controls, with `_s<seed>` where a file has one row per seed;
P7 uses those of C6 and C7. The other names follow the paper (C1 to C10).
Bootstrap intervals use 1,000 replicates with seed 7 and resample family groups and benign names.
C4 and C5 use the mean of their five routers.
