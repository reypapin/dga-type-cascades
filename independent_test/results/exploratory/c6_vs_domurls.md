# C6 vs DomURLs-BERT alone on test v3 (EXPLORATORY, not preregistered)

Saved predictions of the single run. Bootstrap: 1000 replicates, seed 7, as in the frozen analysis.

- F1: C6 0.8466, DomURLs-BERT 0.8669 (preregistered P6: C6 - DomURLs = -0.0203 [-0.0467, +0.0029], not clear).
- FPR: C6 0.0343, DomURLs-BERT 0.0393; C6 - DomURLs = -0.0050 [-0.0063, -0.0037], clear: True.
- Recall: C6 0.7567, DomURLs-BERT 0.7921 (difference -0.0355).
- Macro recall, 34 groups: C6 - DomURLs = -0.0280 [-0.0599, +0.0025], clear: False.

## Where the two differ, by C6 route

| C6 route | domains | DGA: C6 right, DomURLs wrong | DGA: DomURLs right, C6 wrong | benign: C6 right, DomURLs wrong | benign: DomURLs right, C6 wrong |
|---|---:|---:|---:|---:|---:|
| DomURLs-BERT (no cue) | 25,262 | 0 | 0 | 0 | 0 |
| Logit (confident) | 63,757 | 325 | 1,652 | 256 | 44 |
| ModernBERT (word cue) | 16,664 | 631 | 1,278 | 449 | 413 |

## Groups with the largest recall gap (C6 - DomURLs-BERT)

- kingminer (n=2000): C6 0.509, DomURLs 0.791, diff -0.282
- grandoreiro (n=2000): C6 0.679, DomURLs 0.952, diff -0.272
- g01_recjs (n=2000): C6 0.384, DomURLs 0.616, diff -0.232
- carnavalheist (n=2000): C6 0.666, DomURLs 0.885, diff -0.219
- prometei (n=2000): C6 0.740, DomURLs 0.874, diff -0.134
- allasenha (n=2000): C6 0.905, DomURLs 0.999, diff -0.094
- metastealer_wl (n=2000): C6 0.300, DomURLs 0.100, diff +0.200
- orchard (n=2000): C6 0.583, DomURLs 0.539, diff +0.043
- chaes (n=261): C6 0.046, DomURLs 0.004, diff +0.042
- gazavat (n=2000): C6 0.163, DomURLs 0.145, diff +0.018
