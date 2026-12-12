# Groups where C6 detects fewer DGA domains than DomURLs-BERT alone (test v3, EXPLORATORY, not preregistered)

Saved predictions of the single run. Descriptive recall per group, no intervals, no correction for 34 groups.
All 34 groups stay in every reported result; this file is error analysis only.
Net DGA = domains C6 finds and DomURLs-BERT misses, minus the reverse. Lost on a route (net) = domains DomURLs-BERT finds and C6 misses on that C6 route, minus the reverse.
On the DomURLs-BERT route C6 uses DomURLs-BERT itself, so nothing differs there.

- Groups with C6 recall below DomURLs-BERT: 15 of 34. Above: 12. Equal: 7.
- Net DGA over all groups: -1974 (Logit route -1327, ModernBERT route -647).

## C6 below DomURLs-BERT

| Group | Type | n | C6 recall | DomURLs-BERT recall | C6 - DomURLs | net DGA (C6 - DomURLs) | share of group routed Logit / ModernBERT / DomURLs-BERT | lost on Logit route (net) | lost on ModernBERT route (net) | Logit recall | ModernBERT recall |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| kingminer | NW | 2000 | 0.509 | 0.791 | -0.282 | -563 | 0.18 / 0.38 / 0.44 | -15 | +578 | 0.996 | 0.038 |
| grandoreiro | NW | 2000 | 0.679 | 0.952 | -0.272 | -545 | 0.37 / 0.04 / 0.59 | +539 | +6 | 0.349 | 0.726 |
| g01_recjs | WL | 2000 | 0.384 | 0.616 | -0.232 | -465 | 0.56 / 0.42 / 0.02 | +564 | -99 | 0.095 | 0.639 |
| carnavalheist | NW | 2000 | 0.666 | 0.885 | -0.219 | -439 | 0.39 / 0.01 / 0.60 | +431 | +8 | 0.309 | 0.462 |
| prometei | NW | 2000 | 0.740 | 0.874 | -0.134 | -267 | 0.04 / 0.27 / 0.70 | +0 | +267 | 0.819 | 0.407 |
| allasenha | NW | 2000 | 0.905 | 0.999 | -0.094 | -187 | 0.03 / 0.07 / 0.90 | +51 | +136 | 0.175 | 0.011 |
| darkwatchman | NW | 2000 | 0.464 | 0.484 | -0.020 | -41 | 0.05 / 0.04 / 0.91 | -2 | +43 | 0.627 | 0.000 |
| mekotio | NW | 2000 | 0.983 | 0.998 | -0.015 | -31 | 0.53 / 0.02 / 0.45 | +30 | +1 | 0.901 | 0.977 |
| abcbot | NW | 648 | 0.907 | 0.931 | -0.023 | -15 | 0.46 / 0.06 / 0.48 | +2 | +13 | 0.693 | 0.623 |
| copperstealer | NW | 2000 | 0.996 | 1.000 | -0.004 | -8 | 0.92 / 0.01 / 0.07 | +0 | +8 | 0.991 | 0.418 |
| ghostweaver | NW | 2000 | 0.996 | 1.000 | -0.004 | -8 | 0.94 / 0.01 / 0.05 | +0 | +8 | 0.999 | 0.670 |
| n3cr0m0rph | NW | 2000 | 0.993 | 0.996 | -0.003 | -6 | 0.84 / 0.04 / 0.12 | +3 | +3 | 0.970 | 0.988 |
| alien_errorfather | NW | 2000 | 0.999 | 1.000 | -0.001 | -2 | 0.94 / 0.01 / 0.06 | +0 | +2 | 0.996 | 0.947 |
| mintsloader | NW | 2000 | 1.000 | 1.000 | -0.000 | -1 | 0.87 / 0.05 / 0.08 | +0 | +1 | 0.996 | 1.000 |
| coper | NW | 2000 | 1.000 | 1.000 | -0.000 | -1 | 0.99 / 0.00 / 0.01 | +1 | +0 | 0.998 | 0.993 |

## C6 above or equal to DomURLs-BERT

| Group | Type | n | C6 recall | DomURLs-BERT recall | C6 - DomURLs | net DGA (C6 - DomURLs) | share of group routed Logit / ModernBERT / DomURLs-BERT | lost on Logit route (net) | lost on ModernBERT route (net) | Logit recall | ModernBERT recall |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| metastealer_wl | WL | 2000 | 0.300 | 0.100 | +0.200 | +401 | 0.17 / 0.83 / 0.00 | -120 | -281 | 0.417 | 0.253 |
| orchard | NW | 2000 | 0.583 | 0.539 | +0.043 | +87 | 0.18 / 0.04 / 0.78 | -91 | +4 | 0.795 | 0.417 |
| gazavat | NW | 2000 | 0.163 | 0.145 | +0.018 | +35 | 0.08 / 0.15 / 0.77 | -42 | +7 | 0.611 | 0.049 |
| tinyfluff | NW | 2000 | 0.123 | 0.114 | +0.009 | +19 | 0.06 / 0.02 / 0.91 | -9 | -10 | 0.571 | 0.195 |
| m0yv | NW | 2000 | 0.959 | 0.950 | +0.009 | +19 | 0.69 / 0.10 / 0.21 | -3 | -16 | 0.978 | 0.969 |
| darkshell | NW | 898 | 0.433 | 0.421 | +0.012 | +11 | 0.08 / 0.01 / 0.91 | -13 | +2 | 0.830 | 0.030 |
| chaes | WL | 261 | 0.046 | 0.004 | +0.042 | +11 | 0.85 / 0.14 / 0.01 | +1 | -12 | 0.046 | 0.161 |
| pseudomanuscrypt | NW | 2000 | 0.973 | 0.968 | +0.005 | +10 | 0.53 / 0.11 / 0.36 | +1 | -11 | 0.939 | 0.973 |
| flubot | NW | 2000 | 0.998 | 0.995 | +0.003 | +6 | 0.91 / 0.03 / 0.06 | -2 | -4 | 0.998 | 0.997 |
| lechiket | NW | 300 | 0.963 | 0.953 | +0.010 | +3 | 0.42 / 0.08 / 0.51 | +1 | -4 | 0.930 | 0.960 |
| zeroaccess | NW | 1460 | 0.529 | 0.527 | +0.001 | +2 | 0.06 / 0.06 / 0.88 | +0 | -2 | 0.545 | 0.655 |
| flashback | NW | 2000 | 0.999 | 0.999 | +0.000 | +1 | 0.95 / 0.02 / 0.03 | +0 | -1 | 0.999 | 0.999 |
| amadey | NW | 336 | 0.012 | 0.012 | +0.000 | +0 | 0.00 / 0.00 / 1.00 | +0 | +0 | 0.881 | 0.000 |
| metastealer_nw | NW | 2000 | 0.999 | 0.999 | +0.000 | +0 | 0.92 / 0.02 / 0.06 | +0 | +0 | 0.999 | 0.996 |
| phorpiex | NW | 1048 | 0.978 | 0.978 | +0.000 | +0 | 0.75 / 0.05 / 0.20 | +0 | +0 | 0.974 | 0.687 |
| coffeeloader | NW | 487 | 0.000 | 0.000 | +0.000 | +0 | 0.29 / 0.00 / 0.71 | +0 | +0 | 0.000 | 0.000 |
| gspy | NW | 245 | 1.000 | 1.000 | +0.000 | +0 | 0.98 / 0.00 / 0.02 | +0 | +0 | 0.992 | 0.976 |
| ftcode | NW | 2000 | 0.998 | 0.998 | +0.000 | +0 | 0.68 / 0.01 / 0.31 | +0 | +0 | 0.999 | 1.000 |
| vo1d | NW | 2000 | 1.000 | 1.000 | +0.000 | +0 | 0.90 / 0.02 / 0.08 | +0 | +0 | 0.999 | 1.000 |
