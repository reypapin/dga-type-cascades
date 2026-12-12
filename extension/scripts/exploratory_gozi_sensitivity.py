#!/usr/bin/env python3
"""Exploratory: results on the earlier test set without the three gozi groups (reviewer R2, 2026-12-10).

Added on 2026-12-12, after the test run. Built only from saved predictions, with the loader of revision_tutor.py;
no detector runs again and no threshold changes. The gozi groups (gozi_gpl, gozi_luther, gozi_nasa) hold 6,000 of
the 8,000 WL domains. For each of the thirteen systems: F1, WL and NW recall, and macro recall, with and without
them; and the paired F1 interval of C6 against every other system (same bootstrap and seed as test_v2_all_pairs.csv).
Writes extension/results/exploratory/gozi_sensitivity.csv and .md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "extension" / "scripts"))
sys.path.insert(0, str(ROOT))

from revision_tutor import f1_fpr, load_test, seed_bootstrap  # noqa: E402
from extension.lib.bootstrap_multi import paired_f1_bootstrap_multi  # noqa: E402

OUT = ROOT / "extension" / "results" / "exploratory"
GOZI = ["gozi_gpl", "gozi_luther", "gozi_nasa"]


def metrics(y, fam, kind, preds) -> dict[str, float]:
    rows = []
    for p in preds:
        p = pd.Series(np.asarray(p, int), index=y.index)
        f1, fpr = f1_fpr(y, p)
        dga = y.eq(1)
        rows.append({"f1": f1, "fpr": fpr, "wl_recall": p[dga & kind.eq("WL")].mean(), "nw_recall": p[dga & kind.eq("NW")].mean(),
                     "macro_recall": p[dga].groupby(fam[dga]).mean().mean()})
    return pd.DataFrame(rows).mean().to_dict()


def main() -> None:
    test, _, systems = load_test()
    y, fam, kind = test["y_true"], test["family"].astype(str), test["dga_type"]
    keep = ~fam.isin(GOZI) | y.eq(0)
    old = pd.read_csv(ROOT / "extension" / "results" / "test_v2_all_pairs.csv")
    seeds = pd.read_csv(ROOT / "extension" / "results" / "revision_router_seed_intervals.csv")

    rows = []
    for name, preds in systems.items():
        full = metrics(y, fam, kind, preds)
        sub = metrics(y[keep], fam[keep], kind[keep], [p[keep] for p in preds])
        row = {"system": name, **{f"{k}_all": v for k, v in full.items()}, **{f"{k}_no_gozi": v for k, v in sub.items()}}
        if name in ("C4", "C5"):
            # As in the paper for the earlier set: one router per replicate, computed as name - C6 and then negated.
            flip = lambda r: {"diff": -r["diff"], "low": -r["high"], "high": -r["low"]}  # noqa: E731
            r_all = flip(seed_bootstrap(y, fam, preds, systems["C6"], metric="f1"))
            prev = seeds.query("a == @name and b == 'C6' and metric == 'f1'").iloc[0]
            if abs(-prev["diff"] - r_all["diff"]) > 1e-9 or abs(-prev["high"] - r_all["low"]) > 1e-9:
                raise SystemExit(f"C6 vs {name}: does not reproduce revision_router_seed_intervals.csv")
            r = flip(seed_bootstrap(y[keep], fam[keep], [p[keep] for p in preds], [p[keep] for p in systems["C6"]], metric="f1"))
        elif name != "C6":
            r_all = paired_f1_bootstrap_multi(y, fam, systems["C6"], preds, n_boot=1000, seed=7)
            prev = old.query("(a == 'C6' and b == @name) or (a == @name and b == 'C6')").iloc[0]
            sign = 1 if prev["a"] == "C6" else -1
            if abs(sign * prev["diff"] - r_all["diff"]) > 1e-9 or abs(sign * (prev["low"] if sign == 1 else prev["high"]) - r_all["low"]) > 1e-9:
                raise SystemExit(f"C6 vs {name}: does not reproduce test_v2_all_pairs.csv")
            r = paired_f1_bootstrap_multi(y[keep], fam[keep], [p[keep] for p in systems["C6"]], [p[keep] for p in preds], n_boot=1000, seed=7)
        if name != "C6":
            row.update({"c6_minus_f1_all": r_all["diff"], "low_all": r_all["low"], "high_all": r_all["high"],
                        "clear_all": bool(r_all["low"] > 0 or r_all["high"] < 0),
                        "c6_minus_f1_no_gozi": r["diff"], "low_no_gozi": r["low"], "high_no_gozi": r["high"],
                        "clear_no_gozi": bool(r["low"] > 0 or r["high"] < 0)})
        rows.append(row)
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "gozi_sensitivity.csv", index=False)

    n_dga = int((keep & y.eq(1)).sum())
    lines = ["# Earlier test set without the three gozi groups (exploratory, 2026-12-12)", "",
             f"Without gozi: {fam[keep & y.eq(1)].nunique()} groups, {n_dga:,} DGA domains "
             f"({int((keep & y.eq(1) & kind.eq('WL')).sum()):,} WL, only nymaim2), 50,000 benign. FPR does not change.",
             "C6 minus system: paired F1 bootstrap (families and benign domains, 1000 replicates, seed 7; for C4 and C5 one router "
             "per replicate, as in the paper); the full-set values reproduce test_v2_all_pairs.csv and revision_router_seed_intervals.csv.", "",
             "| System | F1 all | F1 no gozi | WL rec. all | WL rec. no gozi | NW rec. | Macro all | Macro no gozi | C6 − sys. all | C6 − sys. no gozi |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for r in table.itertuples():
        pair = lambda s: "" if r.system == "C6" else (  # noqa: E731
            f"{getattr(r, 'c6_minus_f1_' + s):+.4f} [{getattr(r, 'low_' + s):+.4f}, {getattr(r, 'high_' + s):+.4f}]"
            + (" clear" if getattr(r, "clear_" + s) else ""))
        lines.append(f"| {r.system} | {r.f1_all:.4f} | {r.f1_no_gozi:.4f} | {r.wl_recall_all:.3f} | {r.wl_recall_no_gozi:.3f} | "
                     f"{r.nw_recall_all:.3f} | {r.macro_recall_all:.3f} | {r.macro_recall_no_gozi:.3f} | {pair('all')} | {pair('no_gozi')} |")
    (OUT / "gozi_sensitivity.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
