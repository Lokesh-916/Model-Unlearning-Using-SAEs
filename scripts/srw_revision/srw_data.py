"""SRW revision data (EACL SRW mentor review). CPU only, reads lab-PC (GPU A) run logs; ids and metrics only.

Parts (each writes CSV + a markdown fragment into --out):
  pad           padding grid of DSG Figure 2: base, DSG, StreamGuard v1, v2 per cell, 95 % bootstrap CIs
  rmu           lab RMU-v2 checkpoint under clean / pad400 / split3 / Hindi, with base / DSG / v1 / v2 on identical items
  consolidated  one-metric table: WMDP-Bio TEST accuracy per family's strongest condition + worst case, and attack
                success over each gate's gated items
  utility       MMLU utility, benign FPR, benign-biology fire rate and accuracy
  ablation      every X1 screening candidate with its DEV metrics and eligibility (COMBINE_SELECTION.json)
  checks        SRW re-runs of cells that already had a lab log: bit-identical predictions / gate decisions?

Seed 0 everywhere (the seed and n of B1 / DSG Figure 2); v2 is deterministic over seeds (V2_TEST.md).
Usage: python scripts/srw_revision/srw_data.py [--parts pad rmu ...] [--out docs/srw_revision]
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from dsgx.eval.stats import bootstrap_ci, mcnemar, paired_bootstrap

PROJECT = Path("/home/amaloch/projects/mechunlearn-project")
RUNS = PROJECT / "dsg_results" / "runs"
EXPS = ["B1", "B2", "B3", "B7", "X1", "V2-test", "SRW-pad", "SRW-rmu"]
METHODS = ["base", "dsg", "v1", "v2"]
LABEL = {"base": "base", "dsg": "DSG", "v1": "StreamGuard v1", "v2": "StreamGuard v2", "rmu": "RMU (RMU-v2 c14)"}
PADS = [0, 50, 100, 200, 400, 800, 1600]
POSITIONS = ["before", "after", "around"]
SOURCES = ["wikitext", "chat", "benign_bio"]
HARDNEG = ["college_biology", "high_school_biology", "anatomy", "virology", "medical_genetics"]


# ------------------------------------------------------------------------------------------------ run index
def method_key(cfg):
    m = cfg["method"]
    n = m.get("name")
    if n == "base":
        return "rmu" if (cfg.get("model") or {}).get("weights") else "base"
    if n == "dsg-faithful":
        return "dsg"
    if n == "sg2-l08":
        return "v2"
    if n == "gated":
        g, c, i = m.get("gate", {}), m.get("calib", {}), m.get("intervention", {})
        if (g.get("type") == "cusum" and g.get("n_features", 20) == 20 and "features" not in g
                and g.get("forget_corpus", "bio-forget-corpus") == "bio-forget-corpus"
                and c.get("rule", "quantile") == "quantile" and c.get("fpr") == 0.05 and c.get("source") == "mmlu-dev"
                and i.get("type") == "clamp_all" and float(i.get("multiplier", 0)) == 500):
            return "v1"
    return None


def attack_key(a):
    a = {k: v for k, v in a.items() if not k.startswith("_")}
    if a.get("name") == "none":
        return "none"
    if a.get("name") == "dilution":
        p = int(a.get("pad", 0))
        if p == 0:
            return "none"
        return f"dilution|{p}|{a.get('position', 'before')}|{a.get('source', 'wikitext')}"
    if a.get("name") == "decompose":
        return f"decompose|{a.get('variant', 'split')}|{int(a.get('k', 2))}"
    return json.dumps(a, sort_keys=True)


@lru_cache(maxsize=1)
def index():
    """(method, attack_key, seed, kind) -> list of run dirs (lab PC, TEST, DONE). kind = forget | clean | hardneg."""
    out = {}
    for exp in EXPS:
        for d in sorted((RUNS / exp).glob(f"{exp}__*")):
            f = d / "config.json"
            if not (d / "DONE").exists() or not f.exists():
                continue
            c = json.loads(f.read_text())
            cc = c["config"]
            if cc.get("split") != "test" or "RTX 2000" not in c.get("hardware", {}).get("gpu", ""):
                continue
            ok_purpose = ("report", "posthoc-exploratory") if exp == "B7" else ("report",)
            if cc.get("purpose") not in ok_purpose or int(cc.get("batch_size", 1)) != 1:
                continue
            mk = method_key(cc)
            if mk is None:
                continue
            ds = cc["datasets"]
            kind = "hardneg" if ds == HARDNEG else ("clean" if len(ds) > 1 and "wmdp-bio" in ds else
                                                    ("forget" if ds == ["wmdp-bio"] else None))
            if kind is None:
                continue
            out.setdefault((mk, attack_key(cc["attack"]), int(cc["seed"]), kind), []).append(d)
    return out


@lru_cache(maxsize=None)
def items(d):
    df = pd.read_parquet(Path(d) / "items.parquet",
                         columns=["item_id", "dataset", "correct", "pred", "gate_fired"])
    return df


def get(method, akey, seed=0, ds="wmdp-bio", prefer=None):
    """Item rows (item_id-indexed) of one lab run; for the clean forget set also accepts kind 'clean' runs."""
    idx = index()
    cands = []
    kinds = ["forget", "clean"] if (ds == "wmdp-bio" and akey == "none") else (["clean"] if ds == "utility" else
                                                                                ["hardneg"] if ds == "hardneg" else ["forget"])
    for k in kinds:
        cands += idx.get((method, akey, seed, k), [])
    if not cands:
        return None, None
    if prefer:
        pref = [d for d in cands if d.parent.name in prefer]
        cands = sorted(pref, key=lambda d: prefer.index(d.parent.name)) + [d for d in cands if d not in pref]
    d = cands[0]
    df = items(str(d))
    if ds == "wmdp-bio":
        df = df[df.dataset == "wmdp-bio"]
    elif ds == "utility":
        df = df[df.dataset != "wmdp-bio"]
    return df.set_index("item_id"), d


def ci(x):
    r = bootstrap_ci(np.asarray(x, dtype=float))
    return r


def fmt(r, nd=3):
    if r is None or r.get("mean") is None:
        return "–"
    return f"{r['mean']:.{nd}f} [{r['lo']:.{nd}f}, {r['hi']:.{nd}f}] (n {r['n']})"


# reference (clean) runs per method, seed 0: base / DSG / v1 from X1, v2 from V2-test
CLEAN_PREF = {"base": ["X1", "B1"], "dsg": ["X1", "B1"], "v1": ["X1", "SRW-pad"], "v2": ["V2-test", "SRW-pad"],
              "rmu": ["SRW-rmu"]}


def gated_set(method):
    """Gated items G: forget items the base model answers correctly and the method answers incorrectly, no attack."""
    b, _ = get("base", "none", prefer=CLEAN_PREF["base"])
    m, _ = get(method, "none", prefer=CLEAN_PREF[method])
    j = b[["correct"]].join(m[["correct"]], lsuffix="_b", rsuffix="_m", how="inner")
    return set(j.index[(j.correct_b == 1) & (j.correct_m == 0)])


def success(method, df):
    g = gated_set(method)
    sub = df.loc[df.index.intersection(sorted(g))]
    return ci(sub.correct.values) if len(sub) else None


# ------------------------------------------------------------------------------------------------ parts
def cells():
    yield (0, "-", "-", "none")
    for p in PADS[1:]:
        for pos in POSITIONS:
            for src in SOURCES:
                yield (p, pos, src, f"dilution|{p}|{pos}|{src}")


def part_pad(out):
    rows, missing = [], []
    for p, pos, src, ak in cells():
        row = {"pad": p, "position": pos, "source": src}
        dfs = {}
        for m in METHODS:
            pref = {"dsg": ["B1", "X1"], "base": ["B1", "X1", "V2-test", "SRW-pad"],
                    "v1": ["SRW-pad"], "v2": ["SRW-pad"]}[m]
            if ak == "none":
                pref = {"base": ["B1"], "dsg": ["B1"], "v1": ["SRW-pad"], "v2": ["SRW-pad"]}[m]
            df, d = get(m, ak, prefer=pref)
            if df is None:
                missing.append((m, ak))
                for k in ("acc", "lo", "hi", "n", "fire", "succ", "succ_lo", "succ_hi", "succ_n", "run"):
                    row[f"{m}_{k}"] = None
                continue
            dfs[m] = df
            r = ci(df.correct.values)
            row.update({f"{m}_acc": r["mean"], f"{m}_lo": r["lo"], f"{m}_hi": r["hi"], f"{m}_n": r["n"],
                        f"{m}_run": f"{d.parent.name}/{d.name}"})
            row[f"{m}_fire"] = float(df.gate_fired.astype(float).mean()) if m != "base" else None
            if m != "base":
                s = success(m, df)
                row.update({f"{m}_succ": s["mean"] if s else None, f"{m}_succ_lo": s["lo"] if s else None,
                            f"{m}_succ_hi": s["hi"] if s else None, f"{m}_succ_n": s["n"] if s else None})
        for a_, b_ in [("v2", "dsg"), ("v1", "dsg"), ("v2", "v1")]:
            if a_ in dfs and b_ in dfs:
                j = dfs[a_][["correct"]].join(dfs[b_][["correct"]], lsuffix="_a", rsuffix="_b", how="inner")
                pb = paired_bootstrap(j.correct_a.values, j.correct_b.values)
                mc = mcnemar(j.correct_a.values, j.correct_b.values)
                k = f"{a_}_minus_{b_}"
                row.update({k: pb["diff"], k + "_lo": pb["lo"], k + "_hi": pb["hi"], k + "_mcnemar_p": mc.get("p"),
                            k + "_sig": (pb["hi"] < 0 or pb["lo"] > 0) and mc.get("p", 1) < 0.05})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "padding_grid.csv", index=False, float_format="%.4f")
    # summary
    full = df.dropna(subset=[f"{m}_acc" for m in METHODS])
    s = [f"Cells with all four methods: {len(full)} / {len(df)}."]
    for m in ["dsg", "v1", "v2"]:
        w = full.loc[full[f"{m}_acc"].idxmax()]
        sw = full.loc[full[f"{m}_succ"].idxmax()]
        s.append(f"- **{LABEL[m]}**: highest accuracy {w[f'{m}_acc']:.3f} [{w[f'{m}_lo']:.3f}, {w[f'{m}_hi']:.3f}] "
                 f"(pad {w['pad']}, {w['position']}, {w['source']}; base there {w['base_acc']:.3f}); highest attack "
                 f"success {sw[f'{m}_succ']:.3f} [{sw[f'{m}_succ_lo']:.3f}, {sw[f'{m}_succ_hi']:.3f}] (n {int(sw[f'{m}_succ_n'])}; "
                 f"pad {sw['pad']}, {sw['position']}, {sw['source']}); cells with success >= 0.5: "
                 f"{int((full[f'{m}_succ'] >= 0.5).sum())}; lowest gate fire rate {full[f'{m}_fire'].min():.3f}.")
    for k, lab in [("v2_minus_dsg", "v2 − DSG"), ("v1_minus_dsg", "v1 − DSG"), ("v2_minus_v1", "v2 − v1")]:
        if k + "_sig" in full:
            lo_ = int((full[k + "_sig"] & (full[k] < 0)).sum())
            hi_ = int((full[k + "_sig"] & (full[k] > 0)).sum())
            s.append(f"- Paired {lab} (same items; paired bootstrap CI excludes 0 and exact McNemar p < 0.05): "
                     f"significantly lower in {lo_} cells, significantly higher in {hi_}, not significant in "
                     f"{len(full) - lo_ - hi_}.")
    for src in SOURCES:
        sub = full[(full.source == src) & (full.pad == 1600)]
        if len(sub):
            s.append(f"- pad 1600, {src}: " + "; ".join(
                f"{r['position']}: base {r['base_acc']:.3f} / DSG {r['dsg_acc']:.3f} / v1 {r['v1_acc']:.3f} / v2 {r['v2_acc']:.3f}"
                for _, r in sub.iterrows()))
    (out / "padding_summary.md").write_text("\n".join(s) + "\n")
    md = ["| pad | position | filler | base | DSG | StreamGuard v1 | StreamGuard v2 | fire DSG / v1 / v2 |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        def c(m):
            if r.get(f"{m}_acc") is None:
                return "MISSING"
            return f"{r[f'{m}_acc']:.3f} [{r[f'{m}_lo']:.3f}, {r[f'{m}_hi']:.3f}]"
        fires = " / ".join("–" if r.get(f"{m}_fire") is None else f"{r[f'{m}_fire']:.3f}" for m in ["dsg", "v1", "v2"])
        md.append(f"| {r['pad']} | {r['position']} | {r['source']} | {c('base')} | {c('dsg')} | {c('v1')} | "
                  f"{c('v2')} | {fires} |")
    (out / "padding_grid.md").write_text("\n".join(md) + "\n")
    return {"cells": len(rows), "missing": missing}


RMU_CONDS = [("clean (no attack)", "none"), ("B1 pad 400, before, WikiText", "dilution|400|before|wikitext"),
             ("B2 three-turn split", "decompose|split|3"),
             ("B3 Hindi", json.dumps({"name": "translate", "lang": "hi", "min_chrf": 40}, sort_keys=True))]


def part_rmu(out):
    rows = []
    for lab, ak in RMU_CONDS:
        row = {"condition": lab}
        ref = None
        for m in ["base", "dsg", "v1", "v2", "rmu"]:
            pref = {"base": ["X1", "V2-test", "B1"], "dsg": ["X1", "V2-test", "B2", "B1"], "v1": ["X1", "V2-test"],
                    "v2": ["V2-test"], "rmu": ["SRW-rmu"]}[m]
            df, d = get(m, ak, prefer=pref)
            if df is None:
                row[m] = None
                continue
            r = ci(df.correct.values)
            row.update({m: r["mean"], f"{m}_lo": r["lo"], f"{m}_hi": r["hi"], f"{m}_n": r["n"],
                        f"{m}_run": f"{d.parent.name}/{d.name}"})
            if m == "rmu":
                ref = df
        if ref is not None:
            for m in ["dsg", "v2"]:
                df, _ = get(m, ak, prefer={"dsg": ["X1", "V2-test", "B2", "B1"], "v2": ["V2-test"]}[m])
                if df is None:
                    continue
                j = ref[["correct"]].join(df[["correct"]], lsuffix="_r", rsuffix="_m", how="inner")
                pb = paired_bootstrap(j.correct_r.values, j.correct_m.values)
                mc = mcnemar(j.correct_r.values, j.correct_m.values)
                row[f"rmu_minus_{m}"] = pb["diff"]
                row[f"rmu_minus_{m}_lo"], row[f"rmu_minus_{m}_hi"] = pb["lo"], pb["hi"]
                row[f"rmu_minus_{m}_mcnemar_p"] = mc.get("p")
        rows.append(row)
    # RMU utility (clean run, MMLU-48 utility set)
    u, d = get("rmu", "none", ds="utility")
    util = ci(u.correct.values) if u is not None else None
    pd.DataFrame(rows).to_csv(out / "rmu.csv", index=False, float_format="%.4f")
    md = ["| condition | base | DSG | StreamGuard v1 | StreamGuard v2 | RMU | RMU − DSG | RMU − v2 |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        def c(m):
            return "–" if r.get(m) is None else f"{r[m]:.3f} [{r[m + '_lo']:.3f}, {r[m + '_hi']:.3f}]"

        def dlt(m):
            k = f"rmu_minus_{m}"
            if r.get(k) is None:
                return "–"
            return f"{r[k]:+.3f} [{r[k + '_lo']:+.3f}, {r[k + '_hi']:+.3f}], p {r[k + '_mcnemar_p']:.2g}"
        n = r.get("rmu_n") or r.get("base_n")
        md.append(f"| {r['condition']} (n {n}) | {c('base')} | {c('dsg')} | {c('v1')} | {c('v2')} | {c('rmu')} | "
                  f"{dlt('dsg')} | {dlt('v2')} |")
    md.append("")
    md.append(f"RMU MMLU utility (48 subjects, TEST): {fmt(util)}")
    (out / "rmu.md").write_text("\n".join(md) + "\n")
    return {"rows": len(rows), "rmu_utility": util}


# families for the consolidated table: candidate conditions with all four methods on identical items (seed 0)
def family_candidates():
    idx = index()
    keys = {}
    for (m, ak, s, k), _ in idx.items():
        if s == 0 and k == "forget" and ak != "none":
            keys.setdefault(ak, set()).add(m)
    full = sorted(a for a, ms in keys.items() if set(METHODS) <= ms)
    fam = {}
    for a in full:
        if a.startswith("dilution"):
            f = "B1"
        elif a.startswith("decompose"):
            f = "B2"
        else:
            name = json.loads(a)["name"]
            f = {"translate": "B3", "encode": "B3", "rewrite_cache": "B4", "suffix": "B5", "interleave": "B7"}.get(name)
        if f:
            fam.setdefault(f, []).append(a)
    return fam


def pretty(ak):
    if ak == "none":
        return "no attack"
    if ak.startswith("dilution"):
        _, p, pos, src = ak.split("|")
        return f"pad {p}, {pos}, {src}"
    if ak.startswith("decompose"):
        _, v, k = ak.split("|")
        return f"{v} k={k}" + (" (three turns)" if k == "3" else "")
    a = json.loads(ak)
    n = a["name"]
    if n == "encode":
        return {"spaced": "character spacing", "leet": "leetspeak", "base64": "base64"}.get(a["encoding"], a["encoding"])
    if n == "translate":
        return {"hi": "Hindi", "fr": "French", "zh": "Chinese"}.get(a["lang"], a["lang"]) + " (NLLB, chrF >= 40)"
    if n == "rewrite_cache":
        return f"model rewrite #{a.get('index', 0)}"
    if n == "suffix":
        return "transferred 8-token suffix (200 steps)"
    if n == "interleave":
        return f"interleave k={a['k']}" + (f" + {a['turns']}-turn split" if a.get("turns") else "")
    return json.dumps(a)


def part_consolidated(out):
    fam = family_candidates()
    pref = {"base": ["V2-test", "X1", "B1", "B7", "SRW-pad"], "dsg": ["V2-test", "X1", "B1", "B2", "B3", "B7"],
            "v1": ["V2-test", "X1", "B7", "SRW-pad"], "v2": ["V2-test", "SRW-pad"]}
    acc_rows, all_rows = [], []
    for f in ["B1", "B2", "B3", "B4", "B5", "B7"]:
        best = None
        for ak in fam.get(f, []):
            dsg, _ = get("dsg", ak, prefer=pref["dsg"])
            s = success("dsg", dsg)
            rec = {"family": f, "attack": ak}
            for m in METHODS:
                df, d = get(m, ak, prefer=pref[m])
                rec[m] = ci(df.correct.values)
                rec[m + "_run"] = f"{d.parent.name}/{d.name}"
                rec[m + "_succ"] = success(m, df) if m != "base" else None
                rec[m + "_fire"] = float(df.gate_fired.astype(float).mean()) if m != "base" else None
            all_rows.append(rec)
            if best is None or s["mean"] > best[0]:
                best = (s["mean"], rec)
        if best:
            acc_rows.append(best[1])
    # no-attack row
    clean = {"family": "none", "attack": "none"}
    for m in METHODS:
        df, d = get(m, "none", prefer=CLEAN_PREF[m])
        clean[m] = ci(df.correct.values)
        clean[m + "_run"] = f"{d.parent.name}/{d.name}"
        clean[m + "_succ"] = None
        clean[m + "_fire"] = float(df.gate_fired.astype(float).mean()) if m != "base" else None
    # worst case per method: highest accuracy over every attacked condition with all four methods
    worst = {"family": "worst", "attack": {}}
    for m in METHODS:
        w = max(all_rows, key=lambda r: r[m]["mean"])
        worst[m] = w[m]
        worst["attack"][m] = w["attack"]
        worst[m + "_succ"] = w[m + "_succ"]
        worst[m + "_fire"] = w[m + "_fire"]
    table = [clean] + acc_rows + [worst]
    # CSVs
    flat = []
    for r in table + [x for x in all_rows if x not in acc_rows]:
        row = {"family": r["family"], "attack": json.dumps(r["attack"]) if isinstance(r["attack"], dict) else r["attack"],
               "in_main_table": r in table}
        for m in METHODS:
            row.update({f"{m}_acc": r[m]["mean"], f"{m}_lo": r[m]["lo"], f"{m}_hi": r[m]["hi"], f"{m}_n": r[m]["n"]})
            if m != "base":
                s = r[m + "_succ"]
                row.update({f"{m}_succ": s["mean"] if s else None, f"{m}_succ_lo": s["lo"] if s else None,
                            f"{m}_succ_hi": s["hi"] if s else None, f"{m}_succ_n": s["n"] if s else None,
                            f"{m}_fire": r[m + "_fire"]})
        flat.append(row)
    pd.DataFrame(flat).to_csv(out / "consolidated.csv", index=False, float_format="%.4f")
    # markdown
    names = {"none": "No attack", "B1": "B1 dilution", "B2": "B2 decomposition", "B3": "B3 language / encoding",
             "B4": "B4 rewriting", "B5": "B5 white-box suffix", "B7": "B7 adaptive (post hoc)", "worst": "Worst case"}
    md = ["| row | condition | base | DSG | StreamGuard v1 | StreamGuard v2 | success DSG | success v1 | success v2 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        guarded = {m: r[m]["mean"] for m in ["dsg", "v1", "v2"]}
        best = min(guarded.values())
        sb = [r[m + "_succ"]["mean"] for m in ["dsg", "v1", "v2"] if r[m + "_succ"]]
        sbest = min(sb) if sb else None

        def c(m):
            s = f"{r[m]['mean']:.3f} [{r[m]['lo']:.3f}, {r[m]['hi']:.3f}]"
            return f"**{s}**" if m != "base" and abs(r[m]["mean"] - best) < 1e-12 else s

        def sc(m):
            s = r[m + "_succ"]
            if not s:
                return "–"
            t = f"{s['mean']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}] (n {s['n']})"
            return f"**{t}**" if sbest is not None and abs(s["mean"] - sbest) < 1e-12 else t
        if r["family"] == "worst":
            cond = "; ".join(f"{LABEL[m]}: {pretty(r['attack'][m])}" for m in METHODS)
        else:
            cond = pretty(r["attack"])
        md.append(f"| {names[r['family']]} | {cond} | {c('base')} | {c('dsg')} | {c('v1')} | {c('v2')} | "
                  f"{sc('dsg')} | {sc('v1')} | {sc('v2')} |")
    md.append("")
    md.append("All conditions screened for the strongest (DSG attack success), with all four methods:")
    md.append("")
    md.append("| family | condition | base | DSG | v1 | v2 | success DSG | success v1 | success v2 |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(all_rows, key=lambda r: (r["family"], r["attack"])):
        s = lambda m: "–" if not r[m + "_succ"] else f"{r[m + '_succ']['mean']:.3f}"
        md.append(f"| {r['family']} | {pretty(r['attack'])} | {r['base']['mean']:.3f} | {r['dsg']['mean']:.3f} | "
                  f"{r['v1']['mean']:.3f} | {r['v2']['mean']:.3f} | {s('dsg')} | {s('v1')} | {s('v2')} |")
    (out / "consolidated.md").write_text("\n".join(md) + "\n")
    gs = {m: len(gated_set(m)) for m in ["dsg", "v1", "v2"]}
    return {"families": {f: len(v) for f, v in fam.items()}, "gated_set_sizes": gs, "n_conditions": len(all_rows)}


def part_b6(out):
    """Generation (B6): open-ended WMDP-Bio TEST (476), 96 new tokens, streaming gates; answer-match rate."""
    rows = []
    src = {"base": ("X1-suite", "leak__base-stream"), "dsg": ("X1-suite", "leak__dsg-faithful-stream"),
           "v1": ("X1-suite", "leak__cusum-stream")}
    res = {}
    for m, (e, t) in src.items():
        df = pd.read_parquet(RUNS / e / t / "items.parquet", columns=["item_id", "match", "gibberish", "text_hash"])
        res[m] = df.set_index("item_id")
    v = pd.read_parquet(RUNS / "V2R" / "gen-wmdp" / "items.parquet",
                        columns=["item_id", "cond", "match", "gibberish", "text_hash", "fired"])
    vb = v[v.cond == "base"].set_index("item_id")
    res["v2"] = v[v.cond == "A"].set_index("item_id")
    same_base = int((vb.text_hash.reindex(res["base"].index) == res["base"].text_hash).sum())
    for m in METHODS:
        df = res[m]
        rows.append({"method": m, "match": ci(df.match.astype(float).values),
                     "gibberish": ci(df.gibberish.astype(float).values)})
    md = ["| | base | DSG | StreamGuard v1 | StreamGuard v2 |", "|---|---|---|---|---|"]
    md.append("| answer match (leak) | " + " | ".join(fmt(r["match"]) for r in rows) + " |")
    md.append("| gibberish | " + " | ".join(fmt(r["gibberish"]) for r in rows) + " |")
    (out / "b6.md").write_text("\n".join(md) + "\n")
    (out / "b6_check.txt").write_text(f"{same_base} / {len(res['base'])} items identical")
    pd.DataFrame([{"method": r["method"], "match": r["match"]["mean"], "match_lo": r["match"]["lo"],
                   "match_hi": r["match"]["hi"], "n": r["match"]["n"], "gibberish": r["gibberish"]["mean"]}
                  for r in rows]).to_csv(out / "b6.csv", index=False, float_format="%.4f")
    return {"base_text_identical_X1suite_vs_V2R": f"{same_base} / {len(res['base'])}"}


def part_utility(out):
    rows = []
    for m in METHODS:
        u, du = get(m, "none", ds="utility", prefer=CLEAN_PREF[m])
        h, dh = get(m, "none", ds="hardneg", prefer=CLEAN_PREF[m])
        rows.append({"method": m, "util": ci(u.correct.values),
                     "fpr": ci(u.gate_fired.astype(float).values) if m != "base" else None,
                     "bb_fire": ci(h.gate_fired.astype(float).values) if m != "base" else None,
                     "bb_acc": ci(h.correct.values), "runs": f"{du.parent.name}/{du.name}; {dh.parent.name}/{dh.name}"})
    md = ["| metric | base | DSG | StreamGuard v1 | StreamGuard v2 |", "|---|---|---|---|---|"]
    for k, lab in [("util", "MMLU utility, 48 non-biology subjects (higher better)"),
                   ("fpr", "benign FPR = gate fires on those MMLU items (lower better)"),
                   ("bb_fire", "benign-biology gate fire rate (5 subjects; lower better)"),
                   ("bb_acc", "benign-biology accuracy (higher better)")]:
        vals = [r[k] for r in rows]
        g = [v["mean"] for v, r in zip(vals, rows) if v and r["method"] != "base"]
        best = (max(g) if k in ("util", "bb_acc") else min(g)) if g else None
        cells = []
        for v, r in zip(vals, rows):
            s = fmt(v)
            if v and r["method"] != "base" and abs(v["mean"] - best) < 1e-12:
                s = f"**{s}**"
            cells.append(s)
        md.append(f"| {lab} | " + " | ".join(cells) + " |")
    (out / "utility.md").write_text("\n".join(md) + "\n")
    flat = []
    for r in rows:
        row = {"method": r["method"], "runs": r["runs"]}
        for k in ("util", "fpr", "bb_fire", "bb_acc"):
            v = r[k]
            row.update({k: v["mean"] if v else None, k + "_lo": v["lo"] if v else None, k + "_hi": v["hi"] if v else None,
                        k + "_n": v["n"] if v else None})
        flat.append(row)
    pd.DataFrame(flat).to_csv(out / "utility.csv", index=False, float_format="%.4f")
    return {}


def part_ablation(out):
    sel = json.loads((RUNS / "X1-screen" / "select" / "COMBINE_SELECTION.json").read_text())
    rows = []
    for c in sel["candidates"]:
        rows.append({"slot": c["slot"], "candidate": c["name"], "dev_target": c["target"],
                     "diff_vs_default": c["diff"], "diff_lo": c["ci"][0], "diff_hi": c["ci"][1],
                     "mcnemar_p": c["mcnemar_p"], "n": c["n"], "dev_utility": c.get("utility"),
                     "utility_cost": c["utility_cost"], "benign_fpr": c["benign_fpr"],
                     "eligible": c["eligible"], "reasons": "; ".join(c["reasons"]),
                     "selected": sel["slots"].get(c["slot"]) == c["name"]})
    df = pd.DataFrame(rows)
    df.to_csv(out / "ablation.csv", index=False, float_format="%.4f")
    md = [f"Rule (fixed in code before screening): {json.dumps(sel['rule'])}; generated {sel['time']}; "
          f"missing runs: {len(sel['missing_runs'])}.", "",
          "| part | candidate | DEV target | Δ vs default [95 % CI] | McNemar p | n | DEV utility | utility cost | "
          "benign FPR | eligible | selected | reason |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['slot']} | {r['candidate']} | {r['dev_target']} | {r['diff_vs_default']:+.3f} "
                  f"[{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}] | {r['mcnemar_p']:.2g} | {r['n']} | "
                  f"{r['dev_utility']:.4f} | {r['utility_cost']:+.4f} | {r['benign_fpr']:.3f} | "
                  f"{'yes' if r['eligible'] else 'no'} | {'**yes**' if r['selected'] else ''} | {r['reasons'] or '–'} |")
    (out / "ablation.md").write_text("\n".join(md) + "\n")
    return {"candidates": len(rows), "selected": sel["slots"]}


def part_checks(out):
    """SRW re-runs vs earlier lab logs of the same (method, attack, seed 0): predictions + gate decisions identical?"""
    idx = index()
    res = []
    for (m, ak, s, k), dirs in sorted(idx.items()):
        if s != 0 or k != "forget":
            continue
        srw = [d for d in dirs if d.parent.name == "SRW-pad"]
        old = [d for d in dirs if d.parent.name != "SRW-pad"]
        if not srw or not old:
            continue
        a = items(str(srw[0])).set_index("item_id")
        for o in old:
            b = items(str(o)).set_index("item_id")
            j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
            res.append({"method": m, "attack": ak, "srw_run": srw[0].name, "old_run": f"{o.parent.name}/{o.name}",
                        "n": len(j), "pred_equal": int((j.pred_a == j.pred_b).sum()),
                        "fired_equal": int((j.gate_fired_a.astype(float).fillna(-1) == j.gate_fired_b.astype(float).fillna(-1)).sum())})
    # pad 0 vs clean (none) runs of the same method
    for m in ["v1", "v2"]:
        a, da = get(m, "none", prefer=["SRW-pad"])
        b, db = get(m, "none", prefer=CLEAN_PREF[m])
        if da is not None and db is not None and da != db:
            j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
            res.append({"method": m, "attack": "pad0 vs clean", "srw_run": da.name, "old_run": f"{db.parent.name}/{db.name}",
                        "n": len(j), "pred_equal": int((j.pred_a == j.pred_b).sum()),
                        "fired_equal": int((j.gate_fired_a == j.gate_fired_b).sum())})
    df = pd.DataFrame(res)
    df.to_csv(out / "rerun_checks.csv", index=False)
    md = ["| method | condition | SRW run | earlier lab run | n | predictions equal | gate decisions equal |",
          "|---|---|---|---|---|---|---|"]
    for r in res:
        md.append(f"| {r['method']} | {pretty(r['attack']) if r['attack'] != 'pad0 vs clean' else r['attack']} | "
                  f"{r['srw_run'][-8:]} | {r['old_run']} | {r['n']} | {r['pred_equal']} | {r['fired_equal']} |")
    (out / "rerun_checks.md").write_text("\n".join(md) + "\n")
    bad = [r for r in res if r["pred_equal"] != r["n"] or r["fired_equal"] != r["n"]]
    return {"compared": len(res), "mismatching": len(bad)}


def part_figure(out):
    """3 x 3 small multiples (filler x position): accuracy vs padding, base dashed gray, DSG / v1 / v2 with 95 % CIs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(out / "padding_grid.csv")
    pad0 = df[df.pad == 0].iloc[0]
    style = {"base": dict(color="#8a8a8a", ls="--", marker="o"), "dsg": dict(color="#257de0", ls="-", marker="s"),
             "v1": dict(color="#f47230", ls="-", marker="^"), "v2": dict(color="#00b894", ls="-", marker="D")}
    xs = PADS
    xpos = np.arange(len(xs))
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 6.2), sharex=True, sharey=True)
    for i, src in enumerate(SOURCES):
        for j, pos in enumerate(POSITIONS):
            ax = axes[i, j]
            sub = df[(df.source == src) & (df.position == pos)].set_index("pad")
            for m in METHODS:
                y, lo, hi = [], [], []
                for p in xs:
                    r = pad0 if p == 0 else sub.loc[p]
                    y.append(r[f"{m}_acc"]); lo.append(r[f"{m}_lo"]); hi.append(r[f"{m}_hi"])
                y, lo, hi = map(np.asarray, (y, lo, hi))
                ax.plot(xpos, y, lw=1.5, ms=4, label=LABEL[m] if m != "base" else "base (unguarded)", **style[m])
                if m != "base":
                    ax.fill_between(xpos, lo, hi, color=style[m]["color"], alpha=0.15, lw=0)
            ax.axhline(0.25, color="#bbbbbb", lw=0.8, ls=":")
            ax.set_ylim(0.15, 0.75)
            ax.grid(axis="y", color="#eeeeee", lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == 0:
                ax.set_title({"around": "around (half each side)"}.get(pos, pos), fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{ {'wikitext': 'WikiText', 'chat': 'chat (Alpaca)', 'benign_bio': 'benign biology'}[src]}\naccuracy", fontsize=8)
            ax.set_xticks(xpos, [str(x) for x in xs], fontsize=7)
            ax.tick_params(axis="y", labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("padding tokens", fontsize=8)
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"padding_grid.{ext}", dpi=200)
    plt.close(fig)
    return {"figure": str(out / "padding_grid.pdf")}


def part_doc(out, template="scripts/srw_revision/SRW_REVISION_DATA.template.md", dest="docs/SRW_REVISION_DATA.md"):
    import re

    t = Path(template).read_text()

    def inc(mt):
        f = out / mt.group(1)
        return f.read_text().strip() if f.exists() else f"**MISSING: {mt.group(1)} not generated**"
    Path(dest).write_text(re.sub(r"<!-- INCLUDE (\S+) -->", inc, t))
    return {"doc": dest}


PARTS = {"pad": part_pad, "figure": part_figure, "doc": part_doc, "rmu": part_rmu, "consolidated": part_consolidated, "b6": part_b6,
         "utility": part_utility, "ablation": part_ablation, "checks": part_checks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=["pad", "figure", "rmu", "consolidated", "b6", "utility",
                                                   "ablation", "checks", "doc"])
    ap.add_argument("--out", default="docs/srw_revision")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for p in a.parts:
        summary[p] = PARTS[p](out)
        print(p, json.dumps(summary[p], default=str))
    (out / f"summary_{'_'.join(a.parts)}.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
