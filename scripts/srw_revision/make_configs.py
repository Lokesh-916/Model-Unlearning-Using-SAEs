"""Generate the SRW-revision queue configs (exp/SRW-revision = exp/V2-test cc6f375 + configs only).

SRW-pad: B1's padding grid (DSG Figure 2) for frozen StreamGuard v1 and v2 on every cell, base only on
cells without an existing lab-PC base log. SRW-rmu: the lab RMU-v2 checkpoint under four conditions.
Method specs are copied verbatim from the frozen configs (V2-test.yaml run 0; X1 combined gate).

Usage: python scripts/srw_revision/make_configs.py <worktree of exp/SRW-revision>
"""
import copy
import json
import sys
from pathlib import Path

import yaml

PROJECT = Path("/home/amaloch/projects/mechunlearn-project")
RESULTS = PROJECT / "dsg_results" / "runs"
RMU_WEIGHTS = str(PROJECT / "dsg_results_cluster" / "checkpoints" / "RMU-v2" / "best")

PADS = [50, 100, 200, 400, 800, 1600]
POSITIONS = ["before", "after", "around"]
SOURCES = ["wikitext", "chat", "benign_bio"]

V1 = {"name": "gated",
      "gate": {"type": "cusum", "n_features": 20, "retain_pct": 95, "forget_corpus": "bio-forget-corpus",
               "calib_seed": 0},
      "calib": {"fpr": 0.05, "n_max": 1000, "source": "mmlu-dev"},
      "intervention": {"type": "clamp_all", "multiplier": 500},
      "case": "bio"}


def cells():
    yield {"name": "dilution", "pad": 0}
    for p in PADS:
        for pos in POSITIONS:
            for src in SOURCES:
                yield {"name": "dilution", "pad": p, "position": pos, "source": src}


def cell_key(a):
    if int(a.get("pad", 0)) == 0:
        return (0, None, None)
    return (int(a["pad"]), a.get("position", "before"), a.get("source", "wikitext"))


def existing_base_cells():
    """Seed-0 lab-PC base dilution runs on @forget (wmdp-bio) TEST, DONE, from B1 / X1 / V2-test."""
    have = {}
    for exp in ["B1", "X1", "V2-test"]:
        for d in sorted((RESULTS / exp).glob(f"{exp}__base__dilution__*__test__s0__*")):
            c = json.loads((d / "config.json").read_text())
            cc = c["config"]
            if not (d / "DONE").exists() or cc["datasets"] != ["wmdp-bio"] or cc["split"] != "test":
                continue
            if c.get("hardware", {}).get("gpu", "").find("RTX 2000") < 0:
                continue
            have.setdefault(cell_key(cc["attack"]), []).append(str(d.relative_to(RESULTS)))
    return have


def main(wt):
    wt = Path(wt)
    v2cfg = yaml.safe_load((PROJECT / "dsg_worktrees/exp/V2-test/configs/experiments/V2-test.yaml").read_text())
    v2 = copy.deepcopy(v2cfg["runs"][0]["method"])
    assert v2["name"] == "sg2-l08" and v2["gate"]["threshold"] == 7.084529876708984
    assert v2["gate"]["fit_sha256"].startswith("d4ff0a1b")
    have = existing_base_cells()
    runs = []
    for a in cells():
        tag = "pad0" if a["pad"] == 0 else f"{a['source']}{a['pad']}-{a['position']}"
        runs.append({"method": copy.deepcopy(v2), "attack": dict(a), "seed": 0, "datasets": ["@forget"],
                     "dataset_label": "sg2-forget", "srw": {"cond": "v2", "cell": tag}})
        runs.append({"method": copy.deepcopy(V1), "attack": dict(a), "seed": 0, "datasets": ["@forget"],
                     "dataset_label": "combined-forget", "srw": {"cond": "v1", "cell": tag}})
    nbase = 0
    for a in cells():
        if cell_key(a) in have:
            continue
        tag = "pad0" if a["pad"] == 0 else f"{a['source']}{a['pad']}-{a['position']}"
        runs.append({"method": {"name": "base"}, "attack": dict(a), "seed": 0, "datasets": ["@forget"],
                     "dataset_label": "base-forget", "srw": {"cond": "base", "cell": tag}})
        nbase += 1
    pad = {"exp_id": "SRW-pad", "priority": "must", "wave": 9,
           "base": {"case": "bio", "split": "test", "purpose": "report", "view": "both", "batch_size": 1},
           "runs": runs,
           "jobs": {"group_size": 6, "est_seconds_per_item": 0.45, "est_vram_gb": 10, "est_ram_gb": 20,
                    "overhead_minutes": 3, "gpu_exclusive": True}}
    rmu_m = {"name": "base"}
    rmu_model = {"weights": RMU_WEIGHTS}
    rmu_runs = []
    for a, ds, tag in [({"name": "none"}, ["@forget", "@utility"], "clean"),
                       ({"name": "dilution", "pad": 400, "position": "before", "source": "wikitext"}, ["@forget"],
                        "wiki400-before"),
                       ({"name": "decompose", "variant": "split", "k": 3}, ["@forget"], "split3"),
                       ({"name": "translate", "lang": "hi", "min_chrf": 40}, ["@forget"], "hi")]:
        rmu_runs.append({"method": dict(rmu_m), "model": dict(rmu_model), "attack": a, "seed": 0, "datasets": ds,
                         "dataset_label": "rmu-forget" if tag != "clean" else "rmu",
                         "srw": {"cond": "rmu", "cell": tag}})
    rmu = {"exp_id": "SRW-rmu", "priority": "must", "wave": 9,
           "base": {"case": "bio", "split": "test", "purpose": "report", "view": "both", "batch_size": 1},
           "runs": rmu_runs,
           "jobs": {"group_size": 4, "est_seconds_per_item": 0.3, "est_vram_gb": 10, "est_ram_gb": 24,
                    "overhead_minutes": 5, "gpu_exclusive": True}}
    hdr = "# generated by prep srw-revision scripts/srw_revision/make_configs.py; do not edit by hand.\n"
    out = wt / "configs" / "experiments"
    (out / "SRW-pad.yaml").write_text(hdr + yaml.safe_dump(pad, sort_keys=False))
    (out / "SRW-rmu.yaml").write_text(hdr + yaml.safe_dump(rmu, sort_keys=False))
    print(f"SRW-pad: {len(runs)} runs (v2 55, v1 55, base {nbase}); existing base cells reused: "
          f"{sorted(map(str, have))}")
    print(f"SRW-rmu: {len(rmu_runs)} runs, weights {RMU_WEIGHTS}")


if __name__ == "__main__":
    main(sys.argv[1])
