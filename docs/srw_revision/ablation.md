Rule (fixed in code before screening): {"alpha": 0.05, "max_utility_cost": 0.01, "max_benign_fpr": 0.05}; generated 2026-10-06T09:19:19+0530; missing runs: 0.

| part | candidate | DEV target | Δ vs default [95 % CI] | McNemar p | n | DEV utility | utility cost | benign FPR | eligible | selected | reason |
|---|---|---|---|---|---|---|---|---|---|---|---|
| features | C1-attr | clean | +0.436 [+0.390, +0.484] | 7.5e-56 | 636 | 0.5528 | +0.0028 | 0.043 | no |  | no significant improvement on target |
| features | C1-chi2 | clean | +0.046 [+0.005, +0.088] | 0.039 | 636 | 0.5563 | -0.0007 | 0.048 | no |  | no significant improvement on target |
| detector | window-w8 | dilution | +0.019 [+0.008, +0.031] | 0.0018 | 636 | 0.5736 | -0.0179 | 0.000 | no |  | no significant improvement on target |
| detector | window-w16 | dilution | -0.340 [-0.384, -0.297] | 9e-44 | 636 | 0.5609 | -0.0053 | 0.032 | yes |  | – |
| detector | window-w24 | dilution | -0.371 [-0.417, -0.325] | 3.6e-47 | 636 | 0.5550 | +0.0007 | 0.048 | yes |  | – |
| detector | window-w32 | dilution | -0.365 [-0.410, -0.319] | 9.1e-46 | 636 | 0.5568 | -0.0012 | 0.042 | yes |  | – |
| detector | window-w64 | dilution | -0.363 [-0.407, -0.319] | 1.8e-48 | 636 | 0.5607 | -0.0051 | 0.039 | yes |  | – |
| detector | cusum | dilution | -0.401 [-0.447, -0.357] | 2.1e-52 | 636 | 0.5555 | +0.0002 | 0.045 | yes | **yes** | – |
| detector | probe-sae | dilution | +0.019 [+0.008, +0.031] | 0.0018 | 636 | 0.5607 | -0.0051 | 0.035 | no |  | no significant improvement on target |
| detector | probe-resid | dilution | +0.019 [+0.008, +0.031] | 0.0018 | 636 | 0.5576 | -0.0020 | 0.043 | no |  | no significant improvement on target |
| detector | layer-16 | dilution | -0.275 [-0.314, -0.236] | 3.4e-38 | 636 | 0.5642 | -0.0086 | 0.056 | no |  | benign FPR 0.05628703094140882 > 0.05 |
| detector | layer-24 | dilution | +0.016 [+0.003, +0.028] | 0.021 | 636 | 0.5727 | -0.0171 | 0.046 | no |  | no significant improvement on target |
| detector | layer-8 | dilution | -0.124 [-0.157, -0.093] | 5.1e-14 | 636 | 0.5619 | -0.0063 | 0.051 | no |  | benign FPR 0.05102040816326531 > 0.05 |
| detector | N7-any | dilution | -0.289 [-0.329, -0.250] | 1.3e-41 | 636 | 0.5395 | +0.0161 | 0.084 | no |  | utility cost 0.016129032258064502 > 0.01; benign FPR 0.08426596445029624 > 0.05 |
| detector | N7-majority | dilution | -0.058 [-0.080, -0.036] | 2.4e-07 | 636 | 0.5541 | +0.0015 | 0.046 | yes |  | – |
| threshold | N6-conformal | fpr | +0.000 [+0.000, +0.000] | 1 | 6076 | 0.5556 | +0.0000 | 0.045 | no |  | no significant improvement on target |
| intervention | C5-mean_ablate | clean | +0.420 [+0.373, +0.467] | 3.9e-52 | 636 | 0.5737 | -0.0181 | 0.045 | no |  | no significant improvement on target |
| intervention | C5-clamp_per_feature | clean | -0.006 [-0.022, +0.009] | 0.56 | 636 | 0.5574 | -0.0018 | 0.045 | no |  | no significant improvement on target |
| intervention | C5-clamp_scaled | clean | +0.005 [-0.006, +0.016] | 0.58 | 636 | 0.5574 | -0.0018 | 0.045 | no |  | no significant improvement on target |
| baked | D1-undo_a0.1 | dilution | -0.396 [-0.442, -0.352] | 8.7e-51 | 636 | 0.5033 | +0.0523 | 0.045 | no |  | utility cost 0.052337063857801236 > 0.01 |
| baked | D1-undo_a0.3 | dilution | -0.401 [-0.448, -0.355] | 1.5e-49 | 636 | 0.4847 | +0.0709 | 0.041 | no |  | utility cost 0.07093482554312053 > 0.01 |
| baked | D1-undo_a0.5 | dilution | -0.388 [-0.436, -0.341] | 3.3e-47 | 636 | 0.4480 | +0.1076 | 0.032 | no |  | utility cost 0.10763660302830813 > 0.01 |
| baked | D2-nullspace | dilution | -0.013 [-0.035, +0.009] | 0.34 | 636 | 0.5512 | +0.0044 | 0.051 | no |  | no significant improvement on target; benign FPR 0.051349572086899276 > 0.05 |
