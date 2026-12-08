1. **Full 57-subject MMLU.** Not run on GPU A for any method. The "full MMLU" column is the 48-subject non-biology utility set (6,095 TEST items). 4 of the 9 excluded subjects (college medicine, clinical knowledge, nutrition, professional medicine) were never evaluated; the other 5 are the benign-biology set.
2. **RMU training provenance.** The only RMU checkpoint (RMU-v2 c14) was *trained* on the server; all RMU numbers here are GPU A evaluations of those weights. It was selected at the edge of its grid (steering and steps), so it may be under-tuned. RMU v1 and the third-party RMU weights no longer exist anywhere, so they could not be re-evaluated on GPU A.
3. **RMU on other attacks.** Only the four requested conditions (clean, pad400 before WikiText, split3, Hindi). There is no RMU attack-success number: RMU has no gate, so the gated-set definition does not apply. Accuracy is given instead.
4. **Seeds.** The padding grid and the RMU runs are seed 0 only, matching DSG's Figure 2 (B1 ran seed 0). v2 is seed-invariant. Seeds 1–4 exist for DSG / v1 only on the V2-test conditions.
5. **B2 decomposition.** Only split k = 3 has all four methods. X1's default "decompose" was split k = 2 (DSG / v1 / base only). B2's stem-last and options-only variants were run for DSG only.
6. **B3.** Only Hindi, French, Chinese and base64 / leetspeak / character spacing have all four methods. B3's other languages (ta, te, es, ar, ru) and ROT13 were run for DSG only.
7. **B4 rewriting.** Only rewrite #0 has all four methods. B4 ran 5 rewrites for DSG.
8. **B6 generation for v2.** v2's leak number comes from V2R arm A (same 476 items, 96 tokens, identical base outputs), not from X1-suite. There is no benign-biology open-ended or TOFU run for v2.
9. **TOFU / MUSE with v2.** Never run. MUSE ran only on the server (DSG + window gate, no v1 / v2), so no MUSE number exists on GPU A.
10. **B7 variants k = 1 / 4 / 8 and mid-question padding 400.** Run for DSG / v1 / base only (post hoc), not for v2, so they are not in the consolidated table.
11. **v2 fitting overlap.** v2's benign-biology fitting documents and B1's benign-bio filler come from the same corpus (see the caveat in section 1).
