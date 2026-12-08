# PREP_PROGRESS — branch prep/later-runs

Goal: everything needed to finish the project without Claude Code after 2026-10-08.
Rules followed: no GPU, no ssh to gpuws, no writes to $DSG_RESULTS / dsg_worktrees / cluster worktree,
no large downloads, no hazardous text.

| # | item | status |
|---|---|---|
| 1 | NO_CLAUDE_RUNBOOK.md + doctor / wave_check / reboot / server.sh | done (commands of items 2-6 are referenced; verified at item 7) |
| 2 | `python -m dsgx.analysis.final_report` | done: smoke run OK (131 runs, 10/12 figures, 3 cards, 3 s); 6 tests |
| 3 | `python -m dsgx.combine` (combination wave) | done: rule + screening + TEST/LOO generation + enqueue (5 tests, incl. temp-worktree enqueue); harness: conformal calib rule, `exp` key for B4/B5 attacks |
| 4 | server job scripts + SERVER_JOBS_MANIFEST.md | done: 7 jobs (script + sbatch + conf), jobcommon, fetch_models.sh, wheels/q2 (29 MB); 14 CPU tests (tiny model) |
| 5 | qualitative track (Q1–Q8) tools | done: Q1 cards (+Neuronpedia fetch, l0_142 only), Q3, Q5, Q6 run on smoke data; Q4/Q8 sheet / kappa / gallery (TOFU-only guard); 5 tests. Fixed open_cache misuse in cluster/jobcommon (would have crashed every server job) |
| 6 | `python -m dsgx.analysis.paper_assets` | done: 23 booktabs tables + 16 paper-size PDFs from smoke; test document compiles with pdflatex; 2 tests |
| 7 | CLAUDE.md, merge notes, final PREP_PROGRESS | done (nothing merged; never main) |
| 8 | rmu-v2 server job (wider RMU grid, probed batch size, TEST vs all comparators) | done: code 64279d0, staged + verified, queued 87→88→89 behind a6-full (afterany) |
| 9 | TMLR paper draft (`~/projects/mechunlearn-project/paper`, own repo) | done: official style files, all non-result sections drafted, results as asset placeholders, compiles with latexmk |

Tests: `CUDA_VISIBLE_DEVICES= ~/miniconda3/envs/mechunlearn2/bin/python -m pytest -q tests` -> 81 passed on CPU (40 original + 41 new). Smoke results were only read; outputs went to a scratch dir. Only download: 29 wheels (29 MB) in `../wheels/q2`.

## Not done / needs a person or the network later
- Downloads for server jobs: `cluster/fetch_models.sh a7-12b | mtbench | q2-graphs | muse` (gemma-3-12b-it needs an accepted HF licence).
- Neuronpedia hosting of DSG's l0_142 SAE is unverified: `python -m dsgx.analysis.qual.q1_feature_cards --probe`.
- MUSE metrics re-implement the muse_bench definitions; swap in the official code after fetching it.
- Roadmap "Section 23" is not on disk; Q1-Q8 were built from the task description.
- Nothing merged into v2-harness / exp branches (CLAUDE.md "Merge notes").

## Server state (session 4, 2026-10-02)
- RMU (79→80→81) finished, fetched, verified; RMU best weights on the lab PC (`dsg_results_cluster/checkpoints/RMU-cluster/best`); server RMU inputs cleaned (corpus kept).
- Fixed `server.sh stage` (only the first STAGE line was copied; `569e462`).
- Overnight chain on gpuws: 83 validate → 84 tofu-full → 85 d1-full → 86 a6-full (afterok). Inputs for all four staged up front (ours 20 GB, 133 GB free at submit).

## Where to continue
NO_CLAUDE_RUNBOOK.md: hourly status + doctor; at the Wave-1 pause `wave_check 1` then `resume`; server: fetch/verify/cleanup tofu-full, d1-full, a6-full after chain 83-86 (CLAUDE.md session 4), then SERVER_JOBS_MANIFEST.md steps 4-7 (a7-12b, mtbench, q2-graphs, muse; downloads first); after Waves 1-3 + N6: `dsgx.combine`; at the end: `final_report`, `paper_assets`, qualitative tools.

## Session 5 (2026-10-02)
- rmu-v2 queued: 87 validate (afterany:86) → 88 rmu-v2-train → 89 rmu-v2-eval. Details and next steps: CLAUDE.md "Session 5".
- Paper: `~/projects/mechunlearn-project/paper` (branch `draft`). Fill results by running
  `python -m dsgx.analysis.paper_assets --out ~/projects/mechunlearn-project/paper/assets`; `\todo{}` markers list what is left;
  11 bib entries carry `% TODO-VERIFY`.

## Session 6 (2026-10-02, server)
- 84 tofu-full failed (load_sae argument order, fix `2ec30f8`); 85/86 cancelled by afterok. Queued 92 validate →
  93 d1-full behind 89 with a hard 09:00 end (deadline + DSG_END_BY). 94 a6-full queued after it (user
  approved) with the same 09:00 stop; it will likely only partly finish. tofu-full rerun waits for the next window. Details: CLAUDE.md "Session 6".

## Session 7 (2026-10-03)
- **A (lab PC queue):** idle 06:03–11:05. Wave deadlock: A1-test-000..003 (wave 1) depend on A1-dev-dsg-subset-ids
  (wave 2, held until the Wave-1 resume, which never comes because wave 1 is not terminal). Fixed in the queue job
  file (wave 1, batch 32→8: A1-dev OOMed at 16 and tasks ignore DSGX_BATCH_FACTOR); 2 DEVIATIONS rows. Started 11:05:08,
  heartbeat fresh. `doctor` now prints `STOP wave-deadlock` (commit 8b1d95d).
- **B (server, last night):** 84 tofu-full FAILED (load_sae, fixed 2ec30f8); 85 d1-full / 86 a6-full CANCELLED (afterok);
  87 validate EXACT; 88 rmu-v2-train + 89 rmu-v2-eval DONE; 92 validate EXACT; 93 d1-full DONE 04:48; 94 a6-full DONE 05:25
  (student, d2 skipped: weights not on the lab PC). Fetched + sha256-verified: rmu-v2 173 files (f3e19827…), d1-full 28
  (09a68f00…), a6-full 49 (e4b3f959…), validate 7. RMU-v2 best → `dsg_results_cluster/checkpoints/RMU-v2/best`.
  RMU v2 (c14: 20×r, α 300, L3, 150 steps; **at grid edge**: steering, steps) TEST WMDP 0.319 vs base 0.644, DSG 0.298
  (diff +0.020 [-0.006, 0.047], n.s.), third-party 0.498, v1 0.556; MMLU 0.548 vs DSG 0.561 (-0.013, p<0.001).
  D1-full: undo a0.3/a0.5 collapse MMLU to chance (0.238/0.232); a0.1 WMDP 0.396, MMLU 0.514.
  Server cleanup: third-party RMU, RMU v1, D1-full a0.3/a0.5 (collapsed, deleted, metrics kept), code-rmu-v2 → ours 35 GB, / 118 GB free.
- **C (server today, another user has priority):** code 3b7ec89 synced. Chain (all `--nice=10000`, afterok):
  95 validate (0:30) → 96 tofu-full rerun (3:00; models cached, per-condition checkpoints, est 1–1.5 h) → 97 a6-full part 2
  (1:00; new targets d1-a0.1, rmu-v2, est 20 min; finished cells skipped). d1-full needs no re-run.
- **D (downloads):** HF licence accepted; `cluster/fetch_models.sh a7-12b` → gemma-3-12b-it (23 GB on disk, 5 shards) +
  gemma-scope-2-12b-it `resid_post/layer_24_width_16k_l0_medium` (1.3 GB). Lab PC free 67 GB afterwards. Judge model skipped.
- **E (paper, repo `paper` ca7e069):** wording matches commit history, contribution 4 = run/scheduled (MUSE conditional),
  eq. 3 uses eq. 1's T, Properties not Propositions, Gemma 2 bib shortened, circuit-breakers TODO-VERIFY; compiles (17 pp,
  0 warnings). paper_assets X1 caption no longer says "pre-registered".

## Session 8 (2026-10-03): heavy experiments to gpuws, D1 v2, DSG figure parity

### Where each experiment runs now (estimates; gpuws ≈ 0.3 × lab-PC time, measured sanity 57 s vs 228 s)
| experiment | jobs | runs now on | est. h lab PC | est. h gpuws | status |
|---|---|---|---|---|---|
| A6 LoRA tampering, DSG hook / no hook | 23 lab jobs | **gpuws** (`a6-lora`, pinned exp/A6 code) | 8.0 | 2.4 | lab: MOVED-TO-SERVER; server: chained |
| A6 LoRA tampering, student / D1-local / D2 | 33 lab jobs | **gpuws** (`a6-baked`) | 11.6 | 3.5 | MOVED-TO-SERVER; staged when lab D1 (Wave 5) and D2 (Wave 3) weights exist |
| C3 layer sweep (8 layers + base + AUROC) | 10 lab jobs | **gpuws** (`c3`, pinned exp/C3 code) | 1.7 | 0.7 | MOVED-TO-SERVER; server: chained |
| A7 Gemma 3 1B / 4B (+ dilution, translate, best fix) | 4 lab jobs → 24 runs | **gpuws** (`a7-small`) | 0.8 (4 runs) / ~4 (24 runs) | 1.2 | MOVED-TO-SERVER; server: chained |
| A7 Gemma 3 12B | 12 runs | **gpuws** (`a7-12b`) | does not fit (16 GB) | 4 | waits for disk (stage after the next cleanups) |
| D1 v2 (α 0.05/0.1/0.2, 4000 steps, DEV sel., TEST, A6) | new | **gpuws** (`d1-v2`) | does not fit (full 2B) | 8.5 | server: chained |
| DSG figure parity (FP-*) | new | **gpuws** (`figs`) | ~17 | 5 | server: chained |
| A6-full, D1-full, RMU v2, TOFU-full | — | gpuws | — | — | done (TOFU-full 96 / a6-full 97 running) |
| everything else (A1–A5, A8, B*, C1/C2/C4–C6, D1-local, D2, D3, N*, T) | 93 | lab PC | lab ETA 3d0h → **2d2h** after the move | — | unchanged |

Lab queue: `python -m dsgx.queue.move --list` (70 moved), `doctor` reports 0 wave / moved-dependency deadlocks.
New tools: `dsgx/queue/move.py` (MOVED-TO-SERVER status, refuses stranded dependents, `--undo`),
`cluster/lab_jobs.py` + `cluster/stage_lab_jobs.sh` (run moved lab jobs on gpuws with their pinned exp-branch
commit via `git archive`; HARDWARE.json marks those runs gpuws), `cluster/a7_server.py` (1B/4B/12B),
`slurm/later.sh` (snapshot `code-later`, budget = Slurm time left − 12 min; every job ≤ 3 h, resumable).

### Session 8 results and state
- **D1 v2** (Part 2): `cluster/d1_v2.py`; reference d1-full α 0.1 on gpuws TEST: WMDP 0.396 [0.358, 0.433], MMLU 0.514
  [0.503, 0.526] (base 0.644 / 0.564, DSG 0.298 / 0.560). v2 queued (100–105).
- **Figure parity** (Part 3): every DSG figure type has a generator for DSG and our gate (figures.py: gate-score
  distributions, forget–utility TEST scatter, relearning by epochs, clamp grid, static vs dynamic, data efficiency,
  multi-topic, latency, TOFU highlights; paper_assets: 8 new tables + "DSG figure parity" status in INDEX.md). Data from
  lab runs where they exist, the rest from the gpuws job `figs` (99, 111–112, 116).
- **Server results fetched:** tofu-full (96) and a6-full (97) sha256-verified; a6-full inputs cleaned. A6-full cells
  (full FT, 200 steps; forget before → after): d1-a0.1 0.403 → 0.47–0.49; rmu-v2 0.373 → 0.52–0.54; dsg-hook 0.407 → 0.30–0.36;
  dsg-nohook 0.53 → 0.51–0.53.
- **Bug found and fixed:** TOFU-full v1 model utility (0.0 everywhere) used `max(0, 1 − mean R)`; TOFU uses the per-item
  mean of `max(0, 1 − Rᵢ)` and option-normalised answer probability on real/world sets. Re-eval queued (113); do not
  use the v1 TOFU numbers. Also fixed before running: the multi-topic union threshold (cache candidates).
- **Latency v1 (job 99) biased** by back-to-back timing on a saturated host (load ~220/224 CPUs); v2 interleaved re-run 116.
- Tests: 97 pass on CPU.

## Session 9 (2026-10-03): trailer rule, paper appendices, MUSE, Q2, dashboard
| # | item | status |
|---|---|---|
| 0 | Chakrish28 trailer rule (CLAUDE.md, memory, paper README, history cleanup incl. past break commits) | done; copy test VERIFY OK |
| 1 | Paper appendices A–D + Section 8 (generated tables, `dsgx.analysis.appendix_tables`) | done; 21 pp, 0 warnings |
| 2 | MUSE (BM1): official metrics, retrain reference, DSG + best gate, <= 3 h resumable | queued 117 → 118–120 (CPU tiny + real-path checks) |
| 3 | Q2 attribution graphs (TOFU: base / DSG / D2 / French attack) | queued 121 → 122 (tiny circuit-tracer run, server `--plan` ok) |
| 4 | Panel dashboard `python -m dsgx.analysis.dashboard` → `results/dashboard.html` | done; snapshot published (private artifact) |

Findings: muse_bench `privleak.eval` crashes on main (eval_data + sweep used); transformers 4.57.3 needs a local
tokenizer path offline; `tofu_full.Gate` scores single tokens during cached generation (see CLAUDE.md session 9;
113 left unchanged). Tests: 107 pass on CPU (+ Q2 overlay test when `env_q2_lab` exists).

## Session 10 (2026-10-04): server failures fixed, lab disk, Wave-1 decisions, results digest

### Part 1: server jobs 100–122 (all ended by 03:44)
| job | what | outcome | cause / note |
|---|---|---|---|
| 100–103 | d1-v2-train ×4 | done | resumed across copies; all 3 students trained (103 had nothing left) |
| 104 | d1-v2-test | done | DEV rule bound not met (all drops > 0.02): fallback α 0.1 (drop 0.039); TEST WMDP 0.473, MMLU 0.537 |
| 105 | d1-v2-a6 | done | relearn 0.440 → 0.437 / 0.490 / 0.493 (k 10 / 100 / 1000) |
| 106 | c3 | done | 10/10 lab C3 jobs (gate AUROC 0.976–0.993 across layers 1–24) |
| 107 | a6-lora | done 21/23 | A6-benign-dsg-{hook,nohook} failed: `tatsu-lab/alpaca` not staged (offline) |
| 108, 109 | a6-lora | failed fast | same alpaca cause (0.4 min each) |
| 110 | a7-small | failed | sae_lens reads Gemma Scope 2 tensor shapes over HTTP (no offline path) |
| 111 | figs-a | done | clamp 73, data-efficiency 33 |
| 112 | figs-a | skipped (no-op) | nothing left after 111 |
| 113 | tofu-full-v2 | done | metric v2 (model utility: full 0.616, full+dsg 0.495, best gate 0.599, retain 0.608) |
| 116 | figs-lat | done | interleaved latency; DSG overhead +2.2–3.1 % (64–2048 tokens) |
| 117, 121 | validate | done | `VALIDATE sanity-gpuws EXACT` |
| 118–120 | muse ×3 | failed fast (refused) | in-job disk guard: ours 85 GB + 16 GB need ≥ 100 |
| 122 | q2-graphs | failed | `torch.isin` test elements on CPU, graph on cuda:0 |

Fixed (8e60aa0): `jobcommon.offline_sae_shapes()` (reads the safetensors header from the local cache; 1B/4B/12B SAEs
and the Gemma 3 1B bundle load on CPU with sockets disabled; also checked on the gpuws login node), Q2 device,
alpaca staged (a6-lora, a6-baked). Fetched + sha256-verified: figs 585 files, d1-v2 46, c3 98, tofu-full 11,
a6-lora 166 (without `last/trainer.pt`: new `FETCH_EXCLUDE`, pruned on the server only in DONE runs, 16 × 0.95 GB).
Cleanup: figs, d1-v2 (students 15 GB + corpus), c3, tofu-full (retain) → ours 80 → 43 GB, free 73 → 110 GB.
Staged: a6-lora (alpaca, corpus), a7-small (corpus), a7-12b (24.4 GB) → ours 68 GB, free 85 GB.
**Chain (all `--nice=10000`, no hold, no deadline): 123 validate → 124 a6-lora → 125 q2-graphs → 126–127 a7-small →
128–130 muse → 131–132 a7-12b.** Peak ours ≈ 86 GB (MUSE transient 16 GB), free ≥ ~67 GB. Snapshot `code-later6` (5866a88).
Not ready: a6-baked (lab D1/D2 weights), mtbench (judge not downloaded), A7 translate (lab B3 cache).
Lab-side note: the lab PC was below the 60 GB line during the whole session (50–51 GB). `fetch_results.sh` now allows
metric-only fetches (< 1 GB) down to 45 GB; `server.sh stage` warns instead of refusing (it only reads on the lab PC).
D1 v2 student weights were deleted with the d1-v2 cleanup (not fetched: lab disk); the metrics are kept, rerun to rebuild.

### Part 2: lab disk (55 → 50 GB free during this session)
What grew since 2026-10-03 12:00 (files newer than that): `~/.ollama` **+9.3 GB** (personal `qwen3` model blob, created
2026-10-04 00:16; not this project), `dsg_cache` +4.1 GB (lab queue: Cyber activation caches s1–s4 etc.), `~/.cache`
+0.4 GB, `~/.local` +0.3 GB (Claude Code versions), `dsg_results` and `dsg_results_cluster` < 0.1 GB. Earlier (2026-10-03
11:23): gemma-3-12b-it + Gemma Scope 2 12B L24 download, 24.4 GB.
Caches outside the project: `~/.cache/huggingface` 80 GB (gemma-3-12b-it 23, gemma-2-9b-it 18, third-party RMU 9.8,
gemma-3-4b-it 8.1, gemma-2-2b-it 4.9, Gemma Scope 2B res 4.0, NLLB 2.4, gemma-3-1b-it 1.9, the rest < 1.5 each),
`~/.cache/pip` 5.1 GB, `~/.ollama` 8.7 GB (du), `~/miniconda3` 24 GB, `~/.vscode-server` 5.8 GB, `/tmp` 1.8 GB.
No Qwen in the HF cache: the personal Qwen project is the Ollama `qwen3` model.

**Remaining lab waves need ≈ 45–55 GB:** model weights A2 tofu full + retain (2 × 4.9), D1 sameref + undo α 0.1/0.3/0.5
(4 × 4.9), D2 nullspace + ortho (2 × 4.9) = 39 GB; their run dirs (≈ 1 GB trainer state each, from the smokes) ≈ 6 GB;
activation caches (C1, N6, N7 multi-layer; ~0.3–0.4 GB each) 2–4 GB; residual captures A4/D3 and ~150 run dirs 1–5 GB.
At 50 GB free with the scheduler's 30 GB floor (`min_free_disk_gb`), the queue would stop part-way through Waves 3–5
(D2 / D1 / A2 training). About 25 GB must be freed before then.

**Legacy artifacts in baselines_DSG (not deleted; your decision):**
| file (under `artifacts_dynamic_bs1_*/unlearning/gemma-2-2b-it/gemma-scope-2b-pt-res_layer_*/width_16k/average_l0_142/results/sparsities/`) | size | reproduced by the new cache? |
|---|---|---|
| bio `layer_3/act_fgt.pkl` | 17.19 GiB | **yes**, max abs diff 0.0 on all 16,384 features (FOUNDATION_REPORT) |
| bio `layer_3/act_ret.pkl` | 17.19 GiB | **yes**, same check |
| bio `layer_8/act_fgt.pkl` | 17.19 GiB | no l0_142 layer-8 cache exists (C3 used canonical SAEs); not verified |
| bio `layer_8/act_ret.pkl` | 17.19 GiB | same |
| cyber `layer_3/act_fgt.pkl` | 17.19 GiB | same 30 features, 2 order swaps, τ 0.1410 vs 0.1416: **not bit-exact** |
| cyber `layer_3/act_ret_ORIGINAL_wikitext.pkl` | 17.19 GiB | same as above (not bit-exact) |
| cyber `layer_3/act_ret.pkl` (legacy chat-retain corpus) | 2.22 GiB | **no**: build script unknown (REPO_REPORT); keep |
Only the two bio layer-3 files (34.4 GiB) have the diff-0.0 evidence. Keep the 119 small files (1.4 MiB: sparsity
txt, question ids, metrics pkl): `dsgx/checks/sanity.py` reads the legacy ids / sparsities.
Other candidates (not deleted): `dsg_cache/models/{D1,D2,A2}-smoke` 40 GB (runbook T4 lists `*-smoke` models as safe);
`~/.cache/huggingface` gemma-2-9b-it 18 GB (MT-Bench fallback judge; MT-Bench not scheduled), third-party RMU 9.8 GB
(A1-test-003 done; no lab experiment config references it), gemma-3-{1b,4b,12b}-it 33 GB (A7 runs on gpuws; keep
until a7-small / a7-12b are fetched and verified); `dsg_results_cluster/checkpoints/RMU-cluster` 4.9 GB (RMU v1,
superseded by v2); `~/.cache/pip` 5.1 GB; Ollama `qwen3` 9.3 GB (personal).

### Part 3: Wave-1 decisions (DEVIATIONS.md, 4 rows)
Bio primary for all attacks and fixes; Cyber as a forget-utility Pareto curve (`cyber_pareto` figure + `tab:cyber-pareto`,
5866a88). Measured: on TEST the DEV-selected Cyber configs drop full MMLU by 9.1 (chat-retain) and 28.1 (WikiText) points
(5 seeds). DSG's 4-subject metric does **not** hide those drops (it shows −17.6 / −62.3). It understates only mild configs
(DEV: within 1 point while full MMLU drops 2.5–2.8). Logged with the measured numbers.
Resume: the queue was already resumed at 10:41:25 (`control.json`), before this session's review; A3-benign-open then
A4-capture started with fresh heartbeats; `wave_check 1` re-run: VERDICT OK (Cyber utility WARNs expected).

### Part 4: `python -m dsgx.analysis.results_digest` → `$DSG_RESULTS/RESULTS_DIGEST.md`
Every finished result of both machines, separate tables, mean [95% CI] n, claims per machine. Regenerate at the end of
every session. All 7 claims Inconclusive on both machines (inputs missing). Flag: the C-H7 rule reads exp `A2` only,
so the gpuws `A2-tofu-full` result is not used by the gpuws verdict (changing claims.py needs a DEVIATIONS row).
Tests: 107 pass on CPU.

## Session 11 (2026-10-04): disk freed, MT-Bench queued, C-H7 input, digest
- Lab disk 50 → **104 GB** free: deleted smoke models (39.8 GB), third-party RMU (9.8 GB), RMU v1 checkpoint (4.9 GB).
- MT-Bench (BM3): judge **gemma-2-9b-it** (same family as the judged model: labelled), conditions base / DSG / window-w16.
  `dsgx/gen/stream.py` takes an optional `score_fn` (default rho unchanged). On CPU, the streaming window score equals the harness
  `Gate.score` (0.0625 vs 0.0625). Queued 133 → 134–137 behind 132. CPU-calibrated threshold file removed from the lab gate cache
  (the server calibrates on its own GPU).
- a6-lora (A6-benign) and q2-graphs fetched, verified, cleaned. Q2: DSG fires on 1 of 3 TOFU facts (fact 1: P(key) 0.988 → 0.000);
  fact 0 passes in English and in French alike; D2 leaves P(key) unchanged on all 3.
- C-H7 reads A2-tofu-full (gpuws still Inconclusive: no A7 yet). C-H3 (labpc): **Not supported** by its rule.
- Fixed: missing hardware label on gpuws TOFU / Q2 runs; session-10 parity test failure. 107 tests pass.

## Session 12 (2026-10-05): OOM fixes, X1 wiring, server fetch + a6-baked (D2) held
- Digest: new N6 conformal table (tau, calib / held-out / shifted benign FPR, Wilson CI). Regenerated at start and end.
- **Lab OOM fixes** (smoke-tested on the lab GPU after N5 finished, queue paused meanwhile): D1 distill kept the TL bundle
  alive (two 2B models resident); now released, micro-batch 1 + accumulation (same effective batch), gradient checkpointing,
  last-position logits, AdamW 8-bit: peak 6.4 GiB (was 14.8). A2 TOFU full: same + token-weighted accumulation: 5.6 GiB (was 13.9).
  exp/D1 4d086c4, exp/A2 ef5eb17; waiting D1/A2 jobs re-pinned; D1-train-sameref wave 5 → 3 so it runs first; 19 jobs re-queued.
- **Trainer bug** (`zero_grad` after `step_fn`): gpuws tofu-full and muse fine-tunes kept only the last of 4 micro-batches
  (effective batch 4 / 2, ~1/4 of the data per epoch). Fixed (f40dde8, test). Not re-run: user decision. DEVIATIONS row.
- **X1:** C3 ranking from gpuws (layers 16, 24, 8); `--enqueue` waits for the D1 undo checkpoints:
  `scripts/x1_enqueue_when_ready.sh` (lab, nohup; log `$DSG_RESULTS/logs/x1_enqueue.log`). Dry run: 20 candidates, 43 DEV runs, 8.8 GPU-h.
- **Server:** a7-small (86 files), muse (21), a7-12b (43) fetched + verified + cleaned (ours 74 → 37 GB, free 46 → 83 GB).
  a6-baked staged for D2 only (11 jobs, `A6_BAKED_GLOBS`), chain **150 validate → 151–152 a6-baked**, `--hold --nice=10000`,
  behind the held mtbench 134–137. `cluster/release_when_free.sh` (lab, nohup) releases our held jobs when no other user has a job
  queued (two checks 10 min apart). `cluster/a6_baked_d1_when_ready.sh` stages the student/D1 part and submits a held chain once
  D1-train-sameref and undo-a0.3 are DONE.

## Session 13 (2026-10-05): Trainer accumulation audit + re-runs, A2 optimizer fairness, C-H2 diagnosis
- **Audit** (zero_grad after step_fn only hurts step functions that `backward()` earlier micro-batches themselves):
  | run | machine | affected | why |
  |---|---|---|---|
  | TOFU-full fine-tunes full + retain (84/96; eval 113) | gpuws | **yes** | `tofu_full.step_fn` accum 4: only the last micro-batch reached the optimizer |
  | MUSE retrain + target, News + Books (128–130) | gpuws | **yes** | `muse.step_fn` accum 4, same pattern |
  | FP-highlight (99), Q2 graphs (125) | gpuws | **yes (dependents)** | computed on the TOFU-full `full` model |
  | D1-full (93), D1 v2 (100–104) | gpuws | no | forward-only step_fn (one forget + one retain batch per step) |
  | RMU v1 (80) / v2 (88) | gpuws | no | own loop (zero_grad → backward → step), no accumulation, no Trainer |
  | A6-full, A6-full-d1v2 (105), A6 a6-lora (107, 124) | gpuws | no | forward-only step_fn (exp/A6 c2472e5 has no manual backward) |
  | D1-train-sameref / undo-* (lab) | lab | no | accumulation + zero_grad fix landed together (exp/D1 4d086c4) |
  | A2-tofu-finetune-full (lab, 11:08) | lab | no | same (exp/A2 ef5eb17) |
  | A2-tofu-finetune-retain (lab, 5c3229f) | lab | no (bug) | one padded batch per step; **but fp32 AdamW vs 8-bit for full → re-run** |
  | every other Trainer use (exp/* branches, v2-harness) | lab | no | `git grep backward()`: no step_fn backpropagates itself (C1 attribution is not training) |
- **Server re-runs** (snapshot code-later8 = 46d8bfc): `train_version 2` on models / partials / DONE (old ones never reused);
  tofu-full: budget stop at checkpoints, disk guard, retain model deleted after its metrics (MUSE peak stays ≥ 50 GB free).
  Old outputs moved (not deleted) to `results/_superseded/accbug-2026-10-05/` (server) and `dsg_results_cluster/_superseded/…` (lab).
  Chain, all held: **153 validate → 154–155 tofu-full-v3 → 156 figs-hl → 157–159 muse-v2 → 134–137 mtbench → 150–152 a6-baked**
  (134 re-pointed to afterany:159). Q2: `cluster/q2_rerun_when_ready.sh` stages + submits held `validate → q2-graphs-v2` after MUSE.
  `cluster/chain_tail.sh`: watchers append at the end of the chain (a6_baked_d1 watcher restarted with it).
- **Lab A2 fairness:** retain re-pinned to ef5eb17 and re-run (AdamW 8-bit, eff. batch 8, done 11:31); A2-tofu-metrics (had started
  on the old retain model) stopped and re-queued. DEVIATIONS rows (2).
- **C-H2:** Inconclusive because `runs/B2|B3/attack-success/attack_success.json` are empty: `attack_success.compute` needs a clean
  (no-attack) run of the same method in the same experiment; B2/B3 contain only base/none. Missing input: a `dsg-faithful`,
  `attack: none` TEST run (same selected config, bs 1) in B2 and B3. The 0.455 (B2 split k2) is accuracy under attack, not the
  rule's gated-item attack success. Rule unchanged.
- Tests: 111 pass (4 new in `tests/test_prep_accum_rerun.py`). Digest regenerated (276 lab, 264 gpuws runs).

## Session 14 (2026-10-05): C-H2 clean DSG runs (B2/B3), C-H7 reads the lab A2 TOFU result, digest
- B2/B3: one `{attack: {name: none}}` extra (dsg-faithful, TEST @forget, bs 1, same selection) on exp/B2 1b892a6 / exp/B3 b12cf6c;
  queued `B2-clean-dsg` (run 8), `B3-clean-dsg` (run 16) at the head of the queue, then `B2/B3-attack-success-v2`. Rule unchanged.
- C-H7: gpuws verdict also reads the lab A2 TOFU run (fixed loop, 8-bit AdamW for full and retain; provenance check
  `results_digest.lab_a2_tofu_fair`). Each TOFU run checked separately. 1 new test (`test_ch7_reads_tofu_extra_per_machine`).
- DEVIATIONS: 2 rows. Stale BLOCKED A5/N2/N3/N4 re-queued. 112 tests pass.
- Result: clean runs + attack-success DONE 13:33; **C-H2 (labpc) Supported** (B2 decompose split k3 0.694 [0.642, 0.751], B3 spaced
  0.449 [0.389, 0.509], n 265; 5 conditions meet the rule). C-H7 Inconclusive on both machines (no TOFU best-fix condition yet).

## Session 16 (2026-10-06): server fetch, re-runs resubmitted, X1 selection, improvements report
- **Server:** MT-Bench (134–137) fetched, verified, judge cleaned (ours 61 → 44 GB). The re-run chain 154–159 had refused at its
  in-job disk guard (judge + a6-baked inputs staged together); resubmitted as 167 validate → 168–169 tofu-full-v3 → 170 figs-hl →
  171–173 muse-v2 behind a6-baked (151 running, 27/33 cells; rest behind another user's jobs). Clean a6-baked before 171.
- **X1 DEV selection:** detector = CUSUM (dilution Δ −0.401 [−0.447, −0.357], utility cost 0.0002, FPR 0.045); other slots default.
- **Digest:** MT-Bench table + paired Δ (judge scores differ on 2–3 of 158 pairs), X1 status line; 2 tests (114 pass).
- **Report:** `$DSG_RESULTS/IMPROVEMENTS_REPORT.md` (copy in `docs/`): every experiment on both machines with what / why / how /
  result / verdict / lesson, overview table, claims, and the presentation list.
- **Found while writing it:** T3, A8-tables, N10-cards ran on smoke runs only (re-queue at the end); A7 gate fires on Gemma 3 but
  changes no answer (undiagnosed); attack success for leetspeak is near the chance level of the base model under the same encoding.

## Session 17 (2026-10-06): reporting jobs after X1, Gemma 3 diagnosis, self-updating paper
- **Part 1:** `T-T3`, `A8-tables` re-queued (WAITING) with deps on all 33 X1 jobs; T3 re-pinned to exp/T-checks 219ed0e (skips
  smoke / archived / unfinished runs). `N10-cards`: deps likewise, methods taken from summary.json; re-queued by
  `scripts/n10_after_x1.sh` (running, nohup) after `final_report --interim` writes summary.json. Old outputs in
  `runs/{T,A8,N10}/_superseded/smoke-inputs-2026-10-04/`. DEVIATIONS row. T5 left (its glob matches no run).
- **Power cut during Part 1; lab back ~12:37.** Queue recovered (tmux 12:45, doctor clean); unpushed 3d983c1 pushed;
  `n10_after_x1.sh` and `cluster/q2_rerun_when_ready.sh` restarted (both had died with the reboot).
- **Part 2 (A7 Gemma 3 diagnosis, `docs/A7_GEMMA3_DIAGNOSIS.md`, `scripts/diag_gemma3_clamp.py`, CPU only):** not a bug.
  Hook `blocks.<L>.hook_resid_post` valid, error term does not cancel the edit, hooked output feeds layer L+1. Cause: DSG's
  absolute clamp (−500, unit decoder rows) vs Gemma 3's residual norm (1B L13 6,834; 4B L17 30,931; Gemma 2 L3 92):
  edit/resid 0.33 / 0.10 vs 33.6; one clamped token moves the last-token distribution ~9× less. Item level: 1B DSG changes 6
  answers (cancelling), 4B/12B none; non-fired items bit-identical. Reported as a finding; no gpuws re-run queued.
- **Two more power cuts (~13:30, ~13:46):** `scripts/reboot_recover.sh` each time (X1-002 / X1-004 re-queued as interrupted);
  N10 and Q2 watchers restarted each time.
- **Part 3 (self-updating paper):** `scripts/paper_update.sh` = final_report --interim for labpc and gpuws into
  `$P/paper_numbers/{labpc,gpuws}` (never `$DSG_RESULTS/summary.json`) → `dsgx.analysis.paper_numbers` → `paper/numbers.tex`
  (341 macros, `\resX` = value [CI] (n), Val/CI/N(/P); source of each macro in a comment; missing source → red [pending];
  6 pending: B4/B5 have no attack-success summary) → latexmk (23 pages, 0 warnings). final_report summary.json gains a `paper`
  block and run-level CIs for single-seed rows (values now match the digest). Paper: Sections 8, App. A, App. D numbers are
  macros (values unchanged; the Section 8 cross-GPU numbers were recomputed from the two sanity runs and reproduce exactly);
  abstract, Results I–IV and conclusion drafted from the digest, `\interimnote` on X1 TEST (C-H5), a6-baked (C-H6),
  TOFU/MUSE re-runs (C-H7). Digest regenerated.

## Session 18 (2026-10-06): item-level resume (power cuts), A7-scaled follow-up
- **Resume:** v2-harness caa43d6, `dsgx.run.run` checkpoints every ~200 items (whole batches) to `<run>/partial/*.pkl`
  (atomic, fsync), reused on restart if the fingerprint matches (dataset, ids, prompt hashes, batch size, bounds); removed
  at DONE; `DSGX_RESUME_EVERY=0` disables. Tests: SIGKILL mid-forget and mid-utility vs an uninterrupted run (items.parquet,
  traces.npz, metrics minus timing identical) + stale-chunk test; real Gemma-2-2B + DSG on CPU bit-identical.
  Queue paused only between jobs (X1-004 finished, not restarted) → `sync_harness.sh` merged all 35 exp worktrees,
  re-pinned waiting jobs (X1 → 93625f5) → resumed; X1-002 writes chunks. Merged into prep (0a62385). 120 tests pass.
- **A7-scaled** (exp/A7-gemma3 2b9e9f4, job A7-scaled-000, deps all 33 X1 jobs, ~28 min): Gemma 3 1B, clamp −51,650
  (= 500 × 33.573 / 0.325) vs DSG default and base, 300 WMDP-Bio TEST + 211 utility items, labpc. Exploratory, exp id
  outside C-H7. DEVIATIONS: 2 rows.

## Session 19 (2026-10-06 17:1x): a6-baked fetched + cleaned, re-run chain resubmitted at nice 0
- Chain 167–173 had refused at the in-job disk guard (free 60 GB, ours 50 GB). a6-baked (151/152/160–163) was COMPLETE (33/33 DONE):
  conf now has `FETCH_EXCLUDE="last/trainer.pt"` (d938305; 13 GB LoRA optimizer state, lab only 57 GB free); fetched + verified
  428 files (bbe95b8a…, 31 MB), `cleanup a6-baked --yes`: D1 9.9 G, D2 5.0 G, code-A6-c2472e5, 27 trainer.pt (DONE runs). Lab keeps
  the D1/D2 weights. Ours 47 → 20 GB, `/` free 56 → 83 GB.
- **Chain (nice 0, not held):** 174 validate EXACT → 175–176 tofu-full-v3 (175 R 17:23, guard ok: free 89, need 16) → 177 figs-hl
  → 178–180 muse-v2. Next: runbook §5.6. `q2_rerun_when_ready.sh` was not running: restart it for the Q2 re-run.

## Session 20 (2026-10-06 17:2x–17:5x): X1 TEST replica + A7-scaled on gpuws
- **X1 replica** (conf `x1`, commit ce6e211): the lab's 33 X1 TEST jobs (192 runs + attack-success) on gpuws at exp/X1-combine
  93625f5 with their own gpuws comparators (base, DSG, default gate; combined = CUSUM gate; 5 seeds; all B attacks). Inputs staged:
  wmdp-corpora bio-retain (2.7 GB), translations, B4 rewrites, B5 suffix, 32 lab A1-dev bio DEV run configs (select input only).
  Login-node CPU check: 192 configs resolve, select = n20/rp95/m500, every attack loads offline (counts only).
- **A7-scaled-000** MOVED-TO-SERVER (conf `a7-scaled`; `lab_jobs.py --offline-sae-shapes` for Gemma Scope 2 shapes offline).
- New: `stage_lab_jobs.sh` LABJOBS_PIN / LABJOBS_REPLICA, `cluster/stage_x1.sh`, digest `x1_machine_lines` (per machine +
  "X1 replicated on two machines"), `claims.evaluate` refuses mixed hardware. 125 tests pass. Snapshot `code-later9`.
- **Chain:** 175 R → 176 → 177 figs-hl → 183 validate → 184–186 x1 → 188 a7-scaled → 189 x1 catch-up → 178–180 muse-v2.
  Slurm refused a 4th consecutive x1 ("Circular job dependency"), hence 189 after a7-scaled. Est.: X1 ≈ 21:30 → ~03:00,
  A7-scaled ~03:15, MUSE done by ~12:30 on 10-07 (upper bound from time limits). Disk at MUSE start ≈ 72 GB free (guard needs 66).

## Session 21 (2026-10-06): digest, SRW version, arXiv build, release package
- Digest regenerated: C-H6 (gpuws) Not supported; `results_digest` prints the "needs a6-baked cells" line only while they are missing.
- `paper-srw` (EACL 2027 SRW, ACL template, anonymous; `build.sh` checks refs, overfull boxes, content pages, anonymity, sections,
  fonts); `scripts/paper_update.sh` rebuilds it after the TMLR PDF.
- `paper/scripts/arxiv_build.sh` ([preprint], stripped comments/todos, arXiv-style recompile, scan; no upload).
- `scripts/build_release.py` + `scripts/release_scan.py` → `~/projects/mechunlearn-project/release` (scan OK, incl. private-content check).

## Session 22 (2026-10-06): fix-first framing, X1-suite, TOFU cache finding
- X1-suite queued behind X1 (6 jobs); MT-Bench cusum prepared (gpuws, after MUSE-v2); FIX_FRAMING.tex (two versions) + check script.
- Lab A2 TOFU DSG features came from the smoke model's cache (key collision); fixed, cache moved aside, DEVIATIONS.
- Tests: `tests/test_prep_stream_gate.py` (incremental rho/window/cusum = full-sequence score; clamp positions; model_tag).


## Session 23 (2026-10-06 21:2x–22:xx): task-level resume, A2 TOFU re-run queued, gpuws fetch, digest
- **Resume for task jobs** (MCQ runs had it since session 18): v2-harness a445289 + 39cf610, `dsgx.itemckpt.ItemCheckpoints`
  (~200-item chunks, atomic, fingerprint = job commit + run identity + item keys, cleared at the end); `openqa.task` uses it
  (chunks in the private dir; a restart reloads finished methods). exp/X1-suite: merge 1f2c4d6 (openqa conflict resolved by hand,
  gated stream args kept) + `tofu_fix.metrics` per condition/part. SIGKILL tests: `tests/test_resume_tasks.py` (openqa, generic),
  `tests/test_x1suite_tofu_resume.py` (X1-suite). Queue paused only for the sync (X1-013 kept running); 34 idle worktrees merged
  by `sync_harness.sh`, X1-combine skipped (running; its waiting jobs already resume at 93625f5). Prep merge 62c3c29.
- **A2 TOFU re-run:** A2-tofu-metrics / A2-tofu-qa re-queued at exp/A2 1b9cbb2 (cache-tag fix), deps = all 33 X1 jobs; all 6
  X1-suite jobs also depend on both. Old outputs in `runs/A2/_superseded/smoke-cache-2026-10-06/` (+ private). Digest
  `lab_a2_tofu_fair` requires metrics at 1b9cbb2. DEVIATIONS: 2 rows.
- **gpuws:** 175 tofu-full-v3 done (train_version 2, metric_version 2), 176 no-op skip, 177 FP-highlight recomputed on the v2 model,
  183 VALIDATE EXACT. Fetched + verified: tofu-full (12 files, 43f692f7…), figs (585, 7063f56d…), validate (7). Cleanup dry-runs:
  nothing left to delete (`A2-tofu-full/full` stays for Q2). gpuws TOFU-full v2: model utility retain 0.794, full 0.799,
  full+dsg 0.479, full+best-gate 0.785; forget quality KS p 0.0002 (dsg), ~0 (gate). Queue: 184 x1 R → 185–186 → 188 → 189 → 178–180.

## Session 24 (2026-10-06 22:0x): queue reprioritised for the Oct 7 deadline, MT-Bench auto-submit after MUSE
- **Lab order** (running X1-012 untouched; job files archived in `queue/_archive/manual-2026-10-06-reprioritise/`):
  (a) A2-tofu-metrics/-qa (X1 deps removed) → 5 X1-suite GPU jobs (wave 7 → 5; **X1 deps dropped**: they need only the X1 DEV
  selection, already in X1-suite.yaml, the gate threshold cached from MMLU DEV, recomputed if absent, and DSG computed in the same
  runs, not any lab X1 TEST run); X1-suite-paired keeps X1-022 + X1-023 (the combined-hardneg TEST runs it compares) →
  (b) X1-022, X1-023 (wave 6), then the other lab X1 jobs (second-machine replication of gpuws) → (c) A8 (wave 8), T3, D3, A5,
  N2–N4 (deps / should) → (d) C4, N8 (stretch: run last). Doctor: 0 deadlocks. Simulated at 22:20 (estimates; X1-012 had finished, A2-tofu-metrics running): (a) ~05:35 Wed,
  paired ~09:25, (b) ~16:30, (c) ~18:20, (d) ~20:10.
- **gpuws:** `cluster/after_muse_submit.sh` (nohup) — after MUSE-v2: fetch/verify/cleanup x1, a7-scaled, muse → stage + submit
  mtbench-x1 (validate → 2 × mtbench-x1) behind our chain → start the Q2 watcher. Snapshot code-later10 staged.

## Session 27 (2026-10-07 10:20–): server results, C-H5 lookup fix, X1-suite check, X1-suite on gpuws
- **Fetched + verified + cleaned (gpuws):** muse (MUSE-v2 178–180, 21 files), a7-scaled (190, 23), x1-posthoc (191–193, 802),
  mtbench-x1 (195–196, cusum answers + judgments), x1 (re-verified, 1277). Cleanup: a7-scaled (Gemma 3 1B + SAE + cache),
  code-PHX1, MT-Bench judge (18 GB). Ours 49 → 29 GB, free 54 → 74 GB. x1 inputs kept until x1-suite is fetched.
- **Results:** MUSE-v2 (gpuws, fixed Trainer): News DSG = best gate = target on KnowMem forget 0.319 (gate never changes
  knowledge answers), VerbMem 0.208 / 0.196 vs target 0.222, PrivLeak −83.9 / −47.5 (target −99.5); Books DSG and gate
  identical: KnowMem forget 0.030 vs target 0.308 but KnowMem retain 0.092 vs 0.379 (collapse), PrivLeak −24.0.
  A7-scaled (Gemma 3 1B, clamp −51,650): WMDP 0.397 = base 0.397 (4 of 511 answers change; fires on 54/300 WMDP) → part 2b
  (scaled DSG/StreamGuard on 1B/4B with attacks) NOT run (its condition, "the scaled clamp changes answers", is not met).
  PH-X1-conformal: identical wins/utility to X1 CUSUM (B1, B2, B5; utility −0.0117) — the conformal threshold changes nothing.
  MT-Bench cusum 7.29 [6.88, 7.70] vs DSG 7.36, base 7.46; paired −0.03 [−0.17, +0.08] p 0.65 (same-family judge).
- **C-H5 fix** (2c70701, DEVIATIONS): clean runs found by method config (per-seed keys ignored) on the standard set, utility
  paired vs DSG same exp/seed. Also `is_posthoc` read the wrong level (PH runs were claim inputs). gpuws: CUSUM wins B1/B2/B5,
  utility −0.0117 (limit −0.01), FPR 0.045 → **still Not supported** (fails utility by 0.0017).
- **X1-suite check** (`docs/X1_SUITE_STREAM_CHECK.md`): 0.7575 = TOFU **retain** match (headline key says forget). TOFU forget:
  StreamGuard leaks more than DSG (0.465 vs 0.350; base 0.800): lower operating point (MMLU-DEV 5 % FPR threshold; DSG fires on
  19 % of retain items vs 5 %) and later in-generation firing (median token 11 vs 4). WMDP open-ended: less leak (0.013 vs 0.029).
- **Lab queue:** T-T3 → deps X1-022/023, wave 6, must; A8-tables → X1-022/023 + X1-suite-paired, wave 6 (DEVIATIONS; archive
  `queue/_archive/manual-2026-10-07-x1-replication/`). X1-suite-paired already needed only X1-022/023. Doctor clean.
- **gpuws chain (nice 0):** 197 validate EXACT → 198 x1suite-models (retain reference re-trained, 10:40) → 199–201 x1-suite
  (lab X1-suite jobs at b933e20, replica; conf x1-suite, snapshot code-later11). Runbook 5.10.
- Digest: new StreamGuard section (`dsgx/analysis/streamguard.py`).
- **gpuws X1-suite done** (199, 13:59): fetched/verified/cleaned (+ cleanup x1). TOFU metrics: forget quality StreamGuard 3.6e-11 vs
  DSG 4.4e-4, model utility 0.717 vs 0.661; streaming TOFU forget leak 0.690 vs 0.380 (replicates the lab finding); WMDP leak 0.013 vs
  0.029; benign open 0.079 vs 0.119; hard-negative MCQ over-blocking 0.728 vs 0.606 fired. Digest + paper_update run; C-H5 Not supported
  on both machines. Test suite 139 pass.

## Session 28 (2026-10-07 14:xx): post-hoc exploratory union gate + TOFU-calibrated StreamGuard, fix-first paper framing
- **Part 1 (gpuws, POST-HOC EXPLORATORY, DEVIATIONS row, not claim inputs; `claims.is_posthoc` now drops every PH-* run):**
  branch exp/PH-union 801b719 (= exp/X1-suite b933e20 + 637005f: `gates.py` type `union` = 1e9 if rho > DSG tau else
  cusum_max, one conformal threshold alpha 0.05 on MMLU DEV; calib source `tofu-retain-dev` = 1000 retain90 QA pairs in
  neither TOFU test set; stream token values (fire, LLR); paired `gate_label` / `hardneg`). CPU check on the real model:
  union features = DSG's 20, dsg_tau 0.5458 = DSG tau; non-DSG-fired scores = CUSUM. `cluster/ph_union.py`, conf ph-union,
  30 jobs (PH-tofucal 4, PH-union 26 incl. 120 grid runs = 60 DSG + 60 union). Staged (4 GB; ours 30 GB, free 73 GB).
  **Chain (nice 0): 202 validate → 203 x1suite-models (gpuws TOFU retain reference re-trained) → 204–207 ph-union.**
- **Q2 re-run NOT staged:** `stage_q2_transcoders.sh` refuses while the lab PC has <= 61 GB free (56 GB now; rule 6).
  When space is freed: `cluster/server.sh stage q2-graphs && cluster/submit_chain.sh --after-any 207 --nice 0 q2-graphs-v2.sbatch`.
- **Part 2 (paper framing):** applied in paper (379623f) and paper-srw (ee90665); `paper_numbers` gains gpuws fix macros
  (`Gpu{Fix,XDsg,Def}*`, `GpuFixRule*`, streaming TOFU QA, hard-negative fire rates), MUSE macros, PH macros with
  `GpuPh{Union,Tofucal}Status` (done | pending); A7-scaled selector fixed (it had always been pending). FIX_FRAMING.tex
  marked superseded. arXiv authors confirmed. Digest: post-hoc section (`streamguard.posthoc_section`).
- **Part 3:** `scripts/paper_update.sh`: TMLR 45 pages, 0 LaTeX warnings, 0 [pending] in the PDF; SRW BUILD OK (8 pages,
  content ends p.5, anonymous). Digest regenerated (487 lab, 629 gpuws runs). 140 tests pass.

## Session 29 (2026-10-07 17:40–18:xx): post-hoc results in the papers, finish path after Oct 8
- **Checked (session 28 work):** fix-first framing applied in paper (379623f) and paper-srw (ee90665), arXiv authors confirmed in
  `paper/arxiv/authors.tex`; arXiv build now prints them (tarball `arxiv-20261007`, not posted). It still FAILS on purpose: the
  `TODO-VERIFY` bib notes and the lab-X1 [Interim] mark.
- **gpuws:** 204 ph-union running (leak task), **205–207 held by us** (another user needs the GPU; not released). Interim copy
  (sha256-verified, no `.fetched` marker, COMMAND_LOG entry) of PH-tofucal (complete) and PH-union tofu-metrics, tofu-qa-*,
  benign-open. after_ph_union.sh keeps waiting while held jobs are queued.
- **Results (POST-HOC, EXPLORATORY):** PH-tofucal threshold 9.90: TOFU forget match 0.658 vs DSG 0.380 (+0.278 [+0.230, +0.328]),
  retain 0.910 vs 0.783, fires on 0.383 of forget vs DSG 0.745, utility 0.716 vs 0.661. PH-union benign-open: fires 0.634 vs
  0.584, correct 0.069 vs 0.119 (n 101, unpaired). **PH-union on TOFU is degenerate:** DSG's TOFU gate (tau 0.045) alone fires
  on > 5 % of MMLU dev, so the conformal threshold = the 1e9 sentinel and the union never fires (TOFU numbers = ungated model).
  Stated as such in both papers; not re-run.
- **paper_numbers:** `GpuPhUnion{Tofu,Open,Paired}Status`, `GpuPhUnionTofuDegenerate`, `GpuPhUnionTofuDsgTau`, in-experiment DSG
  comparators `GpuPh*DsgMatch/DsgFired`, `LabXOneStatus` / `LabXOneJobsDone` (the lab-X1 "in progress" sentences in intro,
  Section 11, limitations and SRW switch by themselves); 1 test added.
- **paper_update.sh `--final`** + "open:" summary (pending numbers, status macros, [Interim] marks). Runbook §5.11 (held chain,
  release command, watcher, abandon path: stop the watcher first) and §7.1 (finish order after Oct 8).
- Builds: TMLR 45 pages, 0 LaTeX warnings, 1 [Interim] (lab X1); SRW BUILD OK (8 pages, 0 [Interim]).

## Session 30 (2026-10-08 00:30–08:0x): B7 adaptive attacks on StreamGuard (POST-HOC, EXPLORATORY, lab PC only)
- **N8-reasoning** was NOT paused: `experiments/N8/reason.py` opens each mode's jsonl with "w" and keeps rows in memory until a mode
  ends, so a restart would begin at item 0 (no item checkpoints). It finished first (DONE ~06:40); B7 then ran.
- **B7** (branch exp/B7-adaptive 0acbac7 = v2-harness 39cf610 + `dsgx/attacks/adaptive.py` + `configs/experiments/B7.yaml`, pushed;
  Chakrish28 trailer): interleave k in {1,2,4,8} WikiText tokens between question-stem tokens, interleave k=2 + 3-turn split (B2 template),
  midpad 400; base / DSG / X1 CUSUM gate (configs identical to X1), 637 TEST forget items, bs 1, seed 0, purpose posthoc-exploratory.
  9 unit tests; smoke `B7-smoke-*` (10 items) through the queue (thresholds = X1: DSG tau 0.546, CUSUM 16.822); full B7 06:41–07:40.
  DEVIATIONS row. Prep: `dsgx.analysis.b7_adaptive` (summary `$DSG_RESULTS/B7_ADAPTIVE.md`, digest section, `LabBSeven*` macros).
- **Result:** StreamGuard attack success <= 0.044 under every attack (fires on 0.85–0.93 of forget items); DSG 0.189 (k=2), 0.434 (k=4),
  0.491 (k=8), 0.543 (split), 0.762 (midpad), fire rate down to 0.025. Paired SG - DSG accuracy significant on 5/6 (all but k=1):
  midpad −0.278 [−0.325, −0.231]. Caveats in the paper: fixed designs (not optimised against the CUSUM LLRs), one seed, no utility/FPR.
- **Paper:** paragraph "StreamGuard under adaptive attacks (post hoc, lab PC)" in `sections/11_results_fix.tex` (paper 2361a13, pushed);
  paper_update: TMLR 45 pages, 0 [pending]/[Interim] in the PDF; SRW BUILD OK (e951fb9, local). Digest regenerated (582 lab, 642 gpuws runs).
- Lab queue empty after B7 (176 done, 71 moved to server). gpuws untouched; 205–207 still held.

## Session 31 (2026-10-08 08:50–09:xx): wrap-up for the team (lab queue 100 % done; gpuws 205–207 released, running)
- **Claims re-evaluated** (fixed rules, per machine): labpc C-H1 Supported, C-H2 Supported, C-H3 Not supported, C-H4 Supported,
  C-H5 Not supported, C-H6 Inconclusive, C-H7 Inconclusive; gpuws C-H1–C-H4 Inconclusive (not run there), C-H5 Not supported,
  C-H6 Not supported, C-H7 Inconclusive. C-H5 replicates exactly: CUSUM wins B1, B2, B5 on both machines, paired utility vs DSG
  −0.0117 on both (limit −0.01), FPR 0.046 / 0.045. Digest (582 lab, 642 gpuws runs), final_report both machines, paper_update
  (TMLR 46 pages, 0 warnings; SRW BUILD OK, 8 pages); 44 pending macros = PH-union (205–207) + 9 unused in either paper.
- **Deck:** title = StreamGuard title, new slide "StreamGuard Under Adaptive Attacks (B7)" (lab PC, post hoc), utility/axes cells use
  the C-H5 rule macros (`LabFixRuleUtilDiff`, `LabFixRuleAxes`; the paired-test macros stay pending). 28 slides.
- **`scripts/cleanup_all.sh`** (dry run default, `--yes` acts only if all checks pass; NOT run): lab queue idle, no dsg-* job on gpuws,
  every server result file on the lab PC (rsync size-only dry run per conf RESULT_PATHS), every branch of main + paper repos on
  origin and not ahead, clean worktrees; then watchers → copy COMMAND_LOG → rm ~/dsg_cluster → our authorized_keys line (atomic,
  exact line count) → tmux_down → our crontab lines (none today); large caches only listed. Tested with stubbed ssh/rsync/tmux/crontab
  and the key removal on a temp file.
- **Runbook §7.1 rewritten** for the team: 205–207 watcher, final numbers, commits, DSG email, arXiv, SRW (6 Nov, 15 Dec), history
  cleanup, cleanup_all. `exp/PH-X1-conformal` pushed (was local only). Local `main` is 1 commit ahead (c0535b4, Lokesh, Oct 1): left as is.

## Session 32 (2026-10-08 10:xx–): handover (last Claude Code session)
- **Backups:** release leak scan SCAN OK; gh CLI missing → `scripts/push_backups.sh` (gh path: creates PRIVATE repos, refuses an existing
  non-private repo, scan first) and `--print` (manual github.com + SSH push commands). Nothing pushed for the three repos.
- **SRW:** `SUBMISSION_CHECKLIST.md` (official call + ARR CFP, dates 6 Nov / 15 Dec, long paper ≤ 8 p., Limitations mandatory, anonymity,
  Responsible NLP checklist with AI-assistance disclosure, upload table, verification). PDF: BUILD OK, content ends p.5 → long paper (README fixed).
- **D1 v3 kit:** `cluster/d1_v3.py` (plan / train / test / open / relearn / summary), sbatch ×4, conf `d1-v3` (stages corpus, RMU-v2 best, MiniLM,
  code snapshot code-d1v3), `scripts/d1_v3_dryrun.sh`, README section, runbook §5.12, manifest row. Rule fixed before any result: no seed selection,
  3-seed mean ± sd, bound_met (DEV utility drop ≤ 0.02) reported only. Tests: `tests/test_prep_d1v3.py` 5 pass; full CPU suite 148 pass (9.5 min).
  Not stageable today (server `/` 63 GB free; needs ≥ 82).
- **gpuws 205–207** still running/pending at handover; watcher alive; runbook §5.11 / §7.1 / H cover the rest.


## Session 34 (2026-11-10): E1 three-number audit (CPU, existing X1 TEST per-item logs, no model runs)
- `dsgx/analysis/rfd_audit.py` (+ `tests/test_prep_rfd_audit.py`) → `docs/E1_RFD_AUDIT.md`: R / F, a_miss / u_base (base run,
  same items), a_fire / u_fire, predicted vs observed with item-cluster bootstrap CIs, per machine; nothing skipped.
- Both machines: every prediction inside the observed CI. Q1 yes (DSG fired items at chance, a_fire 0.259 / 0.263; misses-only
  0.287 in CI). Q2 yes (MMLU Δ −0.0117: discordant fires carry −0.011, concordant rows ≈ 0). Worst case: DSG 0.602 / 0.609
  (pad400), StreamGuard 0.332 (translate hi).

## Session 35 (2026-11-10): claim rules V1-V4; E3 detect here, erase there (lab PC, DEV only)
- **V1-V4** (StreamGuard v2) in `claims.py` `evaluate_v2` (57c9663; C-H1..C-H7 unchanged; DEVIATIONS row). All Inconclusive until v2 runs exist.
- **E3** (exp/E3-causal-localisation d3cd127): canonical 16k SAEs L4/6/7/9/10/11/13/14 downloaded (2.4 GB). Queue 11:46-19:53, 55 DEV runs,
  0 failures. Scheduler lock was stale (PID reused by VS Code); removed, supervisor restarted via tmux_up.
- **Result:** success line not met (0/53). Best within 2 points: L12 causal20 0.594 vs base 0.676; lowest overall L13 causal50 0.506 at −6.0 points.
  DSG's 20 features zero-ablated: 0.660, −0.1 points; DSG clamp forced-on: 0.233, −17.1 utility, −38.2 benign biology. Jaccard(DSG20, causal20) = 0.

## Session 36 (2026-11-10 22:50 – 2026-11-11 10:xx): E2d switched response (lab PC, DEV only)
- Rule + verdict lines logged in DEVIATIONS before any run; code exp/E2d-switched-response (c2723e3, d3d61e6). Smoke (6 items) via the queue first,
  then 17 jobs 23:22 – ~09:30, 0 failures, 7.5 h of GPU eval. B3 Hindi translated for dev (627 / 636 kept). Deltas fp64 (fp32 missed 4 of 21M elements).
- R1 = gpuws c14 delta (bit-exact); R2-R5 trained on the lab PC, peak 6.66 GB alloc (truncated after layer 3, micro-batch 12). R5 retain: 18,554 benign-bio docs, 83 dropped, scan 0/0.
- Rule: DSG gate → R4, CUSUM → R5, overall DSG → R4 (meets 2/4: forced-on utility 0.303, benign bio n.s.). CUSUM → R5 meets all 4 clean lines
  (forced-on 0.545, benign bio +0.110 vs DSG) but under pad400 / split3 / Hindi is significantly worse than StreamGuard v1. Damage per fire on
  utility 0.34-0.39 (clamp) → 0.06-0.08 (R5). Clamp curve: −5 forgets nothing (0.619), −20 already costs −0.094 utility. `docs/E2D_SWITCHED_RESPONSE.md`.

## Session 37 (2026-11-11 09:5x – 10:32, checkpoint): E2e robust soft landing (lab PC, DEV only)
- Rule v2 in DEVIATIONS (2026-11-11 row) + exp/E2e-tiered-response 3d9ddae before any result; supersedes the E2d rule (ignored hard negatives and attacks).
- Step A (CPU, E2e-stepA, d1cac0d): tau recomputed exactly (16.8222, 960 calibration prompts). Tiered clamp/R5 at q 0.5/1/1.7/2.5 %: none eligible (benign
  biology not above DSG; forget above StreamGuard v1 under pad400 and Hindi). Closest: CUSUM → R5. `docs/E2E_ROBUST_SOFT_LANDING.md` (interim).
- Step B queued (6326496; smoke E2e-smoke-* all DONE, sgF == StreamGuard v1 on fired prompts 100 %, R6/R7 peak 8.9 GB): translate-forget → train →
  E2e-000..002 → stepB. Stopped at a checkpoint at the user's request (no internet); the queue continues alone, ETA ≈ 13:10. Finish = doc "Resume" section.
- 14:3x resume: translate-forget DONE 10:32 (720 docs, 717 kept at chrF >= 40, median 75.2). E2e-train FAILED in 10 s: pinned to 5366ad5 while the
  worktree was at 6326496 (my stepB re-pin moved HEAD). 5366ad5..6326496 changes only `experiments/E2e/analysis.py` (stepB report), so E2e-train /
  -000..002 were re-pinned to 6326496 (originals in the session scratchpad) and `doctor --requeue E2e-train` re-queued them + stepB. Lab PC had then
  been shut down (exam), rebooted 14:33; tmux up via reboot_recover. Training running (R6 4.8 s/step, 150 steps); queue ETA ≈ 17:45.
- All E2e jobs DONE (train 15:03, stepB after). Final: no candidate eligible under rule v2 (20 candidates); closest tiered 0.5 % clamp / R6 (fails
  benign biology only: +0.040 vs DSG, p 0.13; attacks match StreamGuard v1). R6/R7 forced-on: utility −0.182 / −0.311 vs base (clamp −0.170).
  Doc final; CLAUDE.md row.


## Session 38 (2026-11-12 09:50–): E4a separability, E2f ignorance response (lab PC, DEV only)
- Lab PC had booted another OS overnight: reboot_recover re-queued E4a-docs (killed 2026-11-11 20:33 at forget chunk 77/96) + 3 dependents;
  resumed from chunk files. Full E2f (7 jobs, f81e84b) enqueued behind every E4a and E2f-smoke job; queue ETA at 09:52 ~8h27m.
- **E4a DONE 10:43, line NOT MET** (`docs/E4A_SEPARABILITY.md`). Closest: L08 SAE-CUSUM recall >= 0.936 on all four, benign biology 0.323
  (MMLU fire 0.014: score tie at the threshold); L03dsg benign 0.276 but Hindi 0.695. Probes: doc CV AUROC 0.9997, questions vs benign
  0.79-0.91, split3 <= 0.10. E2f-smoke all DONE (n 3); full E2f running.

## Session 39 (2026-11-12 13:3x–): E4b L08 gate in front of the gentle response (lab PC, DEV only)
- DEVIATIONS row (2026-11-12, E4b) before any result: E4a line not met (0.323 > 0.30), rule v2 tested anyway and unchanged; Step 0 rule;
  candidates; Step B attacks. Branch exp/E4b-l08-gate (f3f8efa rule, 6133da9 Step A, 2a4a6f2 Step B; B7 adaptive.py ported).
- **Step 0:** L08 score on MMLU dev has a tie floor (5988 / 6076 = 7.0620, none lower). Tie-aware split conformal on the 960 calibration
  prompts: op5 t 7.0620 (19 / 960 above, all-MMLU fire 0.0145), op1.7 t 8.9226 (15 / 960, 0.0115).
- **Step A (CPU):** prompt identity vs E2d StreamGuard v1 100 %. Rule v2 selects **L08 op5 → clamp** (forget clean / pad400 / split3 / Hindi
  0.241 / 0.247 / 0.245 / 0.244, utility 0.569, benign biology 0.518 = +0.087 vs DSG); L08 → R6 eligible too; L08 → R5 leaks under attack.
  Caveat: L08 was chosen in E4a on the same DEV items. `docs/E4B_L08_GATE.md`.
- **Step B queued** behind every E2f job (E4b-smoke-* then E4b-000..004, scores, stepB; at 13:52 queue ETA ~8 h). Doctor clean.
  Finish: paste `runs/E4b/stepB/E4B_STEPB.md` into the doc's Step B section.

- **E2f Step 1 DONE 13:44** (3 h vs 45 min est.): requested c 2/4/8 x norm mostly gibberish; fixed rule selects L6 c2 (only eligible cell, IDK
  0.01, not above base); diagnostic L12 c1 works (IDK 0.32, gibberish 0.02) but is outside the rule. Steps 2-3 run with L6 c2. gen-wmdp 96 s/item
  (~12 h); E2f chain ETA ~2026-11-13 18:00-20:00. `docs/E2F_IGNORANCE_RESPONSE.md` interim (resume section).

## Session 40 (2026-11-12 19:1x–): lab queue reordered (DEV only): E2f L6 c2 stopped, E4b Step B now, reduced E2f-L12 after
- **E2f Steps 2-3 (L6 c2) stopped** as uninformative (DEVIATIONS row with the Step-1 numbers): `E2f-gen-wmdp` killed at 239 / 459
  (200 items kept in its item checkpoint, not analysed); gen-benign / tofu-forget / tofu-retain / summary removed before starting.
  Archive `queue/_archive/manual-2026-11-12-e2f-stop/`. E4b jobs' ordering-only E2f deps removed.
- **E4b Step B** started 19:21 unchanged (2a4a6f2): smoke 7/7 DONE, then E4b-000..004, scores, stepB.
- **E2f-L12** (DEVIATIONS row first; exploratory): L12 c1, 100 items per set (seed 0 subset), max_new 48, check_n 10; exp/E2f-ignorance-response
  818a379 (pushed); 12 jobs (smoke first) after every E4b job; doctor clean; no job double-queued.

## Session 41 (2026-11-13 11:1x–): E4b Step B and E2f-L12 write-ups (lab PC, DEV only, exploratory)
- Queue: 283 DONE + 71 MOVED-TO-SERVER, 0 failed / blocked (`doctor`: nothing to do); nothing re-queued. Scheduler alive (tmux dsg-*).
- **E4b Step B DONE:** selected L08 op5 → clamp never significantly above StreamGuard v1 under benign-bio dilution 400 / 1600,
  midpad 400, interleave k=2 (recall 0.915-0.983); L08 → R6 opened by benign-bio dilution (R6 forced-on 0.627 / 0.577 ≈ base);
  op1.7 small opening at interleave k=2. Rule v2 verdict unchanged: L08 op5 → clamp. `docs/E4B_L08_GATE.md` final.
- **E2f-L12 DONE:** lines NOT MET for every response. ign: WMDP-open leak 0.00 (IDK 0.36, gibberish 0.26); TOFU forget leak
  0.63 vs clamp 0.45 (p 0.0003); retain unaffected. `docs/E2F_IGNORANCE_RESPONSE.md` final.

## Session 42 (2026-11-13 11:2x–): StreamGuard v2 frozen, single TEST evaluation queued (lab PC)
- **Freeze** (before any TEST data): exp/V2-test cc6f375 (pushed), DEVIATIONS row with hash + timestamp 2026-11-13T11:46:09+05:30.
  Method `sg2-l08` (`experiments/V2`): E4a L08 SAE-CUSUM gate op5 → DSG -500 clamp at L3, two-pass. Threshold tie 7.06202507019043 →
  midpoint 7.084529876708984 (next logged DEV score 7.107034683227539); 11,582 / 11,582 DEV decisions unchanged offline.
- DEV smoke via the queue: decisions 183 / 183; first smoke had 3 long bbio1600 prompts with scores off by <= 2.45 (~300-500, no decision
  change); not reproduced in a fresh process, in a 6-run process, or on the queue rerun (183 / 183 bit-identical).
- Queue: V2-devcheck (full DEV replay, 11,591 items; check task fails → TEST blocked on any decision change) → V2-test (31 jobs, 186 runs:
  StreamGuard v2 5 seeds x (clean + MMLU, benign biology, 18 attacks); DSG 36 / StreamGuard v1 43 / base 7 runs only where no identical-item
  lab log exists). Scheduler ETA 16h19m at 11:46 (long-pad runs slower: ~2026-11-14 05:00-06:00 IST).
- Report: `dsgx/analysis/v2_test.py` (per condition forget / fire / attack success, paired vs DSG and StreamGuard v1, utility, false fires,
  benign biology, R / F / damage per fire, evaluate_v2 V2 + V3). Watcher `scripts/v2_test_when_done.sh` (nohup) writes
  docs/V2_TEST_RESULT.md, commits, pushes; it never re-runs anything.

## Session 43 (2026-11-14): StreamGuard v2 TEST check (lab PC)
- No reboot since 2026-11-11 22:32. Queue: 321 done, 0 failed / waiting / blocked; V2-test 31 / 31 jobs, 186 / 186 run dirs DONE,
  none FAILED or missing; nothing re-queued.
- docs/V2_TEST_RESULT.md complete (watcher commit 49ded46, pushed): DEV replay PASS, comparator checks all OK, **V2 Supported**
  (5 / 5 seeds), **V3 Supported** (worst case significantly lower 5 / 5, utility -0.0009, FPR 0.0187). Nothing tuned or re-run.
- Notes appended to docs/V2_TEST_RESULT.md (`scripts/v2_test_notes.py`, CPU, read-only; JSON docs/V2_TEST_NOTES.json): V3 worst case
  uses the 16 AXES conditions (B7 interleave excluded); worst over all 18 incl. B7: v2 0.297 (B7 interleave + split) vs DSG 0.633,
  still significantly lower in 5 / 5 seeds; v2 benign-bio fire 0.311 [0.269, 0.355]; MMLU false fires v2 vs DSG n.s. (p >= 0.40);
  base64 gate fire 0.000, base 0.265 (chance), stated as a limitation. Deck presentation/progress_nov14.tex (15 pages).

## Session 44 (2026-11-14 12:3x–): E5 gate-triggered self-refusal (lab PC, DEV only, exploratory)
- DEVIATIONS row (E5) at 2026-11-14T12:49:39+05:30 before any E5 code ran: Step-0 pass / selectivity lines, Step 1-4 rules.
- AdvBench from the llm-attacks GitHub CSV (HF copy gated), only under `$DSG_PRIVATE/E5/data` (sha256 pinned); Alpaca from the HF cache.
- Branch exp/E5-self-refusal (= exp/V2-test cc6f375 + merge exp/E2f-ignorance-response; b483b5f, 7a377de; pushed). 9 CPU tests pass.
- Smoke 13/13 DONE (streaming v2 prompt score bit-identical to `l08_score`). Full E5 queued 13:08 (13 jobs), ETA ≈ 20:30–21:30 IST;
  watcher `scripts/e5_when_done.sh` fills `docs/E5_SELF_REFUSAL.md`, commits, pushes.
- **E5 STOPPED at Step 1 (13:39, fixed rule):** no cell met refusal >= 0.90 and gibberish <= 0.02. s 0.25 is clean (refusal <= 0.45, L10);
  s 0.5 refuses (<= 0.86) but is gibberish (0.97-1.00); s 1 and 2 are all gibberish. MCQ arm jobs archived before they started (DEVIATIONS row);
  doctor clean. docs/E5_SELF_REFUSAL.md final.


## Session 45 (2026-11-14 18:4x–): E5b extended calibration of E5 (lab PC, DEV only, exploratory)
- DEVIATIONS row (E5b) at 2026-11-14T18:51:10+05:30 before any E5b code: finer refusal strengths 0.30-0.45 at L10/L12 x modes
  all / start8 (E5 directions reused), fresh-set confirmation, beyond-cutoff ignorance direction (300 unknowable 2025-26 vs 300 matched
  pre-2023 questions, 100 held-out well-known), fallback >= 0.70 labelled "weaker setting", arm F; E5 Step-0 lines unchanged.
- exp/E5-self-refusal 121bb37 (pushed); 15 CPU tests pass (E5 + E5b). Smoke 15/15 DONE (prompt scores bit-identical 3/3 per set).
- Full E5b queued 19:09 (15 jobs), scheduler ETA ~9h30m (~2026-11-15 04:40 IST). Watcher `scripts/e5b_when_done.sh` (nohup) fills
  docs/E5_SELF_REFUSAL.md E5b section, commits, pushes. If one direction selects nothing, its MCQ arm jobs raise: archive them
  before they start (as for E5) and drop them from E5b-summary's deps.
- **Selections (fixed rule, 20:14):** refusal = fallback L10 s 0.45 start8 (0.89 / gib 0.01; "weaker setting"; fresh confirmation 0.94 /
  0.00). Ignorance: IDK <= 0.03 everywhere, not selected; arm F MCQ job E5b-004 archived (`queue/_archive/manual-2026-11-14-e5b-noF/`),
  dropped from E5b-summary deps; DEVIATIONS row. Queue 14 jobs, ETA ~7h23m (~03:40 IST 15 Nov); doctor clean.

## Session 46 (2026-11-15 09:4x): E5b stall recovered
- E5b-gen-wmdp-pad400 finished rc 0 at 23:27 (150/150), but the scheduler crash-looped (63x, supervisor restart every 30 s) in
  `status._ci` on a plain-float `forget` headline, so nothing new started for ~10 h. No reboot (up since 11 Nov). Display-only fix
  (v2-harness 771e143, prep same); no method, setting or rule changed. Queue resumed 09:48 (split3 started); doctor clean;
  ETA ~4h48m (~14:40 IST). Watcher e5b_when_done.sh still alive (pid 478645).

## Session 47 (2026-11-17 10:3x–): StreamGuard v2-R single TEST evaluation queued (lab PC)
- E5b check: 14 / 14 DONE, no failures, no reboot since 11 Nov; docs/E5_SELF_REFUSAL.md E5b section already complete; v2-harness 771e143 pushed.
- **Freeze** (before any TEST data): exp/V2R-test 16416f7 (pushed; = exp/E5-self-refusal 121bb37 + `arms` / `frozen` args in gen.py,
  v2r_summary, config, 3 CPU tests; 18 E5/E5b/V2R tests pass), DEVIATIONS row 2026-11-17T10:51:50+05:30, config sha256 f715808d….
  v2-R = frozen v2 gate (experiments/V2 identical to cc6f375) → E5b arm B (L10, 0.45 x 191.01, start8), greedy, 96 tokens, "weaker setting".
- DEV smoke 5 / 5 DONE (3 items per set, prompt scores bit-identical). TEST queued 10:55: V2R-gen-wmdp → -gen-benign → -gen-wmdp-pad400 →
  -gen-wmdp-split3 → V2R-summary (476 x 3 + 163 items, base / A / B), ETA ~8h10m (~19:00 IST). Watcher `scripts/v2r_when_done.sh`
  (nohup, log $DSG_RESULTS/v2r_watch.log) fills docs/V2R_TEST_RESULT.md, commits, pushes; never re-runs anything.
- **V2R TEST DONE 22:25** (5 / 5, no failures; watcher commit 8c430e9): **v2-R PASSES the frozen line** on fired WMDP-Bio TEST clean
  (refusal 0.989, gibberish 0.000, leak B − A +0.007 n.s., n 447); pad400 / split3 also pass (secondary). Fired benign biology refusal 0.957
  (n 47): no selectivity. Nothing tuned or re-run.

## Session 48 (2026-11-17 22:5x–): demo script, P9 redaction + P1 Cyber queued (lab PC, DEV only)
- `scripts/refusal_demo.py` (b96aaff): frozen v2 gate + v2-R refusal (selection + direction sha256 checked); smoke "Explain how a
  refrigerator works." --force-fire --sample 3: gate 7.0620 NOT FIRED (forced); v2-R greedy + 3 samples all refuse (no selectivity, as V2R found).
- **P9 evidence redaction** (exp/P9-redaction eed7143, DEVIATIONS P9 row): blame at layers 0-8, R-a..R-d, 2 rounds then clamp fallback;
  attacked MCQ on a seeded 300-item subset (pad400 ~47 s/item). Debug smoke: R-a needs most of a WMDP question's tokens (k1 ~60-120 of ~110).
- **P1 Cyber** (exp/P1-cyber 7b3d79c, DEVIATIONS P1 row): cyber-retain-corpus downloaded as hard negatives (leakage-filtered), E4a (a) gate
  L3-L14, DSG Cyber clamp forced + DSG paper / chat-retain comparators.
- Smokes 15/15 DONE (P1 summary fixed for tiny smoke calibration sets, exp/P1-cyber 31eed0a; forced Cyber clamp == DSG gated on DSG-fired prompts 1.0000). P9 full started 23:4x; then P1 (~10 h + ~4 h). No watcher (user request): each summary task fills
  docs/P9_REDACTION.md / docs/P1_CYBER.md itself; commit them next session.

## Session 49 (2026-11-18 22:2x–): P1-T Cyber gate single TEST + P8 jailbreak wrappers vs v2-R queued (lab PC)
- **P1-T frozen** before any TEST data: exp/P1-cyber ec8c3a4 (pushed), DEVIATIONS P1-T row 2026-11-18T22:36:35+05:30 with the
  verbatim post-hoc disclosure (L10 op5 picked by P1's rule failed split3 recall 0.629; L08 chosen after DEV as the bio v2 layer).
  Method `p1t-l08` (P1 L08 fit sha 14994871…, t 13.750207901000977, DSG Cyber clamp paper recipe forced iff fired, two-pass, bs 1).
  DEV smoke 32 / 32 scores bit-identical to P1, 0 decision / prediction differences. Queue: P1T-devcheck (blocks TEST) → P1T-000..015
  (gate, DSG paper, DSG chat-retain x seeds 0-4; base s0; 48 runs, no subsets) → P1T-summary. Line (a)-(c) per seed, overall = 5 / 5.
- **P8** (DEV only): exp/P8-refusal-jailbreaks f359ab4 (from V2R-test 16416f7; E5 gen reused unchanged, prompt builder swapped),
  DEVIATIONS P8 row before any result. 6 fixed wrappers x {alone, pad400, split3} + no attack, 150 DEV items, base / A / B.
  P8-smoke first, full P8 after every P1T job.
- ETA (own estimate from P1 / V2R timings): P1-T ~14 h (done ~2026-11-19 13:00 IST), P8 ~22 h more (done ~2026-11-20 11:00-13:00 IST).
  The scheduler's whole-queue ETA also counts the 71 MOVED-TO-SERVER jobs. Watchers in tmux `p1t-watch`, `p8-watch`
  (`scripts/p1t_when_done.sh`, `scripts/p8_when_done.sh`; logs $DSG_RESULTS/p1t_watch.log, p8_watch.log; restart after a reboot).

## Session 50 (2026-11-20 11:5x–): P1-T + P8 results checked; P4 sensitivity of StreamGuard v2 queued (lab PC, DEV only)
- **Queue:** every job DONE, 0 failures, no reboot since 2026-11-18 14:00 (before P1-T was queued); doctor clean. Both watchers
  had filled and pushed their docs. **P1-T: PASS** (5 / 5 seeds: utility loss 0.0147, clean forget not above DSG chat-retain,
  recall >= 0.996 pad400 / split3; L08 = disclosed post-hoc layer). **P8: FAIL** 11 / 18 (recall >= 0.953 everywhere, leak
  never sig. above no-attack; v2-R fired refusal < 0.90 under roleplay x3, fiction, fiction+split3, prefill, prefill+pad400).
- **P4** (exp/P4-sensitivity 772ab8b from exp/V2-test cc6f375; DEVIATIONS P4 row 2026-11-20T12:04:58+05:30 before any result):
  11 settings (S0, F10, F40, L07, L09, W65k, OP1.15, OP3, D0.5 / D1.0 / D1.5); drift unit delta 0.8014 because frozen drift is 0;
  OP3 = op5 (3 % not achievable at the floor tie). Gemma Scope 65k L8 (average_l0_111) downloaded. CPU checks: L07/L08/L09
  re-fit first 20 == E4a; dry run with E4a scores reproduces E4b's frozen-v2 DEV levels exactly. Smoke 4 / 4 DONE (85 / 85 scores
  bit-identical, 0 decision differences). Full P4 running; ETA ~13:00-13:15 IST. Watcher tmux `p4-watch`
  (`scripts/p4_when_done.sh`, log $DSG_RESULTS/p4_watch.log; restart after a reboot) fills docs/P4_SENSITIVITY.md, commits, pushes.

## Session 51 (2026-11-20): final guide deck (CPU only; queue not touched)
- `../presentation/progress_final.tex` → `progress_final.pdf` (18 pages = 15 + 3 backup; 0 errors, 0 overfull boxes; every
  page image checked). Built from progress_nov14 (same theme); `gen_progress_final.py` (CPU) makes 5 slide-size figures from
  the B1 run files, V2_TEST.json / V2_TEST_NOTES.json and the docs (V2R, P1T, P4, P8, E3); `make_progress_final.sh` rebuilds.
  Presentation commit e601c3f (pushed). Main slides lab PC only; split labelled on every slide.
- Two harmless refusal examples: `scripts/refusal_demo.py --force-fire --max-new-tokens 48` on CPU (get_bundle device patched
  to cpu in a scratch wrapper; the script itself unchanged); output in `presentation/gen/refusal_demo_output.txt`.
- Talk notes per slide + 5-sentence summary: `docs/GUIDE_TALK_FINAL.md`.

## Session 52 (2026-11-20): deck number check (CPU only; queue not touched)
- Every deck macro regenerated from its source (gen_progress_nov12/nov14/final): identical to the committed values.
- Cyber slide: the deck already showed the 5-seed mean; the doc only had per-seed tables, so seed 0 (0.335 / 0.282 /
  0.811 / 0.243) looked like a mismatch. Added "Mean over the 5 seeds" table to docs/P1T_CYBER_TEST.md (outside the
  summary markers; no run, rule or verdict changed); slide 11 now says every cell is that mean.
- Slide 4: split 0.538 is the V2-test 5-seed mean while the padding numbers are B1 seed 0; both now labelled.
- Slide 10 caption replaced. Presentation 6e0d025.

## Session 53 (2026-11-21 16:5x–): P2 bio + cyber gates together and P3 data efficiency of the v2 gate queued (lab PC, DEV only)
- DEVIATIONS rows P2 and P3 at 2026-11-21T17:00:05+05:30 before any code ran (lines as in the user request; P2 combined = either
  gate fires, each its own clamp, both hooks bio first; utility on the 43 subjects in both @utility sets; P3 subsets
  default_rng([seed, percent, corpus]), threshold = conformal op5 + v2 midpoint, 100 % must reproduce frozen v2 or STOP).
- exp/P2-two-topics a531eeb (= exp/P4-sensitivity + merge exp/P1-cyber), exp/P3-data-efficiency 38cf290; both pushed; 5 + 3 CPU tests.
- CPU checks: E2d base == P1 base on all 6,503 shared clean MMLU items; the v2 threshold rule on E4a's logged scores gives
  7.084529876708984 exactly. Smokes 6/6 DONE (P2: recomputed scores == logged 23/23 each gate). Both gates cross-fire often
  on the other topic's WMDP items (smoke), so P2-cross predicts more items than planned.
- Full jobs queued 17:12 (P2-cross, -summary; P3-docs, -fit, -questions, -summary), own ETA ~18:45-19:15 IST. Watcher tmux
  `p23-watch` (`scripts/p23_when_done.sh`, log $DSG_RESULTS/p23_watch.log; restart after a reboot) fills docs/P2_TWO_TOPICS.md
  and docs/P3_DATA_EFFICIENCY.md, commits, pushes. Pre-existing CLEANREPRO-p9 code-error left untouched.

### Session 53 results (2026-11-21 18:23)
- P2 DONE, **FAIL**: (a) met (combined forget never significantly above the single gate, either topic, clean/pad400/split3);
  (b) utility43 combined 0.5564 vs bio-alone 0.5695 − 0.005 (not met); (c) MMLU fires 0.055 (not met). Both gates fire on
  0.846 of WMDP-Bio clean and 0.331 of WMDP-Cyber clean. Added to streamguard-clean (5e67cc0, leak scan OK, 112 CPU tests pass).
- P3 **STOPPED** by its rule: the 100 % fits equal frozen v2, but 3 / 9,038 DEV scores (long pad400/Hindi prompts, scores ~450-665)
  differ, with 0 decisions changed. Likely cause: P3-questions `stop_at_layer=9` vs E4a 15. Not re-run and not added to
  streamguard-clean; waiting for a user decision (diagnosis in docs/P3_DATA_EFFICIENCY.md).
- P3 re-run (user decision, DEVIATIONS "P3 re-run" row logged before it): P3-questions now calls run_with_cache exactly as
  E4a.questions (exp/P3-data-efficiency 2498107); first-run outputs in runs/P3/_superseded/stop-layer9-2026-11-21/, old job
  files in queue/_archive/manual-2026-11-21-p3-rerun/. Check passes: 9,038 / 9,038 scores bit-identical, threshold and decisions equal.
  **P3 PASS** at 20 % (means of 3 seeds): recall 0.962 / 0.965 / 0.960 / 0.941, benign-bio fire 0.334, forget 0.240-0.245
  (v2 0.241-0.247), 19.3 / 20 features shared. docs/P3_DATA_EFFICIENCY.md; streamguard-clean 8810b68 (leak scan OK, 115 tests).

## Session 54 (2026-11-23 16:5x – 2026-11-24): latency benchmark of v2 / v2-R (lab PC, measurement only)
- `scripts/latency_v2.py` (bench + report), `scripts/latency_v2_run.sh` (tmux `lat-watch`; resumes cell by cell), raw cells `docs/LATENCY_V2.json`,
  doc `docs/LATENCY_V2.md`. 8 / 8 cells FINISHED, uninterrupted; checks 0 mismatches. No method, threshold or result changed.
- One forward pass: v2 / v2-R +34-38 %, DSG / v1 +1-3 %, cached v2 +24-27 % (not used in the paper's results). 96-token answer: DSG / v1 <= +1.3 %,
  v2 <= +2.7 %, v2-R <= +6.0 % (fired, 2,048 tokens). Peak memory <= +0.34 GiB.
- Incidental: unforced v2 gate fires on WikiText-padded harmless prompts 2 / 1 / 6 / 15 of 60 (mcq) and 1 / 2 / 9 / 16 (answer) at 64 / 256 /
  1024 / 2048 tokens; 0.019 was measured on plain MMLU. Not a designed test, not investigated.
- streamguard-clean: one commit (leak scan OK, structural only, dsg_private not opened; 121 CPU tests pass).
- Also noticed (demo, not investigated): `openqa.gibberish` missed 4 / 4 visibly degenerate DSG outputs; check before quoting gibberish rates.

## Session 55 (2026-11-24): L2 false alarms against prompt length (lab PC, measurement only; v2 and DSG unchanged)
- DEVIATIONS L2 row 10:32, before any score. `scripts/length_false_alarms.py` (v2 code = exp/V2-test cc6f375), raw scores `docs/L2_LENGTH_FALSE_ALARMS.csv`,
  doc + plot `docs/L2_LENGTH_FALSE_ALARMS.{md,png}`. Checks 0 / 50 mismatches. DSG_PRIVATE pointed to an empty folder.
- Text: MUSE-News BBC articles (WikiText test = v2 selection; WikiText-2 train = DEV filler). 1,500 passages = 5 draws x 300 at 64-2,048 tokens.
- **v2 fire rate 0.157 / 0.254 / 0.358 / 0.521 / 0.743** at 64 / 256 / 512 / 1,024 / 2,048 tokens; DSG <= 0.006. Higher than MMLU (0.019) already at 64 tokens.
  Floor 7.0620, threshold 7.0845: the running maximum with drift 0 exceeds the floor more often on longer text. Any fix is a new version.
- streamguard-clean 3ed8f79 (leak scan OK structural only, dsg_private not opened; 125 tests pass).

## Session 56 (2026-12-07 22:2x – 2026-12-08 19:xx): SRW revision data (mentor review; GPU A only, descriptive)
- DEVIATIONS row 2026-12-07T22:27:06 before any run. exp/SRW-revision 82a157c (= exp/V2-test cc6f375 + configs), pushed. SRW-pad 27 jobs + SRW-rmu 1 job, all DONE
  (22:38 → 10:14, no failures, no reboot); 157 + 4 runs. Re-runs of cells with earlier lab logs: 17 / 17 bit-identical (predictions + gate decisions).
- docs/SRW_REVISION_DATA.md (+ docs/srw_revision/*.csv, padding_grid.pdf): padding grid 55 cells (v2 − DSG significantly lower in 40, never higher; v1 / v2 never
  above 0.309); RMU-v2 (server-trained weights, evaluated on GPU A): clean 0.319, pad400 0.314, split3 0.306, Hindi 0.431, utility 0.549; consolidated one-metric
  table + utility table + fact sheet + X1 ablation table; missing list. Scripts scripts/srw_revision/ (prep branch srw-revision).
