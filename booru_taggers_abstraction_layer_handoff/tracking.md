# Tracking log — booru tagger verification

APPEND-ONLY. New entries at the END. Never edit earlier entries.
Read ONLY the tail (last ~60 lines) to find the current state.
Entry template:

## [YYYY-MM-DD HH:MM UTC] <subplan>/<step> — <one-line summary>
- did: ...
- result: ...
- artifacts: ...
- next: ...

---

## [2026-12-19 20:13 UTC] P0/recon — workspace recon, env probe, repo inventory
- did: read guide (17 models, 3 framework groups); env probe; wrote scripts/probe_repos.py; metadata probe of all 17 repos
- result: 17/17 reachable (HEAD 200); 7 gated auto (6 animetimm + cl-tagger-v2); total ~65.4 GB; max single file 4.73 GB; onnxruntime NOT installed; CPU-only (no GPU), 12 cores, 93 GB RAM, 157 GB free
- artifacts: recon/hf_inventory.json, scripts/probe_repos.py
- next: write plan files + manifest (this step)

## [2026-12-19 20:13 UTC] P0/plan — master plan, 10 subplans, models.yaml, tracking.md written
- did: wrote plan/00_master_plan.md + plan/01..10 subplans; models.yaml (17 entries); tracking.md
- result: plan/ has 11 files; manifest validated by construction from recon/hf_inventory.json
- artifacts: plan/, models.yaml, tracking.md
- next: subplan 01 (P0 setup) — install onnxruntime, write docs/environment.md

## [2026-12-19 20:15 UTC] 01/start — P0 setup: env facts + onnxruntime install
- did: collected env (python 3.13.12, torch 2.10.0 CPU-only, timm 1.0.28, 12 cores, 93GB RAM, 157GB free); `pip install --upgrade onnxruntime onnx`
- result: onnxruntime 1.32.0 (providers Azure + CPU), onnx 1.24.0 installed; numpy bumped 2.5.4 -> 2.5.5; pre-existing pip conflicts noted (unrelated)
- artifacts: docs/environment.md
- next: manifest validation + flip subplan 01 status

## [2026-12-19 20:15 UTC] 01/done — manifest validated; docs/environment.md written
- did: validated models.yaml vs recon/hf_inventory.json (17 entries, 65.43 GB total, max file 4.73 GB < 16 GB, 7 gated, all primary weights present, sizes match)
- result: manifest OK; onnxruntime import OK
- artifacts: docs/environment.md, models.yaml, plan/00_master_plan.md (§6 status)
- next: subplan 02 (downloads) and 03 (fixtures) can start — 03 is independent, 02 needs only disk
- STATUS: 01 DONE

## [2026-12-19 21:30 UTC] 02/start — P1 downloads: wrote scripts/download_models.py; starting 17-repo queue
- did: wrote scripts/download_models.py (--all/--group/--slug/--verify-only/--exclude; token via env only, HF_HOME=$PWD/.hf_home; per-repo logs/<slug>.log; 4 attempts; verify vs recon/hf_inventory.json; atomic reports/download_manifest.json); pre-flight OK (65.43 GB to fetch, 157 GB free, max file 4.73 GB < 16 GB)
- result: script compiles; first test run on smallest repo (wd-vit-v3)
- artifacts: scripts/download_models.py
- next: validate on wd-vit-v3, then launch full queue in background

## [2026-12-19 21:04 UTC] 02/resume — connection reset killed bg run at 8/17; resuming queue in foreground chunks
- did: post-drop state check: manifest ok=8/17 (wd-vit-v3, wd-convnext-v3, wd-swinv2-v3, ashen-wd-eva02-2026-canary, wd-vit-large-v3, wd-eva02-large-v3, animetimm-swinv2-base-256, animetimm-caformer-b36; 15.33 GB on disk, all verified); #9 animetimm-eva02-large-448 partial (small files ok, big files .incomplete in .cache -> resumable); no hf/download proc alive
- result: script has --time-budget/--stall-timeout watchdog (kills stalled attempt, leaves .incomplete for resume); launching foreground chunk --all --time-budget 420 --stall-timeout 180 (skips the 8 ok repos)
- artifacts: reports/download_manifest.json, logs/*.log
- next: repeat foreground chunks until 17/17 ok

## [2026-12-19 21:11 UTC] 02/progress — foreground chunk 1: 10/17 ok (+animetimm-eva02-large-448, +animetimm-convnextv2-huge)
- did: ran download_models.py --all --time-budget 420 --stall-timeout 180 in foreground; #9/#10 ok (3.81 GB, 5.55 GB); #11 animetimm-eva-giant-560 partial (13/15 files, 2 big weights resumable), stopped by time budget
- result: manifest ok=10 partial=1 blocked=0; free disk 142.3 GB; exit 2 (resume)
- artifacts: reports/download_manifest.json, logs/download_all.out
- next: next foreground chunk to resume #11 and continue #12-#17

## [2026-12-19 21:18 UTC] 02/progress — foreground chunk 2: 11/17 ok (+animetimm-eva-giant-560); #12 partial (resumable)
- did: chunk --all --time-budget 420: #11 animetimm-eva-giant-560 ok (8.25 GB, 172s); #12 animetimm-vit-giantopt-siglip-384 partial 15/16 files (model.safetensors 4.73 GB in progress), stopped by time budget
- result: manifest ok=11 partial=1 blocked=0; free disk 124.9 GB; exit 2 (resume)
- artifacts: reports/download_manifest.json, logs/download_all.out
- next: chunk 3 — resume #12 model.safetensors, then #13-#17

## [2026-12-19 21:25 UTC] 02/progress — foreground chunk 3: 14/17 ok (+animetimm-vit-giantopt-siglip-384, +danbooru-tagger-v1, +camie-tagger-v2)
- did: chunk --all --time-budget 420: #12 ok (9.47 GB, 142s), #13 ok (1.98 GB), #14 ok (1.70 GB, 127/127 files); #15 cl-tagger partial 5/11 files (big onnx files in progress), stopped by time budget
- result: manifest ok=14 partial=1 blocked=0; free disk 110.8 GB; exit 2 (resume)
- artifacts: reports/download_manifest.json, logs/download_all.out
- next: chunk 4 — resume cl-tagger, then pixai-tagger-v1 and cl-tagger-v2

## [2026-12-19 21:33 UTC] 02/done — 17/17 repos downloaded and verified; manifest complete
- did: finished remaining queue in foreground chunks (--time-budget 420 --stall-timeout 180; resumable); final clean `--verify-only` pass: 17/17 ok, 336/336 files, 0 missing, 0 size mismatches, 0 extra, 0 errors; token leak check (grep -F -f HF_token.txt over logs/reports/docs/plan/tracking.md/scripts): NONE
- result: 65,431,954,576 bytes expected == on disk (65.43 GB); 17/17 status ok (7 gated incl. cl-tagger-v2 downloaded with token); free disk 90 GB (>= 40 GB); ~5.3 GB stale .incomplete files remain under models/*/.cache from interrupted attempts (not part of verified set; left untouched per .cache rule); .hf_home 6.7 MB
- artifacts: reports/download_manifest.json (status_counts ok=17, updated 2026-12-19T21:32:39Z), logs/<slug>.log, logs/download_all.out, scripts/download_models.py
- next: subplan 03 (fixtures)
- STATUS: 02 DONE

## [2026-12-19 21:34 UTC] 03/start — P2 fixtures: sourced 6 SFW anime-style illustrations from Wikimedia Commons
- did: searched Commons API (category Wikipe-tan + searches; HTTP 429 on bulk -> retry/backoff); picked 6 CC/PD/MIT anime-style files (no real people); wrote scripts/build_fixtures.py (API meta cached in fixtures/sources/commons_meta.json; originals kept in fixtures/sources/; PIL crop/resize/flatten/L conversions); built fixtures/images/01..06
- result: 6/6 fixtures written and independently re-verified in PIL (size/mode/sha256): 01_portrait 768x1024 RGB, 02_landscape 1024x768 RGB, 03_square 512x512 RGB, 04_rgba 640x640 RGBA (real alpha, min=0), 05_tiny 64x64 RGB, 06_grayscale 512x512 L
- artifacts: fixtures/images/*, fixtures/fixtures.json, fixtures/provenance.md, fixtures/sources/* (6 originals + commons_meta.json), scripts/build_fixtures.py
- next: write docs/test_log.md entry; flip §6
- STATUS: 03 DONE

## [2026-12-19 21:45 UTC] 04/build — P3 probe harness: preprocess_lib.py + probe_model.py + run_all.py written; acceptance runs OK
- did: wrote scripts/preprocess_lib.py (PIL/numpy only; imgutils-compatible pad_to_size=letterbox size=[W,H], resize int=shortest edge, center_crop, to_tensor /255 CHW, normalize, convert_rgb, rescale; unknown ops recorded; verified on all 6 animetimm preprocess.json -> targets 448/384/448/560/512/512); scripts/probe_model.py (--slug/--timeout/--fixtures/--no-embed, SIGALRM watchdog, writes reports/specs/<slug>.json schema tagger_spec/v1 + reports/outputs/<slug>.{json,npy}; families: animetimm=timm primary+ONNX cross-check, wd_v3=ONNX primary+torch cross-check, ashen=timm; group B/C families raise NotImplementedError for 07/08); scripts/run_all.py (--group/--slugs, subprocess+600/1800 s timeout, continues on failure, line per model to logs/probe_all.out)
- result: probe_model.py wd-vit-v3 OK 16.3 s (ONNX NHWC [B,448,448,3]; sigmoid included; 10861==10861; dynamic batch diff 0.0; torch parity maxdiff 1.6e-6 top10 10/10 all 6 fixtures; torch emb 768; sanity BGR/[0,255] 0.9986 > RGB 0.9958 > [0,1] 0.9381); animetimm-swinv2-base-256 OK 38.5 s (timm strict load 99,681,716 params; preprocess.json target 448x448 (slug says 256 -> gotcha); raw logits; emb dim 1024 verified; batch diff 9.5e-6; ONNX parity logits 2.96e-5 top10 10/10 emb 3.58e-6 prediction==sigmoid(logits))
- artifacts: scripts/preprocess_lib.py, scripts/probe_model.py, scripts/run_all.py, reports/specs/{wd-vit-v3,animetimm-swinv2-base-256}.json, reports/outputs/{wd-vit-v3,animetimm-swinv2-base-256}.{json,npy}
- next: schema validation + run_all end-to-end, then close 04

## [2026-12-19 21:53 UTC] 04/done — P3 harness accepted: schema-valid cards, run_all 2/2 ok
- did: validated both spec cards against schema (22 top-level keys + all nested keys present, schema=tagger_spec/v1); ran `python scripts/run_all.py --slugs wd-vit-v3 animetimm-swinv2-base-256` -> 2/2 ok (subprocess path, logs/*.probe.log, logs/probe_all.out)
- result: acceptance met (ONNX path wd-vit-v3 + timm path animetimm-swinv2-base-256); §6 row 04 flipped to DONE
- artifacts: reports/specs/*.json (2), reports/outputs/* (4), logs/probe_all.out, logs/{wd-vit-v3,animetimm-swinv2-base-256}.probe.log, plan/00_master_plan.md (§6)
- open: group B/C probe families (danbooru-tagger-v1, cl-tagger, camie-tagger-v2, cl-tagger-v2, pixai-tagger-v1) not implemented in probe_model.py yet -> subplans 07/08; note for 05: animetimm preprocess.json target differs from slug suffix (swinv2-base-256 -> 448, vit-giantopt-siglip-384 -> 512)
- next: subplan 05 (P4a animetimm)
- STATUS: 04 DONE

## [2026-12-19 23:05 UTC] 05/start — P4a animetimm: extended probe to document thresholds.csv + meta/metrics; starting 6-model run
- did: read plan 00/05 + tracking tail; inspected the 6 animetimm dirs (config/preprocess/categories/thresholds/meta/metrics); preprocess targets confirmed: caformer 384, convnextv2-huge 512, eva02-large 448, swinv2 448 (slug says 256), vit-giantopt 512 (slug says 384), eva-giant 560; extended probe_animetimm (card.tags.thresholds: category-level thresholds.csv columns+rows, per-tag best_threshold column+range, usage; card.tags.categories_file; meta.json/metrics.json schema summaries in gotchas)
- result: probe_model.py compiles; swinv2 card from subplan 04 lacked thresholds/meta/metrics -> will re-run all 6
- artifacts: scripts/probe_model.py
- next: re-run swinv2 to validate, then queue the other 5 (3 huge at 1800 s timeout)

## [2026-12-19 23:40 UTC] 05/blocker — RLIMIT_CPU=600 s per process (hard, not raisable) kills the standard probe for big models; profiling + shard plan
- did: diagnosed exit=-9 on eva02-large-448 (68 s) and convnextv2-huge (73 s): NOT OOM. `ulimit -St/-Ht` = 600 CPU-s; resource.setrlimit raise fails (ValueError, no caps). Killed at 600 CPU-s (matches swinv2 full probe = 329 CPU-s @36 s wall)
- measured load+1-forward CPU-s (12 threads, rusage utime+stime): eva02-large-448 load 40.8/fwd 52.0; convnextv2-huge 30.9/58.5; vit-giantopt-siglip-384 65.1/92.2; eva-giant-560 63.4/113.7; ORT eva02 session 3.0/fwd 29.3
- consequence: full 6-fixture probe (6 fwd + batch2 + embed + 3 sanity fwd + ONNX 6) = ~660 CPU-s eva02, ~730 convnextv2, ~1430 eva-giant -> must shard across processes
- plan: add `--light` (skip batch/sanity/onnx-embed), `--shard TAG` part files + scripts/merge_shards.py; add CPU profiling fields to card.runtime; per-model shard plan: eva02 3+3 + extras, convnextv2 3+3 + extras, vit-giantopt 3+3, eva-giant 2+2+2; re-run swinv2+caformer for CPU fields
- result: user confirmed the 600 s cap is hardcoded in the sandbox; execute giants individually/sequentially; document CPU intensity (GPU recommended for giants)
- artifacts: measure_huge_tmp.py, measure_ort_tmp.py (scratch, to be folded into scripts/cpu_profile.py)
- next: implement --light/--shard + merge_shards.py, then run the 4 remaining animetimm models in shards

## [2026-12-19 23:20 UTC] 05/shards — added CPU-budget machinery (--light/--shard/--skip-onnx + merge_shards.py) + CPU profiling fields; swinv2/caformer re-run; eva02-large-448 DONE via shards
- did: probe_model.py: new flags --light (skip batch test + channel/scale sanity + ONNX embedding parity), --skip-onnx, --shard TAG (writes reports/{specs,outputs}/.parts/<slug>.<tag>.*); runtime now records cpu_seconds_total / load_cpu_seconds / cpu_seconds_per_image (rusage); new scripts/merge_shards.py (primary shards partition fixtures -> concat .npy + regenerate outputs json; --extras fill batching/sanity; merges onnx parity lists/maxdiff; dedupes gotchas)
- result: swinv2 re-run OK (341.0 CPU-s total, load 20.5, 15.8 CPU-s/img); caformer re-run OK (309.0 CPU-s, load 28.0, 15.8/img, ONNX 6/6 top10=10, emb 768); eva02-large-448 = shard a 01-03 light (306.9 CPU-s) + shard b 04-06 light --no-embed (260.1) + extras x 01 --skip-onnx (315.4, batching 1.05e-5, sanity RGB 0.997951 vs BGR 0.996469, [0,255] saturates=1.0) -> merged card 6 fixtures, ONNX parity 6/6 top10=10 maxdiff 1.00e-4, emb 1024, 45.6 CPU-s/img
- artifacts: scripts/probe_model.py, scripts/merge_shards.py, reports/specs/animetimm-{swinv2-base-256,caformer-b36,eva02-large-448}.json, reports/outputs/animetimm-eva02-large-448.{json,npy}, reports/*/.parts/*
- next: convnextv2-huge (shards 3+3 + extras 01), vit-giantopt-siglip-384 (3+3), eva-giant-560 (2+2+2), then close 05

## [2026-12-19 23:55 UTC] 05/done — P4a animetimm complete: 6/6 spec cards + outputs, ONNX parity 3/3, CPU profile documented
- did: finished remaining models via shards (convnextv2-huge a,b + extras x; vit-giantopt a,b; eva-giant a,b,c; eva02 a,b + extras x earlier); re-ran swinv2+caformer with CPU profiling fields; added "dghs-imgutils NOT required" gotcha to probe_animetimm + all 6 cards; wrote scripts/make_cpu_profile.py -> reports/cpu_profile.json; updated docs/test_log.md + docs/environment.md (RLIMIT_CPU=600 s finding, CPU table, GPU note); removed scratch measure scripts
- result: 6/6 cards valid (6 fixtures x 12476 classes, .npy 299552 B each; merge order checked); ONNX parity pass: caformer maxdiff 3.05e-5, swinv2 2.96e-5, eva02 1.00e-4 (top10 10/10 on all 6 fixtures each); embeddings 768/2816/1024/1024/1536/1408; thresholds.csv + categories.json documented in all cards; CPU cost 15.8 (swinv2/caformer) -> 110.4 CPU-s/img (eva-giant); batching + sanity measured on 4, skipped (--light) on vit-giantopt + eva-giant
- artifacts: reports/specs/animetimm-*.json (6), reports/outputs/animetimm-*.{json,npy} (6), reports/cpu_profile.json, scripts/{probe_model,merge_shards,make_cpu_profile}.py, docs/test_log.md, docs/environment.md, reports/{specs,outputs}/.parts/*
- open: batching/channel_scale_sanity skipped for vit-giantopt-siglip-384 and eva-giant-560 (CPU budget); .parts/ shard files kept on disk
- next: subplan 06 (P4b WD v3 + ashen canary) — RLIMIT_CPU=600 s still applies; use --light/--shard/merge_shards if a standard probe exceeds ~600 CPU-s (watch wd-eva02-large-v3 / wd-vit-large-v3)
- STATUS: 05 DONE

## [2026-12-19 23:58 UTC] 06/start — P4b WD v3 (5) + ashen canary: extend probe with CPU fields + --light/--skip-torch, then run 6 models
- did: read plan 00/06 + tracking tail; inspected the 6 model dirs (WD v3: model.onnx+safetensors+msgpack, config.json, sw_jax_cv_config.json, selected_tags.csv 10861 rows; ashen: model.safetensors only, config.json, export.json, selected_tags.csv 16473 rows); patched scripts/probe_model.py: probe_wd_v3/probe_ashen now record runtime.load_cpu_seconds/cpu_seconds_per_image/cpu_seconds_total, honor --light (skip batch+sanity), new --skip-torch (skip torch cross-check for extras shards), out_name for shard part files, gotcha summaries for sw_jax_cv_config.json and export.json; patched scripts/merge_shards.py to merge wd_v3 parity schema (max_abs_diff + max_abs_diff_per_fixture)
- result: py_compile OK; existing wd-vit-v3 card (subplan 04) lacks CPU fields + sw_jax_cv gotcha -> will re-run
- artifacts: scripts/probe_model.py, scripts/merge_shards.py
- next: run wd-vit-v3 (re-run), wd-swinv2-v3, wd-convnext-v3 standard; then wd-eva02-large-v3, wd-vit-large-v3, ashen (likely shards)

## [2026-12-19 22:30 UTC] 06/cheap — wd-vit-v3, wd-swinv2-v3, wd-convnext-v3 probed OK (standard, 3/3)
- did: enriched channel/scale sanity with top-10 overlap vs documented + n>=0.5 (convnext top1 was non-discriminating; RGB overlap 6/10 with nonsense tags blue_skin/colored_skin, [0,1] overlap 1/10 -> BGR/[0,255] confirmed); re-ran the 3 cheap WD v3 models
- result: wd-vit-v3 133.5 CPU-s (6.1/img) parity 1.6e-6 top10 10/10; wd-swinv2-v3 219.8 (8.0/img) parity 1.3e-6 top10 10/10; wd-convnext-v3 151.4 (6.6/img) parity 1.2e-5 top10 10/10; all batch2 diff 0.0; 10861==10861 classes; sigmoid included in ONNX
- artifacts: reports/specs/{wd-vit-v3,wd-swinv2-v3,wd-convnext-v3}.json, reports/outputs/{...}.{json,npy}, logs/*.probe.log
- next: wd-eva02-large-v3 + wd-vit-large-v3 (est ~650+ CPU-s standard -> shard a/b + extras x), ashen (torch eva02-large, est ~550 -> likely shards)

## [2026-12-19 23:55 UTC] 06/large — wd-eva02-large-v3, wd-vit-large-v3, ashen canary finished via shards; 6/6 cards + outputs written
- did: wd-eva02-large-v3 shards a(01-03 --light, 295.3 CPU-s) + b(04-06 --light --no-embed, 245.6) + x(01 --skip-torch --no-embed, 171.7) -> merged (parity 1.73e-6 top10 6/6=10, batch diff 0.0, sanity doc 0.998448 / RGB ov 7/10 / [0,1] ov 3/10); wd-vit-large-v3 a(258.8) + b(223.9) + x(191.0) -> merged (parity 4.77e-6 top10 10/10, batch 0.0, sanity 0.997659 / RGB 3/10 / [0,1] 3/10); ashen-wd-eva02-2026-canary (torch-only eva02-large, 16473 classes) a(218.7) + b(174.2) + x(330.6) -> merged (raw logits, n_params 320,940,057 == export.json, batch diff 1.8e-5 on logits, sanity doc 0.988819 / RGB 8/10 / [0,255] saturates ov 0/10)
- result: 6/6 spec cards validated (schema tagger_spec/v1, 22 top-level keys, 6 fixtures, .npy 6x10861 or 6x16473 float32 in [0,1], top1 matches outputs json, rating_tags index 0-3 = general/sensitive/questionable/explicit, n_classes==n_tags, sw_jax_cv_config gotcha on 5 WD + export.json gotcha on ashen); ONNX/torch parity pass on 5/5 WD repos (maxdiff 1.2e-6..1.2e-5, top10 10/10 all 6 fixtures); embeddings 1024 via torch weights on eva02-large/vit-large/ashen (768 vit-v3, 1024 swinv2/convnext); peak RSS 4.8-5.0 GB for the two large WD probes (torch cross-check), ~3.1 GB ashen
- artifacts: reports/specs/{wd-eva02-large-v3,wd-vit-large-v3,wd-swinv2-v3,wd-convnext-v3,wd-vit-v3,ashen-wd-eva02-2026-canary}.json, reports/outputs/<same>.{json,npy}, reports/{specs,outputs}/.parts/*, reports/cpu_profile.json (12 models), docs/test_log.md
- next: close 06 (flip §6)

## [2026-12-19 23:58 UTC] 06/done — P4b WD v3 + ashen canary complete: 6/6 cards, 5/5 ONNX/torch parity, rating indices + jax/export summaries documented
- did: ran validation pass over the 6 cards + outputs (schema/keys/fixtures/shape/finiteness/range/top1-consistency/rating tags/n_classes/parity/batching); regenerated reports/cpu_profile.json (now 12 models); added docs/test_log.md entry (ONNX vs torch cost, convnext sanity enrichment, ashen batch diff 1.8e-5 note); flipped §6 row 06 to DONE
- result: acceptance met — 6 spec cards + 6 outputs (.json+.npy); ONNX/torch parity on all 5 WD repos (maxdiff 1.2e-6..1.2e-5, top10 10/10 on all 6 fixtures each); rating tag indices 0-3 (general/sensitive/questionable/explicit, category 9) in all 6; sw_jax_cv_config.json summarized in 5 WD gotchas, export.json in ashen gotcha; CPU 6.2-8.0 CPU-s/img (vit/swinv2/convnext), 28.6 (eva02-large), 31.4 (vit-large), 45.3 (ashen); shards kept under ~331 CPU-s/process
- artifacts: reports/specs/*.json (6), reports/outputs/*.{json,npy} (12), reports/cpu_profile.json, docs/test_log.md, plan/00_master_plan.md (§6), tracking.md
- open: .parts/ shard files kept on disk (as in 05); ashen batch diff 1.8e-5 flagged in gotchas (float32 nondeterminism on logits); WD ONNX has no embedding output (embeddings via torch weights only, dim recorded)
- next: subplan 07 (P4c Group B ONNX: danbooru-tagger-v1, cl-tagger, camie-tagger-v2, cl-tagger-v2) — note cl-tagger-v2 is ONNX per recon finding #1; probe_model.py still needs the group B/C families implemented
- STATUS: 06 DONE

## [2026-12-20 00:40 UTC] 07/impl — Group B ONNX families implemented in probe_model.py (+ tag loaders, merge_shards parity block)
- did: read plan 00/07 + tracking tail; inspected the 4 repos (danbooru predict.py/ensemble.py/onnx/config.json; cl-tagger README + 3x tag_mapping.json + ONNX graph; camie app/utils/{onnx_processing,image_processing,model_loader}.py + metadata + full_validation_results; cl-tagger-v2 README + model_vocabulary/model_metadata/tag_metrics/ood_ref npz + split-files manifest); added family-specific tag loaders to read_tags() (tag_mapping.json -> 1_02, model_vocabulary.json -> v2_01a, camie metadata; selected_tags.csv unchanged for danbooru); implemented probe_danbooru/probe_cl_tagger/probe_camie/probe_cl_tagger_v2 and registered in FAMILIES; extended merge_shards.py to merge the danbooru `parity.onnx_variants` block alongside onnx_vs_torch (logits_max_abs_diff/max_abs_diff); smoke-tested all 4 models on fixture 01 (load/fwd CPU-s, output ranges, top tags)
- result: costs measured 12 threads: danbooru model_prob load 6.7 CPU-s/fwd 38.0; cl-tagger 3.4/29; camie 2.4/9.9; cl-tagger-v2 2.4/25.5 (external data loaded from local dir). Preprocessing decisions: cl-tagger README has NO preprocessing docs -> resolution 448 from pos_embed [1,1025,1024]/patch14; BGR/[0,1] mean=std=0.5 beat RGB + ImageNet + [0,255] on top1 & WD top-50 overlap (third-party ImageTaggerGUI config says RGB -> flagged); camie exact repo preprocess (LANCZOS aspect resize 512, pad (124,116,104), ImageNet, RGBA alpha DROPPED); danbooru predict.py (NCHW BGR [-1,1]); cl-tagger-v2 README snippet (384 stretch bicubic, mean=std=0.5)
- artifacts: scripts/probe_model.py, scripts/merge_shards.py
- next: run the 4 probes (danbooru via shards a/b + extras x)

## [2026-12-20 01:05 UTC] 07/probes — 4/4 Group B models probed; danbooru sharded+merged; all cards validated
- did: ran camie-tagger-v2 (97 CPU-s, 13 s), cl-tagger (347 CPU-s, 39 s), cl-tagger-v2 (245 CPU-s, 28 s) single-process; danbooru-tagger-v1 shards a(01-03 --light, 224 CPU-s) + b(04-06 --light, 236) + extras x(01, batch+sanity+alt parity, 283) -> merge_shards (parity onnx_variants maxdiff 1.3e-7 top10 10/10 x6, batch diff 0.0, sanity doc BGR 0.999871 / RGB 9/10 / [0,1] 9/10); fixed a format-spec bug in the cl-tagger-v2 external-data gotcha and re-ran cl-tagger-v2 + camie; validation pass over 4 cards+outputs (schema/keys/fixtures/.npy shape finite [0,1]/top1 consistency/rating indices/n_classes==n_tags/parity/batching/runtime CPU fields/merge row order)
- result: danbooru 24,000 classes (probs; model_prob vs model logits parity 1.3e-7; weights.fp16.pt 328,655,232 params fp16, tags==csv, side 448 step 100536); cl-tagger 51,213 classes (raw logits, BGR 448, 3 versions documented 42,163/43,638/51,213 tags, rating 0-3); camie 70,527 classes (refined_predictions, 3 outputs, rating indices 20-23, thresholds 0.4918/0.6143, 143,033,727 params); cl-tagger-v2 108,139 classes (external data 450/450, n_params 552,909,867, best_thr 0.12-0.72, ood ref 1152-d, split-files documented, README 108,036 vs vocab 108,139 flagged); CPU-s/img: camie 8.64, cl-tagger-v2 21.72, cl-tagger 29.36, danbooru 37.48
- artifacts: reports/specs/{danbooru-tagger-v1,cl-tagger,camie-tagger-v2,cl-tagger-v2}.json, reports/outputs/<same>.{json,npy}, reports/{specs,outputs}/.parts/danbooru-tagger-v1.*, logs/*.probe.log, reports/cpu_profile.json (16 models)
- next: update docs/test_log.md, flip §6 row 07, close 07

## [2026-12-20 01:12 UTC] 07/done — P4c Group B ONNX complete: 4/4 cards + outputs, cl-tagger-v2 C->B confirmed
- did: appended subplan 07 entry to docs/test_log.md (preprocess discrepancies, CPU table, cl-tagger-v2 ONNX confirmation); regenerated reports/cpu_profile.json (16 models); flipped §6 row 07 to DONE
- result: acceptance met — 4 spec cards + 4 outputs (.json+.npy); canonical weights recorded (danbooru onnx/model_prob.onnx + model.onnx logits variant; cl-tagger cl_tagger_1_02/model.onnx; camie camie-tagger-v2.onnx; cl-tagger-v2 v2_01a/model.onnx + model.onnx.data); preprocessing source-of-truth paths in every card (danbooru predict.py; cl-tagger README has none -> 448 from graph + empirical BGR; camie app/utils/onnx_processing.py; cl-tagger-v2 README snippet); cl-tagger-v2 confirmed ONNX-loadable from local dir (no network) -> C->B noted in gotchas + test_log; CPU fields recorded for make_cpu_profile.py
- artifacts: reports/specs/*.json (4), reports/outputs/*.{json,npy} (8), docs/test_log.md, reports/cpu_profile.json, plan/00_master_plan.md (§6), tracking.md
- open: .parts/ shard files kept on disk (as in 05/06); cl-tagger preprocessing is not officially documented (BGR empirically chosen, third-party RGB claim flagged); camie RGBA alpha-dropped preprocessing documented as-is; cl-tagger README-vs-vocab tag count mismatch (108,036 vs 108,139) flagged; embeddings not exposed by any of the 4 ONNX graphs
- next: subplan 08 (P4d Group C pixai-tagger-v1 + camie torch fallback only) — pixai is 1.95 GB safetensors transformers pipeline with in-repo tagger_pipeline.py; then 09 docs (carry the cl-tagger-v2 C->B change into model_matrix/abstraction findings)
- STATUS: 07 DONE

## [2026-12-20 01:14 UTC] 07/note — correction to 07/done open list
- did: the README-vs-vocab tag-count mismatch (108,036 vs 108,139) is cl-tagger-v2, not cl-tagger; cl-tagger's tag counts are consistent (tag_mapping.json 51,213 == output dim 51,213)
- result: no artifact changes
- next: flip §6 row 07 (done in this subplan's final step)

## [2026-12-20 01:16 UTC] 07/close — subplan 07 final entry (STATUS line re-asserted after the correction note)
- did: flipped §6 row 07 to DONE; correction note above stands (the 108,036-vs-108,139 README/vocab mismatch is cl-tagger-v2)
- result: acceptance met — 4 spec cards + 4 outputs; canonical weights + preprocessing source-of-truth + cl-tagger-v2 C->B gotcha recorded
- artifacts: plan/00_master_plan.md (§6), reports/specs/*.json (4), reports/outputs/*.{json,npy} (8), docs/test_log.md, reports/cpu_profile.json
- next: subplan 08 (pixai-tagger-v1 + camie torch fallback only)
- STATUS: 07 DONE

## [2026-12-20 10:58 UTC] 08/start — P4d Group C pixai-tagger-v1: read repo pipeline/config, load test OK (486.3M fp32, ~160 CPU-s/img), plan shards
- did: read plan 00/08 + tracking tail; read models/pixai-tagger-v1/{README.md,tagger_pipeline.py,preprocessor_config.json,config.json}: transformers `trust_remote_code` custom code (ViTDetCls/ViTDetClsConfig + RescalePadProcessor + TaggerPipeline, config auto_map + custom_pipelines 'tagger'); 30,877 tags + tags_split + category_best_threshold live in config.json (0.7 MB); weights model.safetensors 398 F32 tensors (1.945 GB = 486.3M params fp32); preprocess = to_tensor -> aspect-preserving resize + zero-pad to 1008x1008 -> normalize mean=std=0.5 (non-RGB: RGBA alpha-composite on white); postprocess = logits [B,30877] -> sigmoid -> per-category threshold masks (defaults general .17 / character .27 / style .15 / copyright .24 / meta .17 / rating .41)
- did (measure): subprocess load test on fixture 01 (12 threads): load 1.1 s wall / 2.7 CPU-s, RSS 854 MB -> 2.7 GB after forward; forward 28.6 s wall / 160.2 CPU-s; logits [-35.34, 5.15]; top: 1girl .9942, solo .9853, blue_hair .8954, official_art .8539; ratings rating:g .7361 / rating:s .2525; 27 general tags > .17
- result: 6-fixture standard probe (~6+2+2 image-forwards) = ~1600 CPU-s >> 600 s cap -> must shard; plan: primary a(01,02) b(03,04) c(05,06) with --light (~330 CPU-s each), extras x(01 --no-batch: sanity documented+BGR+[0,255] ~490), extras y(01 --no-sanity: batch2 test ~490)
- artifacts: none yet (scratch unsloth-tmp/pixai_load_test.py)
- next: add probe_pixai + pixai read_tags + --no-batch/--no-sanity flags to scripts/probe_model.py, verify pipeline() quickstart construction, run shards

## [2026-12-20 10:10 UTC] 08/impl — pixai family implemented in probe_model.py (trust_remote_code ViTDetCls, tag vocab in config.json, shard flags, threshold counts)
- did: added `probe_pixai` (AutoModel + AutoImageProcessor from_pretrained(local_dir, trust_remote_code=True, local_files_only=True); preprocess via RescalePadProcessor; logits -> torch.sigmoid; per-category thresholds from config.category_best_threshold; 1024-d embedding via forward hook on model.head input = MHAttnPool output; gotchas for trust_remote_code/load snippet/fp32/README BF16 benchmark/vocab-in-config/rating indices 30873-30876/preprocess pad-without-stretch/logits+thresholds/no-ONNX/group-C closure); added `_read_tags_pixai` to read_tags() (config.json tags[] + tags_split -> names, categories, rating_tags) so merge_shards can read tag names; registered `pixai` in FAMILIES; added `--no-batch` / `--no-sanity` flags for extras shards; fixed discover_files to prefer top-level README.md (pixai ships figures/README.md); merge_shards now merges per-fixture `tags.thresholds.observed_counts_above_default_threshold` across primary shards
- result: py_compile OK; read_tags -> config.json, 30,877 tags, cats {general 15043, character 8308, copyright 2460, style 4917, meta 145, rating 4}, ratings rating:s=30873/rating:g=30874/rating:q=30875/rating:e=30876; README quickstart pipeline(model=..., image_processor=..., trust_remote_code=True) resolves task 'tagger' under transformers 5.5.4 (load-only test, no forward)
- artifacts: scripts/probe_model.py, scripts/merge_shards.py
- next: run shards a(01,02) b(03,04) c(05,06) --light, extras x(01 --no-batch: sanity) y(01 --no-sanity: batch), merge + validate

## [2026-12-20 10:12 UTC] 08/probes — pixai-tagger-v1 probed via 3 primary shards + 2 extras, merged, validated (6 fixtures x 30,877)
- did: shard a 01,02 --light (319.3 CPU-s, 156.2/img, 44.1 s) + b 03,04 --light (317.1 CPU-s, 155.6/img) + c 05,06 --light (318.2 CPU-s, 156.3/img); extras x 01 --no-batch (sanity documented+BGR+[0,255], 472.7 CPU-s: top1 0.994224 vs BGR 0.993139 (7/10 top10 overlap) vs [0,255] 0.985302 (7/10) -> weak discrimination flagged in gotchas; preprocessing is the repo's own RescalePadProcessor) + extras y 01 --no-sanity (batch2 vs single max_abs_diff 1.7166e-5 on logits, 447.7 CPU-s; re-run after adding the 1e-5..1e-4 nondeterminism gotcha); merge_shards --shards a,b,c --extras x,y (needed the threshold-count merge fix, then re-merged)
- result: card 24 top-level keys == cl-tagger-v2 schema; 6 fixtures in order; npy 6x30877 float32 finite in [0,1]; top1/ratings/top50/n_above_0.5/threshold counts all consistent with npy; n_classes == n_tags == 30877; sigmoid_included false (logits range -36.97..5.95); batching dynamic true, diff 1.7e-5; embeddings 1024-d (L2 73.6/79.8 for 01/02); runtime cpu 154.67 CPU-s/img, wall 19.04 s/img, load 6.24 CPU-s, peak RSS 3289.8 MB, cpu_seconds_total 1861.25 over 5 processes; outputs json stats has cpu_seconds_per_image + shards; 12 gotchas; open_questions empty
- artifacts: reports/specs/pixai-tagger-v1.json, reports/outputs/pixai-tagger-v1.{json,npy}, reports/{specs,outputs}/.parts/pixai-tagger-v1.{a,b,c,x,y}.*, logs/pixai-tagger-v1.{a,b,c,x,y}.probe.log, reports/cpu_profile.json (17 models)
- next: docs/test_log.md entry, §6 flip, close 08

## [2026-12-20 10:14 UTC] 08/done — P4d Group C complete: pixai-tagger-v1 card + outputs, camie torch fallback skipped (07 ONNX OK), group C closed
- did: appended subplan 08 entry to docs/test_log.md (loader/preprocess/postprocess/CPU/shard notes, camie skip); added transformers 5.5.4 + torchvision 0.25.0 rows to docs/environment.md; regenerated reports/cpu_profile.json (17 models, pixai 154.67 CPU-s/img = most expensive per image on CPU); flipped §6 row 08 to DONE (08/start entry above was timestamped 10:58 by a typo; actual clock was 09:57 UTC)
- result: acceptance met — reports/specs/pixai-tagger-v1.json + reports/outputs/pixai-tagger-v1.{json,npy}; 6/6 fixtures; no blockers; Group C closed (pixai stays transformers/trust_remote_code torch-only; camie-tagger-v2 ONNX already Group B from 07 — nothing else to move; cl-tagger-v2 C->B from 07 unchanged)
- artifacts: reports/specs/pixai-tagger-v1.json, reports/outputs/pixai-tagger-v1.{json,npy}, docs/test_log.md, docs/environment.md, reports/cpu_profile.json, plan/00_master_plan.md (§6), tracking.md
- open: .parts/ shard files kept on disk (as in 05-07); batching/sanity measured on fixture 01 only (extras); README BF16-forward path not benchmarked on CPU (fp32 checkpoint used); no ONNX export in repo -> no parity block possible
- next: subplan 09 (P5 docs: model_matrix, 17 model cards, abstraction findings) — carry cl-tagger-v2 C->B + pixai trust_remote_code/pad-without-stretch/rating-last-4 findings into the docs
- STATUS: 08 DONE

## [2026-12-20 10:14 UTC] 09/start — P5 docs: read plans/guide/cards, plan make_reports.py + generated docs
- did: read plan/00 + plan/09, tail of tracking.md, tagger_framework_grouping_abstraction_guide.md; inspected all 17 spec cards (24 keys), 17 outputs (.json top50 per fixture + .npy), reports/cpu_profile.json, models.yaml, docs/environment.md + docs/test_log.md (both current through subplan 08), scripts/preprocess_lib.py + probe_model.py family loaders/preprocessors
- result: docs/model_cards/ does not exist yet; scripts/make_reports.py does not exist yet; final grouping confirmed A=12 (6 animetimm + 5 WD v3 + ashen), B=4 (danbooru, cl-tagger, camie, cl-tagger-v2), C=1 (pixai); all 17 cards have open_questions=[]
- artifacts: none yet
- next: write scripts/make_reports.py (models.yaml + specs -> matrix, 17 cards, findings doc), generate + validate

## [2026-12-20 10:16 UTC] 09/impl — make_reports.py written; 19 docs generated (matrix + 17 cards + findings); snippets smoke-tested
- did: wrote scripts/make_reports.py (deterministic, no timestamps; reads models.yaml + reports/specs/*.json + reports/outputs/*.json; generates docs/model_matrix.md with the 16 required columns, docs/model_cards/<slug>.md from the step-3 template, docs/abstraction_layer_findings.md with final grouping/corrections, capability matrix, interface proposal (TaggerBackend/Preprocessor/LayoutAdapter/TagDecoder/EmbeddingCapability) + per-model adapter assignment + guide right/wrong + caveats; --check mode verifies docs on disk match)
- did (fixes after first render): short_resize now checks pad before stretch (pixai was mislabeled 'stretch' -> 'resize+pad'); parity_short fallback returns 'n/a (ONNX only)' for onnxruntime cards without a parity block (camie); card snippet note uses the real slug; mean/std rounded to 6 decimals; findings 'no threshold artifact' count fixed to 7 (5 WD v3 + ashen + cl-tagger)
- result: 19/19 docs generated, make_reports.py --check OK; 17/17 card snippets compile (ast.parse); smoke-ran the exact card snippets for wd-vit-v3 and animetimm-caformer-b36 -> rc=0 and top-5 match reports/outputs/<slug>.json exactly (wd-vit-v3 1girl/solo/apron/twintails/long_sleeves; caformer 1girl/solo/apron/long_sleeves/open_mouth)
- artifacts: scripts/make_reports.py, docs/model_matrix.md, docs/model_cards/*.md (17), docs/abstraction_layer_findings.md
- next: final acceptance check, verify environment/test_log unchanged (current), flip §6 row 09, close 09

## [2026-12-20 10:18 UTC] 09/done — P5 docs complete: 17-row matrix, 17 model cards, abstraction findings; §6 row 09 flipped
- did: verified acceptance (matrix 17 rows x 16 required columns; 17 model cards with requirements/files/pip/custom code + minimal run snippet + preprocessing spec + output semantics + observed top-10 per fixture + gotchas/open questions; findings lists A/B/C grouping with corrections vs the guide, capability matrix, interface proposal + per-model adapter assignment, guide right/wrong); checked docs/test_log.md + docs/environment.md are current through subplan 08 (nothing missing, left unchanged); flipped §6 row 09 to DONE
- result: acceptance met — scripts/make_reports.py reproduces all 19 generated docs byte-for-byte (--check OK); docs carry cl-tagger-v2 C->B, pixai trust_remote_code/pad-without-stretch/rating-last-4, animetimm thresholds.csv/best_threshold, WD ONNX-primary, camie alpha-dropped, danbooru BGR [-1,1]/24k general-only, cl-tagger empirical BGR/3 versions, ashen torch-only, RLIMIT_CPU sharding + CPU-s/img table
- artifacts: scripts/make_reports.py, docs/model_matrix.md, docs/model_cards/*.md (17), docs/abstraction_layer_findings.md, plan/00_master_plan.md (§6), tracking.md
- open: none for 09; spec cards/outputs untouched (no re-probes run); subplan 10 smoke test can use the generated snippets (wd-vit-v3 + animetimm-caformer-b36 already verified here)
- next: subplan 10 (P6 verify & close)
- STATUS: 09 DONE

## [2026-12-20 12:00 UTC] 10/start — P6 verify & close: read plans + tracking tail, extract exact card snippets
- did: read plan/00_master_plan.md + plan/10_p6_verify_close.md + tail of tracking.md; extracted the exact "Minimal run snippet" ```python block from docs/model_cards/wd-vit-v3.md and docs/model_cards/animetimm-caformer-b36.md; loaded recorded top-5 from reports/outputs/<slug>.json (fixtures["01_portrait.png"]["top50"][:5])
- result: baseline to reproduce — wd-vit-v3: 1girl, solo, apron, twintails, long_sleeves; animetimm-caformer-b36: 1girl, solo, apron, long_sleeves, open_mouth; both cards have exactly one python block
- artifacts: none yet
- next: run both snippets verbatim in fresh subprocesses from repo root (300 s wall timeout each), compare top-5 sets; completeness check; cleanup; closing entry; flip §6 row 10


## [2026-12-20 11:25 UTC] 10/done — P6 verify & close: smoke test passes, completeness OK, cleanup done, project closed
- did (smoke test from docs only): extracted the exact ```python block from docs/model_cards/wd-vit-v3.md and docs/model_cards/animetimm-caformer-b36.md, ran each verbatim in a fresh subprocess from the repo root with a 300 s wall timeout (both rc=0, far under the 600 CPU-s cap); compared top-5 of fixtures/images/01_portrait.png against reports/outputs/<slug>.json fixtures["01_portrait.png"]["top50"][:5]
  - wd-vit-v3: 2.31 s wall / 8.06 CPU-s / peak RSS 788 MB -> 1girl, solo, apron, twintails, long_sleeves (exact match: same top-5 set, same order, all 5 probabilities identical to 6 dp)
  - animetimm-caformer-b36: 5.21 s wall / 10.84 CPU-s / peak RSS 1715 MB -> 1girl, solo, apron, long_sleeves, open_mouth (exact match: same top-5 set, same order, all 5 probabilities identical to 6 dp)
  - result: both documented snippets work as-is; no card/spec/output changes needed (spec cards + outputs untouched in 10)
- did (completeness): 17/17 spec cards reports/specs/<slug>.json (schema tagger_spec/v1, 24 top-level keys, 0 blocked, open_questions=[] everywhere); 17/17 outputs .json + .npy (6 fixtures each, top-50 per fixture); docs/model_matrix.md 17 data rows x 16 columns; docs/model_cards/ 17 cards; docs/environment.md + docs/test_log.md present and current through 08 (no gap found, left unchanged); docs/abstraction_layer_findings.md present; `python scripts/make_reports.py --check` -> OK (19 generated docs up to date); download manifest 17/17 status ok, files_ok==files_expected, no missing/size mismatches, 65.43 GB on disk == expected; models/ has 17 dirs (67 GB)
- did (cleanup): `du -sh .hf_home` = 6.8 MB -> NOT deleted (rule: delete only if it duplicates > 1 GB; it is far below threshold and no runtime path depends on it — all models are local under models/<slug>/ and both smoke tests ran without HF_HOME); models/ kept; .cache/ untouched (258 GB unrelated models); `df -h .` = 455G total / 342G used / 90G available (80% used, >= 40 GB free rule satisfied)
- did (plan): flipped §6 row 10 to DONE (all §6 rows 01–10 DONE); ticked all 7 §1 checkboxes (no exceptions); set plan header Status to COMPLETE; appended this closing entry
- artifacts: tracking.md (this entry), plan/00_master_plan.md (§1 + §6 + header), unsloth-tmp/smoke10/* (snippet copies + .out/.err run evidence; not canonical)
- note: the 10/start entry above was timestamped 12:00 UTC by typo; actual clock was ~11:20 UTC
- open questions (project-level; all 17 spec cards have open_questions=[]):
  1. cl-tagger preprocessing is empirical (README documents none; third-party RGB claim flagged) — BGR confirmed empirically.
  2. camie-tagger-v2 drops alpha (repo behaviour, documented as-is).
  3. cl-tagger-v2 README tag count 108,036 vs vocabulary 108,139 — trust the vocabulary.
  4. Batching not measured for animetimm-eva-giant-560 and animetimm-vit-giantopt-siglip-384; batching/sanity measured on fixture 01 only for sharded models.
  5. pixai-tagger-v1 channel/scale sanity is weakly discriminative (preprocessing taken verbatim from the repo RescalePadProcessor); README BF16 path not benchmarked on CPU (fp32 checkpoint used).
  6. No ONNX export for pixai-tagger-v1, ashen canary, animetimm-convnextv2-huge, animetimm-vit-giantopt-siglip-384, animetimm-eva-giant-560 -> no ONNX parity block; danbooru-tagger-v1 / cl-tagger / camie-tagger-v2 / cl-tagger-v2 are ONNX-only (no torch parity).
  7. Shard part files reports/{specs,outputs}/.parts/ kept on disk as raw evidence (not deleted); .hf_home kept (6.8 MB < 1 GB threshold).
  8. Smoke test covers 2 representative models (1 ONNX, 1 timm) per plan; the other 15 card snippets were ast-compiled in 09 but not executed end-to-end in 10.
- docs pointers: docs/model_matrix.md · docs/model_cards/<slug>.md (17) · docs/abstraction_layer_findings.md · docs/environment.md · docs/test_log.md · reports/specs/<slug>.json · reports/outputs/<slug>.{json,npy} · reports/cpu_profile.json · reports/download_manifest.json · scripts/make_reports.py (regenerates all 19 docs; --check OK)

## [2026-12-20 11:25 UTC] 10/summary — per-model final summary table (slug -> downloaded -> inference -> latency -> notes)
- latency = CPU s/img (process rusage user+sys) · wall s/img, from reports/cpu_profile.json (CPU-only, 12 threads)

| slug | downloaded | inference | latency (CPU-s/img · wall s/img) | notes |
|---|---|---|---|---|
| `animetimm-caformer-b36` | 16/16 files, 1.61 GB | 6/6 fixtures, 6/6 top-50 | 15.77 · 1.48 | A · timm caformer_b36; ONNX↔torch parity pass; thresholds.csv/best_threshold; **smoke-tested in 10** |
| `animetimm-convnextv2-huge` | 14/14 files, 5.55 GB | 6/6 fixtures, 6/6 top-50 | 56.00 · 5.67 | A · timm convnextv2_huge; no ONNX; thresholds.csv/best_threshold; probed in shards |
| `animetimm-eva02-large-448` | 17/17 files, 3.81 GB | 6/6 fixtures, 6/6 top-50 | 45.62 · 4.38 | A · timm eva02_large_patch14_448; ONNX↔torch parity pass; thresholds.csv/best_threshold |
| `animetimm-swinv2-base-256` | 16/16 files, 1.27 GB | 6/6 fixtures, 6/6 top-50 | 15.78 · 1.48 | A · timm swinv2_base_window8_256; ONNX↔torch parity pass; thresholds.csv/best_threshold |
| `animetimm-vit-giantopt-siglip-384` | 16/16 files, 9.47 GB | 6/6 fixtures, 6/6 top-50 | 88.62 · 8.88 | A · timm vit_giantopt_patch16_siglip_384; no ONNX; batching not measured; peak RSS 9.9 GB |
| `animetimm-eva-giant-560` | 15/15 files, 8.25 GB | 6/6 fixtures, 6/6 top-50 | 110.41 · 11.21 | A · timm eva_giant_patch14_560; no ONNX; heaviest animetimm; batching not measured |
| `wd-eva02-large-v3` | 8/8 files, 3.78 GB | 6/6 fixtures, 6/6 top-50 | 28.62 · 2.67 | A · ONNX primary + torch parity pass; BGR [0,255] |
| `wd-vit-large-v3` | 9/9 files, 3.78 GB | 6/6 fixtures, 6/6 top-50 | 31.39 · 2.95 | A · ONNX primary + torch parity pass; BGR [0,255] |
| `wd-swinv2-v3` | 8/8 files, 1.27 GB | 6/6 fixtures, 6/6 top-50 | 7.98 · 0.73 | A · ONNX primary + torch parity pass; BGR [0,255] |
| `wd-convnext-v3` | 8/8 files, 1.18 GB | 6/6 fixtures, 6/6 top-50 | 6.35 · 0.58 | A · ONNX primary + torch parity pass; BGR [0,255] |
| `wd-vit-v3` | 8/8 files, 1.14 GB | 6/6 fixtures, 6/6 top-50 | 6.18 · 0.57 | A · ONNX primary + torch parity pass; BGR [0,255]; **smoke-tested in 10** |
| `ashen-wd-eva02-2026-canary` | 7/7 files, 1.28 GB | 6/6 fixtures, 6/6 top-50 | 45.34 · 4.45 | A · torch-only (no ONNX); WD-style BGR; no thresholds file |
| `danbooru-tagger-v1` | 9/9 files, 1.98 GB | 6/6 fixtures, 6/6 top-50 | 37.48 · 3.96 | B · ONNX (2 variants parity pass); BGR [-1,1]; ~24k general-only vocab |
| `cl-tagger` | 11/11 files, 8.43 GB | 6/6 fixtures, 6/6 top-50 | 29.36 · 2.93 | B · ONNX only; 3 versions, canonical 1_02 (51,213 tags); preprocess empirical (BGR); no thresholds |
| `camie-tagger-v2` | 127/127 files, 1.70 GB | 6/6 fixtures, 6/6 top-50 | 8.64 · 0.88 | B · ONNX only; alpha dropped; 3 outputs (refined_predictions main) |
| `pixai-tagger-v1` | 22/22 files, 1.95 GB | 6/6 fixtures, 6/6 top-50 | 154.67 · 19.04 | C · transformers trust_remote_code; vocab in config.json; pad-without-stretch; 486.3M fp32; heaviest (154.7 CPU-s/img) |
| `cl-tagger-v2` | 25/25 files, 8.97 GB | 6/6 fixtures, 6/6 top-50 | 21.72 · 2.16 | B (guide: C) · ONNX + external data; README 108,036 vs vocab 108,139; per-tag thresholds |

- result: 17/17 downloaded (manifest ok, bytes match), 17/17 inference OK (6/6 fixtures each, top-50 + full prob matrix recorded), 0 blocked
- next: none — project complete
- STATUS: 10 DONE — PROJECT COMPLETE

## [2026-12-20 11:25 UTC] 10/close — final entry (exact status line per subplan acceptance)
- did: re-asserted the closing status line in the exact form required by plan/10_p6_verify_close.md (10/summary + 10/done entries above are the closing summary)
- result: all subplan 10 acceptance items met — 2-model smoke test passes from docs only, completeness 17/17 across specs/matrix/cards/outputs, cleanup decided (.hf_home kept: 6.8 MB < 1 GB; .cache untouched; 90 GB free), closing summary written
- next: none
STATUS: 10 DONE — PROJECT COMPLETE


## [2026-12-23 23:32 UTC] 10/post-close — batching verified for animetimm-eva-giant-560 and animetimm-vit-giantopt-siglip-384
- context: the two giant animetimm models were probed with `--light` in shards (RLIMIT_CPU=600 s per process), which skips the batch-of-2 test — that was the only reason for the missing `batching` data (see docs/test_log.md subplan 05 entry); it was not a model limitation
- did: wrote `scripts/check_batching.py` (loads timm + model.safetensors exactly like the card snippet; single(01_portrait) + single(02_landscape) + batch-of-2([01,02]); compares raw logits like the other animetimm cards; also cross-checks sigmoid rows vs the recorded single-image rows in reports/outputs/<slug>.npy); ran it in a fresh subprocess per model (300 s wall timeout, 12 threads, both rc=0)
- result: dynamic batching supported on both — animetimm-eva-giant-560 max|Δ| 5.72e-06 (row0 3.81e-06, row1 5.72e-06), 466.7 CPU-s (load 59.9 + infer 406.8), 54.2 s wall, peak RSS 8.56 GB; animetimm-vit-giantopt-siglip-384 max|Δ| 1.53e-05 (row0 1.34e-05, row1 1.53e-05; >1e-5 heuristic gotcha, same order as caformer 1.53e-05), 376.4 CPU-s (load 63.8 + infer 312.6), 55.4 s wall, peak RSS 9.72 GB; cross-check: singles reproduce the recorded outputs exactly (prob diff 0.0), batch rows match recorded probs to <=1.3e-06
- artifacts: scripts/check_batching.py, reports/batching_check.json (raw evidence), reports/specs/{animetimm-eva-giant-560,animetimm-vit-giantopt-siglip-384}.json (batching + gotchas), regenerated docs (scripts/make_reports.py; --check OK), docs/test_log.md (follow-up entry), handoff zip rebuilt
- open: none new; channel_scale_sanity for the two giants remains skipped (--light; preprocess.json is the repo's own source of truth)
- next: none
STATUS: 10 DONE — PROJECT COMPLETE
