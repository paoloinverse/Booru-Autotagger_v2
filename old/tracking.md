# Booru Dataset Tagger — project tracking

Append-only log. Newest entries at the bottom; read the tail. Format:
`## [YYYY-MM-DD HH:MM UTC] <id>/<phase> — <title>` with `did / result / artifacts / next`.

## [2026-12-24 00:20 UTC] 01/start — merge additional functions & skills into the specifications proposal
- did: read `classifier_specifications_proposal.md` (5.5 KB, sections 1.1 capabilities + 1.2 implementation) and `classifier_additional_functions_and_skills.md` (5 topics: file/folder navigation, positive tag promotion, local model storage, CPU/GPU selection, inference/export/MCP)
- did: read the handoff design doc (`docs/abstraction_layer_findings.md`), `docs/model_matrix.md`, `models.yaml`, `reports/cpu_profile.json`, 17 spec cards (preprocess / output / embeddings / batching / tags / thresholds / runtime) to ground every merged claim in measured facts
- plan: (1) archive the pre-merge proposal, (2) merge new capabilities into 1.1 in the existing bullet voice, grouped by theme, (3) merge the technical counterparts into 1.2 as sub-sections, (4) move the superseded legacy preprocessing block to Appendix A with a contradiction note, (5) add a short open-points appendix, (6) verify nothing was lost
- note: GUI framework = PySide6 (stated by user; the proposal already used QThread/QTableWidget/WordWrapDelegate) — to be written up as an explicit framework rationale in 1.2
- next: write the merged document

## [2026-12-24 00:55 UTC] 01/merge — merged classifier_additional_functions_and_skills.md into classifier_specifications_proposal.md
- did: rewrote `classifier_specifications_proposal.md` as one document: 1.1 (user capabilities, grouped: Models/storage/hardware · Dataset/images/tag review · Tag control · Execution · Export/persistence) and 1.2 (implementation, 13 sub-sections) + Appendix A + Appendix B
- did: every original bullet kept verbatim (checked: 33/35 original content lines match at >=0.79 similarity; the 2 rewritten ones are the HF_HOME/storage bullet — now user-selectable model dir — and the WordWrapDelegate/PreviewWindow line, which now sits in the per-image tag view bullet)
- did: added PySide6 rationale (intro + 1.2 "GUI (PySide6 / Qt 6)") per user note; 17-row placement table generated from reports/cpu_profile.json
- result: 5/5 topics of the additional file merged in both halves (capability + implementation): tree/multiselect/per-image tags+undo-redo; positive tag promotion; local model storage + smart inspection; CPU/GPU selection; batch/multi-device/embeddings/raw/MCP
- artifacts: classifier_specifications_proposal.md (26.4 KB, 230 lines), _archive/classifier_specifications_proposal.2026-12-24.pre-merge.md (original, 5,466 B, sha256[:12]=34fc46f164a5), _archive/proposal_preview.html (render check)
- next: verify (markdown render, JSON blocks, no lost content) and report the contradictions found in the legacy block

## [2026-12-24 01:05 UTC] 01/verify — render + content check, contradictions flagged
- did: markdown-it render → 1 table, 3 fenced blocks (3 JSON, all parse), 26 lists, 1 blockquote; code fences balanced (6); inline math balanced outside code spans; heading tree 2× h2 + 15× h3 + 2 appendices
- did: checked the legacy "data handling and preprocessing" block against the abstraction layer → 4 contradictions: (1) target size/layout sniffed from sess.get_inputs()[0].shape (really per-model recipe, 384–1008 px, only WD v3 NHWC); (2) single /255 switch (really [0,255] / [0,1] / [-1,1] / ±0.5 + ImageNet/CLIP); (3) RGBA always composited on white (camie + cl-tagger-v2 drop alpha); (4) cv2 INTER_AREA (really bicubic / LANCZOS / bilinear + letterbox / pad-square / stretch / pad-without-stretch)
- result: legacy block moved to Appendix A with a status note naming the 4 contradictions; the parts that survive (Unicode-safe reading, RGB/BGR per model) kept in 1.2
- artifacts: none new
- next: user review of Appendix B (8 open points) before any implementation work
- correction: 1.2 has 10 sub-sections (15 `###` headings in total, 5 of them in 1.1)

## [2026-12-24 01:40 UTC] 02/answers — 8 open points answered, spec updated
- did: applied the user's answers to `classifier_specifications_proposal.md` (1.1 + 1.2 + Appendix B rewritten as a decision table)
  1. positive-list scope → lists stay global; NEW per-node immunity: two checkboxes per file/folder (immune to negative list, immune to positive list), inherited downwards, tri-state → 1.1 "Per-Node List Immunity" + new 1.2 section "List immunity (file / folder checkboxes)" (flags immune_negatives/immune_positives, nearest-ancestor-or-self resolution, stored relative to the dataset root)
  2. promotion vs negatives → promoted tag wins; conflicting entry auto-removed from the negative list (announced + undoable) → 1.1 + 1.2 "Collision with the negative list"
  3. promotion curve → knee 0.9 / asymptote 1.0 confirmed (text unchanged, moved out of open points)
  4. AMD → experimental flag, off by default, bug-report prompt on failure → 1.1 + 1.2 Devices "Experimental AMD support" + `experimental_amd` in config
  5. calibrated thresholds → per model × per category; per-category artifact fills the controls, else one operating point, per-tag best_threshold as optional layer (on by default for cl-tagger-v2), user value overrides, else post-processing → 1.2 "Threshold resolution" (rewritten) + 1.1 threshold bullet
  6. raw export → .npz confirmed (body already said so; decision recorded)
  7. undo granularity → only the edited tag is pinned; tags are elements, not substrings (CSV text is a view over an element model, commit = parse + diff → per-tag commands) → 1.1 + 1.2 GUI "Undo/redo" + "Tags are elements, not substrings"
  8. batch size → handoff updated 2026-12-23 (reports/batching_check.json, scripts/check_batching.py): eva-giant-560 5.72e-6, vit-giantopt-siglip-384 1.53e-5 → batching now 17/17, "unverified" wording removed, 1.1 count fixed (15 of 17 → all 17)
- did: re-rendered (`_archive/proposal_preview.html`) — 2 tables (placement 17 rows, decisions 8 rows), 3 JSON blocks parse, 16 h3 headings, math balanced
- result: doc 30.3 KB / 251 lines; Appendix B is now "Design decisions confirmed (2026-12-24)" with a question→decision→section table; no open points left
- artifacts: classifier_specifications_proposal.md, _archive/proposal_preview.html
- next: implementation (or a further spec pass) — no open questions outstanding

## [2026-12-24 02:00 UTC] 03/mcp-bind — MCP bind addresses/ports per interface
- did: added the missing MCP networking requirement to `classifier_specifications_proposal.md`
  - 1.1 MCP HTTP Server Mode: "local MCP endpoint" → "MCP endpoint"; bind choice stated (loopback default, physical interface, 0.0.0.0, own port each); path-request caveat reworded to "client sees the same filesystem"
  - 1.2 MCP HTTP server: intro now "binds to the addresses enabled in the GUI — loopback only by default" + new "**Bind addresses and ports**" block: entry list {address, port, enabled}, candidates (localhost 127.0.0.1/::1, localnet address of every physical interface with name/IPv4/IPv6/up-down, wildcards 0.0.0.0 and ::), loopback-only default with one shared port (e.g. 8765), 0.0.0.0-vs-specific-address conflict refused, "exposed" marking + no-auth warning, Apply rebinds the listener without reloading models, Refresh re-enumerates and matches by interface name
  - config persistence: 1.1 "Agent IP/Port" → "MCP bind addresses/ports"; 1.2 "MCP (host/port, default return set)" → "MCP (per-interface bind list — address, port, enabled — and the default return set)"
- result: doc 32.3 KB / 262 lines; render re-checked (2 tables, 3 JSON blocks, math balanced, 16 h3); no other section touched
- artifacts: classifier_specifications_proposal.md, _archive/proposal_preview.html
- next: none outstanding

## [2026-12-24 02:10 UTC] 04/mcp-auth — no OAuth/OAuth2: warning-only, operator responsibility
- did: replaced the "no auth scheme is specified for this revision" wording with a decision — MCP has no authentication by design (no OAuth/OAuth2 or any other scheme); binding beyond loopback marks the entry *exposed* and the GUI warns, leaving exposure limited to trusted internal networks/clients as the operator's responsibility
- did: same statement added to the 1.1 MCP HTTP Server Mode bullet (one trailing sentence) so the caveat is visible at capability level
- did: Appendix B extended from 8 to 10 rows (9 = MCP bind addresses, 10 = MCP authentication); intro now reads "the points that were open at the first merge, plus the two MCP decisions taken after it"
- result: doc 33.1 KB / 264 lines; render re-checked (2 tables, 29 rows, 3 JSON blocks, math balanced)
- artifacts: classifier_specifications_proposal.md, _archive/proposal_preview.html
- next: none outstanding

## [2026-12-25 23:45 UTC] 01/close — phase 1 (specification) closed; phase 2 (build plan) opens in the next chat
- did: merged the additional functions/skills into the proposal (01/merge), answered the 8 open points (02/answers), added MCP bind addresses/ports per interface (03/mcp-bind), recorded the no-authentication decision (04/mcp-auth)
- result: `classifier_specifications_proposal.md` = 33.1 KB / 264 lines — 1.1 (5 groups, 19 capability bullets), 1.2 (10 sub-sections, 39 implementation bullets), Appendix A (legacy preprocessing, superseded), Appendix B (10 confirmed decisions)
- artifacts moved to `old/`: this log (`old/tracking.md`), `classifier_additional_functions_and_skills.md` (user move), `_archive/` (pre-merge copy + render preview)
- next: phase 2 — SPEC.md / PLAN.md + subplans / DESIGN.md / LEARNINGS.md / DECISION_LOG.md / SESSIONS.md; handoff prompt in `NEXT_CHAT_PROMPT.md`
