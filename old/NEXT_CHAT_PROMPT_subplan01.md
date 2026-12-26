# Booru Dataset Tagger — session 2: execute subplan 01 (project skeleton) and make the first push

You are continuing the **Booru Dataset Tagger** project: a PySide6 (Qt 6) desktop application that runs booru tagger models over image datasets and exposes the loaded ensemble over MCP.

Phase 1 (requirements → specification) and phase 2 (specification → build plan) are **finished**. This chat executes **subplan 01** of the build plan: the project skeleton. Nothing else — subplans 02…16 are for later chats.

## Where things stand (workspace root)

| path | what it is |
|---|---|
| `SPEC.md` | the living specification (source of truth for behaviour). §1.1 capabilities, §1.2 implementation, Appendix A (superseded), Appendix B (10 decisions) |
| `PLAN.md` | the single master plan: master checklist, 16-row status table (all `TODO`), coverage matrix, milestones. **Read §0, §0.1, §3, §5.** |
| `plan/01_project_skeleton.md` | **this chat's work package** — its `## Checklist` is the acceptance criteria |
| `plan/02…16_*.md` | the other 15 work packages (later chats) |
| `DESIGN.md` | how it is built: module map (§2), interfaces, pipeline, threading, formats, config schema (§8), error handling |
| `DECISION_LOG.md` | ADR log — D-001…D-030, all `accepted` (the five `proposed` ones were approved by the user on 2026-12-26) |
| `LEARNINGS.md` | durable findings + gotchas |
| `SESSIONS.md` | one entry per chat |
| `tracking.md` | append-only work log — **read the tail only**, append at the start and the end of the session |
| `old/` | phase-1 archive + the phase-2 prompt (`old/NEXT_CHAT_PROMPT_phase2.md`) |
| `booru_taggers_abstraction_layer_handoff/` | measured model documentation (17 spec cards, recorded outputs, fixtures) — **read-only evidence, never edit** |
| `HF_token.txt` | HuggingFace token (fine-grained read) — needed by subplan 04, **not in this chat** |
| `GITHUB_token.txt` | GitHub token for the new repo — used in this chat for the first push |

**Environment:** Python 3.13.12 · 12 cores · 93 GB RAM · ~100 GB free disk · **no GPU** (`torch.cuda.is_available() == False`) · `onnxruntime` and `PySide6` are **not installed yet** · torch 2.10.0+cu130, timm 1.0.28, transformers 5.5.4, pillow 13.0.0, numpy 2.5.4, psutil 7.2.2 present · no model weights on disk · the workspace is **not a git repository yet**.

**GitHub:** the user created an empty repository — `https://github.com/paoloinverse/Booru-Autotagger_v2` (public, default branch `main`). The first commit of this project goes there.

## Read first

1. `PLAN.md` — §0 (how to use the plan), §0.1 (scope), §3 (status table), §5 (milestones).
2. `plan/01_project_skeleton.md` — the whole file; its `## Checklist` is the definition of the finished part.
3. `DESIGN.md` §1–§2 (architecture, package layout) and §8 (config schema — only for the path helpers).
4. `DECISION_LOG.md` D-011…D-014, D-021, D-022, D-026.
5. The tail of `tracking.md` (last ~40 lines) and `SESSIONS.md`.
6. `booru_taggers_abstraction_layer_handoff/docs/environment.md` for the measured versions.

## What this chat must produce

Subplan 01, end to end:

- the `pyproject.toml` (name `booru-dataset-tagger`, `src/` layout, deps, console script `booru-tagger`, pytest config) and the package tree of `DESIGN.md` §2 (`core/`, `mcp/`, `gui/`, `data/`), `__version__`;
- `pip install -e .` plus the two missing packages (`PySide6`, `onnxruntime`); record the versions;
- `scripts/check_env.py`, `paths.py`, `logsetup.py` (with the secret-redaction filter), `app.py` / `__main__.py` (`--version`);
- `tests/conftest.py` (`QT_QPA_PLATFORM=offscreen`), `tests/test_smoke.py`, `tests/test_logging.py`, `tests/test_paths.py`, `tests/test_no_secrets.py`;
- `git init -b main`, `.gitignore`, the first commit, the remote and the first push to `https://github.com/paoloinverse/Booru-Autotagger_v2` (branch `main`).

## Rules

- **The checklist rule.** Tick a box only with the evidence behind it and append ` — evidence: <file | command | test>` to the line. A subplan is `DONE` only when every box in its own checklist is ticked and evidenced. No box without proof.
- Append a **start** entry to `tracking.md` before working and an **end** entry after; format `## [YYYY-MM-DD HH:MM UTC] <id>/<phase> — <title>` + `did / result / artifacts / next`. Newest at the bottom; never edit an old entry.
- Update the `PLAN.md` status table (row 01 → `WIP` at the start, `DONE` at the end) and the `Status:` line at the top of `plan/01_project_skeleton.md` in the same session. Add a `SESSIONS.md` entry for this chat.
- If the implementation deviates from `DESIGN.md`, update `DESIGN.md` in the same session. If something is ambiguous, add a `DECISION_LOG.md` entry and ask — do not choose silently.
- **Never edit `booru_taggers_abstraction_layer_handoff/`** (read-only evidence).
- **Tokens:** `GITHUB_token.txt` is for the push in this chat; `HF_token.txt` is for subplan 04 later. Never echo, print, log, commit or paste either one; never put a token in `.git/config`, in a remote URL or in a commit message. `.gitignore` lists `*_token.txt`; `tests/test_no_secrets.py` proves no tracked file contains a token value. Use the token through a transient credential helper (e.g. `git -c credential.helper='!f() { echo username=x-access-token; echo "password=$(cat GITHUB_token.txt)"; }; f' push -u origin main`) — the file is read at push time, the token is not stored anywhere.
- Do **not** reinstall torch; `nvidia-smi` exists but there is no driver; headless box → `QT_QPA_PLATFORM=offscreen` in every Qt test.
- Do **not** start subplan 04 (downloads, ~65.4 GB) or any other subplan in this chat. If 01 is DONE and the user asks to continue, the next subplan is 02 (`plan/02_model_spec_registry.md`).

## Commit / push notes

- Commit the docs (`SPEC.md`, `PLAN.md`, `DESIGN.md`, `DECISION_LOG.md`, `LEARNINGS.md`, `SESSIONS.md`, `tracking.md`, `plan/`, `old/`), the handoff directory (15 MB, evidence) and the skeleton. Do **not** commit: the token files, `models/`, `.hf_cache/`, `.cache/` (258 GB of unrelated models), `unsloth-tmp/`, `.unsloth_attachments/`, the handoff `.zip` duplicate, `__pycache__/`, `.pytest_cache/`, `*.log`, `dist/`, `build/`, `*.egg-info/`.
- The repo is **public**: double-check `git status` / `git ls-files` before the push that no token and no large unrelated file is staged.
- Suggested first commit message: `phase 2: build plan + docs; phase 3: project skeleton (subplan 01)`.
- The remote is empty — the first push creates `main`.

## Definition of done for this chat

- every `- [ ]` in `plan/01_project_skeleton.md` ticked with evidence;
- `PLAN.md` row 01 = `DONE`, subplan `Status: DONE`;
- `tracking.md` start + end entries, `SESSIONS.md` session 2 entry;
- the first commit is pushed to `https://github.com/paoloinverse/Booru-Autotagger_v2` (branch `main`) and `git ls-remote` shows it;
- no code outside subplan 01; stop and report for the user's review.
