# 01 — Project skeleton and runtime environment

**Status:** DONE · **Depends on:** — · **Blocks:** everything · **Master:** `PLAN.md`

## Goal
An installable package `booru_dataset_tagger` (distribution `booru-dataset-tagger`, D-013) with the two missing runtime dependencies installed (`PySide6`, `onnxruntime`), a runnable entry point, logging with secret redaction, app-path helpers and a pytest harness. No application behaviour yet.

## Inputs
- `SPEC.md` §1.2 intro (PySide6 / Qt 6), §1.2 *Configuration persistence*
- `DECISION_LOG.md` D-013 (package layout), D-014 (dependencies), D-026 (packaging)
- `booru_taggers_abstraction_layer_handoff/docs/environment.md` (measured versions)
- phase-2 prompt *Environment*: torch 2.10.0+cu130, timm 1.0.28, transformers 5.5.4, pillow 13.0.0, numpy 2.5.4, psutil 7.2.2 present; onnxruntime + PySide6 missing; no GPU

## Steps
1. `pyproject.toml`: name `booru-dataset-tagger`, `src/` layout, requires-python >= 3.11, dependencies (PySide6, onnxruntime, torch, timm, transformers, safetensors, huggingface_hub, pillow, numpy, psutil), console script `booru-tagger = booru_dataset_tagger.app:main`, pytest config.
2. Create the package tree of `DESIGN.md` §2 with `__init__.py` files; `__version__ = "0.1.0"`.
3. `pip install -e .` and install the two missing packages; record versions.
4. `scripts/check_env.py` — prints python, package versions, ORT providers, `torch.cuda.is_available()`, cpu count, RAM, disk; exit 0.
5. `paths.py` — config dir, log dir, default model dir (`<workspace>/models`).
6. `logsetup.py` — stderr + rotating file handler; `RedactionFilter` + `register_secret()`.
7. `app.py` / `__main__.py` — `main(argv)`: `--version` prints and exits; otherwise builds the `QApplication` (no window yet).
8. `tests/conftest.py` (`QT_QPA_PLATFORM=offscreen`) + `tests/test_smoke.py`.
9. Git: `git init -b main`; `.gitignore` (token files `*_token.txt`, `models/`, `.hf_cache/`, `.cache/`, `unsloth-tmp/`, `.unsloth_attachments/`, `*.zip`, `__pycache__/`, `.pytest_cache/`, `*.log`, `dist/`, `build/`, `*.egg-info/`); commit the docs + the handoff (15 MB) + the skeleton; add the remote `https://github.com/paoloinverse/Booru-Autotagger_v2.git` and push `main` with the token from `GITHUB_token.txt` through a transient credential helper — never in `.git/config`, never on the command line, never echoed.
10. `tests/test_no_secrets.py`: asserts no token value (read from `HF_token.txt` / `GITHUB_token.txt` at test time) appears in any tracked file.

## Checklist
- [x] `pyproject.toml` declares the package, the `booru-tagger` console script and the dependency set; `pip install -e .` succeeds — evidence: pip output in `tracking.md` (`PIP_IGNORE_INSTALLED=0 python -m pip install -e .` → `Successfully installed booru-dataset-tagger-0.1.0`, all dependencies already satisfied)
- [x] `python -m booru_dataset_tagger --version` exits 0 and prints the version without a display — evidence: command output in `tracking.md` (`booru-tagger 0.1.0`, exit 0) + `tests/test_smoke.py::test_module_version_command`
- [x] `python scripts/check_env.py` prints the package versions, the ORT providers and `torch.cuda.is_available()` (False here) — evidence: output recorded in `tracking.md` (PySide6 6.12.1, onnxruntime 1.32.0, torch 2.10.0+cu130, providers `AzureExecutionProvider, CPUExecutionProvider`, `torch.cuda.is_available(): False`)
- [x] `PySide6` imports and a `QApplication` constructs under `QT_QPA_PLATFORM=offscreen` — evidence: `tests/test_smoke.py::test_qt_offscreen` passed
- [x] logging writes to stderr and a rotating file; a registered secret never appears in the output — evidence: `tests/test_logging.py` passed (4 tests: stderr+file, secret redaction, exception redaction, rotation)
- [x] path helpers resolve the config dir, the log dir and the default model dir — evidence: `tests/test_paths.py` passed (8 tests)
- [x] `pytest` collects and passes the skeleton tests — evidence: pytest output in `tracking.md` (`23 passed, 1 warning`)
- [x] `src/booru_dataset_tagger/data/` exists and is declared as package data in `pyproject.toml` — evidence: `pyproject.toml` `[tool.setuptools.package-data]` + `src/booru_dataset_tagger/data/__init__.py`; `tests/test_smoke.py::test_pyproject_declares_console_script_and_package_data` passed
- [x] git repository initialised on branch `main`; `.gitignore` excludes the token files, `models/`, `.hf_cache/`, `.cache/`, `unsloth-tmp/`, `.unsloth_attachments/`, `*.zip` and the caches; the first commit is pushed to `https://github.com/paoloinverse/Booru-Autotagger_v2` — evidence: `git log --oneline` → `c38eacc phase 2: build plan + docs; phase 3: project skeleton (subplan 01)`; `git ls-remote origin` → `c38eaccc51c7faf99b22dad702ae57c79982154c refs/heads/main`
- [x] no token value appears in any tracked file or in the git history — evidence: `tests/test_no_secrets.py` passed (2 tests); `git grep -I -F -q -f HF_token.txt` and `git grep -I -F -q -f GITHUB_token.txt` no match (exit 1); `git log --all -p | grep -q -F -f ...` no match (exit 1)

## Artifacts
`pyproject.toml`, `.gitignore`, `src/booru_dataset_tagger/{__init__,__main__,app,paths,logsetup}.py`, `scripts/check_env.py`, `tests/conftest.py`, `tests/test_smoke.py`, `tests/test_logging.py`, `tests/test_paths.py`, `tests/test_no_secrets.py`

## Gotchas
- Do **not** reinstall torch (cu130 wheel, ~2.5 GB, no GPU here).
- `onnxruntime` needs a cp313 wheel (1.32.0 was measured in the handoff environment).
- Headless box: every Qt test needs `QT_QPA_PLATFORM=offscreen`.
- `nvidia-smi` exists but there is no driver — `torch.cuda.is_available()` is the truth.
- Never print or log tokens (D-022). `HF_token.txt` (gated downloads, for subplan 04) and `GITHUB_token.txt` (the new empty repo `paoloinverse/Booru-Autotagger_v2`, branch `main`) are in the workspace root and must never be committed.
- The GitHub remote is a fresh, empty repository: the first push creates `main`.
- `.cache/` in the workspace is 258 GB of unrelated models — ignore it, never add it.
- The handoff directory (15 MB) is committed as project evidence; its `.zip` duplicate is ignored.
