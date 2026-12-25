# 12 — MCP HTTP server

**Status:** TODO · **Depends on:** 09, 10, 11 · **Blocks:** 15, 16

## Goal
Expose the loaded ensemble over HTTP: the bind list of `SPEC.md` §1.2, the request/response schema, concurrent requests queued per device, non-blocking background init, no authentication.

## Inputs
- `SPEC.md` §1.1 *MCP HTTP Server Mode*; §1.2 *MCP HTTP server* (bind list, request, response)
- D-009, D-010, D-018, D-027; `DESIGN.md` §10

## Steps
1. `mcp/protocol.py`: request/response dataclasses, validation, JSON-RPC framing (D-018).
2. `mcp/server.py`: `ThreadingHTTPServer`, bind list apply/refresh, exposed warning, handlers → `engine.predict`.
3. Interface enumeration (name, IPv4, IPv6, up/down).
4. Tests.

## Checklist
- [ ] bind list entries `{address, port, enabled}`; candidates = loopback 127.0.0.1 / ::1, the localnet address per physical interface (name, IPv4, IPv6, up/down), wildcards 0.0.0.0 / :: — evidence: `tests/test_mcp_binds.py`
- [ ] default loopback only, shared port 8765; per-address port override — evidence: test
- [ ] enabling `0.0.0.0` / `::` together with a specific address of the same family on the same port is refused — evidence: test
- [ ] non-loopback entries are marked *exposed* and carry the no-auth warning — evidence: test
- [ ] Apply rebinds without reloading models; Refresh re-enumerates and matches by interface name — evidence: test
- [ ] request schema: `image {path|b64}`, `return` subset, `positives`, `negatives`, `threshold {mode: mcut|static, value}`, `models`; defaults — evidence: test
- [ ] response schema: `tags_csv`, `tags [{tag, score, category, promoted}]`, `embeddings`, `raw` (paths only) — evidence: test
- [ ] `tags_csv` equals the batch caption for the same image and settings — evidence: test
- [ ] concurrency: requests queue on the per-device lock; background model init does not block the server — evidence: test
- [ ] no authentication anywhere (no auth header check, no login route) — evidence: test/review
- [ ] exports in MCP mode go to the export folder and their paths are returned — evidence: test
- [ ] JSON-RPC 2.0 `initialize` / `tools/list` / `tools/call` (`tag_image`) and the plain `POST /tag` both work (D-018) — evidence: test

## Artifacts
`mcp/protocol.py`, `mcp/server.py`, `tests/test_mcp_*.py`

## Gotchas
- D-018 is settled (approved 2026-12-26): JSON-RPC 2.0 MCP (`initialize` / `tools/list` / `tools/call`) **and** the plain `POST /tag`, one handler.
- No auth by design: do not add one.
- `raw` is a path list, never the dense vector inline.
- The listener must not die on a bad request.
- Absolute paths only resolve when the client sees the same filesystem.
