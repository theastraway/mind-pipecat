# Changelog

## 0.1.0 (2026-12-10)

First release.

- `MindMemoryService`: a `FrameProcessor` that loads MIND context at session start, recalls relevant memories each turn (capped at 2 seconds so it never slows a call), and saves the conversation to MIND per session or per turn.
- `mind_tools()`: `remember_fact` and `recall` direct functions the LLM can call.
- `mind_mcp_client()`: connect Pipecat's `MCPClient` to MIND's hosted MCP server.
- Offline tests on real Pipecat pipelines against a local fake MIND, plus a live check (`python -m mind_check`) that writes, recalls and deletes a test memory.
- Tested with Pipecat v1.18.0.
