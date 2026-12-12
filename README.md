# mind-pipecat

Persistent memory for [Pipecat](https://github.com/pipecat-ai/pipecat) voice agents, backed by [MIND](https://m-i-n-d.ai).

A voice bot forgets everything when the call ends. With `mind-pipecat` it:

- **knows the user from the first turn.** MIND context (who the user is, their rules) loads in the background when the pipeline starts and is added to the LLM context as soon as it arrives.
- **recalls before every reply.** Each user turn is searched against MIND, and the matching memories go into the context for that turn only.
- **saves the conversation.** When the call ends, the conversation is saved as one private MIND entry (or one entry per exchange).
- **remembers facts on request.** The `remember_fact` and `recall` tools let the LLM save and look up facts itself.

It is one `FrameProcessor` and works with any STT, LLM, TTS and transport Pipecat supports. Python 3.11+ and `pipecat-ai` 1.18+. Tested with Pipecat v1.18.0 on Python 3.11, 3.12 and 3.13.

Maintained by [Astra AI](https://github.com/theastraway), the company behind MIND.

## Quickstart

```bash
pip install git+https://github.com/theastraway/mind-pipecat
export MIND_API_KEY=mind_...   # https://m-i-n-d.ai > Settings > Developer > API Keys
```

Put `MindMemoryService` between the user aggregator and the LLM, and give the LLM the tools:

```python
from mind_pipecat import MEMORY_INSTRUCTIONS, MindClient, MindMemoryService, mind_tools

mind = MindClient()

context = LLMContext(
    messages=[{"role": "system", "content": "You are a brief voice assistant.\n\n" + MEMORY_INSTRUCTIONS}],
    tools=mind_tools(mind),
)
aggregators = LLMContextAggregatorPair(context)

pipeline = Pipeline([
    transport.input(),
    stt,
    aggregators.user(),
    MindMemoryService(mind),
    llm,
    tts,
    transport.output(),
    aggregators.assistant(),
])
```

Say "I prefer window seats". Hang up, connect again and ask "what seat do I like?". A full runnable bot is in [examples/voice_agent.py](examples/voice_agent.py).

## What you get

| Piece | What it does |
| --- | --- |
| `MindMemoryService(mind, ...)` | The `FrameProcessor`. On `StartFrame` it loads MIND context in the background. On each `LLMContextFrame` it adds the context (once) and the turn's recalled memories as `developer` messages. On `EndFrame` / `CancelFrame` it saves the conversation. |
| `mind_tools(mind)` | Two Pipecat direct functions, `remember_fact(title, fact)` and `recall(question)`. List them in `LLMContext(tools=...)` and Pipecat registers them with the LLM. |
| `MEMORY_INSTRUCTIONS` | A short system-prompt block telling the model when to call the tools. |
| `mind_mcp_client()` | MIND's MCP server as a Pipecat `MCPClient`, for the no-code route below. |
| `MindClient` | A small async client for MIND's REST API (`/developer/v1`), on the `aiohttp` Pipecat already ships. |

### Memory never slows down or breaks a call

- Session context can take several seconds. It loads in the background and is added from the first turn after it arrives; no turn waits for it.
- Per-turn recall is a fast keyword search over MIND entries, cut off after `recall_timeout` (default 2 s). If it is slower, that turn runs without it.
- If MIND is down or the key is wrong, the bot runs normally and logs a warning.

### Options

```python
MindMemoryService(
    mind,
    load_context=True,
    context_sections=("user", "rules"),  # also: "soul", "priorities", "recent"
    context_for_task="booking travel",   # focus the context
    recall_each_turn=True,
    recall_limit=3,
    recall_timeout=2.0,
    save="session",                      # "session" (one entry per call), "turn" (one per exchange) or "off"
    save_title="Pipecat voice conversation",
    tags=["my-bot"],
    position=1,                          # where the developer messages go (after the system prompt)
)
```

`saved_entry_ids` lists what the service saved; `context_text` and `last_recall` show what it added.

Saved conversations hold only user and assistant text. The MIND messages the service added and tool traffic are left out.

## MCP instead of function tools

Pipecat speaks MCP, so the LLM can use MIND's own tools with no code from this package beyond a helper:

```bash
pip install "mind-pipecat[mcp] @ git+https://github.com/theastraway/mind-pipecat"
```

```python
from mind_pipecat import mind_mcp_client

mcp = mind_mcp_client()   # mind_context, mind_query, mind_remember; tools=None for all of them
context = LLMContext(messages=messages, tools=await mcp.tools())
```

Or with Pipecat alone:

```python
from mcp.client.session_group import StreamableHttpParameters
from pipecat.services.mcp_service import MCPClient

mcp = MCPClient(server_params=StreamableHttpParameters(
    url="https://www.m-i-n-d.ai/mcp", headers={"X-API-Key": os.environ["MIND_API_KEY"]},
))
```

You can combine both: `MindMemoryService` for automatic context, recall and saving, and MCP for everything else in MIND (to-dos, CRM, projects).

## Configuration

| Env var | Default | |
| --- | --- | --- |
| `MIND_API_KEY` | (required) | Read when a client is created, never at import. |
| `MIND_BASE_URL` | `https://m-i-n-d.ai` | REST base. |
| `MIND_MCP_URL` | `https://www.m-i-n-d.ai/mcp` | For `mind_mcp_client()`. |

Everything is saved as **private** MIND entries, tagged `pipecat` by default (change with `MindClient(source=...)`, `MindMemoryService(tags=[...])` or `mind_tools(client, tags=[...])`).

## Tests and the live check

```bash
pip install -e ".[test]"
pytest -q                      # real Pipecat pipelines against a local fake MIND; no network, no key
MIND_API_KEY=mind_... python -m mind_check.check
```

Run these from a clone of this repo: `mind_check` is a repo-only harness and is not shipped in the PyPI wheel. It runs the whole path against real MIND with a scripted LLM service (no LLM key, no cost), through a real pipeline: user aggregator, `MindMemoryService`, LLM, assistant aggregator.

1. A writer bot saves a fact with a random marker through `remember_fact`. Its conversation is saved when the pipeline ends.
2. A fresh reader bot, with no shared history, must get the session context and the per-turn recall in its LLM context, and must answer the right fact from `recall`.
3. The check deletes every entry it created and confirms search no longer finds them.

CI runs the tests on Python 3.11, 3.12 and 3.13, then the live check against a MIND test account. A recorded run is in [verified/](verified/).

## License

MIT

## Release

Releases are published to PyPI from a maintainer's machine, not from GitHub Actions (Actions is turned off on theastraway repos).

1. Bump the version and merge to `main`.
2. Run `~/.claude/scripts/pypi-publish-all.sh mind-pipecat` on the release Mac. It builds the sdist and wheel, runs `twine check --strict`, uploads with an account-scoped PyPI API token, and confirms the new version on PyPI. A version already on PyPI is skipped.
