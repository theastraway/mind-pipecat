from __future__ import annotations

import asyncio
import copy
import os

import pytest
from pipecat.frames.frames import EndFrame, Frame, LLMContextFrame, LLMFullResponseEndFrame, LLMFullResponseStartFrame, LLMMessagesAppendFrame, LLMTextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.workers.runner import WorkerRunner

from mind_check import check, rules
from mind_pipecat import (
    MindClient,
    MindError,
    MindMemoryService,
    format_context,
    keywords,
    mind_api_key,
    mind_mcp_client,
    search_memories,
)
from mind_pipecat.memory import CONTEXT_HEADER, RECALL_HEADER, _conversation_lines
from tests.fake_mind import FakeMind


def client_for(fake: FakeMind, key: str | None = None) -> MindClient:
    return MindClient(api_key=key or fake.key, base_url=fake.url)


class RecordingLLM(LLMService):
    """Answers every turn with "reply N" and keeps a copy of the messages it was given."""

    def __init__(self) -> None:
        super().__init__(settings=LLMSettings(
            model="recording", system_instruction=None, temperature=None, max_tokens=None, top_p=None,
            top_k=None, frequency_penalty=None, presence_penalty=None, seed=None,
            filter_incomplete_user_turns=None, user_turn_completion_config=None,
        ))
        self.seen: list[list] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return
        self.seen.append(copy.deepcopy(frame.context.get_messages()))
        await self.push_frame(LLMFullResponseStartFrame())
        await self.push_frame(LLMTextFrame(f"reply {len(self.seen)}"))
        await self.push_frame(LLMFullResponseEndFrame())


async def converse(memory: MindMemoryService, turns: list[str], *, wait_context: bool = True) -> RecordingLLM:
    llm = RecordingLLM()
    context = LLMContext(messages=[{"role": "system", "content": "Be brief."}])
    pair = LLMContextAggregatorPair(context)
    worker = PipelineWorker(Pipeline([pair.user(), memory, llm, pair.assistant()]), idle_timeout_secs=None)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())
    if wait_context:
        await memory.wait_for_context()
    for i, text in enumerate(turns, 1):
        await worker.queue_frames([LLMMessagesAppendFrame([{"role": "user", "content": text}], run_llm=True)])
        for _ in range(400):
            if len(llm.seen) >= i and any(m.get("content") == f"reply {i}" for m in context.get_messages()):
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError(f"turn {i} got no reply")
    await worker.queue_frame(EndFrame())
    await asyncio.wait_for(run, 10)
    return llm


def ours(messages: list, header: str) -> list[str]:
    return [m["content"] for m in messages if isinstance(m.get("content"), str) and m["content"].startswith(header)]


# -- helpers ------------------------------------------------------------------------------


def test_key_is_read_lazily(monkeypatch):
    monkeypatch.delenv("MIND_API_KEY", raising=False)
    with pytest.raises(MindError, match="MIND_API_KEY"):
        mind_api_key()
    monkeypatch.setenv("MIND_API_KEY", " mind_x ")
    assert mind_api_key() == "mind_x"


def test_format_context_skips_empty_and_failed_sections():
    resp = {"sections": [
        {"section": "user", "status": "ok", "items": [{"text": "Likes  tea.", "date": "2026-12-01"}]},
        {"section": "rules", "status": "ok", "items": []},
        {"section": "recent", "status": "error", "items": [{"text": "x"}]},
    ]}
    assert format_context(resp) == "User:\n- Likes tea. (2026-12-01)"
    assert format_context(None) == ""


def test_keywords_drop_stopwords_and_prefer_long_words():
    assert keywords("What is my favorite seat on flights?") == ["favorite", "flights", "seat"]
    assert keywords("what color for marker pcmind-ab12?", limit=2) == ["pcmind-ab12", "marker"]
    assert keywords("Is it? Yes, me too.") == ["yes"]
    assert keywords("") == []


def test_conversation_lines_skip_mind_messages_and_tools():
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "developer", "content": f"{CONTEXT_HEADER}:\n- x"},
        {"role": "user", "content": "Hi  there"},
        {"role": "assistant", "content": f"{RECALL_HEADER}:\n- y"},
        {"role": "tool", "content": "result"},
        {"role": "assistant", "content": "Hello"},
    ]
    assert _conversation_lines(messages) == ["User: Hi there", "Assistant: Hello"]


# -- client -------------------------------------------------------------------------------


async def test_client_rejects_html_and_errors():
    async with FakeMind(html_for="/context") as fake:
        async with client_for(fake) as mind:
            with pytest.raises(MindError, match="expected JSON"):
                await mind.context()
            with pytest.raises(MindError, match="HTTP 404"):
                await mind.get_entry("nope")
        async with client_for(fake, key="wrong") as bad:
            with pytest.raises(MindError, match="HTTP 401"):
                await bad.search_entries("x")


async def test_client_unreachable_is_a_mind_error():
    async with MindClient(api_key="k", base_url="http://127.0.0.1:9") as mind:
        with pytest.raises(MindError):
            await mind.search_entries("x")


async def test_search_memories_ranks_by_keyword_hits_and_fetches_content():
    async with FakeMind() as fake:
        fake.add("Seat preference", "Prefers window seats on long flights.")
        fake.add("Meal", "Vegetarian meals on flights.")
        fake.add("Unrelated", "Plays chess.")
        async with client_for(fake) as mind:
            lines = await search_memories(mind, "Which seat do I like on flights?")
    assert lines[0] == "- Seat preference: Prefers window seats on long flights."
    assert lines[1] == "- Meal: Vegetarian meals on flights."
    assert len(lines) == 2


# -- the processor ------------------------------------------------------------------------


async def test_context_is_added_once_and_recall_is_replaced_each_turn():
    async with FakeMind() as fake:
        fake.add("Seat preference", "Prefers window seats.")
        fake.add("Drink", "Drinks green tea.")
        async with client_for(fake) as mind:
            memory = MindMemoryService(mind, save="off")
            llm = await converse(memory, ["Which seat do I like?", "And my drink?"])
    first, second = llm.seen
    assert ours(first, CONTEXT_HEADER) == [f"{CONTEXT_HEADER}:\nUser:\n- Name: Test User. (2026-12-10)"]
    assert first[1]["content"].startswith(CONTEXT_HEADER)  # right after the system prompt
    assert first[2]["content"].startswith(RECALL_HEADER)
    assert "window seats" in ours(first, RECALL_HEADER)[0]
    # Second turn: context still there once, the recall message was replaced, not added.
    assert len(ours(second, CONTEXT_HEADER)) == 1
    assert len(ours(second, RECALL_HEADER)) == 1
    assert "green tea" in ours(second, RECALL_HEADER)[0]
    assert "window seats" not in ours(second, RECALL_HEADER)[0]
    assert all(m.get("role") == "developer" for m in first if m.get("content", "").startswith(RECALL_HEADER))


async def test_slow_context_never_stalls_a_turn():
    async with FakeMind(context_delay=3) as fake:
        async with client_for(fake) as mind:
            memory = MindMemoryService(mind, save="off")
            loop = asyncio.get_running_loop()
            t0 = loop.time()
            llm = await converse(memory, ["hello there"], wait_context=False)
            assert loop.time() - t0 < 2.5
    assert ours(llm.seen[0], CONTEXT_HEADER) == []


async def test_slow_search_is_skipped_after_recall_timeout():
    async with FakeMind(search_delay=3) as fake:
        fake.add("Seat preference", "Prefers window seats.")
        async with client_for(fake) as mind:
            memory = MindMemoryService(mind, save="off", recall_timeout=0.3, load_context=False)
            loop = asyncio.get_running_loop()
            t0 = loop.time()
            llm = await converse(memory, ["Which seat do I like?"])
            assert loop.time() - t0 < 2.5
    assert ours(llm.seen[0], RECALL_HEADER) == []
    assert memory.last_recall == []


async def test_mind_down_does_not_break_the_call():
    async with FakeMind() as fake:
        async with client_for(fake, key="wrong") as mind:
            memory = MindMemoryService(mind)
            llm = await converse(memory, ["Which seat do I like?"])
    assert len(llm.seen) == 1
    assert ours(llm.seen[0], CONTEXT_HEADER) == [] and ours(llm.seen[0], RECALL_HEADER) == []
    assert memory.saved_entry_ids == []


async def test_save_session_writes_one_entry_at_the_end():
    async with FakeMind() as fake:
        async with client_for(fake) as mind:
            memory = MindMemoryService(mind, tags=["t1"])
            await converse(memory, ["I like window seats", "And green tea"])
        assert len(memory.saved_entry_ids) == 1
        entry = fake.entries[memory.saved_entry_ids[0]]
    assert entry["title"].startswith("Pipecat voice conversation on ")
    assert entry["tags"] == ["t1"]
    assert entry["content"] == ("User: I like window seats\nAssistant: reply 1\n"
                                "User: And green tea\nAssistant: reply 2")
    assert CONTEXT_HEADER not in entry["content"] and RECALL_HEADER not in entry["content"]


async def test_save_turn_writes_each_finished_exchange():
    async with FakeMind() as fake:
        async with client_for(fake) as mind:
            memory = MindMemoryService(mind, save="turn", load_context=False)
            await converse(memory, ["I like window seats", "And green tea"])
            await asyncio.sleep(0.1)
        contents = [fake.entries[i]["content"] for i in memory.saved_entry_ids]
    assert contents == ["User: I like window seats\nAssistant: reply 1", "User: And green tea\nAssistant: reply 2"]


async def test_save_off_writes_nothing():
    async with FakeMind() as fake:
        async with client_for(fake) as mind:
            memory = MindMemoryService(mind, save="off")
            await converse(memory, ["I like window seats"])
        assert fake.entries == {} and memory.saved_entry_ids == []


def test_bad_save_mode():
    with pytest.raises(ValueError):
        MindMemoryService(MindClient(api_key="k"), save="sometimes")  # type: ignore[arg-type]


# -- tools, through Pipecat's own function calling -----------------------------------------


async def test_remember_then_recall_through_the_real_pipeline(monkeypatch):
    async with FakeMind() as fake:
        monkeypatch.setenv("MIND_API_KEY", fake.key)
        monkeypatch.setenv("MIND_BASE_URL", fake.url)
        monkeypatch.setenv("READ_ATTEMPTS", "1")
        monkeypatch.setenv("MIND_MARKER", "pcmind-test0001")
        monkeypatch.setenv("MIND_COLOR", "teal")
        assert await check.amain() == 0
        assert fake.entries == {}  # the check cleaned up after itself
        assert ("POST", "/query") in fake.calls  # recall also asked the graph


async def test_recall_tool_says_nothing_found():
    async with FakeMind() as fake:
        async with client_for(fake) as mind:
            reader = check.ScriptedLLMService("reader", marker="pcmind-none")
            await check.run_conversation(mind, reader, "What is the favorite color for marker pcmind-none?",
                                         memory=MindMemoryService(mind, save="off"))
    assert "Nothing in memory about that." in reader.tool_results[0]["content"]
    assert reader.final == "I don't remember that."
    assert rules.evaluate("teal", reader.final, ["recall"])[0] is False


# -- MCP ------------------------------------------------------------------------------------


def test_mind_mcp_client(monkeypatch):
    pytest.importorskip("mcp")
    monkeypatch.setenv("MIND_API_KEY", "mind_k")
    monkeypatch.delenv("MIND_MCP_URL", raising=False)
    mcp = mind_mcp_client()
    assert mcp._server_params.url == "https://www.m-i-n-d.ai/mcp"
    assert mcp._server_params.headers == {"X-API-Key": "mind_k"}
    assert mcp._tools_filter == ["mind_context", "mind_query", "mind_remember"]
    assert mind_mcp_client(tools=None, url="http://x/mcp")._tools_filter is None
