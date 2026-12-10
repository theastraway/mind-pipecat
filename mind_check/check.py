"""Live check: a Pipecat bot remembers a fact in MIND, a fresh bot recalls it.

    python -m mind_check.check

It runs two real Pipecat pipelines (text in, no transport, no audio) with a
scripted LLM service, so it needs no LLM key and costs nothing:

    user aggregator -> MindMemoryService -> ScriptedLLMService -> assistant aggregator

  1. writer: saves a fact with the remember_fact tool. Its conversation is
     saved to MIND as one entry when the pipeline ends (save="session").
  2. reader: a fresh pipeline (no shared history). The session-start MIND
     context and the per-turn recall must both reach the model, and it must
     answer the right color from the recall tool.
  3. cleanup: deletes every entry the check created and confirms search no
     longer finds the marker.

Env:
  MIND_API_KEY         required. Never printed.
  MIND_BASE_URL        optional, default https://m-i-n-d.ai
  READ_ATTEMPTS        reader attempts (default 3), READ_WAIT_SECONDS between them (default 10).
  KEEP_TEST_MEMORY=1   keep the test entries. By default the check deletes them.
  TRANSCRIPT           path for a JSON transcript (no secrets, no private MIND
                       text: only tool names, args, result sizes and flags).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import sys
from typing import Any

from pipecat.frames.frames import EndFrame, LLMMessagesAppendFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.workers.runner import WorkerRunner

from mind_pipecat import MEMORY_INSTRUCTIONS, MindClient, MindError, MindMemoryService, mind_api_key, mind_tools

from . import rules
from .scripted import ScriptedLLMService

INSTRUCTIONS = "You are a friendly voice assistant.\n\n" + MEMORY_INSTRUCTIONS


async def run_conversation(
    mind: MindClient,
    llm: ScriptedLLMService,
    user_text: str,
    *,
    memory: MindMemoryService | None = None,
    timeout: float = 90,
) -> MindMemoryService:
    """One fresh pipeline, one user turn, then EndFrame. Returns the memory service."""
    memory = memory or MindMemoryService(mind, tags=[rules.TAG])
    context = LLMContext(
        messages=[{"role": "system", "content": INSTRUCTIONS}],
        tools=mind_tools(mind, tags=[rules.TAG]),
    )
    pair = LLMContextAggregatorPair(context)
    pipeline = Pipeline([pair.user(), memory, llm, pair.assistant()])
    worker = PipelineWorker(pipeline, idle_timeout_secs=None)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())
    try:
        await memory.wait_for_context()  # the check needs it before the turn; a live call need not wait
        await worker.queue_frames([LLMMessagesAppendFrame([{"role": "user", "content": user_text}], run_llm=True)])
        deadline = asyncio.get_running_loop().time() + timeout
        while not llm.final:
            if run.done() or asyncio.get_running_loop().time() > deadline:
                raise RuntimeError(f"{llm.role} gave no answer")
            await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())
        await asyncio.wait_for(run, timeout)
    finally:
        if not run.done():
            await worker.cancel()
            await asyncio.wait_for(run, 10)
    return memory


def public(llm: ScriptedLLMService, memory: MindMemoryService) -> dict[str, Any]:
    return {
        "context_loaded": bool(memory.context_text),
        "context_reached_model": llm.saw_context,
        "recall_reached_model": rules.find_color_near_marker(llm.recall_text, llm.marker) is not None,
        "calls": llm.calls,
        "results": [{"chars": len(r["content"]), "marker_found": llm.marker in r["content"]}
                    for r in llm.tool_results],
        "final": llm.final,
        "session_saved": bool(memory.saved_entry_ids),
    }


def finish(transcript: dict[str, Any], ok: bool, reason: str) -> int:
    transcript["result"] = {"pass": ok, "reason": reason}
    path = os.environ.get("TRANSCRIPT")
    if path:
        with open(path, "w") as f:
            json.dump(transcript, f, indent=2)
            f.write("\n")
    print(("PASS: " if ok else "FAIL: ") + reason)
    return 0 if ok else 1


async def cleanup(mind: MindClient, ids: list[str], marker: str) -> bool:
    try:
        for eid in ids:
            await mind.delete_entry(eid)
        left = [e for e in await mind.search_entries(marker, limit=10) if e.get("entry_id") in ids]
        return not left and not await mind.search_entries(marker, limit=10)
    except MindError as exc:
        print(f"cleanup error: {exc}")
        return False


async def amain() -> int:
    mind_api_key()  # fail fast if unset
    attempts = int(os.environ.get("READ_ATTEMPTS", "3"))
    wait = float(os.environ.get("READ_WAIT_SECONDS", "10"))
    marker = os.environ.get("MIND_MARKER") or rules.new_marker()
    color = os.environ.get("MIND_COLOR") or rules.pick_color()
    transcript: dict[str, Any] = {
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "model": "scripted",
        "marker": marker,
        "expected_color": color,
        "steps": [],
    }
    created: list[str] = []

    async with MindClient(source="pipecat-mind-check") as mind:
        ok, reason = False, "not run"
        try:
            # 1. Writer saves the fact; its conversation is saved at EndFrame.
            w = ScriptedLLMService("writer", marker=marker, color=color)
            wm = await run_conversation(mind, w, f"Please remember: {rules.memory_content(marker, color)}")
            created += wm.saved_entry_ids
            transcript["steps"].append({"bot": "writer", **public(w, wm)})
            fact_ids = rules.extract_ids(w.tool_results[-1]["content"]) if w.tool_results else []
            created += fact_ids
            if not fact_ids:
                return finish(transcript, False, "writer did not save to MIND")
            print(f"writer saved {rules.memory_title(marker)!r} (id {fact_ids[0][:8]}-...),"
                  f" session saved: {bool(wm.saved_entry_ids)}, context loaded: {bool(wm.context_text)}")
            if not wm.saved_entry_ids:
                return finish(transcript, False, "writer conversation was not saved at the end of the session")

            # 2. A fresh reader recalls it.
            for attempt in range(1, attempts + 1):
                r = ScriptedLLMService("reader", marker=marker)
                rm = await run_conversation(mind, r, f"What is the favorite color for marker {marker}?")
                created += rm.saved_entry_ids
                step = public(r, rm)
                transcript["steps"].append({"bot": f"reader attempt {attempt}", **step})
                ok, reason = rules.evaluate(color, r.final, [c["tool"] for c in r.calls])
                if ok and not (step["context_loaded"] and step["context_reached_model"]):
                    ok, reason = False, "MIND context did not reach the reader's model"
                if ok and not step["recall_reached_model"]:
                    ok, reason = False, "per-turn recall did not put the fact in the reader's context"
                print(f"reader attempt {attempt}: {r.final!r} -> {reason} (context reached model:"
                      f" {step['context_reached_model']}, turn recall had the fact: {step['recall_reached_model']})")
                if ok or attempt == attempts:
                    break
                await asyncio.sleep(wait)
        finally:
            # 3. Clean up everything the check created, then confirm it is gone.
            if os.environ.get("KEEP_TEST_MEMORY") == "1":
                transcript["cleanup"] = "kept (KEEP_TEST_MEMORY=1)"
            elif created:
                gone = await cleanup(mind, created, marker)
                transcript["cleanup"] = (f"deleted {len(created)} entries, search confirms gone"
                                         if gone else "NOT confirmed gone")
                print(f"cleanup: {transcript['cleanup']}")
                if not gone:
                    ok, reason = False, f"test entries {created} not cleaned up"

    return finish(transcript, ok, reason)


def main() -> None:
    sys.exit(asyncio.run(amain()))


if __name__ == "__main__":
    main()
