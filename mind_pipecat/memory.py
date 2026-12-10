"""MIND memory for Pipecat: a context FrameProcessor, LLM tools, and an MCP helper."""

from __future__ import annotations

import asyncio
import datetime as dt
import os
import re
from typing import Any, Iterable, Literal

from loguru import logger
from pipecat.frames.frames import CancelFrame, EndFrame, Frame, LLMContextFrame, StartFrame
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams

from .client import MindClient, MindError, mind_api_key

DEFAULT_MIND_MCP_URL = "https://www.m-i-n-d.ai/mcp"
MEMORY_TOOLS = ("mind_context", "mind_query", "mind_remember")
# "user" and "rules" are the useful sections for a caller. "priorities" and
# "recent" can take much longer on a large account, so they are opt-in.
DEFAULT_CONTEXT_SECTIONS = ("user", "rules")

CONTEXT_HEADER = "What MIND knows about this user"
RECALL_HEADER = "Memories from MIND that may be relevant to the user's last message"

MEMORY_INSTRUCTIONS = """\
You have long-term memory in MIND.
- When the user tells you something worth keeping (a preference, a fact about
  them, a decision), call remember_fact with a short title and the fact.
- Before you answer anything about the user or the past, check the MIND
  memories in your context; if they don't cover it, call recall.
  Answer from what you find. If nothing is found, say you don't remember.
  Never invent a memory.
- Keep spoken answers short."""

_STOPWORDS = frozenset("""
a about above after again all also am an and any are as at be because been before being
below between both but by can could did do does doing done down during each few for from
further get got had has have having he her here hers him his how i if in into is it its
just know like me might more most my no nor not now of off on once only or other our ours
out over own please remember said same say she should so some such tell than that the
their them then there these they this those through to too under until up us very was we
were what when where which while who whom why will with would you your yours
""".split())
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'_-]*")


def _why(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


# -- text helpers -----------------------------------------------------------------


def format_context(resp: dict[str, Any] | None, *, max_items: int = 40) -> str:
    """Turn a POST /context response into plain text lines, each fact dated."""
    lines: list[str] = []
    for section in (resp or {}).get("sections") or []:
        items = section.get("items") or []
        if section.get("status") not in (None, "ok") or not items:
            continue
        lines.append(f"{str(section.get('section', 'context')).capitalize()}:")
        for item in items:
            text = " ".join(str(item.get("text") or "").split())
            if not text:
                continue
            date = item.get("date")
            lines.append(f"- {text}" + (f" ({date})" if date else ""))
            if len(lines) >= max_items:
                return "\n".join(lines)
    return "\n".join(lines)


def keywords(text: str, *, limit: int = 3) -> list[str]:
    """The most distinctive words of a user message, for MIND's word-level entry search.

    MIND's entry search matches words and phrases, not whole questions, so a turn
    is searched by its longest non-stopword words (longer words are rarer).
    """
    seen: list[str] = []
    for w in _WORD.findall(text or ""):
        w = w.strip("'_-").lower()
        if len(w) < 3 or w in _STOPWORDS or w in seen:
            continue
        seen.append(w)
    return sorted(seen, key=len, reverse=True)[:limit]


def _entry_line(entry: dict[str, Any], max_chars: int = 600) -> str:
    content = " ".join(str(entry.get("content") or "").split())[:max_chars]
    title = entry.get("title") or "Untitled"
    return f"- {title}: {content}" if content else f"- {title}"


async def search_memories(
    client: MindClient, text: str, *, limit: int = 3, max_keywords: int = 3
) -> list[str]:
    """Keyword search over MIND entries, then fetch each hit (search hits carry no content).

    Hits that match more keywords come first. Superseded entries are skipped.
    Returns one formatted line per entry.
    """
    words = keywords(text, limit=max_keywords)
    if not words:
        return []
    results = await asyncio.gather(
        *(client.search_entries(w, limit=limit) for w in words), return_exceptions=True
    )
    score: dict[str, int] = {}
    hits: dict[str, dict[str, Any]] = {}
    errors = 0
    for res in results:
        if isinstance(res, BaseException):
            errors += 1
            continue
        for e in res:
            eid = e.get("entry_id")
            if not eid or e.get("superseded"):
                continue
            eid = str(eid)
            score[eid] = score.get(eid, 0) + 1
            hits.setdefault(eid, e)
    if errors == len(results):
        raise MindError("MIND entry search failed for every keyword")
    top = sorted(score, key=lambda k: -score[k])[:limit]
    full = await asyncio.gather(*(client.get_entry(eid) for eid in top), return_exceptions=True)
    return [_entry_line(hits[eid] if isinstance(f, BaseException) else f) for eid, f in zip(top, full)]


def _is_ours(message: Any, header: str) -> bool:
    return (
        isinstance(message, dict)
        and isinstance(message.get("content"), str)
        and message["content"].startswith(header)
    )


def _latest_user_text(messages: list[Any]) -> str | None:
    for m in reversed(messages):
        if isinstance(m, LLMSpecificMessage) or not isinstance(m, dict):
            continue
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):  # multi-part content: join the text parts
            text = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
            return text or None
        return None
    return None


def _conversation_lines(messages: list[Any]) -> list[str]:
    """User and assistant text turns, skipping MIND's own injected messages and tool traffic."""
    lines = []
    for m in messages:
        if isinstance(m, LLMSpecificMessage) or not isinstance(m, dict):
            continue
        role, content = m.get("role"), m.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
            continue
        if _is_ours(m, CONTEXT_HEADER) or _is_ours(m, RECALL_HEADER):
            continue
        lines.append(f"{'User' if role == 'user' else 'Assistant'}: {' '.join(content.split())}")
    return lines


# -- the processor ----------------------------------------------------------------------


class MindMemoryService(FrameProcessor):
    """Gives a Pipecat bot persistent MIND memory.

    Place it between the user context aggregator and the LLM:

        pipeline = Pipeline([transport.input(), stt, user_aggregator,
                             MindMemoryService(), llm, tts, transport.output(),
                             assistant_aggregator])

    What it does with each ``LLMContextFrame`` (one per user turn):

    * **Session-start context.** On ``StartFrame`` it starts loading MIND context
      (``user`` and ``rules`` by default) in the background. As soon as it has
      arrived, it is inserted once as a developer message. It never blocks a turn.
    * **Turn-start recall.** It searches MIND entries for the user's last message
      and puts the matches in a developer message, replacing the previous turn's,
      so the context does not grow. Bounded by ``recall_timeout``.
    * **Turn-end save.** With ``save="turn"`` each finished user/assistant exchange
      is saved as a private entry when the next turn starts (and the last one at
      the end of the session). With ``save="session"`` (the default) the whole
      conversation is saved as one private entry when the pipeline ends.
      ``save="off"`` saves nothing; the ``remember_fact`` tool still works.

    A MIND failure or timeout is logged and the frame passes through unchanged:
    memory never fails a call.
    """

    def __init__(
        self,
        mind: MindClient | None = None,
        *,
        load_context: bool = True,
        context_sections: Iterable[str] = DEFAULT_CONTEXT_SECTIONS,
        context_for_task: str | None = None,
        context_max_tokens: int = 1500,
        context_timeout: float = 30.0,
        recall_each_turn: bool = True,
        recall_limit: int = 3,
        recall_timeout: float = 2.0,
        save: Literal["session", "turn", "off"] = "session",
        save_title: str = "Pipecat voice conversation",
        tags: list[str] | None = None,
        position: int = 1,
        save_timeout: float = 15.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if save not in ("session", "turn", "off"):
            raise ValueError("save must be 'session', 'turn' or 'off'")
        self._owns_client = mind is None
        self.mind = mind or MindClient()
        self._load_context = load_context
        self._context_sections = tuple(context_sections)
        self._context_for_task = context_for_task
        self._context_max_tokens = context_max_tokens
        self._context_timeout = context_timeout
        self._recall_each_turn = recall_each_turn
        self._recall_limit = recall_limit
        self._recall_timeout = recall_timeout
        self._save = save
        self._save_title = save_title
        self._tags = tags
        self._position = position
        self._save_timeout = save_timeout

        self.context_text = ""
        self.last_recall: list[str] = []
        self.saved_entry_ids: list[str] = []
        self._context_task: asyncio.Task | None = None
        self._context_inserted = False
        self._last_query: str | None = None
        self._last_context: LLMContext | None = None
        self._saved_lines = 0  # conversation lines already saved (save="turn")
        self._finished = False
        self._started = asyncio.Event()
        self._save_lock = asyncio.Lock()  # turn saves and the final save never overlap

    # -- lifecycle --------------------------------------------------------------

    async def wait_for_context(self) -> str:
        """Wait for the session-start context load. Returns the context text ("" if none).

        Safe to call before the pipeline has started: it waits for the StartFrame first.
        A live bot does not need this; the context is added whenever it arrives.
        """
        if not self._load_context:
            return self.context_text
        await self._started.wait()
        if self._context_task is not None:
            try:
                await asyncio.shield(self._context_task)
            except asyncio.CancelledError:
                if not self._context_task.cancelled():
                    raise
        return self.context_text

    async def _fetch_context(self) -> None:
        try:
            resp = await asyncio.wait_for(
                self.mind.context(
                    sections=list(self._context_sections),
                    for_task=self._context_for_task,
                    max_tokens=self._context_max_tokens,
                ),
                timeout=self._context_timeout,
            )
        except (MindError, asyncio.TimeoutError) as exc:
            logger.warning(f"MIND context not loaded: {_why(exc)}")
            return
        self.context_text = format_context(resp)

    async def _finish(self) -> None:
        """Save what is left of the conversation, once."""
        if self._finished:
            return
        self._finished = True
        self._started.set()  # release any wait_for_context() if the pipeline never started
        if self._context_task is not None and not self._context_task.done():
            await self.cancel_task(self._context_task)
        if self._save != "off" and self._last_context is not None:
            await self._save_new_lines(self._last_context.get_messages(), final=True)
        if self._owns_client:
            await self.mind.aclose()

    async def cleanup(self) -> None:
        await self._finish()
        await super().cleanup()

    # -- saving -------------------------------------------------------------------

    async def _save_new_lines(self, messages: list[Any], *, final: bool) -> None:
        async with self._save_lock:
            await self._save_new_lines_locked(messages, final=final)

    async def _save_new_lines_locked(self, messages: list[Any], *, final: bool) -> None:
        lines = _conversation_lines(messages)
        if not final:
            # The last user message is the turn now starting; only save what precedes it.
            while lines and lines[-1].startswith("User: "):
                lines = lines[:-1]
        new = lines[self._saved_lines:]
        if not any(line.startswith("User: ") for line in new):
            return
        date = dt.datetime.now(dt.timezone.utc).strftime("%B %-d, %Y")
        title = f"{self._save_title} on {date}"
        if self._save == "turn":
            first = next(line for line in new if line.startswith("User: "))[6:]
            title = f"{self._save_title} turn: {' '.join(first.split()[:8])}"
        content = "\n".join(new)[:12000]
        try:
            entry_id = await asyncio.wait_for(
                self.mind.remember(title, content, tags=self._tags), timeout=self._save_timeout
            )
        except (MindError, asyncio.TimeoutError) as exc:
            logger.warning(f"MIND save failed: {_why(exc)}")
            return
        self._saved_lines += len(new)
        self.saved_entry_ids.append(entry_id)
        logger.debug(f"MIND saved {len(new)} conversation lines as {entry_id}")

    # -- per turn -------------------------------------------------------------------

    def _put(self, messages: list[Any], header: str, text: str | None, position: int) -> list[Any]:
        """Remove our previous message with this header, then insert the new one (if any)."""
        messages = [m for m in messages if not _is_ours(m, header)]
        if text:
            pos = max(0, min(position, len(messages)))
            messages.insert(pos, {"role": "developer", "content": f"{header}:\n{text}"})
        return messages

    async def _on_context(self, context: LLMContext) -> None:
        self._last_context = context
        messages = context.get_messages()
        changed = False

        if (
            not self._context_inserted
            and self._context_task is not None
            and self._context_task.done()
            and self.context_text
        ):
            messages = self._put(messages, CONTEXT_HEADER, self.context_text, self._position)
            self._context_inserted = changed = True

        query = _latest_user_text(messages)
        if self._recall_each_turn and query and query != self._last_query:
            self._last_query = query
            try:
                self.last_recall = await asyncio.wait_for(
                    search_memories(self.mind, query, limit=self._recall_limit),
                    timeout=self._recall_timeout,
                )
            except (MindError, asyncio.TimeoutError) as exc:
                logger.warning(f"MIND recall skipped: {_why(exc)}")
                self.last_recall = []
            pos = self._position + (1 if self._context_inserted else 0)
            messages = self._put(messages, RECALL_HEADER, "\n".join(self.last_recall), pos)
            changed = True

        if changed:
            context.set_messages(messages)

        if self._save == "turn":
            self.create_task(self._save_new_lines(list(messages), final=False), name="mind_save_turn")

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            if self._load_context and self._context_task is None:
                self._context_task = self.create_task(self._fetch_context(), name="mind_context")
            self._started.set()
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMContextFrame):
            try:
                await self._on_context(frame.context)
            except Exception as exc:  # memory must never stop a turn
                logger.warning(f"MIND memory skipped for this turn: {exc}")
            await self.push_frame(frame, direction)
        elif isinstance(frame, (EndFrame, CancelFrame)):
            await self._finish()
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)


# -- LLM tools ----------------------------------------------------------------------------


def mind_tools(
    client: MindClient, *, tags: list[str] | None = None, query_timeout: float = 8.0
) -> list[Any]:
    """Two Pipecat direct functions bound to a MindClient: remember_fact and recall.

    List them in the context and Pipecat registers them with the LLM:

        context = LLMContext(messages, tools=mind_tools(mind))

    ``recall`` searches entries (instant, sees new memories) and also asks MIND's
    graph, which knows more but is slower; the graph part is skipped after
    ``query_timeout`` seconds so a caller is never left waiting.
    """

    async def remember_fact(params: FunctionCallParams, title: str, fact: str) -> None:
        """Save a fact about the user to long-term memory (MIND).

        Args:
            title: A short plain name for the fact, e.g. "Seat preference".
            fact: The fact itself, in one or two full sentences.
        """
        try:
            entry_id = await client.remember(title, fact, tags=tags)
            result = f"Saved to memory (id {entry_id})."
        except MindError as exc:
            logger.warning(f"MIND remember failed: {exc}")
            result = "Could not save that to memory right now."
        await params.result_callback(result)

    async def recall(params: FunctionCallParams, question: str) -> None:
        """Look up the user's long-term memory (MIND) before answering about them or the past.

        Args:
            question: What to look up, e.g. "What seat does the user prefer?"
        """
        parts: list[str] = []
        # Entry search sees a memory the moment it is saved; the graph index can lag by minutes.
        try:
            lines = await search_memories(client, question, limit=3)
            if lines:
                parts.append("Matching memories:\n" + "\n".join(lines))
        except MindError as exc:
            logger.warning(f"MIND search failed: {exc}")
        try:
            answer = (await asyncio.wait_for(
                client.query(question, max_context_tokens=1500), timeout=query_timeout
            )).strip()
            if answer:
                parts.append("Related context from MIND:\n" + answer[:3000])
        except (MindError, asyncio.TimeoutError) as exc:
            logger.warning(f"MIND query skipped: {_why(exc)}")
        await params.result_callback("\n\n".join(parts) if parts else "Nothing in memory about that.")

    return [remember_fact, recall]


# -- MCP --------------------------------------------------------------------------------------


def mind_mcp_client(
    *,
    tools: Iterable[str] | None = MEMORY_TOOLS,
    url: str | None = None,
    api_key: str | None = None,
    timeout: float = 30,
) -> Any:
    """MIND's MCP server as a Pipecat MCPClient (needs ``pipecat-ai[mcp]``).

        mcp = mind_mcp_client()
        context = LLMContext(messages, tools=await mcp.tools())

    By default only the memory tools are exposed; pass tools=None for all of them.
    """
    from mcp.client.session_group import StreamableHttpParameters
    from pipecat.services.mcp_service import MCPClient

    return MCPClient(
        server_params=StreamableHttpParameters(
            url=url or os.environ.get("MIND_MCP_URL") or DEFAULT_MIND_MCP_URL,
            headers={"X-API-Key": mind_api_key(api_key)},
            timeout=timeout,
        ),
        tools_filter=list(tools) if tools is not None else None,
    )
