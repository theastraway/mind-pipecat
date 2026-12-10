"""An in-memory fake of MIND's /developer/v1 REST API, served by a local aiohttp server."""

from __future__ import annotations

import asyncio
import uuid

from aiohttp import web
from aiohttp.test_utils import TestServer


class FakeMind:
    """Start with ``async with FakeMind() as fake:``; point a MindClient at ``fake.url``."""

    def __init__(self, *, key: str = "mind_test", context_status: str = "ok",
                 html_for: str | None = None, context_delay: float = 0.0, search_delay: float = 0.0):
        self.key = key
        self.context_status = context_status
        self.html_for = html_for  # a path that answers with an HTML page, like a mis-routed SPA
        self.context_delay = context_delay
        self.search_delay = search_delay
        self.entries: dict[str, dict] = {}
        self.calls: list[tuple[str, str]] = []
        app = web.Application()
        app.router.add_route("*", "/developer/v1/{tail:.*}", self.handle)
        self._server = TestServer(app)

    @property
    def url(self) -> str:
        return str(self._server.make_url("")).rstrip("/")

    async def __aenter__(self) -> "FakeMind":
        await self._server.start_server()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._server.close()

    def add(self, title: str, content: str) -> str:
        eid = str(uuid.uuid4())
        self.entries[eid] = {"entry_id": eid, "title": title, "content": content, "tags": []}
        return eid

    async def handle(self, request: web.Request) -> web.StreamResponse:
        path = "/" + request.match_info["tail"]
        self.calls.append((request.method, path))
        if request.headers.get("x-api-key") != self.key:
            return web.json_response({"error": "invalid key"}, status=401)
        if path == self.html_for:
            return web.Response(text="<!doctype html><html></html>", content_type="text/html")
        body = await request.json() if request.method == "POST" else {}

        if request.method == "POST" and path == "/context":
            await asyncio.sleep(self.context_delay)
            return web.json_response({
                "sections": [
                    {"section": "user", "status": self.context_status,
                     "items": [{"text": "Name: Test User.", "date": "2026-12-10"}]},
                    {"section": "rules", "status": "ok", "items": []},
                ],
                "max_tokens": body.get("max_tokens"),
            })
        if request.method == "POST" and path == "/entries":
            eid = str(uuid.uuid4())
            self.entries[eid] = {"entry_id": eid, "title": body["title"], "content": body["content"],
                                 "tags": body.get("tags", [])}
            return web.json_response({"id": eid, "title": body["title"]})
        if request.method == "POST" and path == "/query":
            # Mimic index lag: the graph query never sees new entries.
            return web.json_response({"response": "", "empty": True})
        if request.method == "GET" and path == "/entries/search":
            await asyncio.sleep(self.search_delay)
            q = request.query.get("query", "").lower()
            # Like MIND: phrase match on title + content, and hits carry no content.
            hits = [e for e in self.entries.values() if q and q in (e["title"] + " " + e["content"]).lower()]
            return web.json_response({"entries": [{**h, "content": None} for h in hits], "total": len(hits)})
        if path.startswith("/entries/"):
            eid = path.rsplit("/", 1)[1]
            if eid not in self.entries:
                return web.json_response({"error": "not found"}, status=404)
            if request.method == "DELETE":
                del self.entries[eid]
                return web.json_response({"deleted": True})
            return web.json_response(self.entries[eid])
        return web.json_response({"error": "no route"}, status=404)
