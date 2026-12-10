"""MIND memory for Pipecat voice agents."""

from .client import MindClient, MindError, mind_api_key, mind_base_url
from .memory import (
    DEFAULT_CONTEXT_SECTIONS,
    MEMORY_INSTRUCTIONS,
    MEMORY_TOOLS,
    MindMemoryService,
    format_context,
    keywords,
    mind_mcp_client,
    mind_tools,
    search_memories,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_CONTEXT_SECTIONS",
    "MEMORY_INSTRUCTIONS",
    "MEMORY_TOOLS",
    "MindClient",
    "MindError",
    "MindMemoryService",
    "format_context",
    "keywords",
    "mind_api_key",
    "mind_base_url",
    "mind_mcp_client",
    "mind_tools",
    "search_memories",
]
