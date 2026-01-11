from app.agent.base import BaseAgent
from app.agent.mcp import MCPAgent
from app.agent.react import ReActAgent
from app.agent.swe import SWEAgent
from app.agent.toolcall import ToolCallAgent

try:
    # Optional dependency chain (e.g., Daytona integration) can make this import fail.
    from app.agent.browser import BrowserAgent
except Exception:  # pragma: no cover
    BrowserAgent = None  # type: ignore[assignment]


__all__ = [
    "BaseAgent",
    "BrowserAgent",
    "ReActAgent",
    "SWEAgent",
    "ToolCallAgent",
    "MCPAgent",
]
