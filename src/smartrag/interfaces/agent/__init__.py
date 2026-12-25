"""The agent's view of a home: usable kbs, search and read.

Core library, no MCP dependency: the MCP server (`smartrag.interfaces.mcp`) is a thin adapter over
`AgentService`, and the kb-aware Web API can return the same models.
"""

from smartrag.interfaces.agent.catalog import MAX_DESCRIPTION, AgentCatalog, agent_description
from smartrag.interfaces.agent.embedders import QueryEmbedders
from smartrag.interfaces.agent.errors import agent_error
from smartrag.interfaces.agent.service import AgentService, safe_title

__all__ = ["MAX_DESCRIPTION", "AgentCatalog", "AgentService", "QueryEmbedders",
           "agent_description", "agent_error", "safe_title"]
