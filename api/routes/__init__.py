"""API route modules:
- research: SSE streaming and research execution endpoints
"""

from api.routes.research import router as research_router

__all__ = ["research_router"]
