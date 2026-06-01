"""
agentcore - context management and parallel tool scheduling for LLM agents.

Public API (everything else is internal):
	wrap()            - decorator that adds both kernels to any agent function
	ContextKernel     - standalone context window manager
	ToolScheduler     - standalone parallel tool executor
	EvictionPolicy    - base class for custom eviction strategies
"""

from agentcore.context.eviction.base import EvictionPolicy
from agentcore.context.kernel import ContextKernel
from agentcore.runtime.loop import wrap
from agentcore.scheduler.scheduler import ToolScheduler

__all__ = [
	"ContextKernel",
	"EvictionPolicy",
	"ToolScheduler",
	"wrap",
]

__version__ = "0.1.0"