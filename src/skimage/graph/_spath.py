from _skimage2.graph._spath import MCP_Diff as MCP_Diff  # noqa: F401

__all__ = ['MCP_Diff']

# Importing `mcp` makes the shim class of the base class.
from . import mcp  # noqa: F401
from skimage._doctest_adapters import adapt_doctests

adapt_doctests(globals())
