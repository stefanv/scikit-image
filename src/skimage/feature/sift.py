from _skimage2.feature.sift import SIFT as SIFT  # noqa: F401

__all__ = ['SIFT']

# Importing `util` makes the shim classes of the base classes.
from . import util  # noqa: F401
from skimage._doctest_adapters import adapt_doctests

adapt_doctests(globals())
