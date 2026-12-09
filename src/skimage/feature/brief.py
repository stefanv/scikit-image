from _skimage2.feature.brief import (
    BRIEF as BRIEF,
    np2 as np2,
)  # noqa: F401

__all__ = [
    'BRIEF',
    'np2',
]

# Importing `util` makes the shim class of the base class.
from . import util  # noqa: F401
from skimage._doctest_adapters import adapt_doctests

adapt_doctests(globals())
