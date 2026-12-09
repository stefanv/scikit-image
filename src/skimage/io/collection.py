"""
Data structures to hold collections of images, with optional caching.
"""

import functools

from _skimage2.io.collection import (
    MultiImage as MultiImage,
    ImageCollection as ImageCollection,
    concatenate_images as concatenate_images,
    imread_collection_wrapper as imread_collection_wrapper,
)  # noqa: F401

__all__ = [
    'MultiImage',
    'ImageCollection',
    'concatenate_images',
    'imread_collection_wrapper',
]

from _skimage2.io.collection import alphanumeric_key  # noqa: F401

from skimage._doctest_adapters import adapt_doctests, returns_shim

adapt_doctests(globals())


_ski2_imread_collection_wrapper = imread_collection_wrapper


@functools.wraps(_ski2_imread_collection_wrapper)
def imread_collection_wrapper(imread):
    return returns_shim(_ski2_imread_collection_wrapper(imread), __name__)


imread_collection_wrapper.__module__ = __name__
