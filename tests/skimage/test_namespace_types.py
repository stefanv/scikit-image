"""Objects built by each namespace have that namespace's classes as types."""

import importlib
import inspect
import os
import sys

import numpy as np
import pytest

import _skimage2
import skimage
from _skimage2.transform._geometric import TRANSFORMS
from skimage._doctest_adapters import _SHIM_FOR_IMPL


SRC = np.array(
    [
        [-12.3705, -10.5075],
        [-10.7865, 15.4305],
        [8.6985, 10.8675],
        [11.4975, -9.5715],
        [7.8435, 7.4835],
        [-5.3325, 6.5025],
        [6.7905, -6.3765],
        [-6.1695, -0.8235],
    ]
)
DST = np.array(
    [
        [0, 0],
        [0, 5800],
        [4900, 5800],
        [4900, 0],
        [4479, 4580],
        [1176, 3660],
        [3754, 790],
        [1024, 1931],
    ]
)
IMAGE = np.random.default_rng(0).random((8, 8, 3))
LABELS = np.arange(64).reshape(8, 8) // 16


def _camera_path(ns):
    return os.path.join(ns.data.data_dir, 'camera.png')


# Every v1 function and method that returns an object of a class that v1
# subclasses.  The v1 API does not grow, so this list stays complete.
# (case name, subpackage, class name, factory taking the namespace module)
CASES = [
    (
        'rag_mean_color',
        'graph',
        'RAG',
        lambda ns: ns.graph.rag_mean_color(IMAGE, LABELS),
    ),
    (
        'RAG.copy',
        'graph',
        'RAG',
        lambda ns: ns.graph.rag_mean_color(IMAGE, LABELS).copy(),
    ),
    (
        'rag_boundary',
        'graph',
        'RAG',
        lambda ns: ns.graph.rag_boundary(LABELS, IMAGE[..., 0]),
    ),
    (
        'imread_collection',
        'io',
        'ImageCollection',
        lambda ns: ns.io.imread_collection(_camera_path(ns)),
    ),
    (
        'imread_collection_wrapper',
        'io',
        'ImageCollection',
        lambda ns: ns.io.imread_collection_wrapper(ns.io.imread)(_camera_path(ns)),
    ),
    (
        'ImageCollection-slice',
        'io',
        'ImageCollection',
        lambda ns: ns.io.ImageCollection(_camera_path(ns))[0:1],
    ),
    (
        'regionprops',
        'measure._regionprops',
        'RegionProperties',
        lambda ns: ns.measure.regionprops(LABELS)[0],
    ),
    (
        'ransac',
        'measure',
        'LineModelND',
        lambda ns: ns.measure.ransac(SRC, ns.measure.LineModelND, 2, 1.0)[0],
    ),
    (
        'Affine+Euclidean',
        'transform',
        'ProjectiveTransform',
        lambda ns: ns.transform.AffineTransform() + ns.transform.EuclideanTransform(),
    ),
    (
        'PiecewiseAffine-affines',
        'transform',
        'AffineTransform',
        lambda ns: ns.transform.PiecewiseAffineTransform.from_estimate(
            SRC, DST
        ).affines[0],
    ),
    (
        'PiecewiseAffine-inverse_affines',
        'transform',
        'AffineTransform',
        lambda ns: ns.transform.PiecewiseAffineTransform.from_estimate(
            SRC, DST
        ).inverse_affines[0],
    ),
    (
        'Affine-inverse',
        'transform',
        'AffineTransform',
        lambda ns: ns.transform.AffineTransform(scale=2).inverse,
    ),
]
for _ttype, _cls in TRANSFORMS.items():
    _name = _cls.__name__
    CASES += [
        (
            f'estimate_transform-{_ttype}',
            'transform',
            _name,
            lambda ns, t=_ttype: ns.transform.estimate_transform(t, SRC, DST),
        ),
        (
            f'{_name}.from_estimate',
            'transform',
            _name,
            lambda ns, n=_name: getattr(ns.transform, n).from_estimate(SRC, DST),
        ),
    ]


# `skimage2` forwards to `_skimage2`; importing `skimage2` here would silence
# the import warning that `test_skimage2_modules_match` expects.
@pytest.mark.parametrize('ns', [skimage, _skimage2], ids=lambda m: m.__name__)
@pytest.mark.parametrize(
    'subpackage, cls_name, make', [pytest.param(*c[1:], id=c[0]) for c in CASES]
)
def test_factory_returns_namespace_class(ns, subpackage, cls_name, make):
    module = importlib.import_module(f'{ns.__name__}.{subpackage}')
    assert type(make(ns)) is getattr(module, cls_name)


def test_failed_estimation_is_shared():
    # v1 and v2 share FailedEstimation, so a failed v1 estimate returns it.
    from _skimage2._shared.utils import FailedEstimation

    result = skimage.transform.estimate_transform(
        'affine', np.ones((4, 2)), np.ones((4, 2))
    )
    assert type(result) is FailedEstimation


SUBPACKAGES = [
    'color',
    'data',
    'draw',
    'exposure',
    'feature',
    'filters',
    'future',
    'graph',
    'io',
    'measure',
    'metrics',
    'morphology',
    'registration',
    'restoration',
    'segmentation',
    'transform',
    'util',
]


def _v1_classes():
    classes = {}
    for subpackage in SUBPACKAGES:
        module = importlib.import_module(f'skimage.{subpackage}')
        for name in module.__all__:
            obj = getattr(module, name)
            if inspect.isclass(obj):
                classes[f'{subpackage}.{name}'] = obj
    return classes


def _impl_class(cls):
    # Classes defined in `skimage` itself are their own implementation.
    return next((c for c in cls.__mro__ if c.__module__.startswith('_skimage2')), cls)


def test_v1_classes_are_v1():
    v2 = []  # Classes in v1 that are actually v2.
    for name, cls in _v1_classes().items():
        if cls.__module__.split('.')[0] == 'skimage':
            continue  # cls already v1
        # Exceptions stay shared, so that v1 code can catch them from v2 code.
        # Protocols stay shared; they only describe other classes.
        shared = issubclass(cls, BaseException) or getattr(cls, '_is_protocol', False)
        if not shared:
            v2.append(name)
    assert v2 == []


def test_v1_classes_keep_v2_hierarchy():
    classes = _v1_classes()
    lost = []  # Classes that are subclasses in v2, but not v1.
    for a, cls_a in classes.items():
        for b, cls_b in classes.items():
            if cls_a is cls_b:
                continue
            if not issubclass(_impl_class(cls_a), _impl_class(cls_b)):
                continue  # Not subclass in v2 namespace.
            if not issubclass(cls_a, cls_b):
                # Subclass in v2 namespace, but not in v1 namespace.
                lost.append(f'{a} -> {b}')
    assert lost == []


# Subclass relationships among public v1 classes.  The v1 API is frozen, so
# these must not change, whatever the `_skimage2` class hierarchy.
V1_SUBCLASSES = {
    ('graph.MCP_Connect', 'graph.MCP'),
    ('graph.MCP_Flexible', 'graph.MCP'),
    ('graph.MCP_Geometric', 'graph.MCP'),
    ('io.MultiImage', 'io.ImageCollection'),
    ('transform.AffineTransform', 'transform.ProjectiveTransform'),
    ('transform.EssentialMatrixTransform', 'transform.FundamentalMatrixTransform'),
    ('transform.EuclideanTransform', 'transform.ProjectiveTransform'),
    ('transform.SimilarityTransform', 'transform.EuclideanTransform'),
    ('transform.SimilarityTransform', 'transform.ProjectiveTransform'),
    # Structural: classes with the methods of the runtime-checkable protocol.
    ('measure.CircleModel', 'measure.RansacModelProtocol'),
    ('measure.EllipseModel', 'measure.RansacModelProtocol'),
    ('measure.LineModelND', 'measure.RansacModelProtocol'),
    ('transform.AffineTransform', 'measure.RansacModelProtocol'),
    ('transform.EssentialMatrixTransform', 'measure.RansacModelProtocol'),
    ('transform.EuclideanTransform', 'measure.RansacModelProtocol'),
    ('transform.FundamentalMatrixTransform', 'measure.RansacModelProtocol'),
    ('transform.PiecewiseAffineTransform', 'measure.RansacModelProtocol'),
    ('transform.PolynomialTransform', 'measure.RansacModelProtocol'),
    ('transform.ProjectiveTransform', 'measure.RansacModelProtocol'),
    ('transform.SimilarityTransform', 'measure.RansacModelProtocol'),
}


def test_v1_class_hierarchy_frozen():
    classes = _v1_classes()
    found = set()
    for a, cls_a in classes.items():
        for b, cls_b in classes.items():
            if cls_a is not cls_b and issubclass(cls_a, cls_b):
                found.add((a, b))
    assert found == V1_SUBCLASSES


def test_v1_shim_classes_findable():
    # Each shim class is at its module and name, for pickle and doctests.
    _v1_classes()  # Import all v1 shim modules.
    lost = []
    for impl_class, shim_class in list(_SHIM_FOR_IMPL.items()):
        if impl_class.__module__.startswith('_skimage2.tests'):
            continue  # Made by tests of the shim machinery.
        name = shim_class.__qualname__
        module = importlib.import_module(shim_class.__module__)
        if getattr(module, name, None) is not shim_class:
            lost.append(f'{module.__name__}.{name}')
    assert lost == []


def test_v1_shim_modules_import_parent_owners():
    # Importing one shim module must make the shim classes of its parents;
    # `adapt_doctests` raises otherwise.  So the module of each shim class
    # imports a module that exports each shim parent, unless it exports the
    # parent itself.
    _v1_classes()  # Import all v1 shim modules.
    shim_classes = set(_SHIM_FOR_IMPL.values())
    missing = []
    for impl_class, shim_class in list(_SHIM_FOR_IMPL.items()):
        if impl_class.__module__.startswith('_skimage2.tests'):
            continue  # Made by tests of the shim machinery.
        module = sys.modules[shim_class.__module__]
        imported = [module] + [v for v in vars(module).values() if inspect.ismodule(v)]
        for parent in shim_class.__bases__:
            if parent not in shim_classes:
                continue  # The implementation class, or a non-shim base.
            if not any(getattr(m, parent.__name__, None) is parent for m in imported):
                missing.append(f'{module.__name__} -> {parent.__qualname__}')
    assert missing == []


def test_shim_classes_add_no_instance_state():
    # `as_shim` changes `__class__`, so shim classes must build instances as
    # their implementation classes do.  Doctest copies of `__init__` share the
    # code of the original.
    _v1_classes()  # Import all v1 shim modules.
    for impl_class, shim_class in list(_SHIM_FOR_IMPL.items()):
        for name in ('__init__', '__new__'):
            impl_code = getattr(getattr(impl_class, name), '__code__', None)
            assert getattr(getattr(shim_class, name), '__code__', None) is impl_code
