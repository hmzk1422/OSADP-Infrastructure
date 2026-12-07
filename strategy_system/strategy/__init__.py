"""Compatibility namespace for the canonical :mod:`uetsc.strategy` package."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys

_LEGACY_PREFIX = "strategy_system.strategy"
_CANONICAL_PREFIX = "uetsc.strategy"


class _CanonicalStrategyLoader(importlib.abc.Loader):
    def __init__(self, canonical_name: str) -> None:
        self.canonical_name = canonical_name

    def create_module(self, spec: importlib.machinery.ModuleSpec):
        del spec
        return importlib.import_module(self.canonical_name)

    def exec_module(self, module) -> None:
        del module


class _CanonicalStrategyFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path=None, target=None):
        del path, target
        if not fullname.startswith(_LEGACY_PREFIX + "."):
            return None

        canonical_name = _CANONICAL_PREFIX + fullname[len(_LEGACY_PREFIX):]
        try:
            canonical_spec = importlib.util.find_spec(canonical_name)
        except (ImportError, ModuleNotFoundError, ValueError):
            return None
        if canonical_spec is None:
            return None

        return importlib.machinery.ModuleSpec(
            fullname,
            _CanonicalStrategyLoader(canonical_name),
            is_package=canonical_spec.submodule_search_locations is not None,
            origin=canonical_spec.origin,
        )


if not any(isinstance(finder, _CanonicalStrategyFinder) for finder in sys.meta_path):
    sys.meta_path.insert(0, _CanonicalStrategyFinder())

sys.modules[__name__] = importlib.import_module(_CANONICAL_PREFIX)
