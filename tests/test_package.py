"""Smoke test: the marlin package and its module layout import cleanly."""

import importlib


def test_marlin_imports():
    assert importlib.import_module("marlin") is not None


def test_submodules_import():
    for submodule in ("data", "sar", "ais", "fusion", "anomaly", "eval", "viz", "pipeline"):
        assert importlib.import_module(f"marlin.{submodule}") is not None
