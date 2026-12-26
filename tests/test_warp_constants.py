"""Warp must not merge constants between the branches of an ``if``.

Warp 1.20 treats a global constant that a function first uses inside both branches of an ``if`` like a local variable: later uses read a
variable that other paths never set. Naming the constant in the function's first line avoids it.
"""

import ast
import importlib
import pkgutil

import pytest

wp = pytest.importorskip("warp")

from pokemon_codesign_env import warp_engine  # noqa: E402

MODULES = [entry.name for entry in pkgutil.iter_modules(warp_engine.__path__)]


@pytest.mark.parametrize("name", MODULES)
def test_constants_stay_constant(name):
    from warp._src.context import ModuleBuilder

    module = importlib.import_module(f"pokemon_codesign_env.warp_engine.{name}")
    if not any(isinstance(value, (wp.Function, wp.Kernel)) and value.module.name == module.__name__ for value in vars(module).values()):
        return
    module = wp.get_module(module.__name__)
    merged = {}
    for function in ModuleBuilder(module, module.resolve_options(wp.config) if hasattr(module, "resolve_options") else module.options).functions:
        nodes = list(ast.walk(function.adj.tree))
        local = {node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)} | {node.arg for node in nodes if isinstance(node, ast.arg)}
        if found := sorted(key for key, var in function.adj.symbols.items() if key not in local and getattr(var, "constant", 0) is None):
            merged[function.key] = found
    assert not merged
