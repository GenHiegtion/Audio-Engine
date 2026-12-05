"""The console's copy of the GPU app's names and autoscaler values must match modal_app.py.

Both files are read as source, so this runs without the Modal SDK.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def _tree(name: str) -> ast.Module:
    return ast.parse((ROOT / name).read_text(encoding="utf-8"))


def _constants(tree: ast.Module) -> dict[str, Any]:
    """Module-level ``NAME = <literal>`` assignments, and MappingProxyType({...}) as a dict."""
    found: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            value = node.value
            if isinstance(value, ast.Call) and getattr(value.func, "id", None) == "MappingProxyType":
                value = value.args[0]
            try:
                found[node.targets[0].id] = ast.literal_eval(value)
            except ValueError:
                pass
    return found


def _gpu_function() -> ast.FunctionDef:
    return next(
        node for node in _tree("modal_app.py").body if isinstance(node, ast.FunctionDef) and node.name == "web"
    )


def _function_kwargs(func: ast.FunctionDef) -> dict[str, Any]:
    for decorator in func.decorator_list:
        if isinstance(decorator, ast.Call) and ast.unparse(decorator.func) == "app.function":
            return {kw.arg: ast.literal_eval(kw.value) for kw in decorator.keywords if kw.arg in (
                "min_containers", "max_containers", "scaledown_window", "buffer_containers")}
    raise AssertionError("web() in modal_app.py has no @app.function decorator")


def _app_name() -> str:
    for node in ast.walk(_tree("modal_app.py")):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "modal.App":
            return ast.literal_eval(node.args[0])
    raise AssertionError("modal_app.py creates no modal.App")


def test_gpu_app_and_function_names_match() -> None:
    console = _constants(_tree("modal_console.py"))

    assert console["GPU_APP_NAME"] == _app_name()
    assert console["GPU_FUNCTION_NAME"] == _gpu_function().name


def test_deploy_defaults_match_modal_app() -> None:
    declared = _function_kwargs(_gpu_function())
    expected = {
        "min_containers": declared.get("min_containers", 0),
        "max_containers": declared["max_containers"],
        "scaledown_window": declared["scaledown_window"],
        "buffer_containers": declared.get("buffer_containers", 0),
    }

    assert _constants(_tree("modal_console.py"))["DEPLOY_DEFAULTS"] == expected


def test_default_gpu_cap_matches_modal_app() -> None:
    console = _constants(_tree("modal_console.py"))

    assert console["DEFAULT_MAX_GPUS"] == _function_kwargs(_gpu_function())["max_containers"]
