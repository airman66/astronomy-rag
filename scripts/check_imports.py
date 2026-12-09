"""Check application boundaries and cycles in static Python imports."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("app", "scripts", "experiments")
FORBIDDEN: dict[str, tuple[str, ...]] = {
    "app": ("scripts", "experiments"),
    "app.llm": ("app.assistant", "app.api", "app.catalog", "app.pipeline", "app.runtime", "app.main"),
    "app.corpus": ("app.assistant", "app.api", "app.catalog", "app.pipeline", "app.runtime", "app.main"),
    "app.catalog": ("app.assistant", "app.api", "app.pipeline", "app.runtime", "app.main"),
    "app.assistant": ("app.api", "app.pipeline", "app.runtime", "app.main"),
    "app.pipeline": ("app.api", "app.assistant", "app.runtime", "app.main"),
    "app.evaluation": ("app.api", "app.main"),
    "app.runtime": ("app.api", "app.main"),
}


@dataclass(frozen=True)
class Import:
    """A resolved local dependency and its source location."""

    module: str
    imported: str
    path: Path
    line: int


def _inside(module: str, package: str) -> bool:
    return module == package or module.startswith(package + ".")


def _modules(root: Path) -> dict[str, Path]:
    modules: dict[str, Path] = {}
    for package in PACKAGES:
        for path in sorted((root / package).rglob("*.py")):
            parts = path.relative_to(root).with_suffix("").parts
            module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            modules[module] = path
    return modules


def _dependencies(module: str, path: Path, modules: set[str]) -> Iterator[Import]:
    package = module if path.stem == "__init__" else module.rpartition(".")[0]
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if isinstance(node, ast.Import):
            names = [name.name for name in node.names]
        elif isinstance(node, ast.ImportFrom):
            parent = node.module or ""
            if node.level:
                parent = resolve_name("." * node.level + parent, package)
            submodules = [f"{parent}.{name.name}" for name in node.names]
            names = [name for name in submodules if name in modules]
            if any(name not in modules for name in submodules):
                names.append(parent)
        else:
            continue
        for imported in names:
            if imported in modules and imported != module:
                yield Import(module, imported, path, node.lineno)


def violations(root: Path) -> list[str]:
    """Describe forbidden import directions and newly introduced static cycles."""
    modules = _modules(root)
    names = set(modules)
    graph = {name: list(_dependencies(name, path, names)) for name, path in modules.items()}
    messages: list[str] = []
    visited: set[str] = set()
    active: list[str] = []

    def location(edge: Import) -> str:
        return f"{edge.path.relative_to(root)}:{edge.line}"

    def visit(module: str) -> None:
        visited.add(module)
        active.append(module)
        for edge in graph[module]:
            blocked = any(
                _inside(module, owner) and any(_inside(edge.imported, rule) for rule in rules)
                for owner, rules in FORBIDDEN.items()
            )
            if blocked:
                messages.append(f"{location(edge)}: forbidden import {module} → {edge.imported}")
            if edge.imported in active:
                cycle = active[active.index(edge.imported) :] + [edge.imported]
                messages.append(f"{location(edge)}: import cycle {' → '.join(cycle)}")
            elif edge.imported not in visited:
                visit(edge.imported)
        active.pop()

    for name in graph:
        if name not in visited:
            visit(name)
    return messages


def main() -> None:
    """Fail on any prohibited dependency or import cycle."""
    failures = violations(ROOT)
    if failures:
        raise SystemExit("\n".join(failures))
    print("Application import boundaries and cycles checked")


if __name__ == "__main__":
    main()
