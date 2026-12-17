from collections import deque
from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
import sys


@dataclass(frozen=True)
class ImportSpec:
    module: str | None
    names: tuple[str, ...] = ()
    level: int = 0
    is_from: bool = False


@dataclass
class ModuleDependencyGraph:
    """Read-only directed dependency graph of internal Python workspace modules."""

    nodes: list[str] = field(default_factory=list)
    forward: dict[str, list[str]] = field(default_factory=dict)
    reverse: dict[str, list[str]] = field(default_factory=dict)
    external_imports: dict[str, list[str]] = field(default_factory=dict)
    stdlib_imports: dict[str, list[str]] = field(default_factory=dict)
    unresolved_imports: dict[str, list[str]] = field(default_factory=dict)
    circular_imports: list[list[str]] = field(default_factory=list)

    def get_forward(self, rel_path: str) -> list[str]:
        return list(self.forward.get(rel_path, []))

    def get_reverse(self, rel_path: str) -> list[str]:
        return list(self.reverse.get(rel_path, []))

    def traverse_related(
        self,
        seed_paths: list[str],
        max_depth: int = 2,
        limit: int = 5,
    ) -> list[tuple[str, int, str]]:
        """
        Bounded BFS from `seed_paths` over both forward and reverse edges.
        Returns list of `(rel_path, depth, reason)` for newly discovered neighbors
        (excluding `seed_paths`), ordered by discovery depth.
        """
        if max_depth <= 0 or limit <= 0 or not seed_paths:
            return []

        visited = set(seed_paths)
        queue: deque[tuple[str, int]] = deque((p, 0) for p in seed_paths if p in self.forward or p in self.reverse)
        discovered: list[tuple[str, int, str]] = []

        while queue and len(discovered) < limit:
            current, depth = queue.popleft()
            if depth >= max_depth:
                continue

            next_depth = depth + 1
            neighbors = [
                (dep, f"imported by {current}") for dep in self.forward.get(current, [])
            ] + [
                (rev, f"imports {current}") for rev in self.reverse.get(current, [])
            ]
            for neighbor, reason in neighbors:
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                discovered.append((neighbor, next_depth, reason))
                if len(discovered) >= limit:
                    break
                queue.append((neighbor, next_depth))

        return discovered


def _build_module_map(python_files: list) -> dict[str, str]:
    """Map dotted Python module names to workspace-relative file paths."""
    module_map: dict[str, str] = {}
    for rec in python_files:
        rel_path = rec.rel_path.replace("\\", "/")
        if not rel_path.lower().endswith(".py"):
            continue
        p = Path(rel_path)
        parts = list(p.with_suffix("").parts)
        if not parts:
            continue
        if p.name == "__init__.py":
            pkg_parts = parts[:-1]
            if pkg_parts:
                module_map[".".join(pkg_parts)] = rel_path
            module_map[".".join(parts)] = rel_path
        else:
            module_map[".".join(parts)] = rel_path
    return module_map


def _package_parts_for_file(rel_path: str) -> list[str]:
    p = Path(rel_path.replace("\\", "/"))
    parts = list(p.parts)
    if not parts:
        return []
    return parts[:-1]


def _classify_non_internal(dotted_name: str) -> str:
    top_pkg = dotted_name.split(".")[0]
    if not top_pkg:
        return "unresolved"
    stdlib_names = getattr(sys, "stdlib_module_names", set())
    if top_pkg in stdlib_names:
        return "stdlib"
    try:
        if importlib.util.find_spec(top_pkg) is not None:
            return "external"
    except (ImportError, ValueError, AttributeError):
        pass
    return "unresolved"


def _resolve_import_spec(
    rel_path: str,
    spec: ImportSpec,
    module_map: dict[str, str],
) -> tuple[list[str], list[str], list[str], list[str]]:
    """
    Resolve a single ImportSpec into `(internal_paths, external, stdlib, unresolved)`.
    Never matches internal modules by bare first-token stem alone.
    """
    internal: list[str] = []
    external: list[str] = []
    stdlib: list[str] = []
    unresolved: list[str] = []

    if spec.level > 0:
        pkg_parts = _package_parts_for_file(rel_path)
        up = spec.level - 1
        if up > len(pkg_parts):
            raw = "." * spec.level + (spec.module or "")
            unresolved.append(raw)
            return internal, external, stdlib, unresolved

        base_parts = pkg_parts[: len(pkg_parts) - up]
        if spec.module:
            target_mod = ".".join(base_parts + spec.module.split("."))
            if target_mod in module_map:
                internal.append(module_map[target_mod])
            else:
                # Could be `from .pkg import submod` where `pkg` is a namespace or package
                matched_any = False
                for name in spec.names:
                    candidate = f"{target_mod}.{name}" if target_mod else name
                    if candidate in module_map:
                        internal.append(module_map[candidate])
                        matched_any = True
                if not matched_any:
                    unresolved.append("." * spec.level + spec.module)
        else:
            # e.g. `from . import database` or `from .. import models`
            for name in spec.names:
                if name == "*":
                    continue
                target_mod = ".".join(base_parts + [name])
                if target_mod in module_map:
                    internal.append(module_map[target_mod])
                else:
                    unresolved.append("." * spec.level + name)
        return internal, external, stdlib, unresolved

    # Absolute import (level == 0)
    mod = (spec.module or "").strip()
    if not mod:
        return internal, external, stdlib, unresolved

    if spec.is_from:
        matched_submod = False
        for name in spec.names:
            if name == "*":
                continue
            sub_candidate = f"{mod}.{name}"
            if sub_candidate in module_map:
                internal.append(module_map[sub_candidate])
                matched_submod = True
        if mod in module_map:
            target_path = module_map[mod]
            if target_path not in internal:
                internal.append(target_path)
            return internal, external, stdlib, unresolved
        if matched_submod:
            return internal, external, stdlib, unresolved
    else:
        if mod in module_map:
            internal.append(module_map[mod])
            return internal, external, stdlib, unresolved

    category = _classify_non_internal(mod)
    if category == "stdlib":
        stdlib.append(mod)
    elif category == "external":
        external.append(mod)
    else:
        unresolved.append(mod)
    return internal, external, stdlib, unresolved


def _detect_cycles(nodes: list[str], forward: dict[str, list[str]]) -> list[list[str]]:
    """Find unique canonical circular import chains across internal modules."""
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=visited
    stack: list[str] = []
    seen_cycles: set[tuple[str, ...]] = set()
    cycles: list[list[str]] = []

    def dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in forward.get(node, []):
            nxt_state = state.get(nxt, 0)
            if nxt_state == 1:
                idx = stack.index(nxt)
                raw_cycle = stack[idx:]
                min_pos = min(range(len(raw_cycle)), key=lambda i: raw_cycle[i])
                rotated = raw_cycle[min_pos:] + raw_cycle[:min_pos]
                canon = tuple(rotated)
                if canon not in seen_cycles:
                    seen_cycles.add(canon)
                    cycles.append(list(canon) + [canon[0]])
            elif nxt_state == 0:
                dfs(nxt)
        stack.pop()
        state[node] = 2

    for n in sorted(nodes):
        if state.get(n, 0) == 0:
            dfs(n)

    return cycles


def build_module_dependency_graph(files: list) -> ModuleDependencyGraph:
    """Build a read-only ModuleDependencyGraph from RepositoryInspector SourceFileRecords."""
    python_files = [
        rec for rec in files if rec.rel_path.replace("\\", "/").lower().endswith(".py")
    ]
    module_map = _build_module_map(python_files)

    nodes = sorted(rec.rel_path.replace("\\", "/") for rec in python_files)
    forward_sets: dict[str, set[str]] = {n: set() for n in nodes}
    reverse_sets: dict[str, set[str]] = {n: set() for n in nodes}
    ext_sets: dict[str, set[str]] = {n: set() for n in nodes}
    std_sets: dict[str, set[str]] = {n: set() for n in nodes}
    unres_sets: dict[str, set[str]] = {n: set() for n in nodes}

    for rec in python_files:
        src_path = rec.rel_path.replace("\\", "/")
        specs = getattr(rec, "import_specs", None)
        if not specs:
            specs = [
                ImportSpec(module=imp, names=(), level=0, is_from=False)
                for imp in (getattr(rec, "imports", None) or [])
            ]
        for spec in specs:
            internal, external, stdlib, unresolved = _resolve_import_spec(src_path, spec, module_map)
            for target in internal:
                if target != src_path:
                    forward_sets[src_path].add(target)
                    reverse_sets[target].add(src_path)
            ext_sets[src_path].update(external)
            std_sets[src_path].update(stdlib)
            unres_sets[src_path].update(unresolved)

    forward = {k: sorted(v) for k, v in forward_sets.items()}
    reverse = {k: sorted(v) for k, v in reverse_sets.items()}
    circular = _detect_cycles(nodes, forward)

    return ModuleDependencyGraph(
        nodes=nodes,
        forward=forward,
        reverse=reverse,
        external_imports={k: sorted(v) for k, v in ext_sets.items() if v},
        stdlib_imports={k: sorted(v) for k, v in std_sets.items() if v},
        unresolved_imports={k: sorted(v) for k, v in unres_sets.items() if v},
        circular_imports=circular,
    )
