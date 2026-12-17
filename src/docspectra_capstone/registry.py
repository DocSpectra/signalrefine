"""Test-module registry: the one document the capsule development check reads.

Moved verbatim from ``verification.py`` in S040 when the registered lane was
retired.  ``load_registry`` validates ``verification/registry.v1.json`` (schema,
hash policy, self-hash, development timeout policy) and
``_restricted_static_test_ids`` is the exact unittest grammar the registry
counts are derived from (``scripts/update_verification_registry.py`` loads it
by AST).  Behaviour, error strings and the hash policy are unchanged.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

REGISTRY_HASH_POLICY = "sha256(canonical_json(document_without_registry_hash))"


class VerificationError(RuntimeError):
    """Typed fail-closed registry error (name kept from ``verification.py``)."""


def _canonical_json_bytes(value: Any) -> bytes:
    """Serialize one value under the verification canonical-JSON policy."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _self_hash(document: Mapping[str, Any], field: str) -> str:
    """Hash a document after excluding its named self-hash field."""

    return hashlib.sha256(
        _canonical_json_bytes({key: value for key, value in document.items() if key != field})
    ).hexdigest()


def load_registry(root: Path, path: Path | None = None) -> dict[str, Any]:
    registry_path = path or root / "verification" / "registry.v1.json"
    try:
        document = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise VerificationError(f"registry-unreadable:{registry_path}:{error}") from error
    if not isinstance(document, dict):
        raise VerificationError("registry-root-not-object")
    if document.get("schema_version") != "docspectra.verification_registry.v1":
        raise VerificationError("registry-schema-unsupported")
    if document.get("hash_policy") != REGISTRY_HASH_POLICY:
        raise VerificationError("registry-hash-policy-unsupported")
    if document.get("registry_hash") != _self_hash(document, "registry_hash"):
        raise VerificationError("registry-self-hash-stale")
    if "development_module_timeouts" in document:
        policy = document["development_module_timeouts"]
        if (not isinstance(policy, dict) or set(policy) != {"default_seconds", "overrides"}
                or type(policy["default_seconds"]) is not int or policy["default_seconds"] <= 0
                or not isinstance(policy["overrides"], dict)):
            raise VerificationError("registry-development-timeout-policy-invalid")
        groups = document.get("groups")
        if (not isinstance(groups, list) or any(not isinstance(group, dict)
                or not isinstance(group.get("modules"), dict) for group in groups)):
            raise VerificationError("registry-development-timeout-membership-invalid")
        for module, override in policy["overrides"].items():
            if sum(module in group["modules"] for group in groups) != 1:
                raise VerificationError("registry-development-timeout-membership-invalid")
            if (not isinstance(override, dict) or set(override) != {"seconds", "reason"}
                    or type(override["seconds"]) is not int or override["seconds"] <= 0
                    or not isinstance(override["reason"], str) or not override["reason"].strip()):
                raise VerificationError("registry-development-timeout-override-invalid")
    return document


def _restricted_static_test_ids(
    path: Path,
    *,
    module_name: str | None = None,
    source_bytes: bytes | None = None,
) -> tuple[str, ...]:
    """Return exact IDs for the deliberately narrow unittest source grammar."""

    try:
        source = (
            path.read_bytes() if source_bytes is None else source_bytes
        ).decode("utf-8")
        tree = ast.parse(source, filename=str(path))
    except (OSError, SyntaxError, UnicodeError) as error:
        raise VerificationError(f"test-inventory-unreadable:{path}:{error}") from error

    logical_module = module_name or path.stem

    def module_scope_nodes(node: ast.AST) -> Iterable[ast.AST]:
        for child in ast.iter_child_nodes(node):
            yield child
            if isinstance(
                child,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.Lambda,
                    ast.ListComp,
                    ast.SetComp,
                    ast.DictComp,
                    ast.GeneratorExp,
                ),
            ):
                continue
            yield from module_scope_nodes(child)

    def looks_like_unittest_collection(name: str) -> bool:
        folded = name.casefold()
        return (
            folded.startswith("test")
            or folded.endswith("tests")
            or folded.endswith("testcase")
        )

    def safe_unittest_decorator(decorator: ast.expr) -> bool:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        return (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "unittest"
            and target.attr in {"skip", "skipIf", "skipUnless", "expectedFailure"}
        )

    unittest_imports = [
        alias
        for node in tree.body
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name == "unittest"
    ]
    if any(alias.asname is not None for alias in unittest_imports):
        raise VerificationError(f"unittest-rebinding-unsupported:{path}")
    direct_testcase_imported = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "unittest"
        and any(
            alias.name == "TestCase" and (alias.asname or alias.name) == "TestCase"
            for alias in node.names
        )
        for node in tree.body
    )

    def exact_testcase_base(base: ast.expr) -> bool:
        return (
            isinstance(base, ast.Attribute)
            and isinstance(base.value, ast.Name)
            and base.value.id == "unittest"
            and base.attr == "TestCase"
        ) or (
            direct_testcase_imported
            and isinstance(base, ast.Name)
            and base.id == "TestCase"
        )

    top_level_classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    class_names: set[str] = set()
    class_nodes: dict[str, ast.ClassDef] = {}
    for node in top_level_classes:
        if node.name in class_names:
            raise VerificationError(
                f"unittest-duplicate-class-definition:{path}:{node.name}:{node.lineno}"
            )
        class_names.add(node.name)
        class_nodes[node.name] = node
    direct_test_cases = {
        name
        for name, node in class_nodes.items()
        if any(exact_testcase_base(base) for base in node.bases)
    }
    if direct_test_cases and not unittest_imports and not direct_testcase_imported:
        raise VerificationError(f"unittest-import-required:{path}")

    inherited_test_cases = set(direct_test_cases)
    changed = True
    while changed:
        changed = False
        for name, node in class_nodes.items():
            if name in inherited_test_cases:
                continue
            if any(
                isinstance(base, ast.Name) and base.id in inherited_test_cases
                for base in node.bases
            ):
                inherited_test_cases.add(name)
                changed = True
    unsupported_inheritance = sorted(inherited_test_cases - direct_test_cases)
    if unsupported_inheritance:
        raise VerificationError(
            f"unittest-inherited-testcase-unsupported:{path}:"
            + ",".join(unsupported_inheritance)
        )

    direct_class_ids = {id(node) for node in top_level_classes}
    for node in module_scope_nodes(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if any(alias.name == "*" for alias in node.names):
                raise VerificationError(
                    f"unittest-star-import-unsupported:{path}:{node.lineno}"
                )
            for alias in node.names:
                binding = alias.asname or alias.name.split(".", 1)[0]
                if binding == "load_tests":
                    raise VerificationError(
                        f"unittest-load-tests-unsupported:{path}:{node.lineno}"
                    )
                direct_testcase_import = (
                    isinstance(node, ast.ImportFrom)
                    and node.module == "unittest"
                    and alias.name == "TestCase"
                    and binding == "TestCase"
                )
                if binding == "unittest" and not (
                    isinstance(node, ast.Import)
                    and alias.name == "unittest"
                    and alias.asname is None
                ):
                    raise VerificationError(
                        f"unittest-rebinding-unsupported:{path}:{node.lineno}"
                    )
                if (
                    looks_like_unittest_collection(binding)
                    and binding[:1].isupper()
                    and not direct_testcase_import
                ):
                    raise VerificationError(
                        "unittest-imported-testcase-unsupported:"
                        f"{path}:{binding}:{node.lineno}"
                    )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "load_tests":
                raise VerificationError(
                    f"unittest-load-tests-unsupported:{path}:{node.lineno}"
                )
            if node.name in direct_test_cases:
                raise VerificationError(
                    f"unittest-testcase-rebinding-unsupported:{path}:{node.lineno}"
                )
        elif isinstance(node, ast.ClassDef) and id(node) not in direct_class_ids:
            nested_tests = [
                child
                for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                and child.name.startswith("test")
            ]
            if (
                any(exact_testcase_base(base) for base in node.bases)
                or nested_tests
                or looks_like_unittest_collection(node.name)
            ):
                raise VerificationError(
                    f"unittest-nontop-level-testcase-unsupported:{path}:{node.lineno}"
                )

    protected_names = {"unittest", "TestCase", *direct_test_cases}
    for node in module_scope_nodes(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if node.id == "load_tests":
                raise VerificationError(
                    f"unittest-load-tests-unsupported:{path}:{node.lineno}"
                )
            if node.id in protected_names:
                code = (
                    "unittest-rebinding-unsupported"
                    if node.id in {"unittest", "TestCase"}
                    else "unittest-testcase-rebinding-unsupported"
                )
                raise VerificationError(f"{code}:{path}:{node.lineno}")
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            targets: tuple[ast.expr, ...]
            if isinstance(node, ast.Assign):
                targets = tuple(node.targets)
            else:
                targets = (node.target,)
            value = getattr(node, "value", None)
            referenced = (
                value.id
                if isinstance(value, ast.Name)
                else value.attr
                if isinstance(value, ast.Attribute)
                else None
            )
            if referenced in inherited_test_cases:
                raise VerificationError(
                    f"unittest-testcase-alias-unsupported:{path}:{node.lineno}"
                )
            for target in targets:
                root = target
                while isinstance(root, (ast.Attribute, ast.Subscript)):
                    root = root.value
                if isinstance(root, ast.Name) and root.id in protected_names:
                    code = (
                        "unittest-rebinding-unsupported"
                        if root.id in {"unittest", "TestCase"}
                        else "unittest-testcase-mutation-unsupported"
                    )
                    raise VerificationError(f"{code}:{path}:{node.lineno}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"exec", "eval"}:
                raise VerificationError(
                    f"unittest-dynamic-module-execution-unsupported:{path}:{node.lineno}"
                )
            if node.func.id in {"setattr", "delattr"} and node.args:
                target = node.args[0]
                root = target
                while isinstance(root, (ast.Attribute, ast.Subscript)):
                    root = root.value
                if isinstance(root, ast.Name) and root.id in protected_names:
                    raise VerificationError(
                        f"unittest-testcase-mutation-unsupported:{path}:{node.lineno}"
                    )

    static_ids: list[str] = []
    uncollectable: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test"):
                uncollectable.append(f"{node.name}:{node.lineno}")
            continue
        if not isinstance(node, ast.ClassDef):
            continue
        methods = [
            child
            for child in node.body
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            and child.name.startswith("test")
        ]
        is_test_case = node.name in direct_test_cases
        if not is_test_case:
            if looks_like_unittest_collection(node.name) and node.bases and not methods:
                raise VerificationError(
                    f"unittest-imported-base-unsupported:{path}:{node.name}:{node.lineno}"
                )
            uncollectable.extend(
                f"{node.name}.{method.name}:{method.lineno}" for method in methods
            )
            continue
        if len(node.bases) != 1 or node.keywords:
            raise VerificationError(
                f"unittest-testcase-shape-unsupported:{path}:{node.name}:{node.lineno}"
            )
        if any(
            not safe_unittest_decorator(decorator)
            for decorator in node.decorator_list
        ):
            raise VerificationError(
                f"unittest-class-decorator-unsupported:{path}:{node.name}:{node.lineno}"
            )
        method_names: set[str] = set()
        for child in node.body:
            if not isinstance(child, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                continue
            targets = child.targets if isinstance(child, ast.Assign) else [child.target]
            if any(
                isinstance(target, ast.Name) and target.id.startswith("test")
                for target in targets
            ):
                raise VerificationError(
                    "unittest-dynamic-test-binding-unsupported:"
                    f"{path}:{node.name}:{child.lineno}"
                )
        for method in methods:
            if isinstance(method, ast.AsyncFunctionDef) or any(
                not safe_unittest_decorator(decorator)
                for decorator in method.decorator_list
            ):
                raise VerificationError(
                    "unittest-test-decorator-unsupported:"
                    f"{path}:{node.name}.{method.name}:{method.lineno}"
                )
            if method.name in method_names:
                raise VerificationError(
                    "unittest-duplicate-test-definition:"
                    f"{path}:{node.name}.{method.name}:{method.lineno}"
                )
            method_names.add(method.name)
            static_ids.append(f"{logical_module}.{node.name}.{method.name}")
    if uncollectable:
        raise VerificationError(
            f"unittest-uncollectable-tests:{path}:" + ",".join(uncollectable)
        )
    return tuple(sorted(static_ids))
