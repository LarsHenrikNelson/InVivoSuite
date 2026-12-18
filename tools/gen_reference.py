"""Generate the MyST API-reference pages from the package docstrings.

Usage::

    uv run python tools/gen_reference.py [--check] [--strict]

Writes one MyST markdown page per public module under
``docs/05-reference/api/`` plus an index grouping pages by subpackage. The
output is committed, so a pull request shows exactly which API documentation
a change adds or removes — re-run after changing docstrings or the public
API. ``--check`` exits non-zero when the generated pages drift from the
committed ones (CI guard). ``--strict`` additionally exits non-zero when
public objects lack docstrings (ratchet; report-only by default).

Parsing is static (griffe), so no package import happens; the two legacy
modules with syntax errors (see the ruff/ty excludes in ``pyproject.toml``)
cannot be parsed and are excluded, matching AGENTS.md.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, cast

import griffe

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "invivosuite"
REFERENCE_DIR = REPO_ROOT / "docs" / "05-reference"
API_DIR = REFERENCE_DIR / "api"
GITHUB_URL = "https://github.com/LarsHenrikNelson/InVivoSuite"
# Legacy modules that cannot even be parsed (documented in AGENTS.md and
# excluded from ruff/ty in pyproject.toml). Basename match is safe: these
# file names occur exactly once in the package tree.
UNPARSEABLE = {"pdc.py", "curve_fit.py"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _ignore_unparseable(directory: str, names: list[str]) -> set[str]:
    """`shutil.copytree` ignore callable dropping bytecode and legacy files."""
    return {n for n in names if n == "__pycache__" or n in UNPARSEABLE}


def load_package() -> griffe.Module:
    """Statically parse the package with numpydoc docstring parsing.

    The tree is staged into a temp directory without the unparseable legacy
    modules, so collection never hits their syntax errors.
    """
    src = REPO_ROOT / PACKAGE
    with tempfile.TemporaryDirectory() as tmp:
        staged_root = Path(tmp)
        shutil.copytree(src, staged_root / PACKAGE, ignore=_ignore_unparseable)
        loader = griffe.GriffeLoader(
            search_paths=[str(staged_root)],
            docstring_parser="auto",
        )
        return cast(griffe.Module, loader.load(PACKAGE))


def iter_modules(package: griffe.Module):
    """Yield the package module and every subpackage/submodule, depth-first.

    Aliases are skipped *before* any property access: alias properties
    resolve their target, and external aliases (e.g. ``__future__``) cannot
    resolve in a statically parsed tree.
    """
    stack = [package]
    while stack:
        module = stack.pop(0)
        yield module
        for member in module.members.values():
            if isinstance(member, griffe.Alias):
                continue
            if isinstance(member, griffe.Module):
                stack.append(member)


def _deref(member: Any) -> Any:
    """Follow griffe aliases to their (in-package) target when possible."""
    if getattr(member, "is_alias", False):
        target = getattr(member, "final_target", None)
        if target is not None:
            return target
    return member


def public_members(obj: Any) -> list[Any]:
    """Public, non-alias, non-attribute members (classes/functions/methods)."""
    out = []
    for name, member in obj.members.items():
        if name.startswith("_"):
            continue
        if getattr(member, "is_alias", False):
            continue
        if getattr(member, "is_attribute", False):
            continue
        out.append(member)
    return out


# ---------------------------------------------------------------------------
# Docstring rendering
# ---------------------------------------------------------------------------

_KIND_LABELS = {
    "parameters": "Parameters",
    "attributes": "Attributes",
    "returns": "Returns",
    "yields": "Yields",
    "receives": "Receives",
    "raises": "Raises",
    "warns": "Warns",
    "see_also": "See also",
    "examples": "Examples",
    "deprecated": "Deprecated",
}


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    return getattr(obj, name, default)


def _clean(text: Any) -> str:
    """Collapse a description to one line for bullet contexts."""
    return " ".join(str(text or "").split())


def _annotation_str(item: Any) -> str:
    for name in ("annotation_string", "annotation_name"):
        value = _attr(item, name, None)
        if value:
            return f"`{value}`"
    annotation = _attr(item, "annotation", None)
    if annotation is None:
        return ""
    return f"`{annotation}`"


def _named_bullet(item: Any) -> str:
    name = _attr(item, "name", "")
    description = _clean(_attr(item, "description", ""))
    kind_bits = [_annotation_str(item)]
    default = _attr(item, "default", None)
    if default not in (None, ""):
        kind_bits.append(f"default: `{default}`")
    tail = f" ({', '.join(kind_bits)})" if any(kind_bits) else ""
    head = f"**{name}**" if name else ""
    body = f" — {description}" if description else ""
    return f"- {head}{tail}{body}".replace("-  — ", "- ")


def _typed_bullet(item: Any) -> str:
    description = _clean(_attr(item, "description", ""))
    name = _attr(item, "return_name", None) or _attr(item, "name", None)
    typ = _annotation_str(item)
    parts = []
    if name:
        parts.append(f"**{name}**")
    if typ:
        parts.append(typ)
    head = " ".join(parts)
    return f"- {head}{' — ' if head else ''}{description}"


def _section_lines(kind: str, value: Any) -> list[str]:
    lines: list[str] = []
    if isinstance(value, str):
        lines.append(value.rstrip())
        return lines
    items = value if isinstance(value, (list, tuple)) else [value]
    for item in items:
        try:
            if kind in ("parameters", "attributes", "see_also"):
                lines.append(_named_bullet(item))
            elif kind == "examples":
                code = _attr(item, "code", None) or _attr(item, "content", "")
                text = _attr(item, "text", None)
                if text:
                    lines.append(_clean(text))
                lines += ["```python", str(code).rstrip(), "```"]
            else:
                lines.append(_typed_bullet(item))
        except Exception:
            continue
    return lines


def render_sections(docstring: Any) -> list[str]:
    """Render parsed numpydoc sections as compact markdown."""
    lines: list[str] = []
    for section in _attr(docstring, "parsed", None) or []:
        kind = _attr(section, "kind", None)
        kind = str(_attr(kind, "value", kind))
        value = _attr(section, "value", None)
        if kind == "text":
            if value:
                lines.append(str(value).rstrip())
                lines.append("")
            continue
        label = _KIND_LABELS.get(kind)
        if label is None:
            continue
        lines.append(f"**{label}:**")
        lines.append("")
        lines += _section_lines(kind, value)
        lines.append("")
    return lines


def signature_str(member: Any) -> str:
    """Full signature string (includes the member name)."""
    signature = _attr(member, "signature", None)
    if signature is None:
        return "(...)"
    if callable(signature):
        try:
            return str(signature())
        except Exception:
            return "(...)"
    stringify = _attr(signature, "stringify", None)
    if callable(stringify):
        try:
            return str(stringify())
        except Exception:
            pass
    return f"({signature})"


def signature_str_named(member: Any, name: str) -> str:
    """Signature rendered with `name` replacing the member's own name
    (class headings built from ``__init__``)."""
    signature = _attr(member, "signature", None)
    text = None
    if callable(signature):
        try:
            text = str(signature())
        except Exception:
            text = None
    if text is None:
        text = f"({signature})" if signature is not None else "(...)"
    if text.startswith("__init__"):
        text = name + text[len("__init__"):]
    return text


def _member_link(file_url: str, lineno: int | None) -> str:
    return f"{file_url}#L{lineno}" if lineno else file_url


def _source_link(
    module_path: str, is_package: bool, lineno: int | None
) -> str:
    rel = "/".join(module_path.split("."))
    rel += "/__init__.py" if is_package else ".py"
    anchor = f"#L{lineno}" if lineno else ""
    return f"{GITHUB_URL}/blob/main/{rel}{anchor}"


def _docstring_block(member: Any) -> list[str]:
    docstring = _attr(member, "docstring", None)
    if docstring is None:
        return []
    return render_sections(docstring)


def render_function(member: Any, file_url: str) -> list[str]:
    return [
        f"### `{member.name}`",
        "",
        f"[source ↗]({_member_link(file_url, _attr(member, 'lineno', None))})",
        "",
        "```python",
        signature_str(member),
        "```",
        "",
        *_docstring_block(member),
    ]


def render_method(cls: Any, method: Any, suffix: str, file_url: str | None) -> list[str]:
    lines = [f"#### `{cls.name}.{method.name}`{suffix}", ""]
    if file_url is not None:
        lines += [f"[source ↗]({_member_link(file_url, _attr(method, 'lineno', None))})", ""]
    lines += [
        "```python",
        signature_str(method),
        "```",
        "",
        *_docstring_block(method),
    ]
    return lines


def render_class(member: Any, file_url: str) -> list[str]:
    lines = [
        f"### `{member.name}`",
        "",
        f"[source ↗]({_member_link(file_url, _attr(member, 'lineno', None))})",
        "",
    ]
    init = _deref(member.members.get("__init__")) if "__init__" in member.members else None
    if init is not None and not getattr(init, "is_alias", False):
        lines += [
            "```python",
            signature_str_named(init, member.name),
            "```",
            "",
        ]
    lines += _docstring_block(member)
    if init is not None and not getattr(init, "is_alias", False):
        lines += _docstring_block(init)
    own = [m for m in public_members(member) if getattr(m, "is_function", False)]
    inherited: dict[str, Any] = {}
    try:
        inherited = {
            name: value
            for name, value in member.inherited_members.items()
            if not name.startswith("_") and getattr(value, "is_function", False)
        }
    except Exception:
        inherited = {}
    for method in own:
        lines += render_method(member, method, "", file_url)
    for name in sorted(inherited):
        lines += render_method(member, inherited[name], " *(inherited)*", None)
    return lines


def page_filename(module: Any) -> str:
    return module.path.replace(".", "-") + ".md"


def render_module(module: Any) -> str:
    is_package = bool(_attr(module, "is_package", False))
    file_url = _source_link(module.path, is_package, None)
    lines = [f"# `{module.path}`", "", f"[source ↗]({file_url})", ""]
    lines += _docstring_block(module)
    classes = [m for m in public_members(module) if getattr(m, "is_class", False)]
    functions = [m for m in public_members(module) if getattr(m, "is_function", False)]
    if classes:
        lines += ["## Classes", ""]
        for cls in classes:
            lines += render_class(cls, file_url)
    if functions:
        lines += ["## Functions", ""]
        for function in functions:
            lines += render_function(function, file_url)
    return "\n".join(lines).rstrip() + "\n"


def _summary(module: Any) -> str:
    docstring = _attr(module, "docstring", None)
    if docstring is None:
        return ""
    return _clean(docstring.value.splitlines()[0] if docstring.value else "")


def render_api_index(modules: list[Any]) -> str:
    lines = [
        "# Module index",
        "",
        "Auto-generated by `tools/gen_reference.py` — one page per public",
        "module, grouped by subpackage.",
        "",
    ]
    groups: dict[str, list[Any]] = {}
    for module in modules:
        parts = module.path.split(".")
        group = parts[1] if len(parts) > 1 else "invivosuite"
        groups.setdefault(group, []).append(module)
    for group in sorted(groups):
        lines += [f"## `{group}`", ""]
        for module in sorted(groups[group], key=lambda m: m.path):
            lines.append(
                f"- [`{module.path}`]({page_filename(module)}) — {_summary(module)}"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Undocumented-API report
# ---------------------------------------------------------------------------


def _documented(member: Any) -> bool:
    if _attr(member, "docstring", None) is not None:
        return True
    if getattr(member, "is_class", False):
        init = _deref(member.members.get("__init__")) if "__init__" in member.members else None
        if init is not None and _attr(init, "docstring", None) is not None:
            return True
    return False


def collect_undocumented(package: griffe.Module) -> list[str]:
    """Public classes/functions/methods (own or inherited) without docstrings."""
    missing: list[str] = []
    for module in iter_modules(package):
        for member in public_members(module):
            if getattr(member, "is_class", False):
                if not _documented(member):
                    missing.append(str(member.path))
                for method in public_members(member):
                    if getattr(method, "is_function", False) and not _documented(method):
                        missing.append(str(method.path))
            elif getattr(member, "is_function", False) and not _documented(member):
                missing.append(str(member.path))
    return missing


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def generate() -> dict[Path, str]:
    package = load_package()
    modules = list(iter_modules(package))
    pages: dict[Path, str] = {
        API_DIR / page_filename(module): render_module(module) for module in modules
    }
    pages[API_DIR / "index.md"] = render_api_index(modules)
    return pages


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the committed pages match a fresh generation (CI guard)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero when public objects lack docstrings",
    )
    args = parser.parse_args()

    pages = generate()
    if args.check:
        changed = sorted(
            str(path)
            for path, text in pages.items()
            if not path.exists() or path.read_text(encoding="utf-8") != text
        )
        stale = sorted(str(path) for path in API_DIR.glob("*.md") if path not in pages)
        if changed or stale:
            for path in changed:
                print(f"outdated: {path}")
            for path in stale:
                print(f"stale (no longer generated): {path}")
            print("Run `uv run python tools/gen_reference.py` to refresh.")
            return 1
        print("API reference pages are up to date.")
        return 0

    API_DIR.mkdir(parents=True, exist_ok=True)
    for path, text in pages.items():
        path.write_text(text, encoding="utf-8")
    for path in API_DIR.glob("*.md"):
        if path not in pages:
            path.unlink()
            print(f"removed stale page: {path}")
    print(f"wrote {len(pages)} pages to {API_DIR}")

    missing = collect_undocumented(load_package())
    if missing:
        print(f"\n{len(missing)} public object(s) lack docstrings:")
        for path in missing:
            print(f"  - {path}")
        print("Docstring coverage keeps the reference useful — add these when touching the code.")
    else:
        print("\nAll public objects are documented.")
    if args.strict and missing:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())