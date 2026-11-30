"""CUDA Tree-sitter parser and lint checks."""

from __future__ import annotations

import re
from collections.abc import Collection
from pathlib import Path

import tree_sitter_cuda
from tree_sitter import Language, Node, Parser


DEFAULT_STREAMS = {b"nullptr", b"NULL", b"cudaStreamLegacy"}
ZERO_LITERAL = re.compile(rb"(?:0+|0[xX]0+|0[bB]0+)[uUlL]*")
RAW_ALLOC = re.compile(rb"(?:::)?cuda(?:Malloc|Free)[A-Za-z0-9_]*")
MACRO_ALLOC = re.compile(rb"\bcuda(?:Malloc|Free)[A-Za-z0-9_]*\b")


class CudaTSParser:
    """Apply syntax-based CUDA rules with the Tree-sitter CUDA grammar.

    All checks are exposed as methods prefixed with ``enforce_``.
    """

    def __init__(self: CudaTSParser) -> None:
        """Initialize the CUDA language parser."""
        self.parser = Parser(Language(tree_sitter_cuda.language()))

    def _finding(
        self: CudaTSParser, code: str, message: str, node: Node | None, source: bytes | None
    ) -> dict[str, object]:
        """Describe a finding with its location and source line.

        Parameters
        ----------
        code : str
            Stable category of the finding.
        message : str
            Explanation of the problem.
        node : Node or None
            Syntax node responsible for the finding, if available.
        source : bytes or None
            CUDA source text, if readable.

        Returns
        -------
        dict[str, object]
            Finding suitable for both printing and programmatic use.
        """
        row = node.start_point.row if node is not None else None
        lines = source.splitlines() if source is not None else []
        return {
            "code": code,
            "line": row + 1 if row is not None else None,
            "column": node.start_point.column + 1 if node is not None else None,
            "source_line": (
                lines[row].decode("utf-8", errors="replace").strip()
                if row is not None and row < len(lines) else None
            ),
            "message": message,
        }

    def _parse_findings(self: CudaTSParser, root: Node, source: bytes) -> list[dict[str, object]]:
        """Report syntax errors that can make a rule's results incomplete.

        Parameters
        ----------
        root : Node
            Root of the parsed CUDA syntax tree.
        source : bytes
            CUDA source text.

        Returns
        -------
        list[dict[str, object]]
            Locations and descriptions of parser errors.
        """
        if not root.has_error:
            return []
        findings = []
        stack = [root]
        while stack:
            node = stack.pop()
            if node.type == "ERROR" or node.is_missing:
                message = (
                    "CUDA parser could not parse this syntax; checks may miss calls"
                    if node.type == "ERROR"
                    else f"CUDA parser expected {node.type}; checks may miss calls"
                )
                findings.append(self._finding("PARSE_ERROR", message, node, source))
            else:
                stack.extend(reversed(node.children))
        return findings

    def _report(
        self: CudaTSParser, enforcement: str, path: Path, requirement: str,
        checked: dict[str, int], findings: list[dict[str, object]],
        approved_containers: Collection[str] | None = None,
    ) -> dict[str, object]:
        """Build one self-contained enforcement result.

        Parameters
        ----------
        enforcement : str
            Name of the rule being run.
        path : Path
            Source file checked.
        requirement : str
            Human-readable description of the rule.
        checked : dict[str, int]
            Number of recognized constructs by type.
        findings : list[dict[str, object]]
            Violations and analysis errors.
        approved_containers : Collection[str] or None
            Scope allowlist for allocation rules, omitted for other rules.

        Returns
        -------
        dict[str, object]
            Structured result for the caller to present.
        """
        result: dict[str, object] = {
            "enforcement": enforcement,
            "file": str(path),
            "requirement": requirement,
        }
        if approved_containers is not None:
            result["approved_containers"] = sorted(set(approved_containers))
        result.update({
            "status": "FAIL" if findings else "PASS",
            "complete": not any(
                finding["code"] in {"READ_ERROR", "PARSE_ERROR", "UNINSPECTED_PREPROCESSOR"}
                for finding in findings
            ),
            "checked": checked,
            "finding_count": len(findings),
            "findings": findings,
        })
        return result

    def _is_default_stream(self: CudaTSParser, node: Node, source: bytes) -> bool:
        """Identify an obvious default-stream expression.

        Parameters
        ----------
        node : Node
            Stream expression in the CUDA syntax tree.
        source : bytes
            CUDA source containing the expression.

        Returns
        -------
        bool
            Whether the expression is a known default-stream value.
        """
        while node.type == "parenthesized_expression" and len(node.named_children) == 1:
            node = node.named_children[0]
        text = source[node.start_byte:node.end_byte]
        return text in DEFAULT_STREAMS or (
            node.type == "number_literal" and ZERO_LITERAL.fullmatch(text) is not None
        )

    def _launch_diagnostic(self: CudaTSParser, node: Node, source: bytes) -> str | None:
        """Return a diagnostic for a launch without a non-default stream.

        Parameters
        ----------
        node : Node
            Kernel launch syntax node.
        source : bytes
            CUDA source containing the launch.

        Returns
        -------
        str or None
            Violation message, or None if the launch passes.
        """
        args = node.named_children
        if len(args) != 4:
            return f"expected 4 launch arguments, found {len(args)}"
        if self._is_default_stream(args[3], source):
            stream = source[args[3].start_byte:args[3].end_byte]
            return "explicit default stream: " + stream.decode("utf-8", errors="replace")
        return None

    def _preprocessor_diagnostic(self: CudaTSParser, node: Node, source: bytes) -> str | None:
        """Return a diagnostic if preprocessor text contains a launch.

        Parameters
        ----------
        node : Node
            Preprocessor argument node.
        source : bytes
            CUDA source containing the preprocessor text.

        Returns
        -------
        str or None
            Unsupported-launch message, or None when no launch is present.
        """
        if b"<<<" in source[node.start_byte:node.end_byte]:
            return "launch in preprocessor text is not inspected"
        return None

    def enforce_non_default_streams(self: CudaTSParser, path: Path) -> dict[str, object]:
        """Require explicit non-default-stream syntax on CUDA launches in a file.

        This does not evaluate stream expressions: a call such as ``stream()``
        passes even if it returns a null/default stream.

        Parameters
        ----------
        path : Path
            CUDA source file to inspect.

        Returns
        -------
        dict[str, object]
            Self-contained enforcement result.
        """
        enforcement = "enforce_non_default_streams"
        requirement = "Kernel launches need four arguments and a non-default stream expression"
        try:
            source = path.read_bytes()
        except OSError as exc:
            return self._report(
                enforcement, path, requirement, {"kernel_launches": 0},
                [self._finding("READ_ERROR", exc.strerror, None, None)],
            )

        root = self.parser.parse(source).root_node
        findings = self._parse_findings(root, source)
        launches = 0
        stack = [root]
        while stack:
            node = stack.pop()
            if node.type == "kernel_call_syntax":
                launches += 1
                problem = self._launch_diagnostic(node, source)
                code = "LAUNCH_ARGUMENT_COUNT" if len(node.named_children) != 4 else "DEFAULT_STREAM"
            elif node.type == "preproc_arg":
                problem = self._preprocessor_diagnostic(node, source)
                code = "UNINSPECTED_PREPROCESSOR"
            else:
                problem = None
            if problem:
                findings.append(self._finding(code, problem, node, source))
            stack.extend(reversed(node.named_children))

        return self._report(
            enforcement, path, requirement, {"kernel_launches": launches}, findings,
        )

    def _name_parts(self: CudaTSParser, node: Node | None, source: bytes) -> list[str]:
        """Get qualified name components without template arguments.

        Parameters
        ----------
        node : Node or None
            Name or template type to inspect.
        source : bytes
            CUDA source containing the name.

        Returns
        -------
        list[str]
            Name components in outer-to-inner order.
        """
        if node is None:
            return []
        if node.type == "qualified_identifier":
            return (
                self._name_parts(node.child_by_field_name("scope"), source)
                + self._name_parts(node.child_by_field_name("name"), source)
            )
        if node.type == "template_type":
            return self._name_parts(node.child_by_field_name("name"), source)
        text = source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")
        return [part.strip() for part in text.split("::")]

    def _container_scope(self: CudaTSParser, node: Node, source: bytes) -> str | None:
        """Find the lexical or qualified class/struct owning a call.

        Parameters
        ----------
        node : Node
            CUDA allocation call to locate.
        source : bytes
            CUDA source containing the call.

        Returns
        -------
        str or None
            Fully qualified owner without template arguments, if identifiable.
        """
        classes: list[list[str]] = []
        namespaces: list[list[str]] = []
        definition = None
        parent = node.parent
        while parent is not None:
            if parent.type == "friend_declaration":
                return None
            if parent.type == "function_definition" and definition is None:
                definition = parent
            if parent.type in ("class_specifier", "struct_specifier"):
                name = parent.child_by_field_name("name")
                if name is None:
                    return None
                classes.append(self._name_parts(name, source))
            elif parent.type == "namespace_definition":
                name = parent.child_by_field_name("name")
                if name is None:
                    return None
                namespaces.append(self._name_parts(name, source))
            parent = parent.parent

        prefix = [part for names in reversed(namespaces) for part in names]
        if classes:
            return "::".join(prefix + [part for names in reversed(classes) for part in names])

        if definition is None:
            return None
        declarator = definition.child_by_field_name("declarator")
        while declarator is not None and declarator.type != "function_declarator":
            declarator = declarator.child_by_field_name("declarator")
        if declarator is None:
            return None
        name = declarator.child_by_field_name("declarator")
        if name is None or name.type != "qualified_identifier":
            return None
        owner = self._name_parts(name, source)[:-1]
        if not owner:
            return None
        if source[name.start_byte:name.end_byte].startswith(b"::") or owner[:len(prefix)] == prefix:
            return "::".join(owner)
        return "::".join(prefix + owner)

    def enforce_no_raw_cudamalloc_cudafree(
        self: CudaTSParser, path: Path, approved_containers: Collection[str]
    ) -> dict[str, object]:
        """Restrict direct cudaMalloc*/cudaFree* calls to approved container scopes.

        Parameters
        ----------
        path : Path
            CUDA source file to inspect.
        approved_containers : Collection[str]
            Class or struct names, namespace-qualified when applicable, without
            template arguments (for example, ``ns::Buffer``).

        Returns
        -------
        dict[str, object]
            Self-contained enforcement result.
        """
        enforcement = "enforce_no_raw_cudamalloc_cudafree"
        requirement = "Direct cudaMalloc*/cudaFree* calls belong only in approved container scopes"
        approved = set(approved_containers)
        try:
            source = path.read_bytes()
        except OSError as exc:
            return self._report(
                enforcement, path, requirement, {"cuda_alloc_free_calls": 0},
                [self._finding("READ_ERROR", exc.strerror, None, None)], approved,
            )

        root = self.parser.parse(source).root_node
        findings = self._parse_findings(root, source)
        calls = 0
        stack = [root]
        while stack:
            node = stack.pop()
            if node.type == "call_expression":
                callee = node.child_by_field_name("function")
                if callee is not None:
                    name = source[callee.start_byte:callee.end_byte]
                    if RAW_ALLOC.fullmatch(name):
                        calls += 1
                        scope = self._container_scope(node, source)
                        if scope not in approved:
                            call = name.decode("utf-8", errors="replace").removeprefix("::")
                            finding = self._finding(
                                "RAW_CUDA_CALL",
                                f"raw {call} outside approved container scope", node, source,
                            )
                            finding["api"] = call
                            finding["scope"] = scope
                            findings.append(finding)
            elif node.type == "preproc_arg" and MACRO_ALLOC.search(
                source[node.start_byte:node.end_byte]
            ):
                findings.append(
                    self._finding(
                        "UNINSPECTED_PREPROCESSOR",
                        "cudaMalloc/cudaFree call in preprocessor text is not inspected",
                        node, source,
                    )
                )
            stack.extend(reversed(node.named_children))

        return self._report(
            enforcement, path, requirement, {"cuda_alloc_free_calls": calls}, findings, approved,
        )
