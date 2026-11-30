"""CUDA Tree-sitter parser and lint checks."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from pathlib import Path

import tree_sitter_cuda
from tree_sitter import Language, Node, Parser


class CudaTSParser:
    """Apply syntax-based CUDA rules with the Tree-sitter CUDA grammar.

    All checks are exposed as methods prefixed with ``enforce_``.
    """

    def __init__(self: CudaTSParser) -> None:
        """Initialize the CUDA language parser."""
        self.parser = Parser(Language(tree_sitter_cuda.language()))

    # ------- Shared diagnostics and results (all enforcements) -------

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
        smem_sources: Mapping[str, str] | None = None,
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
        smem_sources : Mapping[str, str] or None
            Shared-memory wrapper accessors, omitted for other rules.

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
        if smem_sources is not None:
            result["smem_sources"] = dict(sorted(smem_sources.items()))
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

    # ------- Non-default stream enforcement -------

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
        return text in {b"nullptr", b"NULL", b"cudaStreamLegacy"} or (
            node.type == "number_literal"
            and re.fullmatch(rb"(?:0+|0[xX]0+|0[bB]0+)[uUlL]*", text) is not None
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

    # ------- Qualified names (allocation and kernel naming) -------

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

    # ------- Raw cudaMalloc/cudaFree enforcement -------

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
        raw_alloc = re.compile(rb"(?:::)?cuda(?:Malloc|Free)[A-Za-z0-9_]*")
        macro_alloc = re.compile(rb"\bcuda(?:Malloc|Free)[A-Za-z0-9_]*\b")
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
                    if raw_alloc.fullmatch(name):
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
            elif node.type == "preproc_arg" and macro_alloc.search(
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

    # ------- Kernel variable name prefix enforcement -------

    def _declarator_name(self: CudaTSParser, node: Node | None) -> Node | None:
        """Find the identifier inside a pointer, array, or initializer declarator.

        Parameters
        ----------
        node : Node or None
            Declarator to inspect.

        Returns
        -------
        Node or None
            Name node, if the declarator names a variable.
        """
        while node is not None and node.type != "identifier":
            node = node.child_by_field_name("declarator")
        return node

    def _shared_initializer(
        self: CudaTSParser, node: Node | None, source: bytes,
        shared: set[str], wrappers: dict[str, str],
    ) -> bool:
        """Recognize simple expressions yielding a shared-memory pointer.

        Parameters
        ----------
        node : Node or None
            Pointer initializer to inspect.
        source : bytes
            CUDA source containing the initializer.
        shared : set[str]
            Known shared arrays and locally derived pointers.
        wrappers : dict[str, str]
            Local wrapper variable names and their registered accessor names.

        Returns
        -------
        bool
            Whether the expression directly derives from a known shared source.
        """
        if node is None:
            return False
        if node.type == "identifier":
            return source[node.start_byte:node.end_byte].decode("utf-8", "replace") in shared
        if node.type == "parenthesized_expression" and len(node.named_children) == 1:
            return self._shared_initializer(node.named_children[0], source, shared, wrappers)
        if node.type == "pointer_expression":
            operand = node.child_by_field_name("argument")
            if source[node.start_byte:node.start_byte + 1] == b"&" and operand is not None:
                if operand.type == "subscript_expression":
                    operand = operand.child_by_field_name("argument")
                return self._shared_initializer(operand, source, shared, wrappers)
        if node.type == "binary_expression" and any(
            child.type in ("+", "-") for child in node.children
        ):
            return self._shared_initializer(
                node.child_by_field_name("left"), source, shared, wrappers
            ) or self._shared_initializer(
                node.child_by_field_name("right"), source, shared, wrappers
            )
        if node.type == "call_expression":
            function = node.child_by_field_name("function")
            if function is not None and function.type == "field_expression":
                receiver = function.child_by_field_name("argument")
                method = function.child_by_field_name("field")
                if receiver is not None and receiver.type == "identifier" and method is not None:
                    name = source[receiver.start_byte:receiver.end_byte].decode("utf-8", "replace")
                    accessor = source[method.start_byte:method.end_byte].decode("utf-8", "replace")
                    return wrappers.get(name) == accessor
        return False

    def enforce_kernel_variable_name_prefixes(
        self: CudaTSParser, path: Path, smem_sources: Mapping[str, str] | None = None
    ) -> dict[str, object]:
        """Require device `d_` and shared `s_` pointer naming in CUDA kernels.

        Parameters
        ----------
        path : Path
            CUDA source file to inspect.
        smem_sources : Mapping[str, str] or None
            Additional wrapper type names mapped to shared-pointer accessor
            methods. ``SharedMemory.getPointer`` is always recognized.

        Returns
        -------
        dict[str, object]
            Self-contained syntax-only enforcement result.
        """
        enforcement = "enforce_kernel_variable_name_prefixes"
        requirement = (
            "Kernel pointer parameters need d_; shared arrays and pointers derived "
            "from shared storage need s_"
        )
        sources = {**(smem_sources or {}), "SharedMemory": "getPointer"}
        checked = {"kernel_pointer_parameters": 0, "shared_arrays": 0, "shared_pointers": 0}
        try:
            source = path.read_bytes()
        except OSError as exc:
            return self._report(
                enforcement, path, requirement, checked,
                [self._finding("READ_ERROR", exc.strerror, None, None)],
                smem_sources=sources,
            )

        root = self.parser.parse(source).root_node
        findings = self._parse_findings(root, source)
        stack = [root]
        while stack:
            node = stack.pop()
            if node.type == "preproc_arg" and any(
                token in source[node.start_byte:node.end_byte]
                for token in (b"__global__", b"__shared__")
            ):
                findings.append(self._finding(
                    "UNINSPECTED_PREPROCESSOR",
                    "kernel or shared declaration in preprocessor text is not inspected",
                    node, source,
                ))
            if node.type == "function_definition" and any(
                child.type == "__global__" for child in node.children
            ):
                declarator = node.child_by_field_name("declarator")
                while declarator is not None and declarator.type != "function_declarator":
                    declarator = declarator.child_by_field_name("declarator")
                parameters = declarator.child_by_field_name("parameters") if declarator else None
                if parameters is not None:
                    for parameter in parameters.named_children:
                        decl = parameter.child_by_field_name("declarator")
                        if decl is None or decl.type not in ("pointer_declarator", "array_declarator"):
                            continue
                        name = self._declarator_name(decl)
                        if name is None:
                            continue
                        checked["kernel_pointer_parameters"] += 1
                        text = source[name.start_byte:name.end_byte].decode("utf-8", "replace")
                        if not text.startswith("d_"):
                            findings.append(self._finding(
                                "DEVICE_POINTER_NAME", f"kernel pointer parameter {text} needs d_",
                                name, source,
                            ))

                shared: set[str] = set()
                wrappers: dict[str, str] = {}
                body = node.child_by_field_name("body")
                pending = [body] if body is not None else []
                while pending:
                    item = pending.pop()
                    if item.type == "declaration":
                        is_shared = any(
                            child.type == "type_qualifier"
                            and source[child.start_byte:child.end_byte] == b"__shared__"
                            for child in item.named_children
                        )
                        type_node = item.child_by_field_name("type")
                        type_name = "::".join(self._name_parts(type_node, source))
                        for decl in item.named_children:
                            if decl.type not in (
                                "identifier", "array_declarator", "pointer_declarator",
                                "init_declarator",
                            ):
                                continue
                            variable = decl.child_by_field_name("declarator") if decl.type == "init_declarator" else decl
                            name = self._declarator_name(variable)
                            if name is None:
                                continue
                            text = source[name.start_byte:name.end_byte].decode("utf-8", "replace")
                            if is_shared and variable.type == "array_declarator":
                                checked["shared_arrays"] += 1
                                shared.add(text)
                                if not text.startswith("s_"):
                                    findings.append(self._finding(
                                        "SHARED_ARRAY_NAME", f"shared array {text} needs s_",
                                        name, source,
                                    ))
                            elif variable.type == "identifier" and type_name in sources:
                                wrappers[text] = sources[type_name]
                            elif variable.type == "pointer_declarator" and self._shared_initializer(
                                decl.child_by_field_name("value"), source, shared, wrappers
                            ):
                                checked["shared_pointers"] += 1
                                shared.add(text)
                                if not text.startswith("s_"):
                                    findings.append(self._finding(
                                        "SHARED_POINTER_NAME", f"shared pointer {text} needs s_",
                                        name, source,
                                    ))
                    pending.extend(reversed(item.named_children))
            stack.extend(reversed(node.named_children))

        return self._report(
            enforcement, path, requirement, checked, findings, smem_sources=sources,
        )

    # ------- No device-wide synchronization enforcement -------

    def enforce_no_device_synchronize(self: CudaTSParser, path: Path) -> dict[str, object]:
        """Reject direct CUDA device-wide synchronization calls.

        Parameters
        ----------
        path : Path
            CUDA source file to inspect.

        Returns
        -------
        dict[str, object]
            Self-contained syntax-only enforcement result.
        """
        enforcement = "enforce_no_device_synchronize"
        requirement = "Do not call cudaDeviceSynchronize (device-wide synchronization)"
        checked = {"device_synchronize_calls": 0}
        try:
            source = path.read_bytes()
        except OSError as exc:
            return self._report(
                enforcement, path, requirement, checked,
                [self._finding("READ_ERROR", exc.strerror, None, None)],
            )

        root = self.parser.parse(source).root_node
        findings = self._parse_findings(root, source)
        stack = [root]
        while stack:
            node = stack.pop()
            if node.type == "call_expression":
                callee = node.child_by_field_name("function")
                if callee is not None and source[callee.start_byte:callee.end_byte] in (
                    b"cudaDeviceSynchronize", b"::cudaDeviceSynchronize",
                ):
                    checked["device_synchronize_calls"] += 1
                    finding = self._finding(
                        "DEVICE_SYNCHRONIZE",
                        "cudaDeviceSynchronize is not allowed", node, source,
                    )
                    finding["api"] = "cudaDeviceSynchronize"
                    findings.append(finding)
            elif node.type == "preproc_arg" and b"cudaDeviceSynchronize" in source[
                node.start_byte:node.end_byte
            ]:
                findings.append(self._finding(
                    "UNINSPECTED_PREPROCESSOR",
                    "cudaDeviceSynchronize in preprocessor text is not inspected",
                    node, source,
                ))
            stack.extend(reversed(node.named_children))

        return self._report(enforcement, path, requirement, checked, findings)

    # ------- Grid-stride index type enforcement -------

    def _binary_operands(
        self: CudaTSParser, node: Node | None, operator: str
    ) -> tuple[Node, Node] | None:
        """Get the operands of a binary expression with a given operator.

        Parameters
        ----------
        node : Node or None
            Expression to inspect.
        operator : str
            Required binary operator.

        Returns
        -------
        tuple[Node, Node] or None
            Left and right operands, or None if the operator does not match.
        """
        while node is not None and node.type == "parenthesized_expression":
            node = node.named_children[0] if len(node.named_children) == 1 else None
        if node is None or node.type != "binary_expression":
            return None
        if not any(child.type == operator for child in node.children):
            return None
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        return (left, right) if left is not None and right is not None else None

    def _cuda_axis(self: CudaTSParser, node: Node, source: bytes, name: bytes) -> str | None:
        """Read an x, y, or z component of a CUDA launch-dimension builtin.

        Parameters
        ----------
        node : Node
            Field expression to inspect.
        source : bytes
            CUDA source containing the expression.
        name : bytes
            Expected builtin (for example, ``blockDim``).

        Returns
        -------
        str or None
            Axis name when the field matches the builtin.
        """
        while node.type == "parenthesized_expression" and len(node.named_children) == 1:
            node = node.named_children[0]
        if node.type != "field_expression":
            return None
        base = node.child_by_field_name("argument")
        field = node.child_by_field_name("field")
        if base is None or field is None or base.type != "identifier":
            return None
        if source[base.start_byte:base.end_byte] != name:
            return None
        axis = source[field.start_byte:field.end_byte]
        return axis.decode("ascii") if axis in (b"x", b"y", b"z") else None

    def _dimension_product(
        self: CudaTSParser, node: Node | None, source: bytes, first: bytes, second: bytes
    ) -> str | None:
        """Recognize a product of two CUDA dimension fields on the same axis.

        Parameters
        ----------
        node : Node or None
            Product expression to inspect.
        source : bytes
            CUDA source containing the expression.
        first : bytes
            First builtin name.
        second : bytes
            Second builtin name.

        Returns
        -------
        str or None
            Shared axis of the product, independent of factor order.
        """
        parts = self._binary_operands(node, "*")
        if parts is None:
            return None
        left, right = parts
        for a, b in ((left, right), (right, left)):
            axis = self._cuda_axis(a, source, first)
            if axis is not None and axis == self._cuda_axis(b, source, second):
                return axis
        return None

    def _grid_stride_loop(
        self: CudaTSParser, node: Node, source: bytes
    ) -> tuple[Node, Node, str] | None:
        """Identify a canonical grid-stride for-loop and its declared index.

        Parameters
        ----------
        node : Node
            For-statement to inspect.
        source : bytes
            CUDA source containing the loop.

        Returns
        -------
        tuple[Node, Node, str] or None
            Index name, its declared type, and the matching x/y/z axis.
        """
        initializer = node.child_by_field_name("initializer")
        if initializer is None or initializer.type != "declaration":
            return None
        declaration = initializer.child_by_field_name("declarator")
        type_node = initializer.child_by_field_name("type")
        if declaration is None or declaration.type != "init_declarator" or type_node is None:
            return None
        name = declaration.child_by_field_name("declarator")
        if name is None or name.type != "identifier":
            return None
        index = source[name.start_byte:name.end_byte]
        start = self._binary_operands(declaration.child_by_field_name("value"), "+")
        if start is None:
            return None
        axis = None
        for a, b in ((start[0], start[1]), (start[1], start[0])):
            thread_axis = self._cuda_axis(a, source, b"threadIdx")
            block_axis = self._dimension_product(b, source, b"blockIdx", b"blockDim")
            if thread_axis is not None and thread_axis == block_axis:
                axis = thread_axis
                break
        if axis is None:
            return None

        condition = node.child_by_field_name("condition")
        comparison = self._binary_operands(condition, "<") or self._binary_operands(condition, "<=")
        if comparison is None or source[comparison[0].start_byte:comparison[0].end_byte] != index:
            return None
        update = node.child_by_field_name("update")
        if update is None or update.type != "assignment_expression":
            return None
        target = update.child_by_field_name("left")
        if target is None or source[target.start_byte:target.end_byte] != index:
            return None
        stride = update.child_by_field_name("right")
        if any(child.type == "=" for child in update.children):
            addition = self._binary_operands(stride, "+")
            if addition is None or source[addition[0].start_byte:addition[0].end_byte] != index:
                return None
            stride = addition[1]
        elif not any(child.type == "+=" for child in update.children):
            return None
        if self._dimension_product(stride, source, b"blockDim", b"gridDim") != axis:
            return None
        return name, type_node, axis

    def enforce_grid_stride_uses_int(self: CudaTSParser, path: Path) -> dict[str, object]:
        """Require an explicit int index in recognized CUDA grid-stride loops.

        Parameters
        ----------
        path : Path
            CUDA source file to inspect.

        Returns
        -------
        dict[str, object]
            Self-contained syntax-only enforcement result.
        """
        enforcement = "enforce_grid_stride_uses_int"
        requirement = "Canonical grid-stride for-loops must declare their index as int"
        checked = {"grid_stride_loops": 0}
        try:
            source = path.read_bytes()
        except OSError as exc:
            return self._report(
                enforcement, path, requirement, checked,
                [self._finding("READ_ERROR", exc.strerror, None, None)],
            )

        root = self.parser.parse(source).root_node
        findings = self._parse_findings(root, source)
        stack = [root]
        while stack:
            node = stack.pop()
            if node.type == "for_statement":
                loop = self._grid_stride_loop(node, source)
                if loop is not None:
                    name, type_node, axis = loop
                    checked["grid_stride_loops"] += 1
                    declared = source[type_node.start_byte:type_node.end_byte]
                    if declared != b"int":
                        index = source[name.start_byte:name.end_byte].decode("utf-8", "replace")
                        actual = declared.decode("utf-8", "replace")
                        finding = self._finding(
                            "GRID_STRIDE_INDEX_TYPE",
                            f"grid-stride index {index} uses {actual}; require int",
                            type_node, source,
                        )
                        finding["index"] = index
                        finding["axis"] = axis
                        findings.append(finding)
            elif node.type == "preproc_arg":
                text = source[node.start_byte:node.end_byte]
                if (
                    re.search(rb"\bfor\s*\(", text) is not None
                    and b"gridDim" in text
                    and b"blockDim" in text
                ):
                    findings.append(self._finding(
                        "UNINSPECTED_PREPROCESSOR",
                        "grid-stride syntax in preprocessor text is not inspected",
                        node, source,
                    ))
            stack.extend(reversed(node.named_children))

        return self._report(enforcement, path, requirement, checked, findings)
