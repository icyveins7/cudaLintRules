"""CUDA Tree-sitter parser and lint checks."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import tree_sitter_cuda
from tree_sitter import Language, Node, Parser


DEFAULT_STREAMS = {b"nullptr", b"NULL", b"cudaStreamLegacy"}
ZERO_LITERAL = re.compile(rb"(?:0+|0[xX]0+|0[bB]0+)[uUlL]*")


class CudaTSParser:
    """Apply syntax-based CUDA rules with the Tree-sitter CUDA grammar.

    All checks are exposed as methods prefixed with ``enforce_``.
    """

    def __init__(self: CudaTSParser) -> None:
        """Initialize the CUDA language parser."""
        self.parser = Parser(Language(tree_sitter_cuda.language()))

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

    def enforce_non_default_streams(self: CudaTSParser, path: Path) -> bool:
        """Require explicit non-default-stream syntax on CUDA launches in a file.

        This does not evaluate stream expressions: a call such as ``stream()``
        passes even if it returns a null/default stream.

        Parameters
        ----------
        path : Path
            CUDA source file to inspect.

        Returns
        -------
        bool
            Whether parsing succeeded and no unsupported or invalid launch syntax occurred.
        """
        try:
            source = path.read_bytes()
        except OSError as exc:
            print(f"{path}: {exc.strerror}", file=sys.stderr)
            return False

        root = self.parser.parse(source).root_node
        issues = int(root.has_error)
        if root.has_error:
            print(f"{path}: CUDA parser errors; checks may miss launches", file=sys.stderr)

        launches = 0
        stack = [root]
        while stack:
            node = stack.pop()
            if node.type == "kernel_call_syntax":
                launches += 1
                problem = self._launch_diagnostic(node, source)
            elif node.type == "preproc_arg":
                problem = self._preprocessor_diagnostic(node, source)
            else:
                problem = None
            if problem:
                print(
                    f"{path}:{node.start_point.row + 1}:{node.start_point.column + 1}: {problem}",
                    file=sys.stderr,
                )
                issues += 1
            stack.extend(reversed(node.named_children))

        print(f"{path}: checked {launches} kernel launches")
        return issues == 0
