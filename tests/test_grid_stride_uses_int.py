from __future__ import annotations

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from cudaLintRules import CudaTSParser

FIXTURES = Path(__file__).parent


class GridStrideIntTests(unittest.TestCase):
    """Check explicit index types on canonical CUDA grid-stride loops."""

    parser: CudaTSParser = CudaTSParser()

    def run_lint(self: GridStrideIntTests, fixture: str) -> dict[str, object]:
        """Check a fixture without writing to standard output.

        Parameters
        ----------
        fixture : str
            Name of a CUDA file in the test directory.

        Returns
        -------
        dict[str, object]
            Structured enforcement result.
        """
        output = StringIO()
        with redirect_stdout(output):
            result = self.parser.enforce_grid_stride_uses_int(FIXTURES / fixture)
        self.assertEqual(output.getvalue(), "")
        return result

    def test_int_indices_pass_on_all_three_axes(self: GridStrideIntTests) -> None:
        """Accept x/y/z loops with int indices and unrelated unsigned loops."""
        result = self.run_lint("valid_grid_stride_int.cu")
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["checked"], {"grid_stride_loops": 3})
        self.assertEqual(result["findings"], [])

    def test_unsigned_size_t_and_auto_fail(self: GridStrideIntTests) -> None:
        """Reject explicit non-int types on direct grid-stride loop indices."""
        result = self.run_lint("invalid_grid_stride_int.cu")
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(result["complete"])
        self.assertEqual(result["checked"], {"grid_stride_loops": 3})
        self.assertEqual(result["finding_count"], 3)
        self.assertEqual(
            [finding["code"] for finding in result["findings"]],
            ["GRID_STRIDE_INDEX_TYPE"] * 3,
        )
        self.assertEqual([finding["axis"] for finding in result["findings"]], ["x", "y", "x"])
        self.assertEqual(
            [finding["index"] for finding in result["findings"]],
            ["linear", "row", "column"],
        )
        self.assertIn("unsigned int linear", result["findings"][0]["source_line"])

    def test_aliased_start_and_stride_are_not_inferred(self: GridStrideIntTests) -> None:
        """Document that alias resolution is outside this syntax-only pattern."""
        result = self.run_lint("aliased_grid_stride.cu")
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["checked"], {"grid_stride_loops": 0})

    def test_macro_and_parser_errors_fail_closed(self: GridStrideIntTests) -> None:
        """Report uninspected macro text and invalid CUDA syntax."""
        macro = self.run_lint("macro_grid_stride.cu")
        self.assertEqual(macro["status"], "FAIL")
        self.assertFalse(macro["complete"])
        self.assertEqual(macro["finding_count"], 1)
        self.assertEqual(macro["findings"][0]["code"], "UNINSPECTED_PREPROCESSOR")
        invalid = self.run_lint("parse_error.cu")
        self.assertEqual(invalid["status"], "FAIL")
        self.assertFalse(invalid["complete"])
        self.assertEqual(invalid["findings"][0]["code"], "PARSE_ERROR")

    def test_missing_file_fails(self: GridStrideIntTests) -> None:
        """Return a structured error for a missing CUDA source file."""
        result = self.run_lint("missing.cu")
        self.assertEqual(result["status"], "FAIL")
        self.assertFalse(result["complete"])
        self.assertEqual(result["findings"][0]["code"], "READ_ERROR")
