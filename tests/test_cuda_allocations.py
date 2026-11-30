from __future__ import annotations

import unittest
from collections.abc import Collection
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from cudaLintRules import CudaTSParser

FIXTURES = Path(__file__).parent


class CudaAllocationTests(unittest.TestCase):
    """Check raw CUDA allocation calls against approved container scopes."""

    parser: CudaTSParser = CudaTSParser()

    def run_lint(
        self: CudaAllocationTests, fixture: str, approved: Collection[str]
    ) -> dict[str, object]:
        """Check a fixture without writing to standard output.

        Parameters
        ----------
        fixture : str
            Name of a CUDA fixture in the test directory.
        approved : Collection[str]
            Approved container names, qualified with their namespaces.

        Returns
        -------
        dict[str, object]
            Structured enforcement result.
        """
        output = StringIO()
        with redirect_stdout(output):
            result = self.parser.enforce_no_raw_cudamalloc_cudafree(
                FIXTURES / fixture, approved
            )
        self.assertEqual(output.getvalue(), "")
        return result

    def test_approved_inline_and_out_of_line_allocations(
        self: CudaAllocationTests,
    ) -> None:
        """Accept allocation variants in approved templated container methods."""
        result = self.run_lint("approved_allocations.cu", {"ns::Buffer"})
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["approved_containers"], ["ns::Buffer"])
        self.assertEqual(result["checked"], {"cuda_alloc_free_calls": 7})
        self.assertEqual(result["findings"], [])

    def test_unapproved_scopes_and_friend_functions_fail(
        self: CudaAllocationTests,
    ) -> None:
        """Reject raw calls in unrelated classes, free functions, and friends."""
        result = self.run_lint("unapproved_allocations.cu", {"ns::Buffer"})
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(result["complete"])
        self.assertEqual(result["checked"], {"cuda_alloc_free_calls": 7})
        self.assertEqual(result["finding_count"], 7)
        findings = result["findings"]
        for name in (
            "cudaMallocPitch", "cudaFree", "cudaMalloc", "cudaMallocAsync",
            "cudaFreeArray", "cudaFreeAsync", "cudaMalloc3D",
        ):
            self.assertIn(name, [finding["api"] for finding in findings])
        self.assertEqual({finding["code"] for finding in findings}, {"RAW_CUDA_CALL"})
        self.assertIn("cudaMallocPitch", findings[0]["source_line"])
        self.assertEqual(findings[0]["scope"], "ns::Other")

    def test_out_of_line_method_without_class_declaration(
        self: CudaAllocationTests,
    ) -> None:
        """Accept qualified methods when the class is declared elsewhere."""
        result = self.run_lint("out_of_line_allocation.cu", {"ns::Buffer"})
        self.assertEqual(result["status"], "PASS")

    def test_explicit_approval_is_required(self: CudaAllocationTests) -> None:
        """Reject container methods when their type was not approved."""
        result = self.run_lint("approved_allocations.cu", ())
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["approved_containers"], [])
        self.assertEqual(result["finding_count"], 7)

    def test_macro_allocation_fails_closed(self: CudaAllocationTests) -> None:
        """Reject a raw allocation hidden in preprocessor text."""
        result = self.run_lint("macro_allocation.cu", {"ns::Buffer"})
        self.assertEqual(result["status"], "FAIL")
        self.assertFalse(result["complete"])
        self.assertEqual(
            [finding["code"] for finding in result["findings"]],
            ["UNINSPECTED_PREPROCESSOR"] * 2,
        )

    def test_parse_errors_fail_closed(self: CudaAllocationTests) -> None:
        """Reject source with CUDA parse errors even without allocation calls."""
        result = self.run_lint("parse_error.cu", {"ns::Buffer"})
        self.assertEqual(result["status"], "FAIL")
        self.assertFalse(result["complete"])
        self.assertEqual(result["findings"][0]["code"], "PARSE_ERROR")
