from __future__ import annotations

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from cudaLintRules import CudaTSParser

FIXTURES = Path(__file__).parent


class CudaLaunchStreamTests(unittest.TestCase):
    """Check CUDA stream diagnostics against source-file fixtures."""

    parser: CudaTSParser = CudaTSParser()

    def run_lint(self: CudaLaunchStreamTests, fixture: str) -> dict[str, object]:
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
            result = self.parser.enforce_non_default_streams(FIXTURES / fixture)
        self.assertEqual(output.getvalue(), "")
        return result

    def test_explicit_streams_and_nested_commas_pass(self: CudaLaunchStreamTests) -> None:
        """Accept explicit streams with nested launch arguments."""
        result = self.run_lint("valid_launches.cu")
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["checked"], {"kernel_launches": 2})
        self.assertEqual(result["findings"], [])
        self.assertNotIn("approved_containers", result)

    def test_stream_call_returning_zero_passes(self: CudaLaunchStreamTests) -> None:
        """Accept a stream call despite its definition returning zero."""
        result = self.run_lint("stream_call_returns_zero.cu")
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["checked"], {"kernel_launches": 1})

    def test_missing_and_default_streams_fail(self: CudaLaunchStreamTests) -> None:
        """Reject omitted and literal default streams."""
        result = self.run_lint("invalid_streams.cu")
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(result["complete"])
        self.assertEqual(result["checked"], {"kernel_launches": 7})
        self.assertEqual(result["finding_count"], 7)
        self.assertEqual(
            [finding["code"] for finding in result["findings"]].count("LAUNCH_ARGUMENT_COUNT"), 2
        )
        self.assertEqual(
            [finding["code"] for finding in result["findings"]].count("DEFAULT_STREAM"), 5
        )
        self.assertEqual(result["findings"][0]["line"], 3)
        self.assertIn("k<<<1, 2>>>", result["findings"][0]["source_line"])

    def test_uninspected_macro_fails(self: CudaLaunchStreamTests) -> None:
        """Reject a launch hidden in preprocessor text."""
        result = self.run_lint("macro_launch.cu")
        self.assertEqual(result["status"], "FAIL")
        self.assertFalse(result["complete"])
        self.assertEqual(result["checked"], {"kernel_launches": 0})
        self.assertEqual(result["findings"][0]["code"], "UNINSPECTED_PREPROCESSOR")

    def test_parse_errors_fail(self: CudaLaunchStreamTests) -> None:
        """Reject source with CUDA parse errors."""
        result = self.run_lint("parse_error.cu")
        self.assertEqual(result["status"], "FAIL")
        self.assertFalse(result["complete"])
        self.assertEqual(result["findings"][0]["code"], "PARSE_ERROR")
        self.assertEqual(result["findings"][0]["line"], 1)

    def test_missing_file_fails(self: CudaLaunchStreamTests) -> None:
        """Report a missing source file without crashing."""
        result = self.run_lint("missing.cu")
        self.assertEqual(result["status"], "FAIL")
        self.assertFalse(result["complete"])
        self.assertTrue(result["file"].endswith("missing.cu"))
        self.assertEqual(result["findings"][0]["code"], "READ_ERROR")
