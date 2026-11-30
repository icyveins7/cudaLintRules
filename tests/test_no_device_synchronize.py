from __future__ import annotations

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from cudaLintRules import CudaTSParser

FIXTURES = Path(__file__).parent


class NoDeviceSynchronizeTests(unittest.TestCase):
    """Check direct device-wide synchronization calls in CUDA fixtures."""

    parser: CudaTSParser = CudaTSParser()

    def run_lint(self: NoDeviceSynchronizeTests, fixture: str) -> dict[str, object]:
        """Check a CUDA fixture without producing output.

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
            result = self.parser.enforce_no_device_synchronize(FIXTURES / fixture)
        self.assertEqual(output.getvalue(), "")
        return result

    def test_other_synchronization_passes(self: NoDeviceSynchronizeTests) -> None:
        """Accept stream/event synchronization and call-looking text in comments."""
        result = self.run_lint("no_device_synchronize.cu")
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["checked"], {"device_synchronize_calls": 0})
        self.assertEqual(result["findings"], [])

    def test_direct_global_and_nested_calls_fail(self: NoDeviceSynchronizeTests) -> None:
        """Reject unqualified, global-qualified, and nested device sync calls."""
        result = self.run_lint("invalid_device_synchronize.cu")
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(result["complete"])
        self.assertEqual(result["checked"], {"device_synchronize_calls": 3})
        self.assertEqual(result["finding_count"], 3)
        self.assertEqual(
            [finding["code"] for finding in result["findings"]],
            ["DEVICE_SYNCHRONIZE"] * 3,
        )
        self.assertEqual([finding["line"] for finding in result["findings"]], [2, 3, 4])
        self.assertEqual(result["findings"][0]["api"], "cudaDeviceSynchronize")
        self.assertNotIn("approved_containers", result)

    def test_macro_text_fails_closed(self: NoDeviceSynchronizeTests) -> None:
        """Reject uninspected macro bodies and aliases mentioning device sync."""
        result = self.run_lint("macro_device_synchronize.cu")
        self.assertEqual(result["status"], "FAIL")
        self.assertFalse(result["complete"])
        self.assertEqual(result["checked"], {"device_synchronize_calls": 0})
        self.assertEqual(
            [finding["code"] for finding in result["findings"]],
            ["UNINSPECTED_PREPROCESSOR"] * 2,
        )

    def test_parse_error_and_missing_file_fail(self: NoDeviceSynchronizeTests) -> None:
        """Reject incomplete analysis with structured read and parser errors."""
        invalid = self.run_lint("parse_error.cu")
        self.assertEqual(invalid["status"], "FAIL")
        self.assertFalse(invalid["complete"])
        self.assertEqual(invalid["findings"][0]["code"], "PARSE_ERROR")
        missing = self.run_lint("missing.cu")
        self.assertEqual(missing["status"], "FAIL")
        self.assertFalse(missing["complete"])
        self.assertEqual(missing["findings"][0]["code"], "READ_ERROR")
