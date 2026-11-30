from __future__ import annotations

import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from cudaLintRules import CudaTSParser

FIXTURES = Path(__file__).parent


class CudaLaunchStreamTests(unittest.TestCase):
    """Check CUDA stream diagnostics against source-file fixtures."""

    parser: CudaTSParser = CudaTSParser()

    def run_lint(self: CudaLaunchStreamTests, fixture: str) -> tuple[bool, str, str]:
        """Check a fixture and capture its diagnostics.

        Parameters
        ----------
        fixture : str
            Name of a CUDA file in the test directory.

        Returns
        -------
        tuple[bool, str, str]
            Success flag, standard output, and standard error.
        """
        output, errors = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            valid = self.parser.enforce_non_default_streams(FIXTURES / fixture)
        return valid, output.getvalue(), errors.getvalue()

    def test_explicit_streams_and_nested_commas_pass(self: CudaLaunchStreamTests) -> None:
        """Accept explicit streams with nested launch arguments."""
        valid, output, errors = self.run_lint("valid_launches.cu")
        self.assertTrue(valid, errors)
        self.assertIn("checked 2 kernel launches", output)

    def test_stream_call_returning_zero_passes(self: CudaLaunchStreamTests) -> None:
        """Accept a stream call despite its definition returning zero."""
        valid, output, errors = self.run_lint("stream_call_returns_zero.cu")
        self.assertTrue(valid, errors)
        self.assertEqual(errors, "")
        self.assertIn("checked 1 kernel launches", output)

    def test_missing_and_default_streams_fail(self: CudaLaunchStreamTests) -> None:
        """Reject omitted and literal default streams."""
        valid, output, errors = self.run_lint("invalid_streams.cu")
        self.assertFalse(valid)
        self.assertEqual(errors.count("expected 4 launch arguments"), 2)
        self.assertEqual(errors.count("explicit default stream"), 5)
        self.assertIn("invalid_streams.cu:3:", errors)
        self.assertIn("checked 7 kernel launches", output)

    def test_uninspected_macro_fails(self: CudaLaunchStreamTests) -> None:
        """Reject a launch hidden in preprocessor text."""
        valid, output, errors = self.run_lint("macro_launch.cu")
        self.assertFalse(valid)
        self.assertIn("launch in preprocessor text is not inspected", errors)
        self.assertIn("checked 0 kernel launches", output)

    def test_parse_errors_fail(self: CudaLaunchStreamTests) -> None:
        """Reject source with CUDA parse errors."""
        valid, _, errors = self.run_lint("parse_error.cu")
        self.assertFalse(valid)
        self.assertIn("CUDA parser errors; checks may miss launches", errors)

    def test_missing_file_fails(self: CudaLaunchStreamTests) -> None:
        """Report a missing source file without crashing."""
        valid, _, errors = self.run_lint("missing.cu")
        self.assertFalse(valid)
        self.assertIn("missing.cu", errors)
