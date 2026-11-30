from __future__ import annotations

import unittest
from collections.abc import Mapping
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from cudaLintRules import CudaTSParser

FIXTURES = Path(__file__).parent


class KernelVariablePrefixTests(unittest.TestCase):
    """Check kernel parameter and shared-pointer naming against CUDA fixtures."""

    parser: CudaTSParser = CudaTSParser()

    def run_lint(
        self: KernelVariablePrefixTests, fixture: str,
        smem_sources: Mapping[str, str] | None = None,
    ) -> dict[str, object]:
        """Inspect a fixture without emitting output.

        Parameters
        ----------
        fixture : str
            Name of the CUDA fixture.
        smem_sources : Mapping[str, str] or None
            Additional shared-memory wrapper accessor mappings.

        Returns
        -------
        dict[str, object]
            Structured enforcement result.
        """
        output = StringIO()
        with redirect_stdout(output):
            result = self.parser.enforce_kernel_variable_name_prefixes(
                FIXTURES / fixture, smem_sources
            )
        self.assertEqual(output.getvalue(), "")
        return result

    def test_valid_kernel_and_registered_wrapper(self: KernelVariablePrefixTests) -> None:
        """Accept device parameters and shared pointers with matching prefixes."""
        result = self.run_lint("valid_kernel_prefixes.cu", {"MyScratch": "data"})
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["checked"], {
            "kernel_pointer_parameters": 3, "shared_arrays": 1, "shared_pointers": 4,
        })
        self.assertEqual(result["smem_sources"], {
            "MyScratch": "data", "SharedMemory": "getPointer",
        })

    def test_bad_names_include_direct_aliases_and_wrappers(
        self: KernelVariablePrefixTests,
    ) -> None:
        """Report kernel parameters, shared arrays, and derived pointers."""
        result = self.run_lint("invalid_kernel_prefixes.cu", {"MyScratch": "data"})
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(result["complete"])
        self.assertEqual(result["finding_count"], 7)
        self.assertEqual(
            [finding["code"] for finding in result["findings"]],
            ["DEVICE_POINTER_NAME", "DEVICE_POINTER_NAME", "SHARED_ARRAY_NAME"]
            + ["SHARED_POINTER_NAME"] * 4,
        )
        self.assertIn("T *ptr = &buf[10]", result["findings"][3]["source_line"])

    def test_unknown_wrapper_not_assumed_shared(self: KernelVariablePrefixTests) -> None:
        """Do not infer memory space from an unregistered wrapper accessor."""
        result = self.run_lint("invalid_kernel_prefixes.cu")
        self.assertEqual(result["smem_sources"], {"SharedMemory": "getPointer"})
        self.assertEqual(result["checked"]["shared_pointers"], 3)
        self.assertEqual(result["finding_count"], 6)

    def test_macro_and_parse_errors_fail_closed(self: KernelVariablePrefixTests) -> None:
        """Report uninspected preprocessor text and parser errors."""
        macro = self.run_lint("macro_kernel_prefixes.cu")
        self.assertEqual(macro["status"], "FAIL")
        self.assertFalse(macro["complete"])
        self.assertEqual(macro["findings"][0]["code"], "UNINSPECTED_PREPROCESSOR")
        invalid = self.run_lint("parse_error.cu")
        self.assertEqual(invalid["status"], "FAIL")
        self.assertFalse(invalid["complete"])
        self.assertEqual(invalid["findings"][0]["code"], "PARSE_ERROR")

    def test_missing_file_returns_read_error(self: KernelVariablePrefixTests) -> None:
        """Report an unreadable file as an incomplete result."""
        result = self.run_lint("missing.cu")
        self.assertEqual(result["status"], "FAIL")
        self.assertFalse(result["complete"])
        self.assertEqual(result["findings"][0]["code"], "READ_ERROR")
