# CUDA lint rules

Install from a checkout with pip (Poetry is not required to use the package):

```bash
python -m pip install .
```

Call the parser from Python; it prints diagnostics and returns `False` if a
check fails:

```python
from pathlib import Path

from cudaLintRules import CudaTSParser

valid = CudaTSParser().enforce_non_default_streams(Path("kernel.cu"))
```

# Enforcements

## No default streams

`enforce_non_default_streams(path)` requires a fourth launch argument for the
stream and rejects obvious default-stream values (`0`, including parenthesized
and suffixed zero literals, `nullptr`, `NULL`, and `cudaStreamLegacy`):

```cuda
kernel<<<grid, block, 0, stream>>>(args);   // accepted
kernel<<<grid, block, 0, stream()>>>(args); // accepted; return value not checked
kernel<<<grid, block>>>(args);              // rejected
```

Tree-sitter's CUDA grammar produces a `kernel_call_syntax` node for each parsed
launch. The check counts its named launch arguments and inspects the fourth
argument's source text; nested commas in expressions such as `dim3(2, 3)` do
not split an argument. It also fails closed on parse errors and on `<<<` found
in `preproc_arg` text, since macro bodies are not inspected as kernel calls.
This is only a syntax check: it does not evaluate expressions or trace values.
In particular, `stream()` passes even if the function returns a null/default
stream. A stream variable may also be null, and the check does not verify
that related CUDA operations use the same stream.

The `.cu` fixtures in `tests/` include intentionally invalid examples. To run
the parser-only tests from a checkout, install with `python -m pip install -e .`
and run `python -m unittest discover -s tests -p 'test_*.py'`. They do not
compile or execute CUDA code.
