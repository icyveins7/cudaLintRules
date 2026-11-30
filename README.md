# CUDA lint rules

Install from a checkout with pip (Poetry is not required to use the package):

```bash
python -m pip install .
```

Call the parser from Python. Each enforcement returns a result dictionary
without printing; callers can display it when needed:

```python
from pathlib import Path
from pprint import pprint

from cudaLintRules import CudaTSParser

result = CudaTSParser().enforce_non_default_streams(Path("kernel.cu"))
pprint(result, sort_dicts=False)
```

Call each `enforce_*` method you want to run; they do not invoke one another.
Results include the rule, file, requirement, `PASS`/`FAIL` status, checked
construct count, and findings with codes, locations, source lines, and reasons.
`complete` is `False` if parsing failed or preprocessor text could not be
inspected; in that case, the findings may be incomplete.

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

## No raw cudaMalloc/cudaFree outside containers

`enforce_no_raw_cudamalloc_cudafree(path, approved_containers)` finds direct
calls named `cudaMalloc*` or `cudaFree*`, including `cudaMallocAsync`,
`cudaFreeAsync`, `cudaMallocPitch` (pitched 2D), and array variants. It rejects
calls outside explicitly approved class/struct methods:

```python
parser = CudaTSParser()
result = parser.enforce_no_raw_cudamalloc_cudafree(
    Path("buffer.cuh"), {"ns::Buffer"}
)
```

Namespaced containers must use qualified names such as `ns::Buffer`; omit
template arguments. Only this enforcement's result contains the
`approved_containers` field (an empty list if none were supplied).
Tree-sitter finds calls by callee name and determines the
surrounding class/struct from the syntax tree, including inline and qualified
out-of-line methods. A class may share a file with unapproved code; only its
own calls are allowed. This does not prove allocations are paired with frees,
or resolve aliased function calls, wrappers, and macro expansions. Parse errors
and call-looking allocation text in macros fail closed.

The `.cu` fixtures in `tests/` include intentionally invalid examples. To run
the parser-only tests from a checkout, install with `python -m pip install -e .`
and run `python -m unittest` from the repository root. They do not compile or
execute CUDA code.
