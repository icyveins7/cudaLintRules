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

## [Safety] No default streams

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

## [Safety] No raw cudaMalloc/cudaFree outside containers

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

## [Performance] No device-wide synchronization

`enforce_no_device_synchronize(path)` rejects direct calls to
`cudaDeviceSynchronize()`, including calls nested in an error-checking macro
invocation or qualified as `::cudaDeviceSynchronize()`. It does not reject
`cudaStreamSynchronize()` or `__syncthreads()`:

```cuda
cudaDeviceSynchronize();       // rejected: waits for the entire device
cudaStreamSynchronize(stream); // accepted by this rule
```

This is a performance/concurrency policy, not a memory-safety check: a
device-wide wait can reduce host/device overlap.

Tree-sitter identifies direct call expressions by their callee text. The rule
does not resolve function aliases or wrappers, and it fails closed on parser
errors and references to `cudaDeviceSynchronize` in preprocessor text.

## [Performance] Grid-stride loops use int indices

`enforce_grid_stride_uses_int(path)` requires an explicit `int` index in
canonical CUDA grid-stride `for` loops. For example, the first loop passes
and the second fails:

```cuda
for (int i = blockIdx.x * blockDim.x + threadIdx.x;
     i < count; i += blockDim.x * gridDim.x) { /* ... */ }
for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
     i < count; i += blockDim.x * gridDim.x) { /* ... */ }
```

The rule compares syntax nodes rather than loop variable names. It recognizes
x, y, and z loops with the same-axis thread/block start, a `<` or `<=`
condition, and an increment of `blockDim * gridDim` (either factor order,
using `+=` or `i = i + ...`). `auto`, `size_t`, and other non-`int` types
fail when this pattern is recognized. Indirect forms with precomputed thread
indices or stride variables, and `while` loops, are not recognized. It does
not prove that the iteration range fits in `int` or that the whole kernel
is launch-size independent. Parse errors and grid-stride syntax inside
preprocessor text fail closed.

## [Readability] Kernel variable name prefixes

`enforce_kernel_variable_name_prefixes(path, smem_sources=None)` requires `d_`
on explicit pointer and array parameters of `__global__` functions. Within
those kernels, it requires `s_` on `__shared__` arrays and local pointers
directly initialized from them (including `&s_buf[10]` and pointer offsets).
It also recognizes pointers initialized from a registered wrapper accessor:

```cuda
__global__ void kernel(int *d_out) {
    extern __shared__ int s_buf[];
    int *s_ptr = &s_buf[10];
    SharedMemory<int> smem;
    int *s_work = smem.getPointer();
}
```

`SharedMemory.getPointer` is registered by default. This `SharedMemory` wrapper
comes from NVIDIA CUDA Samples'
[`simpleTemplates/sharedmem.cuh`](https://github.com/NVIDIA/cuda-samples/blob/master/Samples/0_Introduction/simpleTemplates/sharedmem.cuh),
not from nvcc's standard headers. Add other types and their pointer-returning
methods with `smem_sources`, using the base type name rather than a particular
template instantiation:

```python
result = parser.enforce_kernel_variable_name_prefixes(
    Path("kernel.cu"), smem_sources={"MyScratch": "data"}
)
```

The result includes the effective `smem_sources` mapping. This is a naming
convention, not proof that a parameter points to global memory or that an
unregistered method returns shared memory. The rule follows simple local
initializers, not arbitrary assignments, casts, aliases, or macro expansions.
It fails closed on parse errors and `__shared__`/`__global__` in macro text.

The `.cu` fixtures in `tests/` include intentionally invalid examples. To run
the parser-only tests from a checkout, install with `python -m pip install -e .`
and run `python -m unittest` from the repository root. They do not compile or
execute CUDA code.
