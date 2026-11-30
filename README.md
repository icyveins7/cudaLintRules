# CUDA lint rules

Install dependencies and run the parser-only tests with Poetry:

```bash
poetry install
poetry run python -m unittest discover -s tests -p 'test_*.py'
```

Run these commands from this repository's root. The tests import `CudaTSParser`
from `cudaLintRules` and call `enforce_non_default_streams(path)` on the `.cu`
fixtures in `tests/`; there is no CLI or build integration yet. This rule
requires an explicit fourth argument on every
`<<<grid, block, shared_bytes, stream>>>` launch and rejects literal default
streams (`0`, `nullptr`, `NULL`, `cudaStreamLegacy`). It reports parser errors
and launches inside preprocessor text (which Tree-sitter cannot inspect).
It cannot prove a stream variable is non-null or that other CUDA operations
use the same stream.

Some fixtures intentionally contain invalid code. Tests only parse them;
they do not compile or execute CUDA code.
