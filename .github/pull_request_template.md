## What changed in TokenForge?

Describe the failure or limitation and the smallest example that exposes it.

## Evidence

Were prefill and decode timed separately? Include batch sizes, cache state, token counts and the reference output. Label analytical estimates explicitly.

For changes in the relevant path, start with `python -m pytest -q tests/test_measurements.py`. Record the commands actually run, any skips and the remaining untested configurations.
