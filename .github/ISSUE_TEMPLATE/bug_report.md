---
name: Bug report
about: Report something that doesn't work as documented
title: "[Bug] "
labels: bug
---

## What happened

A clear and concise description of the bug.

## Minimal reproducible example

```python
from pydeax import ...
# ...
```

## Expected vs actual

**Expected:**

**Actual:**

## Environment

- pydeax version (`python -c "import pydeax; print(pydeax.__version__)"`):
- Python version (`python --version`):
- OS:
- LP solver used (default = PuLP+CBC):

## Dataset shape (if relevant)

- n DMUs:
- m inputs:
- s outputs:
- contains negatives? Y/N
- panel data? Y/N

## Verification status

If your bug surfaced via the verification harness:
- which test? (e.g. `tests/test_invariants.py::test_invariant[...]`)
- which dataset / model combination?

## Additional context

Anything else that might help (logs, screenshots, paper reference, etc.)
