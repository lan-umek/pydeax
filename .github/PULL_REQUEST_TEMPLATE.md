## Summary

Briefly describe what this PR does.

## Type of change

- [ ] Bug fix (non-breaking)
- [ ] New feature (non-breaking)
- [ ] Breaking change (existing API changes)
- [ ] New model (please link the paper)
- [ ] Documentation only
- [ ] Refactor / internal cleanup
- [ ] Verification harness extension

## Checklist

- [ ] Tests pass locally (`pytest`)
- [ ] New code has unit tests
- [ ] Verification harness still green
  (`pytest tests/test_baseline_matrix.py tests/test_invariants.py`)
- [ ] If a new model: added to `verification/model_matrix.py` and an
      invariant if applicable
- [ ] If behaviour changed: regenerated affected baselines and committed
- [ ] CHANGELOG.md updated under "Unreleased"
- [ ] Docstring includes literature reference (for new models)
- [ ] `ruff check` and `ruff format` pass

## Related issues

Closes #...
