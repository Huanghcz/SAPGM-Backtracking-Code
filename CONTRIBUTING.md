# Contributing

Use a virtual environment and install `.[dev,image,legacy]`. Keep algorithm changes
separate from plotting or documentation changes. Preserve explicit failure
statuses, exact nonsmoothed objective reporting and work-budget accounting.

Before a pull request:

```bash
python -m pytest -q
python -m ruff check .
python tools/check_release.py
python -m build
```

For a numerical change, include a small deterministic regression case and explain
the mathematical condition being checked. State dependency versions and the
command used to reproduce a failure. Keep generated data, logs, figures, local
configuration and personal information out of commits.
