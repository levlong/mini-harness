---
name: add-tool
description: Steps for adding a new tool to this harness (args model, registration, test)
---
1. Put the tool in the `tools/` module that fits, or a new `tools/<topic>.py`
   with a `register(reg, ...)` function. Read `tools/files.py` as the example.
2. Describe the arguments with a pydantic model. Give every field a
   `description`: it is the only documentation the model sees.
3. Return a string. For failures, raise or return `ERROR: ...` and say what to
   do next; the registry turns exceptions into that form.
4. A new module must be registered in `default_registry()` in `tools/__init__.py`.
5. Add a test in `tests/`: one success and one error case, no network.
6. Run `pytest -q`.
