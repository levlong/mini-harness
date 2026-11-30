"""PostToolUse hook for write_file: if a .py file was written, check it compiles.

The file is already written (Post hooks can't undo), so on a syntax error we
tell the model with {"decision": "block", "reason": ...} and it can fix it
right away instead of finding out later from a failing run.
"""

import json
import sys
from pathlib import Path

event = json.load(sys.stdin)
path = event["tool_input"].get("path", "")
if not path.endswith(".py") or event["tool_response"].startswith("ERROR"):
    sys.exit(0)

source = (Path(event["cwd"]) / path).read_text(encoding="utf-8")
try:
    compile(source, path, "exec")
except SyntaxError as e:
    print(json.dumps({"decision": "block", "reason": f"{path} has a syntax error on line {e.lineno}: {e.msg}. Fix it."}))
