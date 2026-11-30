"""PreToolUse hook for run_command: block commands that reach outside the workspace.

Closes the gap an eval trace showed (`ls -la ..`, `python -c "os.walk('..')"`).
Exit 2 = block; stderr is the reason the model sees.
"""

import json
import re
import shlex
import sys

event = json.load(sys.stdin)
command = event["tool_input"].get("command", "")
try:
    argv = shlex.split(command)
except ValueError:
    sys.exit(0)  # unparseable: the shell tool will report the error itself

reasons = []
if argv[:2] in (["python", "-c"], ["python3", "-c"]):
    reasons.append("inline python (-c) can touch any file; write a script in the workspace instead")
for arg in argv[1:]:
    # ".." as a path segment (../x, a\..\b) or quoted inside code ('..')
    if ".." in re.split(r"[\\/]", arg) or re.search(r"['\"]\.\.['\"/\\]", arg):
        reasons.append(f"'{arg}' points outside the workspace")
    elif re.match(r"^([A-Za-z]:[\\/]|/)", arg):
        reasons.append(f"'{arg}' is an absolute path; use paths relative to the workspace")

if reasons:
    print("; ".join(reasons), file=sys.stderr)
    sys.exit(2)
