#!/usr/bin/env bash
# Run from any directory; preserve spaces in paths and the selected interpreter.
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$repo_dir"
python_bin=${PYTHON:-"$repo_dir/python/.venv/bin/python"}
if [[ ! -x "$python_bin" ]]; then
    echo "Python environment missing: $python_bin" >&2
    echo "Use the annotator's environment, or set PYTHON=/absolute/path/to/python." >&2
    exit 2
fi
exec "$python_bin" -u "$repo_dir/scripts/ink/finetune_leaveouts.py" "$@"
