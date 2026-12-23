#!/usr/bin/env bash
set -euo pipefail

task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${VIRTUAL_ENV:-}" || ! -x "$VIRTUAL_ENV/bin/python" ]]; then
  printf 'Активируйте проектное .venv перед запуском.\n' >&2
  exit 2
fi

mkdir -p "$task_root/logs"
log_path="$task_root/logs/$(date -u +%Y%m%dT%H%M%SZ).log"
{
  "$VIRTUAL_ENV/bin/python" -m pip install --disable-pip-version-check -r "$task_root/requirements.txt"
  "$VIRTUAL_ENV/bin/python" "$task_root/run.py" "$@"
} 2>&1 | tee -a "$log_path"
