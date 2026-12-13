#!/usr/bin/env bash
# The demo script as a pass/fail check (demo-app/src/scenario): three sessions through the demo
# app's own loop, store and tools; exits non-zero if any step fails.
#
#   ./demo-test.sh                                    # offline mock, no key
#   ./demo-test.sh --base-url http://127.0.0.1:8090/v1 --model <id>   # a local server
#   ./demo-test.sh --base-url <endpoint>/v1 --model <id> --api-key-env BASETEN_API_KEY
#
# --out <file> sets the JSON report (default demo-app/scenario-report.json). A key is read from
# the named environment variable, or from halo-private/.env when it isn't set.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
env_file="$here/../.env"
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  if [[ "${args[i]}" == "--api-key-env" ]]; then
    var="${args[i + 1]}"
    if [[ -z "${!var:-}" && -f "$env_file" ]]; then
      value="$(grep -E "^${var}=" "$env_file" | head -1 | cut -d= -f2- | sed -e 's/^["'\'']//' -e 's/["'\'']$//')"
      export "$var=$value"
    fi
  fi
done
cd "$here/demo-app"
[[ -d node_modules ]] || npm ci --silent
exec npm run --silent scenario -- "$@"
