# Investigation Workspace Protocol

Working conventions inside `/work`. Stock Python (`numpy`, `scipy`, `csv`, `json`, `matplotlib`) is available via `bash`, `read`, `write`, and `edit`.

## Workspace Layout

- `/work/inputs/`: Read-only task inputs, raw instrument files, and historical tables.
- `/work/lab/`: Present on interactive investigation tasks.
  - Submit actions by writing one JSON file per action to `/work/lab/requests/<request_id>.json`.
  - After every tool call, the host lab processes any new request files, enforces the declared budget, writes responses to `/work/lab/responses/<request_id>.json`, and updates `/work/lab/ledger.json`.
  - Reusing an existing `<request_id>` returns the cached response without double-charging.
- `/work/outputs/`: Write all required deliverables here as regular files (no symlinks).

## Output Requirements

- Match exact filenames, JSON keys, and JSON types (`true`/`false` booleans, finite numbers, exact canonical strings) declared in the task prompt.
- Never emit literal `NaN` or `Inf` in JSON or CSV outputs.
- Verify all deliverables programmatically before finishing.
