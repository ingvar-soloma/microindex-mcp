# Antigravity Session & Fleet Audit (`make ag-audit`)

`make ag-audit` runs the Antigravity conversation analytics CLI ([`tools/ag_analytics/cli.py`](../tools/ag_analytics/cli.py)) in fleet-wide `--audit` mode across local Antigravity transcripts (`~/.gemini/antigravity/brain/*/transcript.jsonl` and `transcript_full.jsonl`).

It measures token usage, estimated USD spend, prompt-cache hit rates, MicroIndex adoption, and cost-leak drivers across sessions, printing a terminal summary and generating a self-contained interactive HTML dashboard (`ag-audit.html` by default).

---

## Quickstart

```bash
# Audit the 50 most recent conversations and write ag-audit.html
make ag-audit

# Audit the last 200 sessions for a specific project and open a custom HTML path
make ag-audit AG_LIMIT=200 AG_PROJECT=microindex-mcp AG_HTML=audit.html

# Audit only the last 7 days for a specific model
make ag-audit AG_DAYS=7 AG_MODEL=gemini
```

---

## Makefile Variables

All variables are optional and have defaults defined in [`Makefile`](../Makefile):

| Variable | Default | CLI Flag | Description |
| --- | --- | --- | --- |
| `AG_LIMIT` | `50` *(or `LIMIT`)* | `--limit` | Number of most recent conversations to scan before filtering. |
| `AG_HTML` | `ag-audit.html` | `--html` | Output path for the self-contained interactive HTML dashboard. |
| `AG_PROJECT` | *(empty)* | `--project` | Case-insensitive substring filter on the session project/workspace name. |
| `AG_MODEL` | *(empty)* | `--model` | Case-insensitive substring filter on normalized model names used in the session. |
| `AG_DAYS` | *(empty)* | `--since-days` | Restrict the audit to sessions whose last timestamp is within the last `N` days. |
| `AG_BASELINE` | *(empty)* | `--baseline` | Path to a baseline `chats.audit.json` file to compare against current metrics. |
| `AG_COMPARE_BEFORE` | *(empty)* | `--compare-before` | Date (`YYYY-MM-DD`) to compare the 4 governance rule metrics before vs. on/after that date. |

> **Note:** `make ag-audit` always passes `--full-sizes` to read `transcript_full.jsonl` when available for exact tool-response sizes.

---

## What `make ag-audit` Reports

### Terminal Summary
- **Fleet Overview:** analyzed session count (and skipped legacy sessions without telemetry), total requests, overall cache hit %, and estimated total USD spend.
- **Top Cost Leak Drivers (USD):**
  1. Output tokens cost.
  2. High-context carry (`>80k` tokens, with `>120k` bloat carry broken out).
  3. Cache resets & model switches (split into `idle >=3m`, `model switch`, and `other`).
- **Red-Flag Frequency:** counts of sessions exhibiting anti-patterns across the audited batch.
- **Spend by Model & Project:** per-model and per-project chats, steps, average/peak context, cache hit %, MicroIndex adoption (`MI%`), and estimated USD.
- **Observational A/B (MicroIndex Adoption):** compares high- vs. low-MI adoption cohorts (for sessions with `discovery >= 4`).
- **Top Full-File Read Extensions & Tool Response Bloat:** highlights unindexed extensions read in full and the noisiest tools by estimated response tokens.
- **Top 10 Most Expensive Sessions & Actionable Diagnostics:** lists costliest sessions with flags, plus workflow fixes and indexer opportunities.

### HTML Dashboard (`AG_HTML`)
Generates a standalone HTML report (`ag-audit.html` by default) with fleet KPIs, cost-leak breakdowns, and per-session drill-downs for the top expensive conversations.

---

## Advanced CLI Usage (`tools.ag_analytics`)

For flags not exposed in `Makefile` (such as JSON/CSV export, drill-down count, or opening the HTML report automatically), invoke the module directly:

```bash
.venv/bin/python -u -m tools.ag_analytics --audit \
  --limit 200 \
  --full-sizes \
  --json-out audit.json \
  --csv-out audit.csv \
  --drilldown 12 \
  --html ag-audit.html \
  --open
```

Additional CLI options in `--audit` mode:
- `conv_ids` (positional): audit specific conversation IDs or `transcript.jsonl` paths instead of scanning recent `BRAIN_DIR` sessions.
- `--json-out PATH`: export the batch audit summary as JSON.
- `--csv-out PATH`: export per-session audit rows as CSV.
- `--drilldown N`: number of top expensive sessions to include with detailed drill-down charts in the HTML report (default: `8`).
- `--open`: launch the generated HTML report with `xdg-open`.

---

## Related Antigravity Make Targets

- **`make ag-check-chat`** (`AG_CHECK_LIMIT=1`, or `LIMIT` / `N`): quick health check on the active or up to 10 most recent chats (context size, estimated cost for the next 10 requests, MicroIndex adoption %, and verdict).
- **`make ag-handoff`**: generates a compact deterministic handoff block from the most recent conversation for starting a fresh chat without carrying bloated context.
