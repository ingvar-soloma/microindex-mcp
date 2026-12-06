VENV := .venv
PYTHON := $(VENV)/bin/python
TARGET ?= examples/polyglot-mini
QUERIES ?= benchmarks/queries_polyglot.json
PROVIDER ?= local
MODEL ?=
DATA_DIR ?=
CUDA ?= 0
OUT ?=
COUNT ?= 6
GEN_PROVIDER ?= offline-template
GEN_MODEL ?=
SHARE ?= 0
REPORT ?=
DIRS ?= .

.PHONY: setup index map bench gen-queries bench-repo share check-rules sync-rules test clean

setup:
	@if command -v uv >/dev/null 2>&1; then \
		uv venv --clear $(VENV); \
		if [ "$$(uname -s)" = "Linux" ] && [ "$(CUDA)" = "0" ]; then \
			uv pip install --python $(PYTHON) --index-url https://download.pytorch.org/whl/cpu torch; \
		fi; \
		uv pip install --python $(PYTHON) -e ".[dev]"; \
	else \
		python3 -m venv $(VENV); \
		$(VENV)/bin/pip install --upgrade pip; \
		if [ "$$(uname -s)" = "Linux" ] && [ "$(CUDA)" = "0" ]; then \
			$(VENV)/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch; \
		fi; \
		$(VENV)/bin/pip install -e ".[dev]"; \
	fi
	@echo "Setup complete. Activate with: source $(VENV)/bin/activate"

index:
	$(PYTHON) -u -m src.indexer --project $(TARGET) \
		$(if $(DATA_DIR),--db-dir $(DATA_DIR),) \
		--provider $(PROVIDER) \
		$(if $(MODEL),--model $(MODEL),)

map:
	$(PYTHON) -u -m src.indexer --project $(TARGET) \
		$(if $(DATA_DIR),--db-dir $(DATA_DIR),) \
		--provider $(PROVIDER) \
		$(if $(MODEL),--model $(MODEL),) \
		--generate-map

bench:
	$(PYTHON) -u benchmarks/run_benchmark.py --project $(TARGET) \
		--queries $(QUERIES) \
		--provider $(PROVIDER) \
		$(if $(MODEL),--model $(MODEL),) \
		$(if $(filter 1,$(SHARE)),--share,)

gen-queries:
	$(PYTHON) -u benchmarks/generate_queries.py --project $(TARGET) \
		--count $(COUNT) \
		$(if $(OUT),--out $(OUT),) \
		--provider $(GEN_PROVIDER) \
		$(if $(GEN_MODEL),--model $(GEN_MODEL),)

bench-repo: gen-queries
	@QUERIES_FILE="$(OUT)"; \
	if [ -z "$$QUERIES_FILE" ]; then \
		SLUG=$$($(PYTHON) -c 'import re, sys; from pathlib import Path; print(re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(sys.argv[1]).expanduser().resolve().name))' "$(TARGET)"); \
		QUERIES_FILE="benchmarks/queries_$${SLUG}.json"; \
	fi; \
	$(PYTHON) -u benchmarks/run_benchmark.py --project "$(TARGET)" \
		--queries "$$QUERIES_FILE" \
		--provider "$(PROVIDER)" \
		$(if $(MODEL),--model "$(MODEL)",) \
		$(if $(filter 1,$(SHARE)),--share,)

share:
	@if [ -z "$(REPORT)" ]; then \
		echo "Usage: make share REPORT=benchmarks/reports/<project>/<version>/<report>.json" >&2; \
		exit 1; \
	fi
	$(PYTHON) -u benchmarks/share_card.py "$(REPORT)"

# --- E2E Eval (pass@1 + tokens in isolated git worktrees) ---

E2E_TASKS ?= benchmarks/e2e_tasks.json
E2E_MODES ?= rg,microindex
E2E_REPEATS ?= 2
E2E_AGENT_PROVIDER ?= auto
E2E_AGENT_MODEL ?=
E2E_TASK_IDS ?=
E2E_GIT_REF ?= HEAD
E2E_NO_REPO_MAP ?= 0

.PHONY: e2e-eval

e2e-eval:
	$(PYTHON) -u benchmarks/run_e2e_eval.py \
		--project . \
		--tasks $(E2E_TASKS) \
		--git-ref $(E2E_GIT_REF) \
		--modes $(E2E_MODES) \
		--repeats $(E2E_REPEATS) \
		--agent-provider $(E2E_AGENT_PROVIDER) \
		$(if $(E2E_AGENT_MODEL),--agent-model "$(E2E_AGENT_MODEL)",) \
		$(if $(E2E_TASK_IDS),--task-ids "$(E2E_TASK_IDS)",) \
		$(if $(filter 1,$(E2E_NO_REPO_MAP)),--no-repo-map,) \
		--embed-provider $(PROVIDER) \
		$(if $(MODEL),--embed-model "$(MODEL)",)

# --- Rules & Skills Sync (multi-agent) ---

check-rules:
	$(PYTHON) -u -m tools.sync_rules --global $(DIRS)

sync-rules:
	$(PYTHON) -u -m tools.sync_rules --global --apply $(DIRS)

# --- Antigravity Tools (ag-*) ---

AG_LIMIT ?= $(or $(LIMIT),50)
AG_CHECK_LIMIT ?= $(or $(LIMIT),$(N),1)
AG_HTML ?= ag-audit.html
AG_PROJECT ?=
AG_MODEL ?=
AG_DAYS ?=
AG_BASELINE ?=
AG_COMPARE_BEFORE ?=

.PHONY: ag-audit ag-check-chat ag-handoff

ag-audit:
	$(PYTHON) -u -m tools.ag_analytics --audit \
		--limit $(AG_LIMIT) \
		--full-sizes \
		$(if $(AG_PROJECT),--project "$(AG_PROJECT)",) \
		$(if $(AG_MODEL),--model "$(AG_MODEL)",) \
		$(if $(AG_DAYS),--since-days $(AG_DAYS),) \
		$(if $(AG_BASELINE),--baseline "$(AG_BASELINE)",) \
		$(if $(AG_COMPARE_BEFORE),--compare-before "$(AG_COMPARE_BEFORE)",) \
		--html $(AG_HTML)

ag-check-chat:
	$(PYTHON) -u -m tools.ag_analytics --check-active --limit $(AG_CHECK_LIMIT)

ag-handoff:
	$(PYTHON) -u -m tools.ag_analytics --handoff

test:
	$(VENV)/bin/pytest -v

clean:
	rm -rf .lancedb_data index_state.json \
		examples/polyglot-mini/.lancedb_data examples/polyglot-mini/index_state.json \
		.pytest_cache *.egg-info dist build
	find . -type d -name "__pycache__" -not -path "./$(VENV)/*" -exec rm -rf {} +
