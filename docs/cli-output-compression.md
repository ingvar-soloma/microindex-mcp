# CLI Output Compression (`rtk` + `scripts/mi-run` Fallback)

MicroIndex eliminates ~76–99% of **code-discovery** token waste via AST indexing (`search_code` + `get_code_chunk`), but AI coding agents can still burn hundreds of thousands of tokens on **noisy terminal output** from `git`, `pytest`, `npm`, `cargo`, `docker`, and `grep`.

This guide pairs **RTK (Rust Token Killer)** for semantic CLI compression with a zero-dependency fallback wrapper ([`scripts/mi-run`](../scripts/mi-run)) so terminal output stays compact by default while preserving errors and exit codes.

---

## Option A: RTK (Rust Token Killer) — Recommended

[RTK (`rtk-ai/rtk`)](https://github.com/rtk-ai/rtk) is a fast Rust CLI proxy that intercepts noisy developer commands (`git`, `pytest`, `npm`, `cargo`, `docker`, `grep`, etc.), strips progress bars and boilerplate, and returns a compact summary (typically **60–90% fewer tokens**).

> **Crates.io Name Collision Warning:** Do **not** run bare `cargo install rtk` — that installs an unrelated crate (`reachingforthejack/rtk`). Always use the official `rtk-ai/rtk` installer or explicit Git URL below.

### 1. Install `rtk`

```bash
# Linux / macOS (installs to ~/.local/bin)
curl -fsSL https://raw.githubusercontent.com/rtk-ai/rtk/master/install.sh | sh

# Or Homebrew (macOS / Linux)
brew install rtk-ai/tap/rtk

# Or Cargo from the official Git repository
cargo install --git https://github.com/rtk-ai/rtk --branch master rtk
```

Verify installation and check token savings anytime:

```bash
rtk --version
rtk gain       # Token-savings dashboard
rtk discover   # Scan recent sessions for unproxied commands
```

### 2. Claude Code `PreToolUse` Hook (`rtk init -g`)

To transparently compress commands executed by Claude Code without modifying prompts or skills:

```bash
rtk init -g
```

This registers a global `PreToolUse` hook that rewrites supported shell commands through `rtk` automatically. Restart your AI client after running `rtk init -g`.

### 3. Shell Wrappers with `--full` Escape Hatch (All Agents / Terminals)

To make original commands (`git`, `pytest`, `npm`, `cargo`, `docker`, `grep`) compact by default in any shell or agent `run_command` — while keeping **`--full`** (or `MI_FULL=1`) to restore original full output — add this helper to `~/.bashrc` or `~/.zshrc`:

```bash
# Compact CLI output by default (uses rtk if installed, otherwise scripts/mi-run).
# Pass `--full` anywhere in args or set `MI_FULL=1` to bypass compression.
_mi_compact_exec() {
    local cmd="$1"
    shift

    local full="${MI_FULL:-0}"
    local args=()
    for arg in "$@"; do
        if [ "$arg" = "--full" ]; then
            full=1
        else
            args+=("$arg")
        fi
    done

    if [ "$full" = "1" ]; then
        command "$cmd" "${args[@]}"
    elif command -v rtk >/dev/null 2>&1; then
        rtk "$cmd" "${args[@]}"
    elif [ -x "./scripts/mi-run" ]; then
        ./scripts/mi-run "$cmd" "${args[@]}"
    else
        command "$cmd" "${args[@]}"
    fi
}

git()    { _mi_compact_exec git "$@"; }
pytest() { _mi_compact_exec pytest "$@"; }
npm()    { _mi_compact_exec npm "$@"; }
cargo()  { _mi_compact_exec cargo "$@"; }
docker() { _mi_compact_exec docker "$@"; }
grep()   { _mi_compact_exec grep "$@"; }
```

With this setup:
- `git log -n 50` or `pytest` → compact output automatically.
- `git log -n 50 --full` or `pytest --full` → full, uncompressed original output.

---

## Option B: Zero-Dependency Fallback (`scripts/mi-run`)

If `rtk` is not installed (e.g., CI containers, air-gapped environments, or minimal workstations), use [`scripts/mi-run`](../scripts/mi-run). It requires only `bash` and standard POSIX coreutils (`head`, `tail`, `wc`, `mktemp`):

- Captures combined `stdout` + `stderr` and **preserves the exact exit code**.
- If output is **≤ 80 lines**, prints it unchanged.
- If output is **> 80 lines**, prints **`head -n 40`**, an omitted-line counter, and **`tail -n 30`** (keeping both initial context and final error/summary blocks).
- For `pytest` / `python -m pytest`, automatically appends **`-q --tb=short`** (unless already specified).
- Bypass anytime with **`scripts/mi-run --full <cmd>`** or **`MI_FULL=1`**.

### Examples

```bash
# Compact git log (auto-capped if > 80 lines)
scripts/mi-run git log -n 50 --stat

# Compact pytest (auto-adds -q --tb=short and caps > 80 lines)
scripts/mi-run .venv/bin/pytest

# Full uncompressed output when debugging deep failures
scripts/mi-run --full git log -n 50 --stat
MI_FULL=1 scripts/mi-run .venv/bin/pytest -v
```

---

## Verifying Token Reduction

You can measure the token reduction on a noisy `git log` or `pytest` run:

```bash
# Compare raw vs compressed line/byte/token counts on git log
git log -n 50 --stat | wc -c
scripts/mi-run git log -n 50 --stat | wc -c

# Or for pytest (run in your terminal):
scripts/mi-run .venv/bin/pytest
```
