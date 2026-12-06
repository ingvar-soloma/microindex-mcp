# MCP Tool Pruning & IDE Config Profiles

Кожен увімкнений MCP-сервер додає JSON-схеми всіх своїх тулзів у `system prompt` **на кожному запиті**. Якщо в сесії підключено 5–10 серверів (browser, GitHub, DB, docs тощо), але ви зараз просто пишете чи рефакторите код, модель щоразу платить за тисячі токенів невикористовуваних схем — і на кожному `cache reset` перекешовує їх за повною ціною input-токенів.

У цій директорії зібрані готові профілі для трьох IDE:
- [`antigravity.json`](antigravity.json) — Antigravity (`~/.gemini/antigravity/mcp_config.json`)
- [`claude-code.json`](claude-code.json) — Claude Code (`.mcp.json` у корені проєкту або `~/.claude.json`)
- [`cursor.json`](cursor.json) — Cursor (`.cursor/mcp.json` у корені проєкту або `~/.cursor/mcp.json`)

---

## Профілі

| Профіль | Сервери | Кількість тулзів | Коли використовувати |
| --- | --- | --- | --- |
| `coding-minimal` | Лише `MicroIndex` (`search_code`, `get_code_chunk`) | **2** | 80–90% щоденної розробки: пошук по коду, фікси, рефакторинг, тести |
| `full-debug` | `MicroIndex` + `chrome-devtools-mcp` + `postgres` + `context7` | **~30+** | Лише під UI-відладку в браузері, SQL/DB-задачі або перевірку зовнішніх доків |

> Замініть `/path/to/microindex-mcp`, `/path/to/your-project` та рядок підключення `postgres` на власні шляхи. Якщо використовуєте централізований `MicroIndex` (з передачею `project_dir`), змінна `INDEXER_DATA_DIR` не обов'язкова.

---

## Скільки токенів це економить

Типовий розмір схеми одного MCP-тулза (назва + опис + параметри) — **~180–250 токенів**:

| Конфігурація | Тулзів у схемі | Overhead схем / запит | Економія vs `full` (на 1 запит) | Економія на 4 269 запитів |
| --- | --- | --- | --- | --- |
| `coding-minimal` (лише MicroIndex) | 2 | **~400 токенів** | базовий мінімум | — |
| `full-debug` (MicroIndex + browser/DB/docs) | ~31 | **~6 500–7 500 токенів** | ~6 100–7 100 токенів | ~26–30M input/cache-read токенів |
| Типовий перевантажений профіль (8–11 серверів: GitHub, Stitch, Genkit, Gopls, Prisma, browser, DB, docs) | ~80–120+ | **~16 000–25 000+ токенів** | **~15 600–24 600+ токенів** | **~66–105M+ токенів** (+ 44 повні ре-кеші без зайвих схем) |

При 44 `cache resets` за цикл роботи кожні зайві 15 000 токенів схем дають **~660 000** зайвих некешованих (повна ціна) input-токенів лише на прогрівах кешу, не рахуючи 4 269 cache-read запитів.

---

## Чекліст: як вимкнути зайві MCP у поточній сесії

### 1. Перед стартом задачі (10 секунд)
- [ ] Визначте тип задачі: якщо не потрібні браузер, БД або зовнішні доки — обирайте `coding-minimal`.
- [ ] Залиште активним лише `MicroIndex` (2 тулзи: `search_code`, `get_code_chunk`).

### 2. Як вимкнути у вашій IDE

**Antigravity** (`~/.gemini/antigravity/mcp_config.json`):
- [ ] Додайте `"disabled": true` для всіх серверів, окрім `MicroIndex` (не треба видаляти їхні налаштування), або підмініть блок `mcpServers` профілем `coding-minimal` з `antigravity.json`.
- [ ] Коли знадобиться UI/DB-дебаг — перемкніть потрібний сервер на `"disabled": false`.

**Claude Code** (`.mcp.json` або `~/.claude.json`):
- [ ] У проєктному `.mcp.json` тримайте лише `coding-minimal`, а `full-debug` винесіть в окремий файл (наприклад, `.mcp.debug.json`) і підключайте лише за потреби: `claude --mcp-config .mcp.debug.json`.
- [ ] У поточній сесії перевірте активні сервери командою `/mcp` та вимкніть зайві.

**Cursor** (`.cursor/mcp.json` або `~/.cursor/mcp.json`):
- [ ] Відкрийте **Cursor Settings → Features → MCP** і вимкніть тумблери біля серверів, які не потрібні в поточній сесії, залишивши лише `microindex`.
- [ ] Або замініть `.cursor/mcp.json` на блок `coding-minimal` з `cursor.json` (Cursor підхоплює зміни без повного перезапуску).

### 3. Після завершення UI / DB / Docs задачі
- [ ] Одразу вимкніть `chrome-devtools-mcp`, `postgres`, `context7` назад у `disabled: true` (або поверніть `coding-minimal`), щоб наступні десятки кодинг-запитів не тягнули їхні схеми.
