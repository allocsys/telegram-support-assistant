# Telegram Support Assistant

Telegram support chatbot for a business. It answers customer questions from
the business's own documents (PDF, Word, Markdown, text) and says "I don't
know" when the answer genuinely isn't there. A customer can look up an order
by its number, or ask for a person: the chat is handed to your staff with the
recent conversation, and the bot relays messages both ways. Admins get stats,
a chat log and a CSV export. Self-hosted, Python.

## Design overview

| Requirement | Where it lives |
|---|---|
| LLM answers from the FAQ / knowledge base, nothing else | `src/corpus.py` loads the documents; `src/answer.py` grounds every reply in the retrieved excerpts and returns `UNKNOWN_REPLY` when they do not contain the answer |
| Add or replace PDF / Word files without code changes | Admins send a `.pdf`, `.docx`, `.md` or `.txt` file to the bot (or drop files into `data/` and run `/reload`); the index rebuilds (`src/docstore.py`) |
| Order status by the number the customer types, under 3 s | `src/orders.py`: JSON / CSV file or your own REST API, 2.5 s timeout, only status, dates, carrier and tracking are shown |
| Live-agent handoff with transcript | `src/handoff.py` + `main.py`: staff chat topic per customer, recent conversation posted first, relay both ways, `/done` and `/endchat` |
| Basic admin log: FAQs, chats, escalations | `/stats`, `/log`, `/log export` (`src/analytics.py`, `src/adminlog.py`); escalation transcripts in `ESCALATION_LOG` |
| Self-hosted Python, setup guide, commented code | This README ("Setup guide"), `deploy/` for a systemd VPS install; modules are small and documented at the top |
| Instant replies | In-memory answer cache + persistent vector index rebuilt only when the documents change |
| Plain text only | All replies are plain text; long replies are split at Telegram's 4096-char limit (`src/sender.py`) |

## What it does

- Loads documents from `DOCS_DIR` (default `data/`), splits them into
  overlapping chunks, and indexes them.
- With an `OPENAI_API_KEY` and Chroma installed, retrieval uses a persistent
  vector index (rebuilt only when the documents change — the fingerprint
  covers document files only, not the logs or the index itself, and
  includes the embedding model); otherwise it uses keyword retrieval,
  which needs no external service. In LLM mode the vector ranking is
  trusted directly (semantic matches have no literal token overlap); in
  extractive mode a keyword floor keeps off-topic chunks out.
- The LLM (gpt-4o-mini by default) answers using ONLY the retrieved excerpts.
  Without a key, or if the LLM call fails, the best chunk is returned
  verbatim — still safe, since it can only repeat the documents. Replies
  are capped at 1000 tokens, and the LLM's reply is checked in code: a
  refusal-like reply counts as a fallback, and a reply sharing no word
  with the excerpts is replaced by the best chunk verbatim.
- **Vector search with Gemini or OpenAI embeddings:** `EMBEDDING_PROVIDER=auto` uses OpenAI embeddings when `OPENAI_API_KEY` is set, otherwise Gemini embeddings when a Gemini key is set, otherwise keyword search. So a Gemini-only deployment also finds documents by meaning, not just shared words.
- **Semantic answer cache:** a paraphrase of an already answered question reuses the stored answer (similarity at least `SEMANTIC_CACHE_THRESHOLD`) with no LLM call, which saves free-tier quota. Cleared when the documents change.
- Answers cite their source file (and PDF page), e.g. `— Source: guide.pdf, p. 3`.
- Matching works for non-English documents too (Persian, Arabic, CJK):
  the tokenizer keeps Unicode letters instead of stripping them.
- Logs every question; unanswered ones go to `data/unanswered.log` so the
  client can see what to add to the documents. A reply that fails to send is
  logged as failed, not answered. Logs rotate monthly
  (`questions-2026-11.log`, ...).
- **Upload documents from Telegram (admin):** send a `.pdf`, `.docx`, `.md` or
  `.txt` file (up to 20 MB) to the bot in a private chat. The bot checks it can
  read text from it (a corrupt file is refused), saves it
  into `DOCS_DIR`, and rebuilds the index. A **scanned (image-only) PDF** is
  read with Gemini OCR instead of being refused: each page image is sent to
  Gemini once, at upload time, and the text is saved as `<name>.ocr.txt`
  (answers still cite `<name>.pdf, p. N`). It needs `GEMINI_API_KEYS`; PDFs
  longer than `OCR_MAX_PAGES` (default 30) are refused, and if any page fails
  nothing is saved, so retry later (the free tier limits requests per minute
  and per day). Only PDFs with no text layer at all are OCR'd, and OCR text
  can contain mistakes on poor scans, so check a few answers. A file with the same name replaces
  the old one. `/docs` lists the documents and `/deldoc name` deletes one (the
  last remaining document can't be deleted). If the index rebuild fails, the
  change is rolled back. Uploads only work in private chats and only for
  `ADMIN_IDS`. On a host with an ephemeral disk (e.g. Render) turn on
  durable storage (see "Keeping data across redeploys"), or uploaded files,
  deletions and logs are lost on the next deploy.
- `/reload` (admin) re-reads the documents and rebuilds the index;
  `/stats` (admin) shows answered/unanswered/failed counts and the most
  common unanswered questions. Admin is closed by default: with no
  `ADMIN_IDS` set, nobody can run them.
- In groups the bot answers when mentioned (@bot), when replied to, and (by
  default) when a message contains a `?`; the @mention is stripped from the
  question before retrieval and logging. `GROUP_MODE` sets the default:
  `mention` (only @mentions and replies), `questions` (the default: those plus
  any message containing a `?`) or `all` (every message). Admins can change it
  at any time from Telegram with `/groupmode mention|questions|all`; the choice
  is saved when durable storage is on and then wins over `GROUP_MODE`
  (`/groupmode reset` goes back to it). Messages not addressed to the bot get
  no reply when the documents have no answer, and no wait or limit notices;
  they are still logged. Telegram only delivers such messages if **privacy
  mode is off** for the bot (@BotFather → `/setprivacy` → Disable; remove and
  re-add the bot to existing groups afterwards). With privacy mode on, the bot
  still works when people write `@bot question`.
- Long replies are split into 4096-character chunks at paragraph/sentence
  boundaries and sent ~0.2 s apart, so a long answer never fails Telegram's
  message limit or trips flood control. If a send fails partway, the user
  is not sent a contradictory fallback on top of the chunks they already got.
- One question per user per 5 s, so one user can't burn the OpenAI key.
- `/start` shows the greeting plus up to 5 questions the documents can
  answer (from their section headings), so new users see what to ask.
- At most 50 questions per user per day, so one user can't burn the
  OpenAI key by spamming.
- Burst protection: at most `LLM_MAX_CONCURRENT` LLM calls run at once; the
  next `LLM_QUEUE_LIMIT` questions wait up to `LLM_QUEUE_WAIT_MS` for a free
  slot, and anything beyond that gets the best document chunk verbatim
  instead of an error. Telegram updates are processed concurrently
  (`CONCURRENT_UPDATES`), so one slow answer never blocks other users.
- Live working signal: "typing..." is refreshed every 4 s while an answer is
  being produced, and a short "Got it — answering shortly." note appears
  (and is removed afterwards) when the question has to wait for a free slot.
- **Follow-up questions:** the bot remembers each (chat, user)'s last
  exchange for 10 minutes, so "and what about refunds?" or "is it free?"
  after a question about booking is answered in that context. Only the
  previous *question* is passed to the model, never the previous answer —
  every reply is still checked against the retrieved excerpts, so nothing
  from the previous answer can leak in as a new claim.
- **Inline mode:** type `@botname <question>` in any chat (no need to add
  the bot) and the matching document chunks come back as articles; tapping
  one sends that chunk verbatim. Inline answers use no LLM call, are not
  logged, and don't count toward the daily cap. An empty query shows the
  documents' own section headings to browse. Turn inline mode on for the
  bot in @BotFather (`/setinline`) so Telegram sends it inline queries.
  Anyone who knows the bot username can search the documents this way, so
  don't put non-public information in them. Inline queries are throttled
  per user (one per 2 seconds) because Telegram sends one per keystroke
  and a vector lookup is a paid embedding call.
- **Guest chat mode** (Bot API 10.0): type `@botname <question>` in any
  private chat, group or supergroup, even one the bot is not a member of, and
  the bot posts its answer there. Unlike inline mode the bot writes the
  answer itself: it comes from the documents only, goes through the same LLM
  limiter, per-user cooldown and daily cap, and is logged like any question.
  Every query gets a reply ("I don't know", a limit notice or a hint). A guest
  answer can take 15-40 s, so the bot first posts a short placeholder
  ("Thinking...") and edits it into the answer (`GUEST_PLACEHOLDER=off` turns
  that off). The answer is one message (cut at 4096 characters), with no typing indicator,
  no follow-up memory and no 👍/👎 buttons, and everyone in that chat can
  read it. Turn it on in @BotFather (Bot Settings, Guest Chat Mode).

## Live-agent handoff

A customer can tap **🙋 Talk to a person** (shown under "I don't know" replies) or send `/human`. The bot then:

1. opens a topic for that customer in the staff chat and posts the recent conversation (up to 30 turns) there;
2. relays the customer's messages to staff and staff replies back, until an agent sends `/done` in the topic or the customer sends `/endchat`;
3. writes the transcript, a reason (`requested`, or `unanswered` when the documents had no answer), the duration and who closed the chat to `ESCALATION_LOG` (the user id is stored as a short hash).

Set it up: create a staff group, add the bot as an admin (turn Topics on for one topic per customer; the bot then needs the Manage Topics right), put the group's chat id in `STAFF_CHAT_ID` (a negative number; get it from @RawDataBot or `getUpdates`). Agents must have access to the bot like any other user, so grant it with `/invite`. With `STAFF_CHAT_ID` empty, handoff is off and the button is not shown. Transcripts are kept in memory only while a chat is active (capped and dropped after 24 h idle); the log keeps what was handed off.

## Order status lookup

A customer who writes an order number ("where is order ORD-1001?") gets its status from your own data. Set `ORDER_SOURCE` to one of:

- a `.json` file: `{"ORD-1001": {"status": "Shipped", "eta": "2026-12-09"}}` (see `demo/orders.json`);
- a `.csv` file with an `order_id` and a `status` column (carrier, tracking, eta, delivered are optional);
- an `https://` URL containing `{id}`, e.g. `https://shop.example/api/orders/{id}`; `ORDER_API_TOKEN` is sent as a Bearer token. The API returns JSON with a `status` (or `order_status` / `state`) field, optionally inside an `order` object, plus any of `eta` / `expected_delivery`, `delivered`, `carrier` / `courier`, `tracking` / `tracking_number`; HTTP 404 means an unknown order. If the shop's API uses other field names, put a thin wrapper in front of it.

Only status, dates, carrier and tracking are ever shown, never names, addresses or phone numbers, even if the data has them. Lookups work in private chats only, are limited per person (3 s apart, `ORDER_DAILY_LIMIT` per day, default 20), and the number is masked in the logs. A slow or failing source answers within `ORDER_TIMEOUT` seconds (default 2.5) with a polite "cannot check right now" and a button to reach a person. With `ORDER_SOURCE` empty, order questions are left to the documents.

## Admin log

- `/stats`: this month's answered / unanswered / failed counts, 👍/👎 votes, the most common unanswered questions and (with handoff on) how many live-agent chats were opened and closed.
- `/log` (or the **📋 Chat log** button in the Admin menu): the latest 10 questions with their status, and the latest 5 live-agent chats with the customer's first message.
- `/log export`: this month's questions and live-agent chats (with full transcripts) as a CSV file you can open in Excel or Sheets.

Logs rotate monthly and hold no Telegram ids. Unanswered questions also go to `data/unanswered.log`: that is the list of gaps to fill in the documents.

## Accuracy test

`tests/accuracy_cases.json` holds 42 customer-style questions about the demo documents: 32 the documents answer (worded differently from the headings) and 10 they do not (the bot must refuse). A question passes when the bot used the right excerpt, or refused an out-of-scope one.

```bash
python -m unittest tests.test_accuracy -v          # keyword path, no key needed: a regression floor (70%)
DOCS_DIR=demo python scripts/accuracy.py           # the real pipeline with your keys; exits 1 below --target (default 90%)
```

Measured here without any API key (keyword search only): 71%. The 90% target is for the LLM + vector path, so run `scripts/accuracy.py` with `OPENAI_API_KEY` or `GEMINI_API_KEYS` set and check the number before promising it to a client. To test the client's own documents, replace the questions and `expect` phrases (a phrase that appears in the right passage) in the JSON file and point `DOCS_DIR` at their folder.

## Setup guide

1. **Create the bot.** In Telegram, talk to @BotFather, send `/newbot`, and keep the token. Find your own numeric user id (for example with @userinfobot): it goes in `ADMIN_IDS`.
2. **Get the code.** `git clone` this repository on the machine that will run it (Python 3.11 or 3.12).
3. **Install.** `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
4. **Configure.** `cp .env.example .env` and fill in at least `BOT_TOKEN` and `ADMIN_IDS`. Add `OPENAI_API_KEY` or `GEMINI_API_KEYS` for LLM answers and meaning-based search; without a key the bot still runs and answers from the best matching passage. Every setting is described in `.env.example` and in "Config" below.
5. **Add your documents.** Put the PDFs / Word files / Markdown into `data/` (or send them to the bot later as an admin). `demo/` holds mock documents: `DOCS_DIR=demo` to try the bot first.
6. **Optional features.** Order lookup: set `ORDER_SOURCE`. Live agents: set `STAFF_CHAT_ID`. See the two sections above.
7. **Check it.** `python -m unittest discover -s tests` and, with a key, `python scripts/accuracy.py`.
8. **Run it.** `python main.py` (`.env` is loaded automatically). For a server, use the systemd unit in `deploy/ai-telegram-faq-bot.service` and `deploy/deploy.sh`.
9. **First use.** Send `/start` to the bot from your admin account. With the access gate on (default), other people need an invite code from `/invite` or the 🔑 Access screen; set `ACCESS_GATE=off` for a fully public bot.
10. **Keep it running.** On a host with an ephemeral disk, turn on durable storage (see "Keeping data across redeploys"). Check `/stats` and `/log` now and then and add documents for the questions it could not answer.

## Commands

| Command | Who | What it does |
|---|---|---|
| `/start` | everyone | Greeting plus up to 5 questions the documents can answer, with the menu buttons |
| `/menu` | everyone | Same as `/start` |
| `/help` | everyone | What the bot does, plus the admin commands |
| `/reload` | admins | Re-read the documents and rebuild the index |
| `/stats` | admins | Answered / unanswered / failed counts plus the most common unanswered questions |
| `/docs` | admins | List the documents the bot answers from, with sizes |
| `/deldoc name` | admins | Delete one document and rebuild the index |
| `/log` | admins | Latest questions and live-agent chats; `/log export` sends this month as a CSV file |
| `/human` | customers | Ask for a person (private chat; needs `STAFF_CHAT_ID`) |
| `/endchat` | customers | Leave the live chat and go back to the bot |
| `/done` | staff | In the staff chat, end the live chat of this topic |
| `/groupmode [mention\|questions\|all\|reset]` | admins | Show or change which group messages the bot answers (saved with durable storage) |
| *(send a file)* | admins | Add or replace a document: `.pdf`, `.docx`, `.md`, `.txt`, private chat only |

Admin commands need your Telegram user id in `ADMIN_IDS`; for everyone else they refuse. Any other text is treated as a question.

## Config (.env)

- `BOT_TOKEN` — from @BotFather (required)
- `OPENAI_API_KEY` — optional; without it the bot answers extractively from
  the documents (best chunk verbatim)
- `OPENAI_MODEL` — default `gpt-4o-mini`
- `GEMINI_API_KEYS` — optional; comma-separated Gemini free-tier keys (one per
  Google project). Tried first, OpenAI is the last fallback. With a Gemini key
  and no OpenAI key, vector search and the semantic cache use Gemini embeddings
- `GEMINI_MODEL` / `GEMINI_FALLBACK_MODELS` — default `gemini-3.5-flash-lite` /
  `gemini-3.1-flash-lite,gemini-3.8-flash,gemini-3.6-flash` (the Lite models have
  the biggest free daily quota, so they go first); a retired model ID is skipped
- `EMBEDDING_PROVIDER` — `auto` (default: OpenAI if its key is set, else Gemini), `openai`, `gemini` or `off` (keyword search only)
- `EMBEDDING_MODEL` — Gemini embedding model, default `gemini-embedding-001`
- `SEMANTIC_CACHE` — `off` disables the semantic answer cache (default on)
- `SEMANTIC_CACHE_THRESHOLD` — minimum similarity for a paraphrase to reuse a cached answer, default `0.9` (0.5-1)
- `ACCESS_GATE` — `off` disables the passphrase / invite-code gate (default on)
- `ADMIN_PASSPHRASE` — fallback passphrase until the owner sets one with `/passphrase` or the Access screen
- `INVITE_HOURS` — how long a single-use invite code works, default `24` (1-720)
- `GUEST_PLACEHOLDER` — `off` disables the "Thinking..." placeholder in guest chat mode
- `OPENAI_MAX_RETRIES` — extra OpenAI attempts on 429/5xx, default `2`
  (the openai SDK backs off exponentially, with jitter)
- `LLM_MAX_CONCURRENT` — LLM calls at once, default `4`
- `LLM_QUEUE_LIMIT` — questions allowed to wait for a slot, default `20` (`0` = no queue)
- `LLM_QUEUE_WAIT_MS` — longest wait for a slot, default `25000`
- `CONCURRENT_UPDATES` — Telegram updates processed at once, default `16`
- `DOCS_DIR` — default `data/`
- `STAFF_CHAT_ID` — chat id of the staff group for live-agent handoff; empty = handoff off
- `ESCALATION_LOG` — default `data/escalations.log`: transcripts of handed-off chats (rotates monthly, user id hashed)
- `ORDER_SOURCE` — a `.json` / `.csv` file or an `https://...{id}` URL for order lookup; empty = off
- `ORDER_API_TOKEN` — sent as a Bearer token to an `ORDER_SOURCE` URL
- `ORDER_TIMEOUT` — seconds to wait for the order source, 0.5-10, default `2.5`
- `ORDER_DAILY_LIMIT` — order checks per person per day, default `20`
- `UNKNOWN_REPLY` — default `I'm not sure — that isn't in the documents I have.`
- `ADMIN_IDS` — comma-separated Telegram user ids of the **owners**: admin commands, document upload and access management. They bypass the gate
- `OCR_MAX_PAGES` — longest scanned PDF to OCR, in pages, default `30`; `0` turns OCR off
- `GROUP_MODE` — group messages the bot answers besides @mentions and replies: `questions` (default: any message with a `?`), `mention` (nothing more) or `all`; DMs always work. Admins can change it live with `/groupmode`
- `MIN_SCORE` — retrieval threshold, default `0.25` (must be > 0 and ≤ 1)
- `TOP_K` — excerpts per question, default `3` (must be ≥ 1)
- `CHUNK_CHARS` — chunk size in characters, default `800` (must be > 0)
- `CHUNK_OVERLAP` — overlap between chunks, default `120` (must be < `CHUNK_CHARS`)
- `CACHE_TTL_SECONDS` — answer cache TTL, default `3600`
- `CACHE_MAX_ENTRIES` — answer cache size, default `200`
- `SHOW_SOURCES` — cite sources in answers, default `true`
- `QUESTIONS_LOG` — default `data/questions.log` (rotates monthly)
- `UNANSWERED_LOG` — default `data/unanswered.log` (rotates monthly)
- `FEEDBACK_LOG` — default `data/feedback.log`: 👍/👎 votes (answer preview only, no user id; rotates monthly)
- `CHROMA_DIR` — persistent vector index, default `data/chroma`
- `BOT_DESCRIPTION` — text above the **Start** button in a new chat ("What can this bot do?"), max 512 chars, `\n` = new line; empty = built-in intro
- `BOT_SHORT_DESCRIPTION` — one-line text on the bot's profile, max 120 chars; empty = built-in line
- `PERSIST`, `DATABASE_URL`, `PERSIST_GITHUB_REPO`, `PERSIST_GITHUB_TOKEN` and related — durable storage, see "Keeping data across redeploys" below

## Access gate and invite codes

The bot is **locked by default**: strangers are ignored until they send the passphrase or an invite code in a private chat (the message is deleted right away). `ADMIN_IDS` people are owners and skip the gate. 5 wrong tries lock a person out for 15 minutes.

- **Passphrase:** owners send `/passphrase` in a private chat, then the new passphrase (8-128 chars, stored only as a salted scrypt hash). `ADMIN_PASSPHRASE` is the fallback. It grants the **user** role.
- **Invite codes (one person each):** owners send `/invite` (user) or `/invite admin` in a private chat. The code (`XXXX-XXXX-XXXX`) is shown once, works **once** and expires after `INVITE_HOURS` (default 24). A **user** code lets the person ask questions; an **admin** code also allows the admin commands and document upload. An admin code upgrades an existing user; a user code never downgrades an admin. Only a sha256 of the code is stored. `/invites` lists unused codes, `/revokeinvite <id>` cancels one.
- **People:** `/grants` lists who got in and their role, `/revoke <id>` removes them (access and admin rights end at once).
- **Buttons:** owners also get a **🔑 Access** button in the main menu (private chat only, never shown to anyone else): new user / admin code, open codes (tap to revoke), people (tap to revoke) and Set passphrase. The commands above keep working.
- **Storage:** the access list lives in Postgres when persistence is on; otherwise it is in memory and resets on restart.
- **Rollback:** `ACCESS_GATE=off` and restart.

## Quick switches (rollback)

Each newer feature has an environment switch, so it can be turned off from the host's settings without a code change:

| Set | Effect |
|---|---|
| `SEMANTIC_CACHE=off` | No semantic answer cache |
| `EMBEDDING_PROVIDER=off` | Keyword search only, no embeddings |
| `GUEST_PLACEHOLDER=off` | Guest chat posts only the final answer |
| `ACCESS_GATE=off` | Everyone can use the bot, no passphrase or code |
| `GEMINI_MODEL` / `GEMINI_FALLBACK_MODELS` | Override the model cascade (leave unset for the tested default) |

## Demo documents

`demo/faq.md` holds 24 mock entries (hours, location, booking, returns, delivery, payments, warranty, privacy, troubleshooting) used by the live demo (`DOCS_DIR=demo`). It is the same content as the FAQ bot's demo (`data/faq.example.md` there), so both demos answer identically (Monday to Friday 9am-6pm, Saturday 10am-2pm). Replace them with the client's documents for a real deployment.

## Inline buttons

- `/start` and `/help` show a menu: **Popular questions** (tap a document heading to get its answer), **How to ask**, and, for admins only, **Reload documents** and **Stats**.
- Every real answer has **👍 Helpful / 👎 Not helpful** buttons. Votes go to `FEEDBACK_LOG` and are counted in `/stats`; the buttons disappear after a vote.
- Taps use the same rate limit and daily cap as typed questions. Admin buttons check `ADMIN_IDS` on every tap.
- "Popular questions" needs `##` headings in the documents; plain PDFs without headings just skip that button.

## Bot menu and intro

On every start the bot sets Telegram's "/" command menu (/start, /menu, /help; admins also see /reload, /stats, /docs, /deldoc and /groupmode) and its intro text.

**Changing the intro:** set `BOT_DESCRIPTION` (and optionally `BOT_SHORT_DESCRIPTION`) in the host's environment settings (on Render: service → Environment) and save. The bot restarts and applies it. Leave empty for the default. Telegram caches the intro: to see the change, delete the chat with the bot and open it again.

## Free hosting (webhook mode)

By default the bot polls Telegram (`BOT_MODE=polling`), which needs an always-on host such as a Render background worker. To run on a host that sleeps when idle, such as a Render **free web service**, set `BOT_MODE=webhook` (`render.free.yaml` does this). Telegram then calls the bot, and the first message after a quiet spell wakes it (about a minute).

- The public URL comes from `WEBHOOK_URL`, or `RENDER_EXTERNAL_URL` on Render. It must be https. The URL path and the secret header Telegram sends are derived from `BOT_TOKEN`; `WEBHOOK_PATH` and `WEBHOOK_SECRET` override them.
- `PORT` is read from the host (default 10000).
- Messages sent while the service slept are kept by Telegram and delivered on wake. Set `WEBHOOK_DROP_PENDING=true` to discard them instead.
- A free web service has a wiped disk on every restart, so keep `DATABASE_URL` set (see below).
- To go back to a worker, deploy `render.yaml` or set `BOT_MODE=polling`. Nothing else changes.

## Keeping data across redeploys

Hosts such as Render workers wipe the disk on every deploy, which would lose
documents uploaded from Telegram, documents deleted from Telegram, and the
logs. Turn on durable storage and the bot mirrors them and restores them at
start-up (the Chroma index is simply rebuilt from the documents). Pick one or
both; with both, writes go to each and reads use the first that has the file:

**Postgres** — set `DATABASE_URL` (for example a Render Postgres internal
URL). That is all: `PERSIST` defaults to `postgres`. The bot creates one
`bot_files` table; `PERSIST_NAMESPACE` (default `telegram-docs-rag-bot`) lets
several bots share one database.

**GitHub repo you own** — create a repository (private is fine), create a
fine-grained token with *Contents: read and write* on that one repository, and
set `PERSIST_GITHUB_REPO=owner/name` and `PERSIST_GITHUB_TOKEN`. Files go to
`bot-data/docs-rag/` on `PERSIST_GITHUB_BRANCH` (default `main`, override the
folder with `PERSIST_GITHUB_PATH`). Every save is a commit, so the client also
gets a history of document changes.

What is stored:

- Every document an admin uploads, and the list of documents an admin deleted
  (so a deleted document that ships with the repo stays deleted after a
  redeploy; uploading a file with that name again clears the deletion).
- The group mode an admin set with `/groupmode`.
- The current month's logs — to Postgres by default, but **not** to GitHub
  unless `PERSIST_LOGS=true`, because they hold users' raw questions and every
  save is a commit. Logs are saved in batches (`PERSIST_FLUSH_SECONDS`, default
  60 s for Postgres, 600 s for GitHub) and once more on shutdown.

If the store is unreachable the bot keeps working from the files it was
deployed with and logs a warning. If a save fails after an upload or deletion,
the admin is told in the reply (the change is live but may be lost on the next
deploy). `PERSIST=off` turns it off even when `DATABASE_URL` is set.

Stored documents are written back over files of the same name at start-up, so
an uploaded `guide.pdf` wins over a `guide.pdf` that ships with the repo.

## Privacy and logs

`data/questions-YYYY-MM.log` and `data/unanswered-YYYY-MM.log` store each
user's question text exactly as typed, with no user id. Users sometimes paste
personal details into a chat, so treat these files as personal data: new log
files are created readable by the bot user only (`0600`), keep them out of
shared backups, and delete old months you no longer need (they are not
cleaned up automatically).

### Delete data (owners only)

Owners (`ADMIN_IDS`) see **🗑 Delete data** in the 🛠 Admin menu (private chat
only; admins who only hold an admin invite do not see it). Each category asks
for a confirmation that is valid for 60 seconds, for one category, and once:

| Button | What it removes |
| --- | --- |
| Uploaded documents | Your uploads and their stored copies. The documents go back to the ones the bot was deployed with (copied at start-up), the index is rebuilt, and the stored document list is cleared. If the index cannot be rebuilt, nothing changes. |
| Question logs | The question, unanswered and feedback logs of every month, on the disk and in durable storage. |
| Saved settings | The group mode set from Telegram (back to `GROUP_MODE`). |
| Access list | The saved passphrase, granted people and invite codes. Owners keep access, and `ADMIN_PASSPHRASE` from the environment still applies. |
| Everything | All of the above. |

The result lists every category on its own line. A category that could not be
removed completely (for example a stored copy that the store refused to
delete) says so instead of reporting success. Deleting documents needs at
least one document to have shipped with the deployment, and the bot keeps a
copy of those in memory (up to 25 MB). Data in backups you made yourself, and
Telegram messages, are not touched.

## Layout

```
main.py            # bot entry, Telegram handling
src/config.py      # env validation
src/corpus.py      # document loading (PDF/DOCX/MD/TXT), chunking, fingerprint
src/docxdoc.py     # dependency-free Word (.docx) reader
src/docstore.py    # admin uploads: validate, save atomically, list, delete
src/persist.py     # durable storage (Postgres / GitHub repo) for documents and logs
src/retrieval.py   # keyword retrieval (Unicode-aware tokenizer)
src/vectorstore.py # optional persistent Chroma index (LangChain)
src/answer.py      # grounded answering (LLM or extractive fallback)
src/rag.py         # FAQBot: load, retrieve, answer, cache
src/cache.py       # in-memory answer cache (thread-safe)
src/limiter.py     # LLM concurrency cap + bounded wait queue
src/working.py     # typing action + "answering shortly" note
src/analytics.py   # question logs + /stats (corrupt lines skipped)
src/adminlog.py    # /log view and CSV export
src/handoff.py     # live-agent handoff: sessions, transcripts, escalation log
src/orders.py      # order status lookup (JSON / CSV / REST adapters)
src/evaluate.py    # accuracy scoring for tests/accuracy_cases.json
scripts/accuracy.py  # run the accuracy set against the real pipeline
src/access.py      # passphrase gate, invite codes, roles
src/access_flow.py # owner 🔑 Access button screen
src/buttons.py     # inline menus and callback data
src/wipe.py        # owner 🗑 Delete data: what each category removes
src/bot_menu.py    # "/" command menu and intro text
src/screens.py     # menu screens
src/embeddings.py  # OpenAI / Gemini embeddings for vector search
src/embedding.py   # Gemini embedding client
src/semantic.py    # semantic answer cache
src/ocr.py         # Gemini OCR for scanned PDFs
src/commands.py    # admin gating, group rules, stats formatting
src/sender.py      # 4096-char message splitting
tests/             # unittest suite (stdlib only, plus handler tests
                 # when python-telegram-bot is installed)
deploy/            # systemd unit + deploy script
data/faq.example.md  # example content — client docs go in data/ (gitignored)
demo/faq.md        # mock demo documents used by the live demo
demo/orders.json   # mock orders for the order lookup demo
```

## Design principles

- **Grounding is the product.** Never let the bot answer from anything but
  the retrieved excerpts. If you change the prompt or the retrieval, keep
  the "answer only from the excerpts, else UNKNOWN_REPLY" rule intact, and
  keep the extractive fallback for when the LLM is unavailable. Keep the
  post-checks in `src/answer.py` too (refusal detection, excerpt-token
  overlap) — the prompt alone is not the guardrail.
- **Order lookups show status only.** Keep `src/orders.py` reading only the status, dates, carrier and tracking fields.
- **Keep the no-LLM path working.** The bot must run with no `OPENAI_API_KEY`
  and without langchain/chromadb installed (keyword retrieval + extractive
  answers). Lazy-import anything heavy inside the function that needs it.
- **Don't weaken the logs.** A failed send is `failed`, not `answered`;
  corrupt log lines are skipped, never fatal.
- **Secrets stay out of git.** Never commit `.env`, client PDFs, or the
  Chroma index (`data/chroma/`, gitignored).

## CI/CD

- **CI** (`.github/workflows/ci.yml`) runs on every push and pull request to `main`: Ruff and ShellCheck, the stdlib-only tests and the full-stack tests on Python 3.11 and 3.12, and an advisory `pip-audit` that never blocks a merge.
- **Deploy** (`deploy.yml`): once CI passes on `main`, runs `deploy/deploy.sh` against the VPS over SSH (pull, venv, tests, restart the systemd unit). It is **off by default**. To turn it on:
  1. In the repo's Settings, create an Environment named `production` (optionally add required reviewers).
  2. Add these secrets: `VPS_HOST`, `VPS_USER`, `VPS_PORT` (optional, default 22), `VPS_SSH_KEY` (a private key dedicated to deploys) and `VPS_HOST_KEY` (the output of `ssh-keyscan -p <port> <host>`).
  3. Add the repository variable `DEPLOY_ENABLED` = `true`.
- The deploy user needs passwordless `sudo` for `systemctl`. The VPS must be able to `git pull` the repo, so if the repo is private, add a read-only deploy key on the VPS first.
- **Dependabot** opens weekly PRs for pip and GitHub Actions updates.

## License

MIT, see [LICENSE](LICENSE).
