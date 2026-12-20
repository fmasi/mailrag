# MCP server — query your mail from any agent

`mailrag` ships a small [Model Context Protocol](https://modelcontextprotocol.io)
server (`src/mcp_server/`) that exposes the **existing** email-RAG query/read
pipeline over stdio, so an MCP client (Claude Code, Claude Desktop, opencode, or
any MCP-capable agent) can **discover, search, question and read attachments**
from your indexed mail without touching the internals.

It is a single, **multi-collection** server: one running process can serve any
corpus you have indexed. Every query tool takes an optional `collection` argument,
so an agent can list what is available and then target a specific corpus per call.

The server is a thin wrapper — retrieval is the same hybrid (bge-m3 dense + learned
sparse, RRF) searcher used by `./mailrag ask`, answers use the same grounded-answer
path, and attachment text comes straight from the same content-addressed store the
CLI uses. No ranking, fusion, answering, or extraction logic is reimplemented.

## When to use it

- **You want an agent to query your mail.** Point Claude Code / opencode at the
  server and it can search threads, ask grounded questions, and pull attachment
  text as part of a larger task.
- **You do _not_ use it to build or maintain the index.** Ingesting mail, the
  LLM cleaning passes, and the interactive wizard stay on the CLI (they are
  long-running, need `--model` / `--workers`, or have a human-in-the-loop
  calibration gate). See the [capability matrix](#cli--mcp-capability-matrix)
  below — nothing is lost, it just lives on the CLI.

## Tools

All seven tools are registered on one server. Every query tool accepts an optional
`collection`; when omitted it falls back to the server's resolved default (see
[Collection discovery & selection](#collection-discovery--selection)).

> **Attachment names on hits.** Each hit carries `attachment_names` — the real
> documents on that thread, inline decoration excluded — so an agent notices a
> deck or a PDF without having to suspect it first. The key is **absent**, never
> empty, when the attachment store has not been built: an always-empty list
> reads as "this corpus has no attachments" rather than "not populated", and
> that mis-taught a real session into never opening the attachment tools at all.
> Every recipe's `attach` step populates it. After `onboard` or a bare `index`, run
> `./mailrag attachments build` once (see
> [Noise signals](#noise-signals-attachments-build)).

> **Bounded output.** `search_email` returns a **snippet window + metadata** per
> hit, not the full thread body (a single call used to emit ~130 K chars). Pull a
> full thread on demand with `get_thread` (or `search_email(..., full=True)`).
> For exact needle hunts — a number, an ID, an email address, an error string —
> use `grep_email`, a literal/regex scan over the raw corpus that bypasses
> embeddings entirely (mind its [cost model](#cost-model--why-the-scan-is-bounded)).
> `grep_email` does not read inside attachments, and search sees only the text
> `index` extracted from them. For a figure in a spreadsheet or a PDF, go
> `list_attachments` → `get_attachment`.

### `list_collections()`

Discover the indexed corpora on the configured Qdrant instance.

- **Args:** none.
- **Returns:** a list of rows `{name: str, points_count: int | None, is_default: bool}`.
  `points_count` is `None` when Qdrant cannot cheaply report it. `is_default` marks
  the corpus the other tools use when no `collection` is passed. With several
  corpora configured and no `--collection` or `$MAILRAG_COLLECTION`, there is no default (the other
  tools refuse to guess), and no row is flagged.
- **Errors:** a clear `ValueError` (`cannot list collections from Qdrant at <url>: …`)
  if Qdrant is unreachable, rather than a crash.

```jsonc
// list_collections()
[
  { "name": "work-rag",     "points_count": 10432, "is_default": true  },
  { "name": "personal-rag", "points_count":  3110, "is_default": false }
]
```

### `search_email(query, collection=None, top_k=5, mode="hybrid", max_chars=500, full=False, since=None, before=None, offset=0)`

Retrieve the email **threads** most relevant to `query`. No LLM call — cheap raw
material for the agent to reason over itself. **Output is bounded** (issue #84):
each hit is a snippet window centred on the query match plus metadata, never the
full thread body.

**It is a ranked sample, not a complete list.** Retrieval takes the 20 best matching
passages and groups them into threads, ordered by relevance, not by
date. A broad query such as a first name returns a handful of the threads that match,
and asking for more than that sample holds (`top_k` above 5, or `offset`) adds threads from a
wider pool of up to 200 passages, after the first ones. Failing to find a thread is not evidence
it is absent. Put names, dates and subject words in the query, run several narrower
searches, and use `grep_email` for an exact name, number or address (it scans the raw
mail and reports `complete`). The server's `instructions` say this once per session,
even with `MAILRAG_FENCE=off`.

- **Args:**
  - `query` (str, required) — natural-language search query.
  - `collection` (str, optional) — corpus to search; defaults to the resolved default.
  - `top_k` (int, default 5) — maximum threads to return, clamped to **50**.
  - `mode` (str, default `"hybrid"`) — retrieval leg: `hybrid` (dense+sparse RRF),
    `dense` (dense-only), or `sparse` (sparse-only).
  - `max_chars` (int, default 500) — snippet window size per hit. Clamped to a hard
    cap of **4000** so a single call can never emit an unbounded payload.
  - `full` (bool, default `false`) — return the full thread `text` instead of a
    snippet. The opt-in escape hatch when you genuinely need the whole body.
  - `since`, `before` (str, optional) — `YYYY-MM-DD`, UTC; `since` is inclusive and
    `before` exclusive. They filter the passages searched: a thread matches when a
    matching passage is in range, and is returned whole. Text from an attachment
    counts as dated like the email that carried it. Mail with no date never matches. A date-filtered search looks
    at 200 passages before dropping out-of-range attachment text, so in a corpus
    heavy with attachments it can return fewer threads than are in range. The filter runs on the existing `date` field, so nothing is re-indexed.
  - `offset` (int, default 0) — threads to skip. Pass the previous `next_offset`.
- **Returns:** `{results, returned, threads_in_sample, candidate_chunks, offset, next_offset, exhaustive, oldest_date, newest_date, note}`.
  `results` holds up to `top_k` **bounded** rows
  `{thread_id, subject, num_emails, snippet, collection, date, last_date, from, to, message_ids, attachment_names}`.
  With `full=true`, `snippet` is replaced by `text` (the whole thread), and
  `collection` names the corpus that answered.
  `next_offset` is `null` when this sample has nothing further; a next page can still
  turn out empty. `candidate_chunks` is
  the passage pool used (20, or 200 once you ask past the first sample), and
  `exhaustive` is always `false`. `oldest_date` and `newest_date` (`YYYY-MM-DD`) span
  the returned rows only, not the corpus, and are `null` when no row has a readable date.
- **Errors:** `ValueError` on a blank `query`, `top_k < 1`, `max_chars < 1`,
  `offset < 0`, a malformed or empty date range, an unknown `mode`, or an unconfigured corpus.

```jsonc
// search_email("invoice from acme in march", collection="work-rag", top_k=1)
// (shown with MAILRAG_FENCE=off; with the fence on, mail fields are marked)
{ "results": [
    { "thread_id": "t-91af", "subject": "Acme invoice #4021", "num_emails": 4,
      "snippet": "…the March Acme invoice #4021 was $12,480, due 2026-04-15…",
      "date": "2026-03-02T09:14:00+00:00", "from": "billing@acme.com",
      "to": "you@co.com", "message_ids": ["m-01", "m-02"], "attachment_names": [] }
  ],
  "returned": 1, "threads_in_sample": 7, "candidate_chunks": 20,
  "offset": 0, "next_offset": 1, "exhaustive": false,
  "oldest_date": "2026-03-02", "newest_date": "2026-03-02",
  "note": "Ranked sample, not a complete list: a thread missing here may still exist. …" }
```

### `get_thread(thread_id, collection=None, mode="hybrid")`

Fetch the **full text** of one thread by `thread_id` — the full-body companion to
the bounded `search_email` (issue #84). Given an id from a `search_email` hit,
returns that thread's complete attributed text plus metadata.

Resolution is an exact **payload-filter key lookup** on the stored `thread_id`
(`HybridSearcher.thread_by_id`), not a search — so any id `search_email` returns
resolves deterministically. (It used to re-run retrieval with the id as the query
and scan the hits, which resolved only ~25% of ids — fixed in issue #109.) Ids
are normalised before lookup, so `<abc@host>` and `abc@host` both work.

- **Args:**
  - `thread_id` (str, required) — the id from a `search_email` result row.
  - `collection` (str, optional) — corpus to read; defaults to the resolved default.
  - `mode` (str, **ignored**) — accepted for backward compatibility only; was the
    retrieval leg before #109. A key lookup has no ranking to vary, so passing it
    changes nothing.
- **Returns:** `{thread_id, subject, num_emails, text, collection, date, last_date, from, to, message_ids, attachment_names}`.
- **Errors:** `ValueError` on a blank id, an unknown thread, or an unconfigured corpus.

### `grep_email(pattern, collection=None, max_matches=50, regex=False, max_files=None, max_seconds=60)`

Literal / regex search over the **raw email corpus** — no embeddings (issue #82).
Walks the raw `.eml` files, decodes each body (quoted-printable + base64, HTML
stripped to text), and returns matching lines plus message metadata. This is the
escape hatch for exact needle hunts (a number, an ID, an email address, an error
string) where dense/hybrid retrieval is blind to numerals and identifiers.

- **Args:**
  - `pattern` (str, required) — the string to find (literal by default).
  - `collection` (str, optional) — restrict the walk to the files this
    collection's corpus profile selects, so a session scoped to one corpus
    cannot read another. Naming a collection no profile knows is an **error**,
    not a full-corpus scan. When scoping applies the files come from the
    profile's own root and `MAILRAG_EML_ROOT` is not consulted at all.
    The file list and the reported `root` are resolved together from one read of
    that profile, so `root` always names the corpus the files in `matches`
    actually came from. Re-onboarding a collection while the server is running
    rewrites its profile, and the next call picks that up (the resolution is
    cached per profile and invalidated by the profile's mtime).
  - `max_matches` (int, default 50) — maximum matching **messages** to return.
    Clamped to a hard cap of **500**. Set it to `1` for an existence check.
  - `regex` (bool, default `false`) — treat `pattern` as a Python regex.
  - `max_files` (int, optional) — stop after scanning this many messages.
  - `max_seconds` (float, default 60, hard cap 900) — wall-clock budget for the
    scan. Over MCP, `null` means the 60 s default, not "no deadline". Only a
    Python caller of `src/mcp_server/grep.py` can switch the deadline off.
- **Returns:** `{matches, scanned, corpus_files, complete, stop_reason, elapsed_s,
  root, collection, scoped}`. `matches` holds up to `max_matches` rows
  `{subject, from, to, date, message_id, attachment_names, matches, path}`, where
  the inner `matches` is a list of matched-line snippets. `collection` and
  `scoped` echo back the scope that answered, so a caller can see what it got
  rather than what it assumed.
- **Errors:** `ValueError` on a blank `pattern`, an invalid regex, a non-positive
  `max_seconds`, a `collection` no corpus profile names (or whose profile cannot
  be read), or a missing corpus (`MAILRAG_EML_ROOT` unset and `~/rag_eml`
  absent). The missing-corpus error applies only to an **unscoped** walk — a
  scoped one never reads that root.

```jsonc
// grep_email("210,000,000")
{
  "matches": [
    { "subject": "Global Partnership Staff call recap",
      "from": "Dana.Reyes@northwind.example", "to": "team@northwind.example",
      "date": "Wed, 30 Jul 2025 …", "message_id": "<a1b2c3@northwind.example>",
      "attachment_names": ["Q3 MBO targets partner team.xlsx"],
      "matches": ["…20% of the $210 million annual plan…"],
      "path": "/Users/you/rag_eml/Inbox/Acme Corp/… .eml" }
  ],
  "scanned": 1841, "corpus_files": 73219, "complete": false,
  "stop_reason": "max_matches", "elapsed_s": 4.4, "root": "/Users/you/rag_eml",
  "collection": null, "scoped": false
}
```

> **Envelope handling.** These exports prepend an mbox `From ` separator and a
> stray byte-count line before the RFC 2822 headers, and Python's parser stops
> reading headers at the first line that is not `Name: value`. `grep_email`
> strips that preamble via the same loader helper the indexer uses. It did not
> always: for a period every hit came back as `(no subject)` with empty
> sender/date/message-id, and the whole raw file — base64 attachment payloads
> included — was treated as body text.

#### Cost model — why the scan is bounded

There is no index behind `grep_email`: every call decodes raw `.eml` files one at
a time, at roughly **2ms per message**. On a real mailbox (the author's is 73k messages /
11 GB) a full pass is minutes of CPU warm, and considerably worse cold.

The match cap alone does **not** bound that work — it stops the walk early only
when the pattern actually *hits*. So:

| Pattern | Behaviour |
|---------|-----------|
| Matches often | Returns in seconds — stops at `max_matches`. |
| Matches rarely / never | Scans the **entire** corpus. |

Which makes *"does this string appear anywhere?"* the most expensive question you
can ask here — and it is the common one. `regex=true` costs no more per message
than a literal (measured: 1.6 vs 1.8 ms/file); what costs is how rarely the
pattern hits. A loose regex that matches nothing is the worst case, and one such
call previously ran an agent into a 30-minute client timeout with nothing to show
for it.

Hence `max_seconds` (default 60) and `max_files`, and hence the scan report:

> **An empty `matches` means "not in this corpus" only when `complete` is
> `true`.** Otherwise the needle is merely absent from the first `scanned` of
> `corpus_files` messages — a weaker claim, and one worth stating as such rather
> than reporting the needle as missing. Re-run with a larger budget to settle it.

For a pure literal over the raw tree, shell `rg` is far faster than this tool —
its one blind spot is base64/quoted-printable bodies, which is exactly what
`grep_email` decodes.

> **Scope note.** `grep_email` searches the message **subject + decoded body**
> only. It does **not** yet read attachment *bytes* — a spreadsheet cell or PDF
> text buried in an `.xlsx`/`.pdf` will not match, though the attachment's
> filename is reported in `attachment_names`. Use `list_attachments` +
> `get_attachment` to read inside those. Attachment text is indexed for
> `search_email` instead (issue #80).

### `answer_question(query, collection=None, k=3, since=None, before=None)`

`since` and `before` narrow retrieval as they do for `search_email`.

The full RAG answer path: retrieve threads, then ground a single-LLM-call answer
over the top-`k`. Before the LLM call it runs a **healthcheck** on the
configured endpoint + key (issue #83, remembered for 5 minutes once it passes), so a mis-configured LLM fails at init with
a clear, actionable message naming **`RAG_LLM_API_KEY`** — not a raw 401 on every
query. The healthcheck is scoped to this path only: `search_email` and `grep_email`
keep working even when the LLM is down.

- **Args:**
  - `query` (str, required) — the question to answer.
  - `collection` (str, optional) — corpus to answer from; defaults to the resolved default.
  - `k` (int, default 3) — number of retrieved threads to ground the answer on.
- **Returns:** `{answer: str, sources: [{thread_id, subject}]}`.
- **Errors:** `ValueError` on a blank `query`, `k < 1`, or an unconfigured corpus;
  `LLMHealthcheckError` (with a `RAG_LLM_API_KEY` / `RAG_LLM_API_BASE` /
  `RAG_LLM_MODEL` hint) when the LLM endpoint is unreachable or rejects the key.

```jsonc
// answer_question("how much was the March Acme invoice?", collection="work-rag")
{
  "answer": "The March Acme invoice (#4021) was $12,480, due 2026-04-15.",
  "sources": [{ "thread_id": "t-91af", "subject": "Acme invoice #4021" }]
}
```

Use `search_email` when the agent wants to reason over the raw threads itself
(no model call); use `answer_question` when you want mailrag to produce the
grounded natural-language answer for you.

### `list_attachments(thread_id=None, message_id=None, collection=None, include_boilerplate=False)`

List the files attached to a thread or a message (parity with the CLI
`./mailrag attachments list`) — and the way in to their contents.

> **The store is built by a recipe's `attach` step, or once by hand.** The
> wizard and `mailrag run` end every recipe with `attach`, which fills it over
> the profile's mail. `mailrag onboard` and a bare `index` do **not**: they
> extract attachment *text* for retrieval down a different path
> (`src/indexing/attachment_docs.py`), which is why attachment content can be
> fully searchable while `list_attachments` returns nothing for every thread.
> After those, run `./mailrag attachments build --profile
> <corpus.profile.json>` once to populate it. Both attachment tools raise an
> actionable error naming that command when the store is empty, rather than
> answering like a thread that simply has no attachments.
>
> **`sync` keeps it current after that.** Each message sync indexes has its
> attachment bytes written to the collection's store first, in the same stage,
> so new mail is listable as soon as it is searchable. Mail synced before this
> behaviour existed is not backfilled: re-run `attachments build` once to pick
> it up (it is idempotent and skips what the store already holds).
>
> If sync is the first thing to write a store, the store is marked partial.
> Attachments it holds are listed as usual, but a lookup that finds nothing
> raises the same actionable error as an empty store, because for older mail
> "nothing stored" only means nobody ingested it. A full `attachments build`
> (without `--limit`) clears the mark.

> **Search sees attachment contents only partly, and `grep_email` not at all.**
> `index` embeds the text it extracts from attachments, so `search_email` and
> `answer_question` can match inside a document. But that text comes from a cheap
> index-time pass (tesseract for scans), and a hit shows a snippet, not the file.
> `grep_email` reads message bodies only. So when the answer lives in a document
> somebody emailed — an invoice PDF, a spreadsheet of figures, a signed contract,
> a scanned letter — search can find the covering email and still look as though
> the numbers are not there. They are; they are in the file.
> The route is: `search_email` / `grep_email` to find the thread → this tool for
> its `sha256`s → `get_attachment` to read one. A search hit's
> `attachment_names` is the hint that a document exists.

> **Ids are mailrag ids.** A message id is the email's RFC `Message-ID` (such as
> `<abc123@mail.gmail.com>`), and a thread id is the `Message-ID` of the thread's
> first message without the angle brackets. Either spelling is accepted for both.
> Gmail's hex thread and message ids are not mailrag ids. An id the
> collection has never indexed raises an error instead of returning `[]`, so "no
> attachments" and "wrong id, or wrong collection" never look the same. A message
> that is indexed but has no attachments still returns `[]`. If Qdrant can't
> answer the check, the tool returns `[]` rather than claim the id is unknown.

- **Args:**
  - `thread_id` (str, optional) — thread whose attachments to list.
  - `message_id` (str, optional) — message whose attachments to list.
  - **At least one** of `thread_id` / `message_id` is required.
  - `collection` (str, optional) — whose attachment store to read. Stores are
    separate per collection, so when neither this nor the default resolves a
    collection the call is refused rather than guessed.
  - `include_boilerplate` (bool, default `false`) — include the decoration rows
    filtered out by default (see below).
- **Returns:** a row per attachment
  `{sha256, filename, mime, size, thread_id, message_id, inline}`.

> **Decoration is filtered out by default** — signature blocks, legal
> disclaimers rendered as images, newsletter headers and spacer pixels, which
> are 61% of attachment rows on a real corpus. Pass `include_boilerplate=true`
> for the unfiltered list; the store keeps every row, only this tool takes the
> opinion.
>
> The verdict prefers **measured OCR signals** and falls back to a metadata
> heuristic for blobs not yet measured (see
> [Noise signals](#noise-signals-attachments-build)). Signals win because the
> heuristic is a guess about content made from metadata, and it misfires both
> ways — it hid a quarterly reporting-deadline table (small, quoted into 15
> threads because it is a useful reference) while a text-poor "access denied"
> screenshot is content someone pasted deliberately.

- **Errors:** `ValueError` when neither identifier is supplied, when no
  collection resolves, when a lookup finds nothing in an empty or partly built
  store (see the build note above), and when every attachment found is decoration.
  That last one says so and points at `include_boilerplate=true`, so it never
  reads as "no attachments".

```jsonc
// list_attachments(thread_id="t-91af")
[
  { "sha256": "9f2c…", "filename": "invoice-4021.pdf",
    "mime": "application/pdf", "size": 84213,
    "thread_id": "t-91af", "message_id": "m-01", "inline": false }
]
```

### `get_attachment(sha256, ocr=None, collection=None)`

Read the **extracted text** of one attachment — PDF, spreadsheet, doc, scan
(parity with the CLI `./mailrag attachments get --text`). The only way to see
inside an emailed document: it extracts (or serves the cached) text, running OCR
when the file is a scan or an image. Raw bytes are **never** returned over MCP.

- **Args:**
  - `sha256` (str, required) — content hash of the attachment (from `list_attachments`).
  - `ocr` (str, optional) — extraction backend: `llm` | `tesseract`
    (like the CLI `--extractor` flag). Defaults to `$RAG_ATTACH_EXTRACTOR` or `llm`.
  - `collection` (str, optional) — whose attachment store to read. A sha256 from
    another corpus is not found, and the call is refused when no collection resolves.
- **Returns:** `{sha256, filename, mime, size, text, text_status, chars}`, plus
  `chars_per_mb` and `text_coverage` (`rich` | `sparse`) for documents above
  50 KB. Always check `text_status` (`extracted`, `empty`, `binary`, `unsupported`,
  `ocr_unavailable` or `error`): it reports
  when extraction failed, so an empty `text` is **not** evidence that the
  document is blank.

> **`text_coverage: "sparse"` means the substance is probably in the pixels.**
> Extraction can succeed and still return almost nothing — a slide deck whose
> argument is a diagram, a scanned page, a chart. In one real case the decisive
> fact was five partner names arranged round a horseshoe graphic, with no
> sentence anywhere saying "five"; text extraction would have returned the
> surrounding boilerplate and looked like success. When this flag is set, treat
> the text as incomplete and render the pages rather than concluding the
> document does not contain the answer.
>
> Calibrated on a real corpus: ten text-bearing PDFs measured 99,000–225,000
> chars/MB, against 1,869 for that diagram PDF and 66 for a 21 MB deck. The cut
> sits at 10,000, about 10× below the text-bearing PDFs and 5× above the diagram PDF.
- **Errors:** `ValueError` on a blank `sha256`, an unknown attachment, or no
  resolvable collection. An unknown sha256 in an empty or partly built store gets
  the store error instead.

```jsonc
// get_attachment("9f2c…", ocr="tesseract")
{
  "sha256": "9f2c…", "filename": "invoice-4021.pdf", "mime": "application/pdf",
  "size": 84213, "text": "ACME CORP  Invoice #4021 …", "text_status": "extracted"
}
```

## Untrusted content

Everything these tools return from a message (subject, sender, recipients, dates, bodies, snippets, matched lines, attachment names and text, and the `answer` of `answer_question`) was written by whoever sent the mail. The server labels it so an agent can tell it from the server's own words:

```
<<UNTRUSTED-MAIL id=3f9a1c07b2e4 kind=body>>
...text from the message...
<<END-UNTRUSTED-MAIL id=3f9a1c07b2e4>>
```

The `id` is random per call, so a message cannot guess the closing marker. Anything in the text that looks like a fence is removed, and invisible characters (zero-width, bidi overrides, control characters, the Unicode tag block) are stripped. Each result carries an `_untrusted` key naming the fenced fields, the id and the number of characters stripped. Any other string in a result is fenced too, except the server's own fields (`sha256`, `collection`, `root`, `text_status`, `text_coverage`, `stop_reason`, `note`, collection `name`). Ids (`thread_id`, `message_id`, `message_ids`) stay as they are when they are plain printable ASCII under 250 characters, because you pass them back to other tools; a sender-written id with spaces or unusual characters comes back fenced and may not resolve. Counts and scan statistics are numbers and are untouched. Bodies and attachment text are cut at 200,000 characters and answers at 20,000, with a `[truncated: N more characters]` marker. The server's `instructions` tell the client the same thing once per session.

Only the MCP tool layer does this. The CLI and the Python functions return plain text.

This is a label, not a shield. It helps a model keep data apart from instructions and gives tests an invariant to check. It does not stop a persuasive message that never touches the markers, and a weak model may ignore it. If your agent can send mail, run commands or fetch URLs, keep those behind permission prompts in any session that reads mail, and do not auto-approve them. Mailrag does not claim to prevent prompt injection.

**Cost and the benchmark switch.** The markers are a fixed cost per fenced field (about 85 characters), so about 620 characters (~155 tokens) for a search row with one attachment. `grep_email` rows carry only those, under one `_untrusted` key for the result, as `search_email` rows do; `get_thread` adds about 100 characters for its key. On synthetic rows (measured 2026-12-20, `chars/4` as the token estimate): `search_email` k=10 with 300-character snippets +6.3k characters (+95%, ~+1.6k tokens); with full 6k bodies +10%; `get_thread` +3%; `grep_email` with 50 matches +29.2k characters (+160%, ~+7.3k tokens). The fence runs after retrieval, so it cannot change which mail is found or the ranking, and the added time is microseconds. It does add to what the agent reads. For retrieval and speed benchmarks, set `MAILRAG_FENCE=off` on the server to return plain results with no `_untrusted` key and no fence paragraph in the `instructions` (the search guidance stays). It is on unless the value is explicitly `off`, `0`, `false` or `no`, and it is for benchmark runs on synthetic or public mail only: never leave it off in a session that reads real mail.

**The answer prompt.** `answer_question`, `mailrag query` and the demo put each retrieved thread inside the same fence in the prompt sent to the local LLM, with a preface saying the fenced text is data, a reminder after it, and a per-thread budget of 40,000 characters (`MAILRAG_ANSWER_THREAD_CHARS`, `0` for no limit). Markdown and HTML images are removed from the model's answer, because an image URL is how a rendered reply leaks data. `MAILRAG_FENCE=off` restores the original plain prompt and leaves the answer alone. The effect on answer quality, and on prompt size and latency (the preface and reminder add roughly 120 words per call, plus the markers), has not been measured: no answer-quality eval exists in the repo yet, so build one and run it with the switch on and off before quoting a number.

Not covered yet: paging for oversized bodies (issue #249, a later step) and the pass-2, summary and rubric prompts used at index time.

## Collection discovery & selection

The server is multi-collection. The typical agent flow is:

1. Call **`list_collections()`** to see what is indexed and which is the default.
2. Pass the chosen `name` as the **`collection`** argument to `search_email` /
   `answer_question` (and, if you like, `list_attachments`).

When a tool is called **without** a `collection`, the corpus is resolved in this
precedence order:

1. the **`collection`** argument (when given);
2. the server's **`--collection`** flag, held per server, never copied into the environment;
3. the **`$MAILRAG_COLLECTION`** environment variable;
4. the **single corpus** configured on this machine, when there is exactly one;
5. the **latest onboarding manifest** (`latest_manifest_collection`), only when no
   corpus profile is recorded at all.

`grep_email` follows the same order, so a server started with `--collection` greps only that corpus unless the call names another. With several corpora and no default it refuses, like the other tools.

With several corpora configured and none of the first three set, the tool
refuses and names the options: answering from the wrong corpus would mix them
silently. If nothing resolves, it returns a clear error
(`no email collection configured: set MAILRAG_COLLECTION or run 'mailrag onboard' first`)
rather than crashing. The same resolution drives the `is_default` flag returned by
`list_collections`.

## Configuration

Config mirrors `./mailrag ask` and is resolved from flags/environment:

| Setting | Resolution (highest precedence first) | Notes |
|---------|---------------------------------------|-------|
| Collection | `collection` arg → `--collection` → `$MAILRAG_COLLECTION` → the single configured corpus → latest onboarding manifest | Per-call `collection` overrides the server default. `grep_email` follows the same order. |
| Qdrant URL | `--qdrant-url` (CLI) → `$MAILRAG_QDRANT_URL` → `$QDRANT_URL` → `http://localhost:6333` | `MAILRAG_QDRANT_URL` lets a host server target `localhost` without inheriting a container-oriented `QDRANT_URL` from `.env` (the [issue #29](https://github.com/fmasi/mailrag/issues/29) gotcha). |
| Attachment store | `$RAG_ATTACH_STORE` → `~/.mailrag/attachments`, **plus the collection name as a subdirectory** | One store per collection, physically separate. See [Attachment store isolation](#attachment-store-isolation). |
| Embedder idle release | `$MAILRAG_MCP_EMBEDDER_IDLE_S` (default `600`, `0` = never) | One bge-m3 per server process, shared by every collection and mode, loaded on the first search and dropped after this many idle seconds (the next search reloads it, a few seconds). `get_thread` and the other lookups never load it. Measured 2026-12-12: 170 MB before the first search, ~2.1 GB with the model loaded, ~0.8 GB after release. |
| Embedder in a worker process | `$MAILRAG_MCP_EMBED_WORKER` (`1` = on, default off) | Runs bge-m3 in a child process (`src/mcp_shared/embed_worker.py`) that exits when the embedder goes idle, so idle release should return all of its memory, including the torch and Metal state that dropping the model inside the server cannot (expected, not yet measured; the single-process residual was 780 MB against 170 MB before the first search, claim A13). The server process then never imports torch. A cold search also pays the worker's start-up. A worker that dies or hangs is replaced on the next call. |
| Concurrency slots | `$MAILRAG_MCP_MAX_GREP` (2), `$MAILRAG_MCP_MAX_LLM` (1), `$MAILRAG_MCP_MAX_OCR` (2) | How many `grep_email`, `answer_question` and `get_attachment` calls may run at once in one server process. Matters when sessions share a daemon: two scans share the GIL, and a local LM Studio serves one request at a time. Raise `MAX_LLM` for a remote endpoint that serves in parallel. A scan's deadline starts when it gets a slot. A call that cannot get a slot within `$MAILRAG_MCP_SLOT_WAIT_S` seconds (default 60) fails with a `busy` error instead of queueing, so a burst of slow calls cannot starve the cheap tools; `duration_s` in the usage log includes that wait. `get_attachment` takes an OCR slot only on a cache miss (and an LLM slot too when the extractor is `llm`), so cached reads never queue. |
| Answer LLM endpoint | `$RAG_LLM_API_BASE` (alias `$RAG_LLM_BASE_URL`) → `http://localhost:1234/v1` | Used only by `answer_question`. See [`BACKENDS.md`](BACKENDS.md). |
| Answer LLM key | `$RAG_LLM_API_KEY` → `lm-studio` placeholder | **Set this in the MCP server config if your endpoint enforces auth** — the `lm-studio` placeholder is for auth-less local servers and is rejected with a 401 otherwise (issue #83). The startup healthcheck names it on failure. |
| Answer LLM model | `$RAG_LLM_MODEL` | Required for `answer_question`; the healthcheck names it when unset. |
| Raw corpus (grep) | `$MAILRAG_EML_ROOT` → `~/rag_eml` | The directory of raw `.eml` files `grep_email` scans. Must be the corpus you onboarded. |
| Usage log | `$MAILRAG_MCP_USAGE_LOG` → `~/.mailrag/mcp_usage.jsonl` | One JSON line per tool call. Set to `off` (or `""`/`0`/`none`) to disable. See [Usage logging](#usage-logging). |
| Usage log arguments | `$MAILRAG_MCP_USAGE_ARGS` → `values` | `values` logs truncated argument values; `names` logs only names and types. |
| Attachment OCR backend | `ocr` arg → `$RAG_ATTACH_EXTRACTOR` → `llm` | `$RAG_ATTACH_MAX_PAGES` bounds how many PDF pages OCR renders. |

> **`answer_question` healthcheck.** An `answer_question` call verifies the LLM
> endpoint + key are reachable and authorized (a success is remembered for 5
> minutes per endpoint and model, a failure never is), and raises a
> clear `LLMHealthcheckError` (naming `RAG_LLM_API_KEY` / `RAG_LLM_API_BASE` /
> `RAG_LLM_MODEL`) if not — instead of leaking an opaque provider 401. The
> non-LLM tools (`search_email`, `grep_email`, `list_collections`,
> `list_attachments`, `get_attachment`) do **not** depend on the LLM and keep
> working when it is down.


## Shared server (opt-in)

Every Claude session normally starts its own `mailrag mcp`, each able to hold its own copy of the bge-m3 model. With `MAILRAG_MCP_SHARED=1` in the server's environment, `./mailrag mcp` starts a small stdlib-only forwarder instead (an estimated 10 MB, no model, not yet measured). It attaches to one shared daemon per configuration and starts it if none is running. `.mcp.json` needs only that one variable added.

- **Transport.** A Unix socket under `~/.mailrag/run/` (directory `0700`, socket `0600`), so the file permissions are the authentication. There is no network port. One connection is one MCP session, framed like stdio.
- **Which daemon.** The socket name is a fingerprint of the checkout, the interpreter, the source files, `.env` and every `MAILRAG_*`, `RAG_*`, `QDRANT_*`, `HF_*`, `TRANSFORMERS_*`, `PYTORCH_*`, `TOKENIZERS_*`, `NVIDIA_*` and `OPENAI_*` setting. Sessions that differ in any of them get different daemons, so one session's LLM endpoint, Qdrant or corpus root is never used for another's mail. A code change gives a new daemon and the old one drains and exits.
- **Per session.** Only the default collection (`--collection`) differs between sessions on one daemon. It travels in the handshake and is held per connection.
- **Lifecycle.** The daemon starts on demand, holds a lock for its whole life (a crash frees it, so there is no pid file to go stale), and exits after `MAILRAG_MCP_DAEMON_IDLE_S` seconds (default 300) with no session. Its log is `~/.mailrag/run/mcp-<fingerprint>.log`: names and counts only.
- **Fallback.** If the daemon cannot be reached or refuses the handshake before it acknowledges, the forwarder runs the ordinary in-process server, so a session still works. `MAILRAG_MCP_SHARED=0` (the default) never uses the daemon.
- **Failure.** If the daemon dies mid-session, every attached session sees the connection close, and each session's MCP client has to reconnect (`/mcp` in Claude Code), which starts a fresh daemon. That is the cost of sharing; the in-process server only ever failed one session.
- **Environment.** The daemon fixes its own `PATH` (adding the Homebrew directories, so `tesseract` is found) and `TMPDIR` (`~/.mailrag/run/tmp`) instead of inheriting the first session's. It loads the project `.env` only, never a parent directory's. Relative paths in settings resolve against the repo root. `MAILRAG_RUN_DIR` moves the run directory (keep it short: Unix socket paths are limited to about 100 bytes).
- **Usage log.** Sessions append to one `mcp_usage.jsonl`. Each record is one short line written with a single append, which POSIX keeps whole across processes, so records do not interleave.
- **Not yet.** Unless `MAILRAG_MCP_EMBED_WORKER=1` is set, the embedder is loaded inside the daemon, so its residual memory (about 0.6 GB in the single-process measurement) stays until the daemon exits. A long `grep_email` scan still shares the GIL with the other scans (at most two run at once, see the concurrency slots). Both are tracked in the shared-server plan.

## Noise signals (`attachments build`)

`./mailrag attachments build` measures each blob after ingesting it and records
the signals used to judge decoration. Roughly 4 minutes for a 45k-row corpus,
because measurement is keyed by **content hash** — the one 6.5 KB logo carried by
2,273 messages is a single blob — and bounded to the cheap tier.

```bash
./mailrag attachments build --profile ~/corpus.profile.json
# attachments: {'emails': 31969, 'attachments': 47956, 'skipped': 0}
# classified:  {'measured': 2570, 'skipped': 0, 'failed': 0}

./mailrag attachments build --profile … --no-classify        # skip it
./mailrag attachments build --profile … --classify-max-size 50000
```

**Why bulk, when extraction is otherwise lazy.** `get_attachment` runs OCR on
first fetch and caches it, which is right for real documents — a large PDF takes
minutes. But filtering happens when attachments are *listed*, while extraction
happens when one is *fetched*, so the blobs nobody has fetched are exactly the
ones polluting listings; lazy measurement never reaches them. The saving grace is
that decoration is small: ~0.09s per blob with tesseract. So the cheap tier is
measured in bulk and the expensive tier stays lazy.

**Engine choice.** The pass defaults to `tesseract`, not the global `llm`
default — it exists to answer "does this image contain words", and measured on
the same images the LLM path is 16–20× slower (8.5s vs 0.4s on a table). Override
with `--extractor` or `$RAG_ATTACH_CLASSIFY_EXTRACTOR`. LLM output is normalised
first: that provider prefixes a `DESCRIPTION:` preamble, which measured raw
inflates a three-word newsletter header from 22 to 159 characters — across the
text-rich threshold — so only the transcription is counted, and the two engines
produce identical signals for the same image.

**Signals, not verdicts.** The store records `chars`, `words`, `unique_words`,
`digits`, dimensions, status and extractor per blob; the verdict is computed from
them at read time. The measurement is corpus-agnostic ("a logo has no text, a
table does"); the thresholds are not, because what counts as decoration differs
from one mailbox to the next. Keeping them apart means re-calibrating for another corpus is a SQL
query, not a re-OCR of thousands of blobs.

The rule, calibrated against images inspected by eye:

| Condition | Verdict |
|---|---|
| Inline, in ≥20 threads | decoration — a disclaimer image sat in 829 threads, a signature block in 61 |
| ≥100 chars of text | content — rescues tables the metadata heuristic hid |
| Not inline (a file attached in its own right) | content |
| Inline, <30 chars **and** in ≥5 threads | decoration |
| anything else | no opinion → metadata heuristic decides |

The rows apply in that order. Only inline images can be called decoration.

Known limit: the 15–25 thread band is ambiguous on recurrence alone — a real
reporting-deadline table sits at 15 threads, a disclaimer at 18. The cut errs
toward keeping, so some signature images survive rather than one real table being
hidden. Splitting that band properly needs a content rule (disclaimer phrasing,
contact-detail patterns), not a bigger threshold.

## Attachment store isolation

Attachment stores are **separate directories per collection**, not one store
filtered by a predicate:

```
~/.mailrag/attachments/
  work-rag-ctx-threadaware-v2/   index.db  blobs/
  personal-rag/                  index.db  blobs/
```

This is a privacy boundary, not housekeeping. On a real machine with a single
shared store, **four thread ids existed in both a work corpus and a personal
one**, so `list_attachments` on any of them returned the other's attachments —
and `get_attachment` accepted any sha256 from any corpus, because a content hash
carries no corpus with it. A `WHERE collection = ?` would close both holes right
up until the first query that forgets it. Separate directories cannot be
un-separated by an omission, which is the property worth having when the two
corpora are an employer's mail and a private life.

Consequences:

- `list_attachments` and `get_attachment` take a **`collection`**, and **refuse
  rather than guess** when none resolves. Guessing means reading personal mail
  while the caller believes they are querying work.
- `./mailrag attachments build --profile <p>` derives the store from the
  profile's own `collection` field, so no extra flag is needed. `attachments
  list` / `get` take `--collection`. An explicit `--store` overrides everything.
  Without one, the CLI, the server and `sync` all resolve the same directory,
  `$RAG_ATTACH_STORE` included (`src/attachments/location.py`).
- Collection names are reduced to one safe path segment, so a name containing
  separators cannot walk out of the store root.
- The same document legitimately appearing in both corpora — a PDF mailed to a
  work and a personal address — is stored once per corpus. That is duplication,
  not leakage.

**Upgrading from a pre-split store.** A flat `index.db` at the store root mixes
every corpus in one index and is **refused with instructions** rather than
silently reused. It is not migrated automatically: rows record the file they came
from, not the collection they were indexed into, so there is no sound way to
split one after the fact. Rebuild each corpus (minutes) and delete the old
directory:

```bash
./mailrag attachments build --profile ~/work.profile.json
./mailrag attachments build --profile ~/personal.profile.json
```

## Usage logging

Every tool call appends one JSON line to `~/.mailrag/mcp_usage.jsonl` (override
with `$MAILRAG_MCP_USAGE_LOG`, disable with `off`):

```jsonc
{"ts": "2026-08-19T08:22:21+00:00", "tool": "grep_email",
 "args": {"pattern": "support@…", "max_matches": 50, "regex": true, "max_seconds": 10},
 "duration_ms": 10088.1, "ok": true, "result_count": 0,
 "complete": false, "scanned": 4138, "stop_reason": "deadline"}
```

Arguments left unset are omitted, so the log shows what callers actually *chose*
to pass — which is the signal for whether a parameter earns its place in the tool
schema. Values are truncated to 200 characters; set `MAILRAG_MCP_USAGE_ARGS=names`
to log only names and types when even a search query is too sensitive to keep on
disk. The log lives outside the repo because it records your own queries against
your own mail.

What it is for: a tool nobody calls is usually a badly *described* tool rather
than an unwanted one, and the log is the only way to tell the difference — along
with which calls are slow enough to be abandoned, which fail, and which arguments
are dead weight. Logging failures are swallowed: a broken log must never break a
search.

```bash
# what gets used
jq -r .tool ~/.mailrag/mcp_usage.jsonl | sort | uniq -c | sort -rn
# slowest calls
jq -r 'select(.duration_ms > 5000) | "\(.duration_ms)ms \(.tool) \(.args)"' ~/.mailrag/mcp_usage.jsonl
# greps that ran out of budget rather than finding nothing
jq -r 'select(.tool=="grep_email" and .complete==false)' ~/.mailrag/mcp_usage.jsonl
```

## Running it

The server needs an already-indexed Qdrant collection — build one first with
`./mailrag onboard` (see [`QUICKSTART.md`](QUICKSTART.md)). Then launch either way:

```bash
# via the CLI verb (recommended — resolves its own interpreter, and loads .env)
./mailrag mcp
./mailrag mcp --collection work-rag --qdrant-url http://localhost:6333

# or as a module — NOT equivalent: this path does not load .env, so every
# setting it would have read (model, API key, corpus root) must be in the
# environment already
python -m src.mcp_server
```

The shim needs no activated environment; the module path must run in the
`mailrag` conda env. Set `HF_HUB_OFFLINE=1` once the bge-m3
weights are cached so `search_email` / `answer_question` embed the query from
cache without contacting the Hub (see [`SETUP.md § 2`](SETUP.md#2-the-mailrag-environment)).
`grep_email` uses no embeddings at all, so it works even before the weights are
cached. The process speaks MCP over stdio and blocks until the client disconnects.

## Registering with an MCP client

**Launch clients through the repo-root `./mailrag` shim.** It is self-locating:
it resolves the repo, the interpreter (`$MAILRAG_PYTHON` → a repo `.venv` → a
conda env named `mailrag` → `python`) and `PYTHONPATH` from its own path, so it
works with no activated environment, no `PYTHONPATH`, and whatever working
directory the client happens to use. There is no *installed* console command
(Poetry stays `package-mode = false`), so this shim is the stable entry point.

**Pick a scope first.** Client config comes in two scopes and they are not
interchangeable:

| | Reaches | Use when |
|---|---|---|
| **User scope** (`claude mcp add -s user`) | every session, any directory | You query your mail *from other projects* — the usual case, since the point of the server is reaching your mail while working on something else. |
| **Project scope** (`.mcp.json`, committed) | only sessions inside this repo | You work on mailrag itself, or you want a shareable zero-setup default for other people cloning it. |

User scope **overrides** project scope, so an entry in both means the user-scope
one runs everywhere and `.mcp.json` is never exercised. Point them at the same
command (below) and that costs you nothing — but be aware that agents outside
this repo see *only* the user-scope entry. Removing it silently cuts them off.

Launching via the shim (`./mailrag mcp`) also runs `load_dotenv()`, which the
bare `python -m src.mcp_server` module path does **not**. That is the difference
between one line of client config and duplicating your whole `.env` — model,
corpus root and API key included — into every client that wants the server.
Secret references (`keychain:` / `env:` / `file:`) resolve too, so no client
config need hold a plaintext key.

### Project scope (`.mcp.json`) — in-repo work and clean clones

The repo ships a project-scoped [`.mcp.json`](../.mcp.json), so any MCP client
that reads project config picks the server up with no per-machine setup and no
secrets in client config:

```jsonc
{
  "mcpServers": {
    "mailrag": {
      "type": "stdio",
      "command": "${CLAUDE_PROJECT_DIR:-.}/mailrag",
      "args": ["mcp"],
      "env": {
        "MAILRAG_QDRANT_URL": "${MAILRAG_QDRANT_URL:-http://localhost:6333}",
        "MAILRAG_EML_ROOT": "${MAILRAG_EML_ROOT:-~/rag_eml}",
        "RAG_LLM_API_BASE": "${RAG_LLM_API_BASE:-http://localhost:1234/v1}",
        "HF_HUB_OFFLINE": "${HF_HUB_OFFLINE:-1}",
        "TRANSFORMERS_OFFLINE": "${TRANSFORMERS_OFFLINE:-1}"
      }
    }
  }
}
```

Each is an env lookup with a default you can override from your shell. The two
offline flags are defaulted **on** deliberately: once the bge-m3 weights are
cached, a stale global `HF_TOKEN` makes model load fail with a 401 against the
Hub, and a server that cannot embed is a server that cannot search. Set them to
`0` in your shell if you genuinely need to fetch weights. Everything else — collection, LLM model, API key —
comes from `.env` via the shim, which is why there is nothing to keep in sync.

The two `localhost` defaults are deliberate: a `.env` written for the container
path points `QDRANT_URL` / `RAG_LLM_API_BASE` at `host.docker.internal`, which a
host-side server cannot reach. `MAILRAG_QDRANT_URL` exists precisely to win that
fight without editing `.env` (the [issue #29](https://github.com/fmasi/mailrag/issues/29)
gotcha).

Claude Code asks you to approve a project-scoped server the first time it sees
it. **Approve it through the `/mcp` prompt, not by editing `~/.claude.json`** —
a running client rewrites that file from its own in-memory state, so hand-edited
approvals are silently discarded. The same applies to adding servers: use
`claude mcp add` rather than editing the file under a live session.

Remember this file is invisible to sessions outside the repo. If your agents
query mail from elsewhere, you need the user-scope entry below as well.

### Claude Code

Working *inside* the repo you need nothing — `.mcp.json` is picked up on
approval. For everywhere else, which is where a mail server usually earns its
keep, add it at user scope:

```bash
claude mcp add mailrag \
  --env MAILRAG_QDRANT_URL=http://localhost:6333 \
  --env MAILRAG_EML_ROOT=/Users/you/rag_eml \
  --env RAG_LLM_API_BASE=http://localhost:1234/v1 \
  -- /Users/you/Git/mailrag/mailrag mcp
```

Verify from a directory outside the repo — that is the case project scope cannot
cover:

```bash
cd ~ && claude mcp list
# mailrag: /Users/you/Git/mailrag/mailrag mcp - ✔ Connected
```

Everything after `--` is the launch command; an absolute path to the shim works
from any directory. `list_collections` lets the agent discover corpora even with
`MAILRAG_COLLECTION` unset. If your LLM endpoint enforces auth, set
`RAG_LLM_API_KEY` in `.env` (a `keychain:`/`env:`/`file:` reference keeps it out
of plaintext) — `answer_question` runs a startup healthcheck and fails loudly
naming that var rather than leaking a raw 401 (issue #83).

> **A running client pins the code it started with.** The shim always launches
> the current working tree, but a client that is already connected keeps the
> server process — and the tool schemas — it loaded at startup. After changing
> server code, reconnect (`/mcp` in Claude Code) or restart the client, or you
> will be testing yesterday's build.

### opencode

Add a `local` MCP entry to `opencode.jsonc`:

```jsonc
{
  "mcp": {
    "mailrag": {
      "type": "local",
      "command": [
        "/Users/you/Git/mailrag/mailrag",
        "mcp"
      ],
      "environment": {
        "MAILRAG_QDRANT_URL": "http://localhost:6333",
        "MAILRAG_EML_ROOT": "/Users/you/rag_eml",
        "RAG_LLM_API_BASE": "http://localhost:1234/v1"
      }
    }
  }
}
```

### Claude Desktop

`claude_desktop_config.json` uses the same shape as Claude Code:

```jsonc
{
  "mcpServers": {
    "mailrag": {
      "command": "/Users/you/Git/mailrag/mailrag",
      "args": ["mcp"],
      "env": {
        "MAILRAG_QDRANT_URL": "http://localhost:6333",
        "MAILRAG_EML_ROOT": "/Users/you/rag_eml",
        "RAG_LLM_API_BASE": "http://localhost:1234/v1"
      }
    }
  }
}
```

## CLI ↔ MCP capability matrix

mailrag's full capability set, and where each lives. The MCP server deliberately
exposes only the **query/read** surface; build, ingest, and interactive steps stay
on the CLI. **Nothing is lost** — the CLI is the complete surface, and the MCP
tools are the agent-facing subset.

| Capability | CLI verb | MCP tool | Why it lives where it does |
|------------|----------|----------|----------------------------|
| Discover indexed corpora | *(implicit)* | `list_collections` | Read-only lookup — cheap and safe for agents. |
| Search threads (bounded) | `ask` / `query` (retrieval) | `search_email` | Pure query; snippet + metadata, the agent's raw-material path. |
| Fetch a full thread | *(implicit)* | `get_thread` | Full-body opt-in companion to the bounded `search_email`. |
| Literal / regex needle hunt | *(shell `grep` over the raw `.eml` tree)* | `grep_email` | No embeddings; exact match over the raw corpus (numbers, IDs, error strings). |
| Grounded answer | `ask` / `query` | `answer_question` | Pure query + one LLM call (with a startup healthcheck); the agent's answer path. |
| List attachments | `attachments list` | `list_attachments` | Read-only metadata lookup. |
| Read attachment text | `attachments get --text` | `get_attachment` | Read-only text extraction (never raw bytes over MCP). |
| Build an assistant end-to-end | `onboard` | — CLI only | Long-running ingest + validation; needs models/flags, not an agent round-trip. |
| Full-screen guided pipeline | `wizard` | — CLI only | Interactive full-screen TUI — human-in-the-loop, not stdio-scriptable. |
| Embed & index a corpus | `index` / `build` | — CLI only | Long-running GPU/MPS embedding job; run deliberately, not per agent call. |
| Run a persona recipe | `run` | — CLI only | Orchestrates a multi-stage build with `--model` / `--workers`. |
| Choose folders/accounts | `scope` / `select` | — CLI only | Configuration step against local mail, done once up front. |
| Measure corpus / chunk size | `measure` / `profile` | — CLI only | Build-time profiling that feeds indexing. |
| Tag bulk noise (Pass 1) | `tag` / `pass1` | — CLI only | Bulk regex/header pass over the whole corpus. |
| Cluster to surface noise | `scan` / `explore` | — CLI only | Bulk embedding clustering, part of the cleaning pipeline. |
| Calibrate the cleaning rubric | `calibrate` | — CLI only | **Human-in-the-loop gate** — you review the rubric before a full pass. |
| Cheap LLM noise verdict | `judge` | — CLI only | Bulk LLM pass with `--model` / `--workers`. |
| LLM summary + noise pass | `summarize` / `pass2` | — CLI only | Long-running one-LLM-call-per-email pass; gated on a calibrated rubric. |
| Blacklist confident noise | `prune` | — CLI only | Writes a skip list that the next `index` applies. A dry-run preview unless you pass `--yes`. |
| Ingest attachments | `attachments build` (a recipe's `attach` step) | — CLI only | Long-running ingest over the profile's mail, plus OCR of small images to flag decoration. |
| Keep a collection fresh | `sync` | — CLI only | Scheduled fetch and index of new mail, with its own state and credentials. |
| Find mail no profile selects | `coverage` | — CLI only | Operator check across corpus profiles, not a query over indexed mail. |
| Report MCP tool use | `usage` | — CLI only | Reads the usage log this server writes. An operator report, not an agent tool. |
| Run the MCP server | `mcp` | *(this server)* | Launches the stdio server itself. |

If you need any CLI-only capability, run it from a shell in the `mailrag` conda env
(e.g. `conda run -n mailrag ./mailrag onboard …`); it then becomes queryable through
the MCP tools above.

## Advanced: driving retrieval from your own code

The MCP tools wrap the same in-process API the CLI uses, so an agent host (or any
Python you write) can skip the stdio layer and call retrieval directly. Run this in
the `mailrag` env, from the repo root, with the bge-m3 weights cached
(`HF_HUB_OFFLINE=1`):

```python
from dotenv import load_dotenv; load_dotenv()
from src.query.hybrid import build_hybrid_searcher
from src.llm.answer import answer_from_threads

searcher = build_hybrid_searcher(
    "work-rag",
    mode="hybrid",     # "hybrid" (best) | "dense" | "sparse"
    rerank=False,      # True = cross-encoder precision boost (slower, +~2 GB RAM)
    dense_top_k=20, sparse_top_k=20, top_n=5,
)

# Thread-aware retrieval — ThreadContext objects (whole threads, not fragments).
contexts = searcher.search_threads("What did we decide about the Q3 budget?")
for c in contexts[:5]:
    print(c.subject)      # thread subject
    print(c.text[:500])   # rendered thread (headers + bodies), ready for an LLM

# Optional grounded answer over the top-k threads (the answer_question path).
print(answer_from_threads("What did we decide about the Q3 budget?", contexts, k=3))
```

`searcher.search(query)` (no expansion) returns ranked `NodeWithScore` chunks if you
want raw passages instead of whole threads. `search_threads` + `answer_from_threads`
are exactly what `search_email` and `answer_question` call under the hood. See
[`RETRIEVAL_GUIDE.md` → How to call it](RETRIEVAL_GUIDE.md#how-to-call-it) for the full
`HybridSearcher` API and [`BACKENDS.md`](BACKENDS.md) for the answer LLM configuration.
