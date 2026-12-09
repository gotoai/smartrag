# Smart RAG

A knowledge source any agent can use. **Search returns evidence** (snippets, stable ids,
citations); the agent, or a person at the search box, writes the answer.

Status: **skeleton** (0.0.x). Knowledge bases and their sources are managed with
`smartrag run kb|source`, and `kb sync` builds the SQLite index (PDF, Office, HTML, Markdown
and other markup, RTF, e-mail, JSON/YAML/XML, CSV/TSV/Excel, and any other text file; BM25 over character bigrams; vectors from a catalog of embedding
providers). `kb search` and `kb read` query the index, and `smartrag mcp` serves them to
agents. `smartrag serve` runs a web console for kb owners (so far: listing and creating
kbs). The
query-plane Web API exists as a contract (tested on an in-memory engine) but is not served
yet. Still to come: the rest of the console, the kb-aware Web API, `doc list|show|remove`,
and PostgreSQL.

## Run

```sh
uv venv --python 3.12 && uv pip install -e '.[dev]'   # '.[tables]' adds DuckDB for tables
.venv/bin/pytest
```

`serve` binds a loopback address only (`127.0.0.1`, `::1` or `localhost`). Its query plane
does not authenticate callers: access from other machines goes through a gateway in front of
it, which handles TLS and API keys. Its web console needs a token and is never put behind a
gateway (see [Web console](#web-console)).

## Knowledge bases

A first kb, from creation to search:

```sh
smartrag run kb new --kb legal --title 法務ナレッジベース --description "契約書と社内規程"
smartrag run source add --kb legal --source kitei ~/Documents/規程 --include '**/*.pdf'
smartrag run source test --kb legal --source kitei      # which files a sync would read
smartrag run kb sync --kb legal
smartrag run kb search --kb legal "有給休暇の繰り越し"
```

## Command line

### Reading the grammar

| Notation | Meaning |
|---|---|
| `UPPERCASE` | A value you type, e.g. `ID` → `legal` |
| `[ … ]` | Optional |
| `a\|b` | Exactly one of the choices, typed as shown |
| `--opt X…` | Repeatable: give the whole option again for each value, `--opt a --opt b` |
| `--name=true\|false` | An on/off setting. It always takes a value: `--recursive=false` (or `--recursive false`); a bare `--recursive` is an error |
| `--dry-run`, `--yes`, `--force` | A switch: give it to turn it on, with no value |

Quote any value that contains spaces or `*` (`'**/*.pdf'`), so the shell passes it unchanged.

### General form

```
smartrag run [--env FILE] [--home DIR] [--format text|json] SUBJECT VERB [OPTIONS] [ARGUMENTS]
smartrag mcp [--env FILE] [--home DIR] [--allow-kb ID]…
smartrag serve [--env FILE] [--home DIR] [--host HOST] [--port PORT]
               [--console=true|false] [--console-port PORT] [--log-level LEVEL]
smartrag version
```

- `--env`, `--home` and `--format` belong to `run` and go **before** the subject:
  `smartrag run --home ./raghome kb list`, not `smartrag run kb list --home ./raghome`.
- `--env FILE` reads environment variables (provider keys, `SMARTRAG_*` settings) from a
  file before anything else: one `NAME=VALUE` per line, `#` comment lines, an optional
  `export `, and values in quotes taken as written. An unquoted value ends at ` #`. A
  variable already set in the environment wins over the file. A malformed line stops
  `run` and `serve` with exit 2, naming the line; `mcp` reports it on stderr and starts
  without the file.
- `--home DIR` is the folder that holds all kbs. Without it: `$SMARTRAG_HOME`, else
  `~/.smartrag`.
- `--format text` (default) prints for people, errors on stderr. `--format json` prints one
  JSON document on stdout, also for a failure (`{"error": {"code", "message", "details"}}`).
- Everything after the verb (its options and arguments) may come in any order.
- `--kb ID` is required by every command that acts on one kb, even when the home holds only
  one kb.
- **Ids** (kb, source): 1–64 characters of lowercase letters, digits, `-` and `_`, starting
  with a letter or a digit. `sink` is reserved for each kb's own folder of ingested copies.
- **Confirmation:** `kb remove`, `source remove` and `kb reindex --rebuild` ask before
  deleting or rebuilding. With `--format json`, or when stdin is not a terminal, nobody can
  answer, so the command fails unless you pass `--yes`.

**Exit codes**

| Code | Meaning |
|---|---|
| 0 | Done (a search with no results is also 0) |
| 1 | Failed; the message says why. `source test` also exits 1 when the source's location is missing or cannot be read |
| 2 | The command line is wrong: an unknown option, a missing required option, a bad value |
| 3 | `kb sync`, `kb ingest`, `kb reindex` only: done, but some files were skipped or failed |
| 130 | `kb sync`, `kb ingest`, `kb reindex` only: interrupted (Ctrl-C). Running the same command again continues where it stopped |

### Commands at a glance

| Command | What it does |
|---|---|
| [`kb list`](#kb-list) | List the kbs in the home |
| [`kb new`](#kb-new) | Create a kb |
| [`kb set`](#kb-set) | Change a kb's title or description, or its provider and model before the first sync |
| [`kb verify`](#kb-verify) | Test the kb's embedding provider with one request |
| [`kb status`](#kb-status) | Show a kb's settings, index and warnings |
| [`kb describe`](#kb-describe) | Show what a kb holds: its sources, documents and attributes |
| [`kb remove`](#kb-remove) | Delete a kb |
| [`kb sync`](#kb-sync) | Index the sources' new and changed files, remove deleted ones |
| [`kb ingest`](#kb-ingest) | Copy files into the kb and index them |
| [`kb reindex`](#kb-reindex) | Re-process old documents, or rebuild the whole index |
| [`kb search`](#kb-search) | Search a kb |
| [`kb read`](#kb-read) | Read a search result with its context |
| [`kb query`](#kb-query) | Run read-only SQL over a kb's tables |
| [`source list`](#source-list) | List a kb's sources |
| [`source add`](#source-add) | Register a folder or file for `kb sync` to follow |
| [`source set`](#source-set) | Change a source's include and exclude patterns or recursion |
| [`source remove`](#source-remove) | Unregister a source and remove its documents |
| [`source test`](#source-test) | Show which files a sync of a source would read |
| [`table list`](#table-list) | List a kb's table locations and their tables |
| [`table add`](#table-add) | Register a file or folder of tables for `kb sync` to import |
| [`table remove`](#table-remove) | Unregister a table location and drop its tables |
| [`table describe`](#table-describe) | Show a table's columns, profile, links and sample rows |
| [`provider list`](#provider-list) | List the embedding providers and models |

### kb commands

#### `kb list`

```
smartrag run kb list
```

Lists the kbs in the home as a table: id, title, kind (`local` or `remote`), number of
sources, and state. The state is `ok`; `locked` (a sync or another writing command is running
on the kb); or `config_error`, followed by what is wrong in its `config.yaml`.

```sh
smartrag run kb list
smartrag run --format json kb list
```

#### `kb new`

```
smartrag run kb new --kb ID [--title TEXT] [--description TEXT]
                    [--provider PROVIDER_ID] [--model MODEL_PROFILE_ID]
                    [--base-url URL] [--api-key-env VAR] [--dimensions N] [--max-input-tokens N]
                    [--chunk-target-tokens N] [--chunk-max-tokens N] [--chunk-min-tokens N]
smartrag run kb new --kb ID [--title TEXT] [--description TEXT]
                    --remote URL --token-env VAR [--remote-kb REMOTE_ID]
```

Creates `<home>/ID/` with `config.yaml`, `sink/`, `cache/` and `runs/`. The first form makes
a **local** kb: the index is built and kept on this machine.

| Option | Default | Meaning |
|---|---|---|
| `--kb ID` | required | The new kb's id, also its folder name. Fails if the kb exists |
| `--title TEXT` | the id | Display name |
| `--description TEXT` | empty | What the kb contains, at most 300 characters. Agents choose a kb by it and do not see a kb without one; set it later with `kb set` |
| `--provider PROVIDER_ID` | `gotoai` | Local kb: the embedding provider, from `provider list` |
| `--model MODEL_PROFILE_ID` | `ruri-v3-310m@8k` | Local kb: one of that provider's models, from `provider list`; for `custom`, the model name the endpoint takes |
| `--base-url URL` | the catalog's | `gotoai` (your own OumiGo deployment) and `custom`: the endpoint's URL, or a `${VAR}` reference. `custom` defaults to `${SMARTRAG_EMBED_BASE_URL}` |
| `--api-key-env VAR` | the provider's usual variable | The environment variable that holds the provider's key (the name, not the key) |
| `--dimensions N` | the model's | Shorter vectors, for a model that allows them; required for `custom` |
| `--max-input-tokens N` | – | `custom`, required: the model's input limit in tokens |
| `--chunk-target-tokens N` | 500 | Local kb: the chunk size aimed at, in tokens (50–8000) |
| `--chunk-max-tokens N` | 768 | Local kb: the largest chunk (50–8000), not less than the target. With its heading path (up to half as much again) it must fit the model's input limit, so at most 5461 for an 8k model |
| `--chunk-min-tokens N` | 80 | Local kb: the smallest chunk (50–8000), not greater than the target |
| `--remote URL` | – | Makes a **remote** kb instead: the `https://` URL of the Smart RAG server that holds it |
| `--token-env VAR` | – | Remote kb, required: the name of the environment variable that holds your token for that server (the name, not the token) |
| `--remote-kb REMOTE_ID` | the `--kb` id | Remote kb: the kb's id on that server |

```sh
smartrag run kb new --kb legal --title 法務ナレッジベース --description "契約書と社内規程"
smartrag run kb new --kb edinet --provider gotoai --model harrier-oss-v1-0.6b@32k
smartrag run kb new --kb own --provider custom --model bge-m3 --base-url http://127.0.0.1:9000/v1 \
                    --api-key-env MY_EMBED_KEY --dimensions 1024 --max-input-tokens 8192
smartrag run kb new --kb hq-legal --remote https://rag.example.com --token-env HQ_RAG_TOKEN --remote-kb legal
```

#### `kb set`

```
smartrag run kb set --kb ID [--title TEXT] [--description TEXT]
                    [--provider PROVIDER_ID] [--model MODEL_PROFILE_ID]
                    [--base-url URL] [--api-key-env VAR] [--dimensions N] [--max-input-tokens N]
                    [--chunk-target-tokens N] [--chunk-max-tokens N] [--chunk-min-tokens N]
```

Changes `config.yaml`, keeping the file's comments and formatting. Give at least one option.

- `--title`: the display name; not empty. Spaces and line breaks collapse to single spaces.
- `--description`: at most 300 characters; `--description ""` empties it, which hides the kb
  from agents.
- `--provider`, `--model`, the endpoint options and the chunk sizes (as for `kb new`): only
  until the kb's first sync, since an index holds the vectors of one model, cut by one set
  of sizes. A provider or model left out
  stays as it is. When the provider stays, its other settings stay too; when it changes,
  only `parallelism` is kept.

```sh
smartrag run kb set --kb legal --description "契約書と社内規程。判例は含まない。"
smartrag run kb set --kb legal --provider voyage_ai --model voyage-4-lite
```

#### `kb verify`

```
smartrag run kb verify --kb ID
```

Sends one short test text to the kb's embedding provider and checks the URL, the API key,
the model and the vector size. It sends a few tokens, so a cloud provider bills a negligible
amount. Exit 1 says what failed.

```sh
smartrag run kb verify --kb edinet
```

#### `kb status`

```
smartrag run kb status --kb ID
```

Shows the kb's settings, sources, sink, index size and last sync, whether a command holds its
lock, which environment variables it needs and whether they are set, and warnings. Makes no
network calls.

`vecspace` is the index's vector space, `model|dimensions|marking`: the model whose
vectors these are (the original model's name, which an identical mirror shares), their
length, and how a text is marked as a query or a document. Vectors can be compared only
within one vecspace, so a kb can move to another model in the same vecspace and keep its
vectors; any other move needs `kb reindex --rebuild`.

```sh
smartrag run kb status --kb legal
```

#### `kb describe`

```
smartrag run kb describe --kb ID
```

Shows what the kb holds: its title, folder (`path`), model, index and description, then for
each source its
location, its documents by file type and file date, and the [attributes](#attributes) the
last sync applied: the folder they came from, the number of rows, and each attribute with
its type or format and its meaning from `schema.json`. A string or boolean attribute with
at most 10 distinct values has them listed; `--format json` lists up to 50. Makes no
network calls.

```
source data
  location    file:///data/EDINET_DATA/rag/data
  documents   36,063: md 36,017, pdf 46; modified 2022-10-13 to 2026-11-18
  attributes  36,063 rows from /data/EDINET_DATA/rag/data.attributes, applied 2026-11-24T07:27:56+00:00
    sec_code         string     4-character 証券コード, e.g. 9064 or 627A
    fiscal_year_end  date       Last day of the fiscal year
    doc_type         string     有価証券報告書 | 半期報告書 | 四半期報告書
                                values: 半期報告書, 四半期報告書, 有価証券報告書
```

```sh
smartrag run kb describe --kb legal
smartrag run --format json kb describe --kb edinet
```

#### `kb remove`

```
smartrag run kb remove --kb ID [--yes]
```

Deletes the folder `<home>/ID/`: its config, its index and the copies in its sink. The
original files of its sources are never touched. Asks first; `--yes` skips the question.

```sh
smartrag run kb remove --kb old-test --yes
```

#### `kb sync`

```
smartrag run kb sync --kb ID [--source SID|sink] [--dry-run] [--force]
                     [--embedding-parallelism N] [--adapt-to-rate-limit=true|false]
                     [--refresh SECONDS] [--exit-with-parent=true|false]
```

Brings the index in line with the sources: indexes files that are new or changed since the
last sync, and removes the documents whose files are gone or no longer match the source's
`include`/`exclude` patterns, and those of sources no longer registered. Unchanged files
are not read again. An interrupted sync (exit 130) continues where it stopped when run again.
Before any file, it reads each source's attributes folder and applies it if it changed (see
[Attributes](#attributes)).

| Option | Default | Meaning |
|---|---|---|
| `--source SID` | all sources and the sink | Sync only this source (`sink`: only the ingested copies). Documents of other sources are left as they are |
| `--dry-run` | off | List, extract and chunk the files, and report documents, chunks and estimated tokens. Calls no embedding endpoint and writes nothing |
| `--force` | off | Re-extract every file, changed or not. Chunks whose text did not change keep their vectors, so only changed text is embedded |
| `--embedding-parallelism N` | `$SMARTRAG_EMBEDDING_PARALLELISM`, else the kb's `embedding.parallelism` (1 unless set) | Embedding requests in flight at once (1 to 4), each in its own worker process. Raise it for a remote endpoint, so the GPU does not wait for the network. 4 is a hard limit, wherever the value comes from. The variable sets it for every kb on the host, also for the web console's tasks; it can come from an `--env` file |
| `--adapt-to-rate-limit=true\|false` | `true` | `true`: wait out rate limits (429, or 503 while a model starts), as described under [Embedding providers](#embedding-providers). `false`: stop at the first one |
| `--refresh SECONDS` | `1` | How often the progress bar is redrawn (at least 0.1) |
| `--exit-with-parent=true\|false` | `false` | `true`: stop cleanly when stdin closes. For a parent program that starts the sync and may exit, such as an agent application like Kari |

Output: on a terminal, a progress bar on stderr, then a summary:

```
[######----------------------------------]   15.5%  5600 / 36063  01:12:09 / 06:33:10  52.4M tokens  43.6M/h
```

That is files done / all files, time elapsed / estimated time left, the tokens sent for
embedding so far and their rate per hour over the last stretch. The bar counts files, so a
large file holds it still while its chunks are embedded. The tokens are the provider's own
count; a provider that gives none is counted by Smart RAG's estimate, and the figure starts
with `~`. Reused vectors cost nothing and are not counted. The summary's `tokens` line
gives the total and says whether the provider counted it, and an `attributes` line per
source says what was applied and what was skipped.

Not on a terminal: one line per document, with its tokens
(`[812/36063] data/yuho/…/S100U9OX.md: added, 157 chunks, 58,210 tokens`). With
`--format json`: one JSON object per event, one per line (a `document` event carries
`tokens` and `tokens_estimated`, the part of it Smart RAG estimated), and the report as the
last line, with `tokens_embedded` and `tokens_embedded_estimated`.

Every run except a dry run keeps its full report in `<kb>/runs/<time>-<operation>.json` and
adds a row to the kb's run history, `<kb>/history.db` (SQLite: operation, start, end,
duration, state, error, documents that failed), which the web console lists. A kb's first
history picks up the reports already in `runs/`.

```sh
smartrag run kb sync --kb legal
smartrag run kb sync --kb legal --dry-run                     # how much would be embedded
smartrag run kb sync --kb edinet --embedding-parallelism 4    # remote endpoint
smartrag run kb sync --kb legal --source kitei --force        # after changing extraction
```

#### `kb ingest`

```
smartrag run kb ingest --kb ID PATH… [--recursive=true|false] [--dry-run]
                       [--embedding-parallelism N] [--adapt-to-rate-limit=true|false]
                       [--exit-with-parent=true|false]
```

Copies the named files into the kb's sink (`<home>/ID/sink/`), then syncs the sink. The
copies are snapshots: later edits to the originals are not picked up (to follow a folder,
use `source add`). Only file types Smart RAG can read are copied. The same content twice,
under any name, is copied once.

| Option | Default | Meaning |
|---|---|---|
| `PATH…` | required | One or more files or folders |
| `--recursive=true\|false` | `false` | `true`: copy the files inside the named folders, at every depth. With `false`, naming a folder is refused before anything is copied |
| `--dry-run` | off | Report the files, bytes, chunks and tokens; copy and embed nothing |
| others | | As for `kb sync` |

Exit 3 also when a named file was skipped (unsupported type, unreadable).

```sh
smartrag run kb ingest --kb legal ~/Downloads/契約書_2026.pdf ~/Downloads/覚書.docx
smartrag run kb ingest --kb legal ~/Documents/規程 --recursive=true
```

#### `kb reindex`

```
smartrag run kb reindex --kb ID --refresh-stale-only [--dry-run] [COMMON]
smartrag run kb reindex --kb ID --rebuild [--from-scratch] [--yes] [--dry-run] [COMMON]
```

`COMMON` is `--embedding-parallelism N`, `--adapt-to-rate-limit=true|false` and
`--exit-with-parent=true|false`, as for `kb sync`. Give exactly one of the two modes.

| Option | Meaning |
|---|---|
| `--refresh-stale-only` | Re-process only the documents built by an older Smart RAG pipeline (a new extractor, chunker or chunk setting). New, changed and deleted files are left for the next `kb sync` |
| `--rebuild` | Build a complete new index beside the live one from all files, then swap it in. Search keeps using the old index meanwhile. Vectors are reused where the vector space is unchanged. This is how a kb moves to a model in another vector space. A stopped rebuild is continued by the next `--rebuild`. Asks first; `--yes` skips the question |
| `--from-scratch` | With `--rebuild`: unconditionally whole. A stopped rebuild is discarded instead of continued, and the old index lends no vectors, so every chunk is embedded again, at the full embedding cost. The web console's 再作成 does this |
| `--dry-run` | Report the work; change nothing |

```sh
smartrag run kb reindex --kb legal --refresh-stale-only
smartrag run kb reindex --kb legal --rebuild --yes
smartrag run kb reindex --kb legal --rebuild --from-scratch --yes
```

#### `kb search`

```
smartrag run kb search --kb ID QUERY [-k|--limit N] [--page N | --cursor TOKEN]
                       [--search-mode hybrid|keyword|vector] [--group-by chunk|document]
                       [--max-per-doc N] [--source SID]… [--type EXT]… [--path PREFIX]
                       [--modified-after DATE] [--modified-before DATE] [--attr FILTER]…
                       [--include highlights|text]… [--snippet-chars N]
                       [--partition-by KEY [--top T]] [--compact=true|false]
```

Returns ranked passages (chunks) with snippets and citations. It returns evidence, never an
answer.

| Option | Default | Meaning |
|---|---|---|
| `QUERY` | required | Natural language. A part in double quotes must appear as an exact phrase on the keyword side; quote the whole query for the shell: `'"年次有給休暇" 繰り越し'` |
| `-k`, `--limit N` | `10` | Results per page, 1–50; 1–100 for compact results |
| `--page N` | `1` | Page number. Use either `--page` or `--cursor`, not both |
| `--cursor TOKEN` | – | The `next_cursor` of a previous `--format json` result: the next page of exactly that search. For programs |
| `--search-mode` | `hybrid` | `hybrid`: keyword and vector results merged; `keyword`: words only; `vector`: meaning only |
| `--group-by` | `chunk` | `chunk`: passages; `document`: one result per document |
| `--max-per-doc N` | `3` | At most N passages from one document (1–50) |
| `--source SID…` | all | Only these sources. Repeat for several: any of them |
| `--type EXT…` | all | Only these file types, by extension without the dot: `pdf`, `md`, `docx`. Repeat for several: any of them |
| `--path PREFIX` | – | Only files whose path inside their source's folder starts with `PREFIX`; end it with `/` to mean a folder. The text output prints `SID/PATH`: give only the `PATH` part. For `kitei/人事/就業規則.pdf`, that is `--path 人事/` |
| `--modified-after DATE` | – | Files last modified at or after `DATE` (local time): `2026-04-01`, `2026-04-01T09:00:00` or `"2026-04-01 09:00:00"` |
| `--modified-before DATE` | – | Files last modified before `DATE` (not including it) |
| `--attr FILTER…` | – | Attributes, see below |
| `--include highlights\|text…` | none | Extra fields: `highlights` (the start and end of each match in the snippet, for programs), `text` (the whole chunk). Repeat for both |
| `--snippet-chars N` | `300`, compact `120` | Snippet length in characters, 50–2000 |
| `--partition-by KEY` | – | Split the documents by an attribute, or by `source`, and take each value's best passages: see [Partitioned search](#partitioned-search) |
| `--top T` | `1` | With `--partition-by`: passages per value, 1–10 |
| `--compact=true\|false` | `true` with `--partition-by`, else `false` | Short results: no attributes and no file path, the last heading only, a 120-character snippet. `kb read` gives the rest |

Different filters combine with AND: `--source kitei --type pdf` means PDFs of `kitei`.

`--attr` filters on a document's attributes (see [Attributes](#attributes)). Every
attribute can be used; one the source's `schema.json` does not declare is a string.

| `FILTER` | Matches documents whose attribute |
|---|---|
| `KEY=VALUE` | equals `VALUE`, read as the key's type (`2026-03-31`, `7203`, `true`) |
| `KEY=A --attr KEY=B` | equals `A` or `B`: repeating a key means OR (at most 1,000 values) |
| `KEY=FROM..TO` | is from `FROM` to `TO`, both included. Integer, number and date keys only; for a string key, `..` is part of the value |
| `KEY=FROM..` / `KEY=..TO` | is at least `FROM` / at most `TO` |

Different keys combine with AND. A range cannot be combined with other values of the same key.

##### Partitioned search

A search ranks everything the filters leave and returns the best passages overall, so a
few documents with strong passages can fill every page. `--partition-by KEY` splits the
documents by a key and lets each value contribute its best `--top` passages: with
`--partition-by sec_code`, one passage per company, for every company the filters leave.

- The key is any attribute the kb has, or `source`. Documents without a value for it are
  left out, and the output counts them.
- With a list for the key in `--attr` (the companies a SQL query over the kb's
  [tables](#tables) selected, say), the partitions are those values; the output names the
  values that have no documents.
- Results keep one score across all partitions, so a company whose best passage ranks 40th
  overall comes after one whose best ranks 3rd. Pages run through every partition, in that
  order, to a depth of 10,000 results.
- `-k`, `--group-by` and `--max-per-doc` apply as usual: `--group-by document --top 2`
  gives each company's two best documents.
- Results are compact unless `--compact=false`.

Both sides rank every passage the filters leave rather than a pool of the best, so a
partitioned search over a large kb takes longer than an ordinary one.

Text output, per result: its rank, its partition value in brackets when partitioned,
title, page or sheet location and outline path (OPath), and which side found it
(`keyword 1 · vector 3` are its ranks there); the snippet; the source and file path and
the `chunk` id (for `kb read`); the link and attributes, if any. A compact result has its
page and last heading, the snippet, and the `chunk` id with the link. When the embedding
endpoint cannot be reached, a `note:` line says that the results are keyword-only.

```sh
smartrag run kb search --kb legal "有給休暇の繰り越し"
smartrag run kb search --kb legal '"年次有給休暇" 繰り越し' --type pdf -k 5
smartrag run kb search --kb legal "出張旅費" --source kitei --path 人事/ --modified-after 2026-04-01
smartrag run kb search --kb edinet "為替変動リスク" --attr sec_code=7203 --attr fiscal_year_end=2026-03-31
smartrag run kb search --kb edinet "研究開発費" --attr sec_code=6758 --attr sec_code=7751 --attr fiscal_year_end=2025-01-01..2026-12-31
smartrag run kb search --kb legal "経費精算" --group-by document --page 2
smartrag run kb search --kb edinet "生成AIの活用とDXの取り組み" --partition-by sec_code --attr sec_code=6273 --attr sec_code=3231 -k 100
```

#### `kb read`

```
smartrag run kb read --kb ID --chunk CHUNK_ID [--scope chunk|neighbors|section|document]
                     [--window N] [--max-chars N] [--page N | --cursor TOKEN]
```

Reads a search result with its context.

| Option | Default | Meaning |
|---|---|---|
| `--chunk CHUNK_ID` | required | A chunk id from `kb search` (`chunk` in the text output, `chunk_id` in JSON) |
| `--scope` | `chunk` | `chunk`: the chunk alone; `neighbors`: with `--window` chunks on each side; `section`: the chunks around it under the same headings (a document without headings: the whole document); `document`: the whole document |
| `--window N` | `1` | For `--scope neighbors`: chunks on each side, 0–20 |
| `--max-chars N` | `4000` | Characters per page, 200–100,000. Pages break between chunks |
| `--page N` / `--cursor TOKEN` | page 1 | As for `kb search` |

```sh
smartrag run kb read --kb edinet --chunk d_ae50b334255c36406537:7a7b5aa3299b3646 --scope section
smartrag run kb read --kb edinet --chunk d_ae50b334255c36406537:7a7b5aa3299b3646 --scope document --page 2
```

#### `kb query`

```
smartrag run kb query --kb ID --sql "SELECT …" [--max-rows N]
```

Runs one read-only SQL statement (DuckDB's dialect) over the kb's [tables](#tables), as an
agent's `query` tool does, and prints the rows, how many the query produced, and the tables
it read. `--max-rows` (default 100, at most 1,000) limits the rows shown, not the query:
aggregate in SQL rather than fetching many rows. A query is stopped after 30 s.

```sh
smartrag run kb query --kb edinet --sql "SELECT industry, count(*) FROM financials GROUP BY 1 ORDER BY 2 DESC"
smartrag run --format json kb query --kb edinet --sql "SELECT * FROM companies WHERE sec_code = '7203'"
```

### source commands

A **source** is a folder (or one file) that `kb sync` follows. Smart RAG reads the files
where they are and copies nothing. A source has no settings command: to change its
`include`, `exclude` or `recursive` after adding it, edit the kb's `config.yaml`.

#### `source list`

```
smartrag run source list --kb ID
```

Lists the kb's sources and its `sink` as a table: id, kind, location (marked `missing` if
it does not exist now), whether subfolders are included, and the include and exclude
patterns. The last line lists the patterns that are always skipped.

#### `source add`

```
smartrag run source add --kb ID --source SID LOCATION [--include GLOB]… [--exclude GLOB]…
                        [--recursive=true|false] [--allow-missing=true|false]
```

Registers `LOCATION` as a new source. The next `kb sync` indexes it.

| Option | Default | Meaning |
|---|---|---|
| `LOCATION` | required | A folder or a file: a path (`~/Documents/規程`) or a `file://` URI. It cannot be inside the kb's own folder, or already another source |
| `--source SID` | required | The new source's id |
| `--include GLOB…` | all files | Only files matching at least one of these patterns |
| `--exclude GLOB…` | none | Skip files matching any of these patterns, even if included |
| `--recursive=true\|false` | `true` | `true`: files in subfolders too; `false`: only the folder's own files |
| `--allow-missing=true\|false` | `false` | `true`: accept a location that does not exist now, e.g. a share that is not mounted |

**Patterns** are matched against each file's path relative to `LOCATION`, with `/`
separators, ignoring case. They must not start with `/`.

| Pattern part | Matches |
|---|---|
| `*` | Any characters within one folder or file name |
| `?` | One character, not `/` |
| `**/` | Zero or more folders: `**/*.pdf` is every PDF at any depth, including the top folder |
| `**` at the end | Everything below: `drafts/**` is everything in `drafts/`, which is then not even walked |
| `[abc]`, `[!abc]` | One of these characters, or none of them |

Some files are always skipped, whatever the patterns: secrets (`.env`, keys, `.ssh`), tool
folders (`.git`, `node_modules`, `.venv`), lock files and attributes folders (`*.attributes`).
`source list` prints the full list.

```sh
smartrag run source add --kb legal --source kitei ~/Documents/規程 --include '**/*.pdf' --include '**/*.docx'
smartrag run source add --kb edinet --source data /data/EDINET_DATA/rag/data --exclude 'drafts/**'
smartrag run source add --kb legal --source share /mnt/legal-share --allow-missing=true
```

#### `source set`

```
smartrag run source set --kb ID --source SID [--include GLOB]... [--exclude GLOB]...
                        [--recursive=true|false]
```

Changes a source in `config.yaml`, keeping the file's comments; what is not given stays.
`--include` and `--exclude` each replace their whole list; `--include=` (empty) clears it.
The next `kb sync` adds the files that now match and removes the documents of those that
no longer do. `source list` shows each source's documents in the index (`-` before the
first sync).

```sh
smartrag run source set --kb legal --source share --include '**/*.pdf' --include '**/*.docx'
```

#### `source remove`

```
smartrag run source remove --kb ID --source SID [--yes]
```

Unregisters the source and removes its documents from the index. Its files are not touched.
Asks first; `--yes` skips the question. The `sink` cannot be removed.

```sh
smartrag run source remove --kb legal --source share --yes
```

#### `source test`

```
smartrag run source test --kb ID --source SID|sink [--sample N]
```

Walks the source the way `kb sync` would, without reading file contents or changing
anything, and reports how many files would be read, by type, which were skipped and why,
and the paths that could not be read. `--sample N` (default 10, 0–1000) lists that many of
the matching paths. Run it after `source add`, or after editing a source's patterns.

```sh
smartrag run source test --kb edinet --source filings --sample 20
```

### table commands

A table location is a file or a folder of tables; it is named by its path, with no id of
its own, since agents see only the tables. Tables are imported by `kb sync`, not by
`table add`. See [Tables](#tables).

#### `table list`

```
smartrag run table list --kb ID
```

Each location, and the tables its last sync imported, with their rows, columns and file.

#### `table add`

```
smartrag run table add --kb ID LOCATION [--allow-missing=true|false]
```

Registers `LOCATION`, a file or a folder (a path or a `file://` URI): a folder is taken
whole, with its subfolders. The next `kb sync` imports it. `--allow-missing=true` accepts a
location that does not exist now, such as a share that is not mounted.

```sh
smartrag run table add --kb edinet /data/EDINET_DATA/rag/tables
```

#### `table remove`

```
smartrag run table remove --kb ID LOCATION [--yes]
```

Unregisters the location, as it was added, and drops its tables at once. Its files are not
touched. Asks first; `--yes` skips the question.

#### `table describe`

```
smartrag run table describe --kb ID NAME
```

Shows a table as an agent's `describe_table` sees it: each column's type, unit and meaning,
its nulls, distinct values, minimum and maximum, the columns that link to document
attributes, a few rows, and the warnings of its import.

```sh
smartrag run table describe --kb edinet financials
```

### `provider list`

```
smartrag run provider list
```

Lists the embedding providers and models a kb can use, with each provider's URL, the
environment variable for its key, and its data terms. Makes no network calls. `--format
json` gives the same as data.

### Notes

- Secrets appear in `config.yaml` only as `${ENV_VAR}` references; a literal value is rejected.
- Commands edit `config.yaml` in place: your comments, key order and quoting are kept.
- Supported file types: PDF, DOCX/DOCM, PPTX/PPTM, HTML, Markdown, reStructuredText,
  AsciiDoc, RTF, e-mail (`.eml`), JSON, JSON Lines, YAML and XML (flattened to `path: value`
  records), plain text and logs, and tables (CSV, TSV, XLSX, XLSM, XLS, XLSB), which are
  converted to TSV internally. Tables inside HTML and Markdown (pipe tables) are read as
  tables too: a large one repeats its header row, with its caption (such as `（単位：百万円）`),
  on every chunk, and a small one is kept whole with the text around it. Any other file is
  indexed as plain text when its first 8 KiB are text, so source code and configuration
  files need no list.

### Attributes

Attributes are facts about a document that are not in the file itself, such as a company
code or a fiscal year. Whoever publishes the files (for example the program that downloaded
them) writes them into a folder **beside** the source folder, named after it with
`.attributes` added:

```
rag/
├── data/                  the source folder (source add … rag/data)
└── data.attributes/
    ├── attributes.jsonl   required
    └── schema.json        optional
```

Every `kb sync` and `kb reindex` reads this folder and applies it if it changed; there is no
separate command, and the location cannot be changed. A source without such a folder has no
attributes. The folder is never indexed as documents, even by a source that contains it.
Files ingested into the sink have no attributes.

**Agents see every attribute.** Whatever `attributes.jsonl` holds is shown to agents with
each search result, and can go from there to the model's provider and into answers. Leave
out anything agents should not see.

- **`attributes.jsonl`** is JSON Lines: one JSON object per line, one line per document.
  `path` is required: the file's path relative to the source folder, with `/` separators.
  Every other key is an attribute:
  ```json
  {"path": "yuho/7203_トヨタ自動車/2026-03期_有価証券報告書_S100Y8NY.md", "title": "トヨタ自動車 有価証券報告書 2026年3月期", "link": "https://example.com/S100Y8NY", "sec_code": "7203", "fiscal_year_end": "2026-03-31"}
  ```
  `title` replaces the document's extracted title in search results and citations, and
  `link` (an `http` or `https` URL) becomes the citation's link. Values are a string,
  number, boolean or `null`, at most 500 characters; lists and objects are not accepted.
- **`schema.json`** says what each attribute is, in a subset of JSON Schema: per property
  a `type` (`string`, `integer`, `number` or `boolean`), optionally a `format` for strings
  (`date`, `date-time` or `uri`), an `enum` of allowed values, and a `description` (up to
  200 characters; a longer one is cut). Other JSON Schema keywords are ignored.
- **Every attribute can be a search filter** (`kb search --attr`, the MCP `attributes`
  argument); its type decides whether ranges work. A key the schema does not declare, or
  every key when there is no `schema.json`, is a string: `7203` is read as `"7203"` and
  `true` as `"true"`.
- **Reserved names.** Attribute names Smart RAG uses for its own result fields (`doc_id`,
  `chunk_id`, `kb_id`, `source_id`, `file_path`, `file_type`, `page`, `text` and a few more)
  are renamed with the prefix `_attr_`: `doc_id` becomes `_attr_doc_id`. A name of your own
  must not start with `_attr_`.
- **A mistake skips only the bad part.** A line that is not a JSON object, has no or a bad
  `path`, repeats an earlier path, or names a file the source does not have is skipped. A
  value that is nested, too long, or does not match the schema is dropped, and the rest of
  its line is kept.
- **If `attributes.jsonl` cannot be read at all** (for example while it is being rewritten),
  the attributes applied before are kept. A `schema.json` that cannot be read is ignored on
  its own. Deleting the folder removes the source's attributes at the next sync.
- **Nothing is re-extracted or re-embedded** when only attributes change, so that sync takes
  seconds.

The sync summary has one `attributes` line per source, followed by what was renamed and
skipped:

```
attributes data: 36,060 rows applied
           renamed doc_id to _attr_doc_id: Smart RAG uses the name
           3 lines skipped: not valid JSON (812, 9051, 20113)
```

### Tables

A kb can hold tables beside its documents, for questions about figures (totals, rankings,
conditions over many companies) that search answers badly. Install the `tables` extra
(`pip install 'smartrag[tables]'`) for DuckDB.

- **What is read:** `.csv`, `.tsv`, Excel (`.xlsx`, `.xlsm`, `.xls`, `.xlsb`) and SQLite
  (`.sqlite`, `.sqlite3`, `.db`). One table per CSV or TSV file, per visible sheet, per
  SQLite table (views are skipped). The first non-empty row of a CSV, TSV or sheet is its
  header.
- **Names:** the file name made safe for SQL: lower case, anything but letters (Japanese
  included), digits and `_` becomes `_`. A sheet or SQLite table adds its own name:
  `book_売上`. Column names are made safe the same way. Two files giving the same name are
  an error naming both; rename one of them.
- **Types are read from every value of a column:** integer, number, boolean, date or
  timestamp when all values read as one, else text. Thousands separators, full-width digits
  and a leading `△` or `▲` (negative) are understood; `-`, `－`, `N/A` and an empty cell are
  null. A column with a leading zero (`0123`) or mixing `7203` with `627A` stays text, so
  codes keep their form. Text files may be UTF-8, UTF-16 with a BOM, or Shift_JIS (CP932).
- **A schema** beside the file, `<file>.schema.json`, says what a table and its columns
  are, in the same JSON Schema subset as attributes plus a table `description` and a column
  `unit`; a declared `type` overrides what the values look like. For a workbook or a SQLite
  database, the file maps each sheet or table name to its schema:
  ```json
  {"description": "主要な財務数値（会社×決算期）",
   "properties": {"sec_code": {"type": "string", "description": "証券コード"},
                  "net_sales": {"type": "number", "unit": "円", "description": "売上高"}}}
  ```
- **Tables meet documents through attributes.** A column named like a document attribute of
  the same kb (`sec_code`, or `doc_id` for an attribute stored as `_attr_doc_id`) links its
  rows to the documents with that value: `table describe` and an agent's `describe_table`
  name these links, and an agent passes the values it selected to search's `attributes`
  filter. **Name the linking columns like the attributes**, or the tables stand alone.
- **Imports follow documents:** `kb sync` reads new and changed files (and those whose
  schema changed) and drops tables whose files are gone; `kb reindex --rebuild` reads every
  file again. A location that is missing, or a file that cannot be read, keeps its tables
  from the last import. The sync summary has a `tables` line.
- **Queries are read-only and confined:** no file or network access, no extensions, 2 GB
  of memory and 4 threads, one statement, 30 s.

## Extraction

The ingestion pipeline is being built piece by piece; the first piece is the table converter.

```sh
python -m smartrag.extract 見積.xlsx            # each table as TSV, under its sheet and cell range
python -m smartrag.extract 見積.csv --json      # the blocks: header, rows, source row numbers
```

CSV, TSV and Excel files become **table blocks**: Excel's own Table objects as they are,
everything else split at blank rows, with a text-only first row taken as the header and a
lone cell above a table as its title. Each block keeps its header apart from its rows, so
the chunker can break between rows and repeat the header at the top of every chunk.
CSV encodings are detected (cp932 before cp1252) and the delimiter is sniffed. Hidden sheets
are skipped unless asked for. Best effort: side-by-side tables with no blank row between
them become one block, and multi-row headers become a header plus data rows.
- Destructive commands ask first, and need `--yes` when there is no terminal.
- Exit codes: `0` success, `1` failed, `2` usage error (`kb sync` adds `3` and `130`).

## Embedding providers

A kb picks a provider and one of its models from the catalog (`provider list`,
`src/smartrag/embedding/providers.yaml`); everything else comes from the catalog:

| `provider_id` | Models | URL | Key |
|---|---|---|---|
| `gotoai` | `ruri-v3-310m@8k`, `harrier-oss-v1-0.6b@8k`, `harrier-oss-v1-0.6b@32k` | `https://embed.api.gotoai.com/v1`, or your own OumiGo deployment's | `${GOTOAI_EMBED_API_KEY}` |
| `voyage_ai` | `voyage-4`, `voyage-4-lite`, `voyage-4-large` | fixed | `${VOYAGE_API_KEY}` |
| `openai` | `text-embedding-3-small`, `text-embedding-3-large` | fixed | `${OPENAI_API_KEY}` |
| `google_gemini` | `gemini-embedding-2` | fixed | `${GEMINI_API_KEY}` |
| `cohere` | `embed-v5.0-pro`, `embed-v5.0-fast` (one vector space) | fixed | `${COHERE_API_KEY}` |
| `mistral` | `mistral-embed` | fixed | `${MISTRAL_API_KEY}` |
| `custom` | any OpenAI-compatible endpoint, described in the config | `${SMARTRAG_EMBED_BASE_URL}` | `${SMARTRAG_EMBED_API_KEY}` |

```yaml
embedding:
  provider_id: voyage_ai
  model_profile_id: voyage-4-lite
  api_key: ${VOYAGE_API_KEY}     # optional: the provider's usual variable is the default
  dimensions: 512                # optional, for a model that allows shorter vectors
```

- The index records its **vector space**: the model's compatibility id, the dimensions, and how
  queries and documents are marked. A model in another space needs `kb reindex --rebuild`; one
  in the same space (harrier `@32k` → `@8k`, `voyage-4` → `voyage-4-lite`) needs nothing.
- Only `gotoai` and `custom` take a `base_url`: `gotoai` uses GotoAI's endpoint unless the kb
  names its own OumiGo deployment (`base_url: ${GOTOAI_EMBED_BASE_URL}`, say), and `custom`
  uses `${SMARTRAG_EMBED_BASE_URL}` unless the kb names one. A cloud provider's URL is fixed,
  so its key cannot be sent elsewhere. A cloud provider without its key fails before sending anything;
  a GotoAI or custom endpoint without authentication simply gets no Authorization header.
- **Rate limits** (`kb sync`, `ingest`, `reindex`; on by default, `--adapt-to-rate-limit=false`
  turns it off): a 429, or GotoAI's 503 while a model starts, is waited out (`Retry-After`, or
  a backoff doubling from 2 s to 60 s, for up to 10 minutes per request); a request still
  refused after a minute is split in halves, and later ones stay that small; fewer requests
  are kept in flight. The progress line shows each wait, the report counts them. Search does
  not wait: it falls back to keyword results at once.
- `custom` also states `model_canonical_name`, `dimensions`, `max_input_tokens` and how it
  marks queries: `dialect: openai_plain` (default), `openai_input_type`, or `openai_prefix`
  with `prefix: {query: "…{text}", document: "…{text}"}`.

## Web API (query plane)

| Method & path | Purpose |
|---|---|
| `GET /v1/sources` | What is indexed, filterable fields, freshness (no URIs, no credentials) |
| `POST /v1/search` | Natural-language search: snippets, ids, citations; filters, cursors, facets |
| `GET /v1/search?q=` | The same for the search box: one result per document, bookmarkable |
| `GET /v1/chunks/{chunk_id}` | Read with `scope=chunk\|neighbors\|section\|document`, paged by `max_chars` |
| `GET /v1/documents/{doc_id}` | Metadata and outline; text in pages with `include=text` |
| `POST /v1/feedback` | `click` / `relevant` / `irrelevant` for a `query_id` |
| `GET /healthz`, `/readyz`, `/version` | Ops |

- Errors always look like `{"error": {"code", "message", "details"}}`.
- A chunk from an older document version returns `410 chunk_superseded`, with the current version.
- `X-SmartRAG-On-Behalf-Of: <user>` names the end user a gateway or UI acts for; it is logged.

Admin operations (sources, sync, jobs, index, query logs, eval) are **not** part of
the Web API by design: they run through the `smartrag` CLI on the operator host, and the
query server holds no source credentials.

## Web console

`smartrag serve` starts a web console for kb owners on its own port, separate from the
query plane's:

```sh
smartrag serve --home ~/.smartrag
# Web console: http://127.0.0.1:8610/?token=…
```

Open the printed address to sign in; the token is exchanged for a session cookie and leaves
the address bar. An address without the token shows a box to enter it. The console's pages
are in Japanese. So far:

- **知識ベース一覧** (kbs): each kb with its state (正常, 使用中 and by which command,
  設定エラー and why). Each kb's id opens its page.
- **知識ベースを新規作成** opens, in a new tab, the page that creates a kb as `kb new` does:
  基本情報 (id, title, description, local or remote) and 埋込APIプロバイダー (the provider,
  its model, and for a custom endpoint its URL, key variable, dimensions and input limit)
  and チャンク設定 (the three chunk sizes).
  After 作成 the tab shows the new kb's page. There, 基本情報's 編集 makes the title and
  description editable, and the provider and model can be changed until the first sync, as
  `kb set` does. データソース lists the kb's sources, and データソースを追加 adds one as
  `source add` does: an id, a folder on the server (typed, or picked in a folder browser)
  with its attributes folder `<folder>.attributes/` shown and checked (a missing one is fine),
  and the file types to take (all by default), which become include or exclude patterns.
  Until a source's first indexing, its row offers 対応ファイル種類を編集 and リストから削除;
  after it, the row shows how many documents it has in the index.
  インデックス builds and updates the index as `kb sync` and `kb reindex --rebuild --from-scratch` do, in
  the background, with a progress bar updated every 10 seconds, 中止, and the history of
  every run from `history.db` (times in JST), 25, 50 or 100 rows a page. スケジュール is still to come.
- **設定情報** (settings): the kbs' home folder in effect. The console never shows
  environment variables or their values.

| Option | Variable | Default | Meaning |
|---|---|---|---|
| `--console=true\|false` | `SMARTRAG_CONSOLE` | `true` | Start the console. `false` leaves nothing to serve until the query plane is served |
| `--console-port PORT` | `SMARTRAG_CONSOLE_PORT` | `8610` | The console's port; it must differ from `--port` |
| – | `SMARTRAG_CONSOLE_TOKEN` | generated at each start | The token, at least 32 characters. When set, `serve` prints the address without it |

- **Loopback only, always with a token.** Whoever holds the token can do what
  `smartrag run` can, with the rights of the `serve` process. The token lives only in that
  process: restart `serve` to change it, which signs every browser out.
- **From another machine:** an SSH tunnel, to any local port:
  `ssh -L 9000:127.0.0.1:8610 server`, then open `http://localhost:9000/?token=…`.
- The console accepts only loopback names in `Host`, and a change only from its own
  origin. Its pages may not be framed.
- A busy port exits 1 with nothing started; a bad option or setting exits 2.

## MCP server (agents)

```sh
smartrag mcp [--env FILE] [--home DIR] [--allow-kb ID]...     # MCP over stdio; spawned by the MCP host
```

| Tool | Purpose |
|---|---|
| `list_kbs()` | The usable kbs: `kb_id` and description only |
| `describe_sources(kb_id)` | Sources, file types, date range, last sync; each source's attributes and what they mean; the filters `search` accepts |
| `search(kb_id, query, k, cursor, source, file_type, modified_after, modified_before, attributes, partition_by, top, compact)` | Hybrid search: passages with snippets and citations, never an answer. `attributes` filters on attributes: a value, a list, or `{from, to}`. `partition_by` gives each value's best `top` passages ([Partitioned search](#partitioned-search)); results are then compact unless `compact` is false |
| `read(kb_id, chunk_id, scope, cursor)` | A passage widened to `neighbors`, its `section` or the `document`, in pages |
| `list_tables(kb_id)` | The kb's [tables](#tables): name, meaning, rows, columns, file |
| `describe_table(kb_id, table)` | Columns with type, unit, meaning and profile; links to document attributes; sample rows |
| `query(kb_id, sql, max_rows)` | One read-only SQL statement: columns, rows (100 by default, 1,000 at most), how many rows it produced, and the tables it read, to cite |

- **Read-only.** Agents never sync, ingest or change a kb.
- **Agents see only usable kbs:** local, with at least one indexed document or table, built
  with the configured model's vector space, and with a description. The set is fixed at startup (it is
  in the server instructions and the `kb_id` enum) and re-checked on every call; any other
  kb id is refused as `not_found`. `--allow-kb` narrows it further.
- **Citations carry the document's full path** (`file_path`), unless the kb's config sets
  `agent.show_paths: false`, and its `link`; error messages never carry paths. Titles are
  cut to file names. Compact results carry neither attributes nor `file_path`; `read`
  gives both.
- **Agents see every attribute** of a document, as the publisher wrote it (see
  [Attributes](#attributes)).
- **Table citations** name each table's file: its full path, or its file name only when the
  kb hides paths.
- **Embedding endpoint down:** keyword results, with `search_mode` `keyword`. A query waits
  at most 10 s with one retry; after a failure the vector side is skipped for 60 s.
- Always starts, even with no home or no usable kb. stdout carries only the protocol; logs
  go to stderr at warning level, without query text.

## Layout

```
src/smartrag/
  models.py        request/response schemas (the contract)
  errors.py        errors with stable codes
  paging.py        opaque cursors bound to their request
  engine/          RetrievalEngine protocol; in-memory engine + sample corpus for tests
  kb/              knowledge bases: home, config.yaml schema, lock, sources (core library)
  extract/         source files to text; tabular.py: CSV/TSV/Excel to TSV table blocks
  chunking.py      units to chunks; index/: SQLite store and bigram lexify
  embedding/       provider catalog, resolve, dialects (marking, wire), the HTTP embedder
                   kb/sync.py: the sync
  search/          kb search (hybrid, RRF, paging), kb read and kb describe
  tables/          table files read and imported into DuckDB at sync; read-only SQL
  agent/           the agent's view: usable kbs, results without paths, fast-failing embedders
  mcp/             MCP server over agent/ (`smartrag mcp`)
  api/             FastAPI app: query routes, ops routes, error shape
  console/         the web console: pages over the core library, sign-in and its guard
  cli/             `smartrag run` (kb, source, table, provider), `smartrag serve`, `smartrag mcp`
```
