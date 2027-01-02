# Smart RAG

A knowledge source any agent can use. **Search returns evidence** (snippets, stable ids,
citations); the agent, or a person at the search box, writes the answer.

Status: **pre-alpha** (0.1.x). Working today:

- **Knowledge bases (kbs)** over local folders and files, managed with
  `smartrag run kb|source`. `kb sync` builds an SQLite index: exact-term search (BM25)
  and vectors from a catalog of embedding providers. It reads PDF,
  Office, HTML, Markdown and other markup, RTF, e-mail, JSON/YAML/XML, CSV/TSV/Excel and any
  other text file.
- **Search and reading** with `kb search` and `kb read`, and for agents with `smartrag mcp`,
  or [over HTTP](#over-http) from other machines.
- **Remote kbs**: kbs that [another Smart RAG server](#remote-kbs) holds and searches.
- **A web console** for kb owners, `smartrag serve`: create kbs, add sources, build and
  update indexes.

Still to come: schedules in the console, `doc list|show`,
`kb export|import|eval|doctor`, and PostgreSQL.

## Run

```sh
uv venv --python 3.12 && uv pip install -e '.[dev]'
.venv/bin/pytest
```

`serve` binds a loopback address only (`127.0.0.1`, `::1` or `localhost`). Its
[MCP endpoint](#over-http) does not authenticate callers: access from other machines goes
through a proxy or gateway in front of it, which handles TLS and API keys. Its web console needs a token and is never put behind a
gateway (see [Web console](#web-console)).

## Knowledge bases

A first kb, from creation to search:

```sh
smartrag run kb new --kb legal --title 法務ナレッジベース --description "契約書と社内規程"
smartrag run source add --kb legal --source kitei ~/Documents/規程 --include '*.pdf'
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
| `--name=true\|false` | An on/off setting. It always takes a value: `--allow-missing=true` (or `--allow-missing true`); a bare `--allow-missing` is an error |
| `--dry-run`, `--yes` | A switch: give it to turn it on, with no value |

Quote any value that contains spaces, `*`, `!` or `$` in single quotes (`'*.pdf'`), so the shell passes it unchanged.

### General form

```
smartrag run [--env FILE] [--home DIR] [--project N] [--format text|json] SUBJECT VERB [OPTIONS] [ARGUMENTS]
smartrag mcp [--env FILE] [--home DIR] [--project N]
smartrag serve [--env FILE] [--home DIR] [--project N] [--host HOST]
               [--mcp=true|false] [--port PORT] [--console=true|false]
               [--console-port PORT] [--kb-pages-only=true|false]
               [--log-level LEVEL] [--exit-with-parent=true|false]
smartrag version
```

- `--env`, `--home`, `--project` and `--format` belong to `run` and go **before** the subject:
  `smartrag run --home ./raghome kb list`, not `smartrag run kb list --home ./raghome`.
- `--env FILE` reads environment variables (provider keys, `SMARTRAG_*` settings) from a
  file before anything else: one `NAME=VALUE` per line, `#` comment lines, an optional
  `export `, and values in quotes taken as written. An unquoted value ends at ` #`. A
  variable already set in the environment wins over the file. A malformed line stops
  `run` and `serve` with exit 2, naming the line; `mcp` reports it on stderr and starts
  without the file.
- `--home DIR` is the folder that holds all projects and their kbs. Without it:
  `$SMARTRAG_HOME`, else `~/.smartrag`.
- `--project N` selects the project, a non-negative integer; the default is 0. A kb
  belongs to one project and lives in `<home>/<N>/<kb id>/`, so a kb id is unique within
  its project only. A project is only this folder level: [`project list`](#project-list)
  shows the ones there are, and `kb new` creates the folder when it is missing. Someone who works alone never needs
  the option. For `smartrag serve` it is different: without it, every project
  is served.
- `--format text` (default) prints for people, errors on stderr. `--format json` prints one
  JSON document on stdout, also for a failure (`{"error": {"code", "message", "details"}}`);
  `kb sync` and `kb reindex` print [one per line](#kb-sync). A wrong command line (exit 2) is
  reported as text on stderr in both formats.
- Everything after the verb (its options and arguments) may come in any order.
- `--kb ID` is required by every command that acts on one kb, even when the project holds
  only one kb.
- **Ids** (kb, source): 1–64 characters of lowercase letters, digits, `-` and `_`, starting
  with a letter or a digit.
- **Confirmation:** `kb remove`, `source remove` and `kb reindex` ask before
  deleting or rebuilding. With `--format json`, or when stdin is not a terminal, nobody can
  answer, so the command fails unless you pass `--yes`.

**Exit codes**

| Code | Meaning |
|---|---|
| 0 | Done (a search with no results is also 0) |
| 1 | Failed; the message says why. `kb sync` also exits 1 when a source was unavailable; the other sources are synced. `source test` also exits 1 when the source's location is missing or cannot be read |
| 2 | The command line is wrong: an unknown option, a missing required option, a bad value |
| 3 | `kb sync`, `kb reindex` only: done, but some files were skipped or failed |
| 130 | `kb sync`, `kb reindex` only: interrupted (Ctrl-C). `kb sync` continues where it stopped when run again; `kb reindex` starts from the beginning |

### Home layout

```
<home>/
├── 0/                      project 0, the default
│   └── legal/              one kb; the folder name is its id
│       ├── config.yaml     its title, description, embedding model, chunk sizes and sources
│       ├── index.db        documents, extracted text, chunks, vectors, keyword index;
│       │                   made by the first sync
│       ├── history.db      one row per sync or reindex
│       ├── smartrag.lock   only while a command changes the kb
│       ├── runs/           the full report of each run
│       └── cache/          vectors ready for search; made again when missing
└── 7/                      another project
```

A kb's files stay in its folder, and the files of its sources stay where they are. `index.db`
holds the full text of the documents, so protect the home as you protect them.

### Versions

An index works with the version of Smart RAG that built it, compared by its first two
numbers: an index built by 0.1.0 works with every 0.1.x, and with no 0.2.x. With another
version, `kb sync`, `kb search`, `kb read`, `kb describe` and the agent tools do not use it:
the commands fail with `version_mismatch`, and agents do not see the kb. Smart RAG never
converts an index. `kb reindex` builds a new one from the sources, embedding every chunk again.

`kb list`, `kb status`, `kb set`, `kb remove` and the `source` commands keep working on such a
kb. `kb list` and `kb status` show the mismatch.

### Commands at a glance

| Command | What it does |
|---|---|
| [`project list`](#project-list) | List the projects of the home |
| [`kb list`](#kb-list) | List the kbs of one project |
| [`kb new`](#kb-new) | Create a kb |
| [`kb set`](#kb-set) | Change a kb's title, description or hidden attributes, or its provider and model before the first sync |
| [`kb verify`](#kb-verify) | Test the kb's embedding provider, or a remote kb's server, with one request |
| [`kb status`](#kb-status) | Show a kb's settings, index and warnings |
| [`kb describe`](#kb-describe) | Show what a kb holds: its sources, documents and attributes |
| [`kb remove`](#kb-remove) | Delete a kb |
| [`kb sync`](#kb-sync) | Index the sources' new and changed files, remove deleted ones |
| [`kb reindex`](#kb-reindex) | Build the whole index again |
| [`kb search`](#kb-search) | Search a kb |
| [`kb read`](#kb-read) | Read a search result with its context |
| [`source list`](#source-list) | List a kb's sources |
| [`source add`](#source-add) | Register a folder or file for `kb sync` to follow |
| [`source set`](#source-set) | Change a source's patterns, location or credentials |
| [`source remove`](#source-remove) | Unregister a source and remove its documents |
| [`source test`](#source-test) | Show which files a sync of a source would read |
| [`provider list`](#provider-list) | List the embedding providers and models |

### project commands

#### `project list`

```
smartrag run project list
```

Lists every project of the home and how many kbs it holds, one without kbs included.
`--project` makes no difference here.

```sh
smartrag run project list
smartrag run --format json project list
```

### kb commands

#### `kb list`

```
smartrag run kb list
```

Lists the kbs of one project, 0 unless `--project` names another, as a table: id, title, kind (`local` or `remote`), number of
sources, and state. The state is `ok`; `locked` (a sync or another writing command is running
on the kb); `config_error`, followed by what is wrong in its `config.yaml`; or
`version_mismatch`, when its index needs a [reindex](#versions).

```sh
smartrag run kb list
smartrag run --project 7 kb list
smartrag run --format json kb list
```

#### `kb new`

```
smartrag run kb new --kb ID [--title TEXT] [--description TEXT]
                    [--provider PROVIDER_ID] [--model MODEL_PROFILE_ID]
                    [--base-url URL] [--api-key-env VAR] [--dimensions N] [--max-input-tokens N]
                    [--embedding-dialect DIALECT]
                    [--chunk-target-tokens N] [--chunk-max-tokens N] [--chunk-min-tokens N]
smartrag run kb new --kb ID [--title TEXT] [--description TEXT]
                    --remote URL [--token-env VAR] [--remote-kb REMOTE_ID]
```

Creates `<home>/<project>/ID/` with `config.yaml` and, for a local kb, `cache/` and `runs/`.
The first form makes a **local** kb: the index is built and kept on this machine.

| Option | Default | Meaning |
|---|---|---|
| `--kb ID` | required | The new kb's id, also its folder name. Fails if the kb exists |
| `--title TEXT` | the id | Display name |
| `--description TEXT` | empty | What the kb contains, at most 300 characters. Agents choose a kb by it and do not see a kb without one; set it later with `kb set` |
| `--provider PROVIDER_ID` | `gotoai` | Local kb: the embedding provider, from `provider list` |
| `--model MODEL_PROFILE_ID` | `ruri-v3-310m@8k` | Local kb: one of that provider's models, from `provider list`; for `custom`, the model name the endpoint takes |
| `--base-url URL` | `${SMARTRAG_EMBED_BASE_URL}` | `custom`: the endpoint's URL, or a `${VAR}` reference. Every other provider's URL is fixed |
| `--api-key-env VAR` | the provider's usual variable | The environment variable that holds the provider's key (the name, not the key) |
| `--dimensions N` | the model's | Shorter vectors, for a model that allows them; required for `custom` |
| `--max-input-tokens N` | – | `custom`, required: the model's input limit in tokens |
| `--embedding-dialect DIALECT` | `openai_plain` | `custom`: how the endpoint tells queries from documents. `openai_plain`: it does not; `openai_input_type`: by an `input_type` field, as OumiGo does. A third one, `openai_prefix`, is set in `config.yaml` ([Embedding providers](#embedding-providers)) |
| `--chunk-target-tokens N` | 500 | Local kb: the chunk size aimed at, in tokens (50–8000) |
| `--chunk-max-tokens N` | 768 | Local kb: the largest chunk (50–8000), not less than the target. With its heading path (up to half as much again) it must fit the model's input limit, so at most 5461 for an 8k model |
| `--chunk-min-tokens N` | 80 | Local kb: the smallest chunk (50–8000), not greater than the target |
| `--remote URL` | – | Makes a **remote** kb instead: the full `https://` address of its project on the server that holds it, ending in `/v1/projects/<N>/mcp` |
| `--token-env VAR` | – | Remote kb, when its server needs a token: the name of the environment variable that holds your token for that server (the name, not the token) |
| `--remote-kb REMOTE_ID` | the `--kb` id | Remote kb: the kb's id on that server |

See [Remote kbs](#remote-kbs).

```sh
smartrag run kb new --kb legal --title 法務ナレッジベース --description "契約書と社内規程"
smartrag run kb new --kb edinet --provider gotoai --model harrier-oss-v1-0.6b@32k
smartrag run kb new --kb own --provider custom --model bge-m3 --base-url http://127.0.0.1:9000/v1 \
                    --api-key-env MY_EMBED_KEY --dimensions 1024 --max-input-tokens 8192
smartrag run kb new --kb hq-legal --remote https://rag.example.com/v1/projects/0/mcp \
                    --token-env HQ_RAG_TOKEN --remote-kb legal
```

#### `kb set`

```
smartrag run kb set --kb ID [--title TEXT] [--description TEXT]
                    [--hide-attribute NAME ...] [--show-attribute NAME ...]
                    [--provider PROVIDER_ID] [--model MODEL_PROFILE_ID]
                    [--base-url URL] [--api-key-env VAR] [--dimensions N] [--max-input-tokens N]
                    [--embedding-dialect DIALECT]
                    [--chunk-target-tokens N] [--chunk-max-tokens N] [--chunk-min-tokens N]
```

Changes `config.yaml`, keeping the file's comments and formatting. Give at least one option.

- `--title`: the display name; not empty. Spaces and line breaks collapse to single spaces.
- `--description`: at most 300 characters; `--description ""` empties it, which hides the kb
  from agents.
- `--hide-attribute`, `--show-attribute`: which [attributes agents see](#hidden-attributes);
  repeatable.
- `--provider`, `--model`, the endpoint options and the chunk sizes (as for `kb new`): only
  until the kb's first sync, since an index holds the vectors of one model, cut by one set
  of sizes. A provider or model left out
  stays as it is. When the provider stays, its other settings stay too; when it changes,
  only `parallelism` is kept. To change them later, edit `config.yaml` and run
  [`kb reindex`](#kb-reindex).

```sh
smartrag run kb set --kb legal --description "契約書と社内規程。判例は含まない。"
smartrag run kb set --kb legal --hide-attribute file_path --hide-attribute attribution
smartrag run kb set --kb legal --provider voyage_ai --model voyage-4-lite
```

#### `kb verify`

```
smartrag run kb verify --kb ID
```

Sends one short test text to the kb's embedding provider and checks the URL, the API key,
the model and the vector size. It sends a few tokens, so a cloud provider bills a negligible
amount. For a [remote kb](#remote-kbs) it calls the kb's server instead and checks the address,
the token and that the server offers the kb. Exit 1 says what failed.

```sh
smartrag run kb verify --kb edinet
```

#### `kb status`

```
smartrag run kb status --kb ID
```

Shows the kb's settings, sources, index size and last sync, the version of Smart RAG that
built the index, whether a command holds its
lock, which environment variables it needs and whether they are set, and warnings. Makes no
network calls.

`vecspace` is the index's vector space, `model|dimensions|marking`: the model whose
vectors these are (the original model's name, which an identical mirror shares), their
length, and how a text is marked as a query or a document. Vectors can be compared only
within one vecspace, so a kb can move to another model in the same vecspace and keep its
vectors; any other move needs `kb reindex`.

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
at most 10 distinct values has them listed; `--format json` lists up to 50. A number or date
attribute has its range, and an attribute that some documents lack says how many: a filter on
it leaves those out. Files that no search finds are counted by why. Makes no network calls.

```
source data
  location    /data/EDINET_DATA/rag/data (local_folder)
  documents   36,063: md 36,017, pdf 46; modified 2022-10-13 to 2026-11-18
  not found   12 no text in it, such as a scanned PDF
  attributes  36,063 rows from /data/EDINET_DATA/rag/data/.attributes, applied 2026-11-24T07:27:56+00:00
    sec_code         string     4-character 証券コード, e.g. 9064 or 627A
    fiscal_year_end  date       Last day of the fiscal year
                                2022-03-31 to 2026-09-30; 46 documents without it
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

Deletes the folder `<home>/<project>/ID/`: its config and its index. The files of its sources are
never touched. Asks first; `--yes` skips the question.

A kb is either deleted or left as it was. While a sync or a reindex runs on it, or on Windows while a
search has its files open, the command fails with `kb_locked`.

```sh
smartrag run kb remove --kb old-test --yes
```

#### `kb sync`

```
smartrag run kb sync --kb ID [--source SID] [--dry-run]
                     [--embedding-parallelism N] [--adapt-to-rate-limit=true|false]
                     [--refresh SECONDS] [--exit-with-parent=true|false]
```

Brings the index in line with the sources. It asks each source what changed since the last
sync and processes only that:

| A file is | What the sync does |
|---|---|
| New | Reads, extracts, chunks and embeds it |
| Changed: its size or modification time differs | Reads it. If its bytes are the same as before, nothing more is done. Otherwise the whole document is extracted and embedded again |
| Unchanged | Nothing: the file is not opened |
| Gone, or no longer matching the source's `include`/`exclude` patterns | Removes its document |

Documents of sources no longer registered are removed too. A file that could not be indexed
(skipped or failed) is not tried again until it changes. An interrupted sync (exit 130)
continues where it stopped when run again. Before any file, it reads each source's
attributes folder and applies it if it changed (see [Attributes](#attributes)).

**A source that cannot be read.** When a source's folder does not exist, for example a
share that is not mounted, the sync reports it, removes nothing of that source, goes on
with the other sources, and ends with exit code 1. When only one of its subfolders cannot
be read, nothing of that source is removed either, but the exit code does not change. A folder that exists and is empty is
taken as it is: every document of that source is removed. A share that leaves an empty
mount folder behind while it is not mounted looks exactly like that, so mount it before a
sync.

If the storage stops answering during a sync, the read is tried again: by default 3 times,
15 seconds apart. If that does not help, the sync leaves the rest of that source for the
next sync, goes on with the other sources, and ends with exit code 1. No file is recorded
as failed because of it. A file that is gone or that may not be read is not waited for.

**Large files.** A file over 128 MB is skipped, and the report says so. The limit is on the
original file, not on its text. When you raise the limit, the next sync takes the files it
now allows. A file already in the index stays there until it changes.

| Variable | Default | Meaning |
|---|---|---|
| `SMARTRAG_MAX_DOCUMENT_SIZE_MB` | `128` | The largest file a sync takes, in MB |
| `SMARTRAG_STORAGE_RETRIES` | `3` | How often a read is tried again when the storage does not answer. `0`: never |
| `SMARTRAG_STORAGE_RETRY_WAIT_SECONDS` | `15` | The wait before each of these tries |

**Chunk settings.** An index is built with one set of chunk sizes, and `kb set` changes
them only before the first sync. If they are changed in `config.yaml` afterwards, `kb sync`
stops and names `kb reindex`. Search keeps using the old index until the reindex
has swapped the new one in.

| Option | Default | Meaning |
|---|---|---|
| `--source SID` | all sources | Sync only this source. Documents of other sources are left as they are |
| `--dry-run` | off | List the sources, extract and chunk the new and changed files, and report documents, chunks and estimated tokens. Calls no embedding endpoint and writes nothing |
| `--embedding-parallelism N` | `$SMARTRAG_EMBEDDING_PARALLELISM`, else the kb's `embedding.parallelism` (1 unless set) | Embedding requests in flight at once (1 to 4), each in its own worker process. Raise it for a remote endpoint, so the GPU does not wait for the network. 4 is a hard limit, wherever the value comes from. The variable sets it for every kb on the host, also for the web console's tasks; it can come from an `--env` file |
| `--adapt-to-rate-limit=true\|false` | `true` | `true`: wait out rate limits (429, or 503 while a model starts), as described under [Embedding providers](#embedding-providers). `false`: stop at the first one |
| `--refresh SECONDS` | `1` | How often the progress bar is redrawn (at least 0.1) |
| `--exit-with-parent=true\|false` | `false` | `true`: stop cleanly when stdin closes. For a parent program that starts the sync and may exit, such as an agent application like Kari |

Output: on a terminal, a progress bar on stderr, then a summary:

```
[######----------------------------------]   15.5%  5600 / 36063  01:12:09 / 06:33:10  52.4M tokens  43.6M/h
```

That is files done / files to process (the new and changed ones), time elapsed / estimated
time left, the tokens sent for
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
smartrag run kb sync --kb legal --source kitei                # one source only
```

#### `kb reindex`

```
smartrag run kb reindex --kb ID [--reuse-unchanged=true|false] [--yes] [--dry-run] [COMMON]
```

Reads every file of the kb's sources again and builds a complete new index beside the live
one, then swaps it in. Search keeps using the old index meanwhile. Asks first; `--yes`
skips the question. This is how a kb moves to:

- a model in another vector space, or other chunk sizes: change them in `config.yaml` first;
- the running version of Smart RAG, when [another one](#versions) built its index.

`COMMON` is `--embedding-parallelism N`, `--adapt-to-rate-limit=true|false` and
`--exit-with-parent=true|false`, as for `kb sync`.

| Option | Default | Meaning |
|---|---|---|
| `--reuse-unchanged=true\|false` | `false` | `false`: every chunk is embedded again, at the full embedding cost. `true`: a chunk whose text is the same as in the old index keeps its vector, and only the others are embedded. Refused when the old index is in another vector space or of another version, since none of its vectors could be used |
| `--dry-run` | off | Report the work, with `--reuse-unchanged=true` also how many vectors would be reused; change nothing |

- **If it fails or is interrupted,** the old index stays in use and the new one is discarded:
  the next `kb reindex` starts from the beginning.
- **Every source must be readable.** If a source is unavailable, or a folder in it cannot be
  read, the reindex stops before it embeds anything, because the new index would lack those
  documents. Make it readable, exclude the folder, or remove the source.

```sh
smartrag run kb reindex --kb legal --dry-run
smartrag run kb reindex --kb legal --yes
smartrag run kb reindex --kb legal --reuse-unchanged=true --yes
```

#### `kb search`

```
smartrag run kb search --kb ID QUERY [-k|--limit N] [--page N | --cursor TOKEN]
                       [--group-by chunk|document] [--max-per-doc N] [--source SID]…
                       [--type EXT]… [--path PREFIX] [--document TEXT]
                       [--modified-after DATE] [--modified-before DATE] [--attr FILTER]…
                       [--include highlights|text]… [--snippet-chars N]
                       [--partition-by KEY [--top T]] [--compact=true|false]
```

Returns ranked passages (chunks) with snippets and citations. It returns evidence, never an
answer.

| Option | Default | Meaning |
|---|---|---|
| `QUERY` | required | Exact terms in double quotes, a meaning without quotes, or both: see [Query language](#query-language). Put the whole query in single quotes for the shell: `'"年次有給休暇" 繰り越しの手続き'` |
| `-k`, `--limit N` | `10` | Results per page, 1–50; 1–100 for compact results |
| `--page N` | `1` | Page number. Use either `--page` or `--cursor`, not both. Pages reach the best 200 results, or 10,000 with `--partition-by` |
| `--cursor TOKEN` | – | The `next_cursor` of a previous `--format json` result: the next page of exactly that search. For programs |
| `--group-by` | `chunk` | `chunk`: passages; `document`: one result per document |
| `--max-per-doc N` | `3` | The best N passages (1–50) of each document come first, so that one long document cannot fill the page; the others follow after those of all documents |
| `--source SID…` | all | Only these sources. Repeat for several: any of them |
| `--type EXT…` | all | Only these file types, by extension without the dot: `pdf`, `md`, `docx`. Repeat for several: any of them |
| `--path PREFIX` | – | Only files whose path inside their source's folder starts with `PREFIX`; end it with `/` to mean a folder. The text output prints `SID/PATH`: give only the `PATH` part. For `kitei/人事/就業規則.pdf`, that is `--path 人事/` |
| `--document TEXT` | – | Only documents whose file name or title contains `TEXT`. Width, case and spaces make no difference: `--document 就業規則.pdf` |
| `--modified-after DATE` | – | Files last modified at or after `DATE` (local time): `2026-04-01`, `2026-04-01T09:00:00` or `"2026-04-01 09:00:00"` |
| `--modified-before DATE` | – | Files last modified before `DATE` (not including it) |
| `--attr FILTER…` | – | Attributes, see below |
| `--include highlights\|text…` | none | Extra fields: `highlights` (the start and end of each match in the snippet, for programs), `text` (the whole chunk). Repeat for both. Not with compact results |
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

##### Query language

| Query | Finds |
|---|---|
| `"年次有給休暇"` | Passages that contain 年次有給休暇 |
| `"休暇" AND "賃金"`, or `"休暇" "賃金"` | Passages that contain both |
| `"休暇" OR "休業"` | Passages that contain either |
| `("休暇" OR "休業") AND "賃金"` | Passages that contain 賃金 and one of the others |
| `休んだ日の給料はどうなるか` | The passages closest in meaning |
| `"休業" 休んだ日の給料はどうなるか` | Passages that contain 休業, those closest in meaning first |

- **Quoted terms are a condition.** Every result contains them, and a term the kb does not
  have finds nothing. A condition is met within one passage (chunk), not across a document.
- **Unquoted text is a meaning.** It only ranks, so it always finds the nearest passages,
  even when none of them fits.
- **`AND`, `OR` and parentheses** combine quoted terms only, in capitals. `AND` and `OR`
  together need parentheses. There is no `NOT`. A query that breaks these rules is refused
  with what to write instead.
- **What a term matches:** the passage's text, its table header and its headings; not the
  file name, the title or the attributes (use `--document`, `--path` and `--attr`). Full and half width,
  upper and lower case, and line breaks inside a Japanese word make no difference. Latin
  words and numbers match whole: `"AI"` does not find `maintain`, nor `"29条"` 129条.
- **Score:** with a meaning, the cosine similarity to it; with quoted terms alone, BM25 over
  the terms. The output says which (`by meaning`, `by keyword`). The two are never mixed and
  cannot be compared.

##### Partitioned search

A search ranks everything the filters leave and returns the best passages overall, so a
few documents with strong passages can fill every page. `--partition-by KEY` splits the
documents by a key and lets each value contribute its best `--top` passages: with
`--partition-by sec_code`, one passage per company, for every company the filters leave.

- The key is any attribute the kb has, or `source`. Documents without a value for it are
  left out, and the output counts them.
- The output also gives the number of documents for each value (`partitions.values` in
  JSON), most first and at most 50 values. With quoted terms, only the documents that have
  them count.
- With a list for the key in `--attr` (a list of companies chosen elsewhere, say), the
  partitions are those values; the output names the values that have no documents.
- Results keep one score across all partitions, so a company whose best passage ranks 40th
  overall comes after one whose best ranks 3rd. Pages run through every partition, in that
  order, to a depth of 10,000 results.
- `-k`, `--group-by` and `--max-per-doc` apply as usual: `--group-by document --top 2`
  gives each company's two best documents.
- Results are compact unless `--compact=false`.

A partitioned search ranks every passage the filters leave, so over a large kb it takes longer
than an ordinary one.

Text output, per result: its rank, its partition value in brackets when partitioned,
title, page or sheet location, outline path (OPath) and score; the snippet; the source and file path and
the `chunk` id (for `kb read`); the link and attributes, if any. A compact result has its
page and last heading, the snippet, and the `chunk` id with the link. With quoted terms or
filters, the first line says how many passages and documents meet them. The snippet is the part
of the passage that shows the most of the query, a quoted term first. When the embedding
endpoint cannot be reached, a query with quoted terms is ranked by them alone and a `note:`
line says so; a query without any fails.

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
| `--max-chars N` | `4000` | Characters per page, 200–100,000. Pages break between chunks; a single longer chunk is cut, and the output says so |
| `--page N` / `--cursor TOKEN` | page 1 | As for `kb search`. These are parts of the reading, not pages of the document |

The citation gives the document's pages from the first chunk returned to the last; `asked_for`
(in JSON) gives those of the chunk asked for, which may stand in another part.

```sh
smartrag run kb read --kb edinet --chunk d_ae50b334255c36406537:7a7b5aa3299b3646 --scope section
smartrag run kb read --kb edinet --chunk d_ae50b334255c36406537:7a7b5aa3299b3646 --scope document --page 2
```

### source commands

A **source** is a folder (or one file) that `kb sync` follows, with its subfolders. Smart
RAG reads the files where they are and copies nothing.

A source names its storage by three settings, which are the keys of its entry in the kb's
`config.yaml`:

| Setting | Meaning |
|---|---|
| `dialect` | The kind of storage. This package has one, `local_folder`: a folder or file of the local file system, which includes a mounted share |
| `location` | Where the source is in that storage, in the dialect's own keys. `local_folder` has one key, `path` |
| `credentials` | What the dialect needs to sign in. `local_folder` takes none: the file permissions of the process decide what can be read |

```yaml
sources:
  - id: kitei
    dialect: local_folder
    location:
      path: /home/me/Documents/規程
    include:
      - '*.pdf'
    exclude:
      - drafts/
```

A config file with `version: 1` was written by Smart RAG 0.0.x and is refused: make the kb
again.

#### `source list`

```
smartrag run source list --kb ID
```

Lists the kb's sources as a table: id, dialect, location (marked `missing` if it cannot be
opened now), the include and exclude patterns, and its documents in the index (`-` before
the first sync). Credentials are shown as stored, that is as `${VAR}` references. The last
line lists the patterns that are always left out.

#### `source add`

```
smartrag run source add --kb ID --source SID PATH
                        [--include PATTERN]… [--exclude PATTERN]… [--allow-missing=true|false]
smartrag run source add --kb ID --source SID --dialect DIALECT --location JSON [--credentials JSON]
                        [--include PATTERN]… [--exclude PATTERN]… [--allow-missing=true|false]
```

Registers a new source. The next `kb sync` indexes it. The first form is the short form
for a local folder or file; the second names the dialect and gives its location as one
JSON object.

| Option | Default | Meaning |
|---|---|---|
| `PATH` | | A local folder or a file: a path (`~/Documents/規程`) or a `file://` URI. The same as `--dialect local_folder --location '{"path": "PATH"}'`. It is stored as a plain absolute path |
| `--source SID` | required | The new source's id |
| `--dialect DIALECT` | | The kind of storage: `local_folder` |
| `--location JSON` | | One JSON object with the dialect's location keys: `'{"path": "/srv/share/manuals"}'` |
| `--credentials JSON` | none | One JSON object with the dialect's credential keys. A secret is a `${VAR}` reference, never the value; `local_folder` takes none |
| `--include PATTERN…` | all files | Only files that at least one of these patterns matches |
| `--exclude PATTERN…` | none | Leave out what any of these patterns matches, even if included |
| `--allow-missing=true\|false` | `false` | `true`: do not open the storage to check it, e.g. for a share that is not mounted now |

- Give either `PATH`, or `--dialect` with `--location`. An unknown dialect, a key the
  dialect does not know, or a value that is not a JSON object exits 2.
- A local location cannot be inside the kb's own folder, and a location cannot already be
  another source of the kb.
- Write JSON in single quotes, so that the shell leaves `${VAR}` as it is.
- Subfolders are always included. For only the files directly in the folder, add
  `--exclude '*/'`.

**Patterns** are written as in a `.gitignore` file and matched against each file's path
relative to the source's location, with `/` separators. Upper and lower case are not told
apart.

| Pattern | Matches |
|---|---|
| `*.pdf`, `tmp*`, `.git` | No `/` in it: a file or folder of that name at any depth |
| `drafts/old`, `/build` | A `/` inside or at the start: relative to the source's location only |
| `drafts/` | A `/` at the end: folders only |
| `*`, `?` | Any characters, or one character, within one folder or file name |
| `[abc]`, `[!abc]` | One of these characters, or none of them |
| `**/`, `/**` | Any number of folders: `docs/**/*.pdf` is every PDF at any depth under `docs` |
| `!final.pdf` | Takes back a match of an earlier pattern in the same list |

- A pattern that matches a folder covers everything in it.
- A later pattern wins over an earlier one. A pattern that starts with a literal `!` or
  `#` is written `\!` or `\#`.
- A pattern that can match nothing, such as `a[` or `a//b`, is refused.
- `--include`: a file is read when the list is empty or matches it. Folders are walked
  either way, since a file deeper down may match.
- `--exclude`: a matched file is left out, and a matched folder is not walked at all. So
  a `!` pattern cannot bring back a file under an excluded folder: write `drafts/*` and
  `!drafts/final.pdf`, not `drafts/` and `!drafts/final.pdf`.

| Wanted | Options |
|---|---|
| Only PDF and Word files, at any depth | `--include '*.pdf' --include '*.docx'` |
| Only what is under the top-level folder `2026` | `--include '/2026/'` |
| Everything but folders named `drafts` and temporary files | `--exclude 'drafts/' --exclude 'tmp*'` |

Some files are always left out, and no pattern brings them back: secrets (`.env`, keys,
`.ssh`), tool folders (`.git`, `node_modules`, `.venv`), lock files and attributes folders
(`.attributes`). `source list` prints the full list. The Smart RAG home is left out too when
it is inside a source's folder.

```sh
smartrag run source add --kb legal --source kitei ~/Documents/規程 --include '*.pdf' --include '*.docx'
smartrag run source add --kb edinet --source data /data/EDINET_DATA/rag/data --exclude 'drafts/'
smartrag run source add --kb legal --source share /mnt/legal-share --allow-missing=true
smartrag run source add --kb legal --source manuals --dialect local_folder \
    --location '{"path": "/srv/share/manuals"}'
```

#### `source set`

```
smartrag run source set --kb ID --source SID [--include PATTERN]… [--exclude PATTERN]…
                        [--location JSON] [--credentials JSON]
```

Changes a source in `config.yaml`, keeping the file's comments; what is not given stays.
Each option replaces its setting as a whole: `--include` and `--exclude` their whole list
(`--include=`, empty, clears it), `--location` and `--credentials` their whole object. The
dialect of a source does not change. The next `kb sync` adds the files that are now listed
and removes the documents of those that no longer are.

```sh
smartrag run source set --kb legal --source share --include '*.pdf' --include '*.docx'
smartrag run source set --kb legal --source share --location '{"path": "/mnt/legal-share-2"}'
```

#### `source remove`

```
smartrag run source remove --kb ID --source SID [--yes]
```

Unregisters the source and removes its documents from the index. Its files are not touched.
Asks first; `--yes` skips the question.

```sh
smartrag run source remove --kb legal --source share --yes
```

#### `source test`

```
smartrag run source test --kb ID --source SID [--sample N]
```

Lists the source the way `kb sync` would, without changing anything, and reports how many
files would be read, by type, how many were left out and why, and the paths that could not
be read. Of a file's content it reads at most the first 8 KiB, and only when the file's
extension does not tell whether it is text. `--sample N` (default 10, 0–1000) lists that many of
the matching paths. Run it after `source add`, or after editing a source's patterns.

```sh
smartrag run source test --kb edinet --source filings --sample 20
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
them) writes them into the folder `.attributes` **in** the source folder:

```
rag/data/                      the source folder (source add … rag/data)
├── .attributes/
│   ├── attributes.jsonl       required
│   └── schema.json            optional
└── yuho/…                     the documents
```

Every `kb sync` and `kb reindex` reads this folder and applies it if it changed; there is no
separate command, and the location cannot be changed. A source without such a folder has no
attributes, and neither has a source that is one file. A folder of that name is never indexed
as documents, at any depth; only the one directly in the source folder is read. It must be a
real folder, not a symbolic link.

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

The sync summary has one `attributes` line per source, followed by what was renamed, skipped
or newly added:

```
attributes data: 36,060 rows applied
           renamed doc_id to _attr_doc_id: Smart RAG uses the name
           3 lines skipped: not valid JSON (812, 9051, 20113)
```

### Hidden attributes

A document has **basic attributes**, which Smart RAG knows by itself (`file_path`, `file_type`,
`indexed_at`), and **extended attributes**, those from the source's attributes folder. Agents
see all of them except the ones the kb hides:

```yaml
agent:
  hidden_attributes: [file_path, attribution]
```

- Set them in the web console (属性, on the kb's page), with
  [`kb set`](#kb-set) `--hide-attribute NAME` and `--show-attribute NAME`, or by hand. The
  next agent call follows the change; nothing is re-indexed.
- Agents get a hidden attribute nowhere: not in `search`, `read` or `describe_sources`, and
  they cannot filter or partition by it.
- An attribute that a sync adds is visible until you hide it. The sync summary names it.
- You can hide an attribute before the first sync. The console also lists those that only the
  source's folder has yet, marked 未同期 (not synced).
- `title`, the ids and a passage's position (`page`, `heading_path`, `location`) cannot be
  hidden: agents need them to read on and to cite.
- It is not access control: the CLI and the web console show every attribute, and a document's
  text may hold the same facts.

## Extraction

Every file becomes text before it is cut into chunks. The [supported file types](#notes) have
extractors of their own, which keep headings, pages and tables; any other text file is read as
it is. A heading is one that the file itself marks: a Markdown `#` line, HTML `h1`–`h6`, a Word
heading style, a slide title. Plain text and PDFs have none, so their passages have no
`heading_path`, and a line such as `第3章 休暇` is ordinary text. Every heading can be searched, also one with no text under it; a file without any text, such as
a scanned PDF or slides that hold only pictures, is skipped. Tables go through one
converter, which can be tried on its own:

```sh
python -m smartrag.core.util.extract 見積.xlsx            # each table as TSV, under its sheet and cell range
python -m smartrag.core.util.extract 見積.csv --json      # the blocks: header, rows, source row numbers
```

CSV, TSV and Excel files become **table blocks**: Excel's own Table objects as they are,
everything else split at blank rows, with a text-only first row taken as the header and a
lone cell above a table as its title. Each block keeps its header apart from its rows, so
the chunker can break between rows and repeat the header at the top of every chunk.
CSV encodings are detected (cp932 before cp1252) and the delimiter is sniffed. Hidden sheets
are skipped unless asked for. Best effort: side-by-side tables with no blank row between
them become one block, and multi-row headers become a header plus data rows.

## Embedding providers

A kb picks a provider and one of its models from the catalog (`provider list`,
`src/smartrag/core/util/embedding/providers.yaml`); everything else comes from the catalog:

| `provider_id` | Models | URL | Key |
|---|---|---|---|
| `gotoai` | `ruri-v3-310m@8k`, `harrier-oss-v1-0.6b@32k` | fixed: `https://embed.api.gotoai.com/v1` ([documentation](https://docs.api.gotoai.com/)) | `${GOTOAI_EMBED_API_KEY}` |
| `voyage_ai` | `voyage-4`, `voyage-4-lite`, `voyage-4-large` | fixed | `${VOYAGE_API_KEY}` |
| `openai` | `text-embedding-3-small`, `text-embedding-3-large` | fixed | `${OPENAI_API_KEY}` |
| `google_gemini` | `gemini-embedding-2` | fixed | `${GOOGLE_API_KEY}` |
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
  queries and documents are marked. A model in another space needs `kb reindex`; one
  in the same space (`voyage-4` → `voyage-4-lite`) needs nothing.
- Only `custom` takes a `base_url`, `${SMARTRAG_EMBED_BASE_URL}` unless the kb names one. Every
  other provider's URL is fixed, so its key cannot be sent elsewhere, and without its key it
  fails before sending anything. A custom endpoint without authentication simply gets no
  Authorization header.
- **Rate limits** (`kb sync`, `reindex`; on by default, `--adapt-to-rate-limit=false`
  turns it off): a 429, or a 503 while a model starts, is waited out (`Retry-After`, or
  a backoff doubling from 2 s to 60 s, for up to 10 minutes per request); a request still
  refused after a minute is split in halves, and later ones stay that small; fewer requests
  are kept in flight. The progress line shows each wait, the report counts them. Search does
  not wait them out: after two more tries (one in the MCP server) it goes on without the
  query's meaning, or fails if the query has no quoted terms. A 429 that means the account has no credit left
  (`insufficient_quota`) is not waited out: the run stops at once.
- `custom` also states `model_canonical_name`, `dimensions`, `max_input_tokens` and how it
  marks queries: `dialect: openai_plain` (default), `openai_input_type`, or `openai_prefix`
  with `prefix: {query: "…{text}", document: "…{text}"}`.
- **Your own [OumiGo](https://github.com/gotoai/oumigo) deployment** is a `custom` endpoint
  that marks by `input_type`. With the names below it gives the same vector space as `gotoai`,
  so an index can move between the two without a reindex:

  ```yaml
  embedding:
    provider_id: custom
    model_profile_id: ruri-v3-310m@8k
    base_url: http://127.0.0.1:9000/v1
    api_key: ${SMARTRAG_EMBED_API_KEY}
    dialect: openai_input_type
    model_canonical_name: GotoAI-Inc/ruri-v3-310m-mirror
    model_embedding_compatibility_id: cl-nagoya/ruri-v3-310m
    dimensions: 768
    max_input_tokens: 8192
  ```

## Web console

`smartrag serve` starts a web console for kb owners on its own port, separate from
[MCP over HTTP](#over-http):

```sh
smartrag serve --home ~/.smartrag
# Web console: http://127.0.0.1:8610/?token=…
```

Open the printed address to sign in; the token is exchanged for a session cookie and leaves
the address bar. An address without the token shows a box to enter it. The console's pages
are in Japanese. So far:

- **知識ベース一覧** (kbs): the kbs of every project, grouped by project once a project
  other than 0 has one; each kb with its state (正常, 使用中 and by which command,
  設定エラー and why, 再作成が必要 when [another version](#versions) built its index). A
  kb's id opens its page, unless its config has an error.
- **知識ベースを新規作成** opens, in a new tab, the page that creates a kb as `kb new` does:
  基本情報 (project, 0 unless changed; id, title, description; a remote kb is made with `kb new`) and 埋込APIプロバイダー (the provider,
  its model, and for a custom endpoint its URL, key variable, dimensions, input limit and dialect)
  and チャンク設定 (the three chunk sizes).
  After 作成 the tab shows the new kb's page. There, 基本情報's 編集 makes the title and
  description editable, and the provider, model and chunk sizes can be changed until the
  first sync, as `kb set` does. データソース lists the kb's sources, and データソースを追加 adds one as
  `source add` does: an id, a folder on the server (typed, or picked in a folder browser)
  with its attributes folder `<folder>/.attributes/` shown and checked (a missing one is fine),
  and the file types to take (all by default), which become include or exclude patterns.
  Each source's row offers 対応ファイル種類を編集 and リストから削除, and shows how many
  documents it has in the index, if any. New file types reach the index with the next sync;
  a removed source's documents leave it at once, after a confirmation. データ属性を確認 shows the
  source's attributes and what its `schema.json` says about them. 属性 chooses
  [which attributes agents see](#hidden-attributes).
  インデックス builds and updates the index as `kb sync` and `kb reindex` do, in
  the background, with a progress bar updated every 10 seconds, 一時停止 and 再開, 中止, and the history of
  every run from `history.db` (times in JST), 25, 50 or 100 rows a page. スケジュール is still to come.
- **設定情報** (settings): the kbs' home folder in effect. The console never shows
  environment variables or their values.

| Option | Variable | Default | Meaning |
|---|---|---|---|
| `--project N` | – | every project | Serve this project only, in the console and over MCP. The console's pages then do not name the project, a new kb goes into it, and pages of other projects are not found |
| `--host HOST` | `SMARTRAG_HOST` | `127.0.0.1` | The loopback address both servers bind |
| `--port PORT` | `SMARTRAG_PORT` | `8710` | The port of MCP over HTTP |
| `--mcp=true\|false` | `SMARTRAG_MCP` | `false` | Serve the kbs to agents [over HTTP](#over-http) |
| `--console=true\|false` | `SMARTRAG_CONSOLE` | `true` | Start the console. `false` needs `--mcp=true` |
| `--console-port PORT` | `SMARTRAG_CONSOLE_PORT` | `8610` | The console's port; it must differ from `--port` |
| `--kb-pages-only=true\|false` | – | `false` | `true`: serve only the pages of single kbs, `/projects/N/kbs/ID`. The list, the new-kb form, the settings page and ログアウト are gone. For an app that lists, creates and removes the kbs itself and opens a kb's page |
| `--log-level LEVEL` | – | `info` | How much `serve` logs, on stderr |
| `--exit-with-parent=true\|false` | – | `false` | `true`: stop cleanly, with any running index task, when stdin closes. For an app that starts `serve` |
| – | `SMARTRAG_CONSOLE_KEY_HINT` | – | One sentence, at most 300 characters, shown where the console says how to set a provider's key. For an app that starts `serve` and keeps the keys itself |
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
smartrag mcp [--env FILE] [--home DIR] [--project N]     # MCP over stdio; spawned by the MCP host
```

| Tool | Purpose |
|---|---|
| `list_kbs()` | The usable kbs: `kb_id` and description only |
| `describe_sources(kb_id)` | Sources, file types, date range, last sync; each source's attributes and what they mean; the filters `search` accepts |
| `search(kb_id, query, k, cursor, source, file_type, modified_after, modified_before, attributes, partition_by, top, compact)` | Hybrid search: passages with snippets and citations, never an answer. `attributes` filters on attributes: a value, a list, or `{from, to}`. `partition_by` gives each value's best `top` passages ([Partitioned search](#partitioned-search)); results are then compact unless `compact` is false |
| `read(kb_id, chunk_id, scope, cursor)` | A passage widened to `neighbors`, its `section` or the `document`, in pages |

- **Read-only.** Agents never sync or change a kb.
- **Agents see only usable kbs:** with a description and at least one indexed
  document, in the configured model's vector space, and built by a compatible
  [version](#versions). They are looked up at every call: a kb created or first indexed
  while the server runs is offered without a restart, and any other kb id is refused as
  `not_found`. The server instructions name the kbs of the start and point to `list_kbs`.
  Limiting an agent to some of them is left to the app that runs the server.
- **A [remote kb](#remote-kbs)** needs only a description.
- **One process can serve many chats.** Calls run side by side, on the same kb too, and
  during a sync, which they see as far as it has committed. Each call sees one state of the
  index throughout. A passage that a sync replaced is refused as `chunk_superseded`, and a
  cursor from before the sync as `cursor_expired`: search again.
- **Citations carry the document's full path** (`file_path`) and its `link`; error messages
  never carry paths. Titles are cut to file names. Compact results carry neither attributes nor `file_path`; `read`
  gives both.
- **Agents see every attribute** of a document, its path and link included, except those the
  kb hides (see [Hidden attributes](#hidden-attributes)).
- **Agents choose exact or meaning search** by how they write the query (see
  [Query language](#query-language)). Each result list says how it was ranked, and how many
  passages and documents meet the quoted terms and filters. `document` limits a search to
  documents by file name or title.
- **`describe_sources` says what is missing:** files that no search finds, and for each
  attribute its range and how many documents have no value.
- **`read` cites the pages of the text it returns;** `asked_for` gives those of the passage
  asked for. A long reading comes in parts (`part` of `parts`).
- **Embedding endpoint down:** quoted terms still work, and a `notice` says that unquoted text
  was not used; a query without quoted terms is an error that says to use them. A query waits
  at most 10 s with one retry; after a failure the endpoint is not asked again for 60 s.
- Serves the kbs of one project (`--project N`, default 0).
- Always starts, even with no home or no usable kb. stdout carries only the protocol; logs
  go to stderr at warning level, without query text.

### Over HTTP

`smartrag serve --mcp=true` offers the same tools to agents on other machines, read-only, at
one address per project:

```sh
smartrag serve --mcp=true --console=false --project 3
# MCP: http://127.0.0.1:8710/v1/projects/3/mcp (read-only, no authentication)
```

- **Smart RAG does not authenticate callers.** The endpoint is off unless asked for, and bound
  to a loopback address. Any program on that machine can read the kbs it serves. A proxy or
  gateway in front handles TLS and decides who else may: for a private kb it checks a key or
  token, and the path tells it which project is asked for.
- **`--project N` serves that project only.** Without it, every project of the home has its
  address.
- **Every usable kb of the project is offered**, except remote ones.
- **What callers see** is what local agents see, the full path of a file included, unless the
  kb [hides it](#hidden-attributes).
- **The server embeds each query** with its own provider and key.
- **`v1` is the version of the tools' contract**, not of the package. Within it, only optional
  arguments and result fields are added. An argument that a tool does not have is refused.

A kb for the public needs only a web proxy, here nginx:

```nginx
# http block
limit_req_zone $binary_remote_addr zone=kb:10m rate=2r/s;

# server block with the certificate
location = /v1/projects/3/mcp {
    limit_req zone=kb burst=20 nodelay;
    limit_req_status 429;
    proxy_pass http://127.0.0.1:8710;
    proxy_set_header Host 127.0.0.1:8710;
    proxy_set_header Origin "";
}
```

The endpoint accepts only loopback names in `Host` and `Origin`, which keeps web pages from
reaching it through a browser on its machine, so the proxy replaces both. The rate limit
matters: a search with unquoted text costs the server one embedding request. Each call through
a remote kb makes two HTTP requests.

### Remote kbs

A kb made with [`kb new --remote`](#kb-new) is searched by another Smart RAG server. To an
agent of the local `smartrag mcp` it is one more kb with the same tools.

```sh
smartrag run kb new --kb edinet --description "Annual reports of listed companies" \
                    --remote https://kb.example.com/v1/projects/3/mcp
smartrag run kb verify --kb edinet      # the address, the token, and that the kb is there
```

- `list_kbs` shows the description given here and does not call the server.
- **When the server cannot be used, the agent is told so**, never that nothing was found:
  `remote_unreachable`, `remote_auth_required`, `remote_rate_limited` or
  `remote_incompatible` (not a Smart RAG, or one whose results cannot be read).
- A kb that names a token is never called without it.
- A call takes at most 60 s, 5 s of them to connect.
- The text of each query goes to that server and to its embedding provider.
- `kb search` and `kb read` work on local kbs only.

## Layout

```
src/smartrag/
  interfaces/        how people and programs reach Smart RAG
    cli/             `smartrag run` (kb, source, provider), `smartrag serve`, `smartrag mcp`;
                     --env files, the settings of `serve`
    console/         the web console: pages over the core, sign-in and its guard
    mcp/             MCP server over agent/: stdio (`smartrag mcp`) and HTTP (`serve`)
    agent/           the agent's view: usable kbs, forwarding for remote ones, safe errors,
                     fast-failing embedders
  core/              all functions; imports nothing from interfaces/
    operations.py    what the interfaces and other packages call: kbs, sources, sync,
                     reindex, search, read, describe; and the types they return
    errors.py        errors with stable codes
    kb/              knowledge bases: home, config.yaml schema, lock, sources, attributes,
                     run history; uses util/ only
    indexing/        sync and reindex; uses kb/ and util/
    search/          kb search (query language, scores, paging), kb read and kb describe; uses kb/ and
                     util/
    util/            what the core is built from; each part has one job and knows no kbs
      storage/       where sources live: the dialect interface, the local folder dialect,
                     include/exclude patterns
      extract/       source files to text; tabular.py: CSV/TSV/Excel to TSV table blocks
      chunking.py    units to chunks
      tokens.py      token estimate; refs.py: `${VAR}` references
      embedding/     provider catalog, resolve, dialects (marking, wire), the HTTP embedder,
                     parallel requests
      remote.py      calls to another Smart RAG server
      indexdb/       the SQLite index, its keyword text and the chunk vector cache
```
