"""The web console: `serve`'s admin plane, on its own port, independent of the query plane.

Server-rendered pages over the core library, the same functions `smartrag run` calls.
The pages have no stable contract and no outside callers.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, FastAPI, Form, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from jinja2 import Environment, PackageLoader, select_autoescape
from starlette.concurrency import run_in_threadpool

from smartrag.__about__ import __version__
from smartrag.core.errors import InvalidRequest, NotFound, SmartRAGError
from smartrag.core.kb.attributes import (
    CLASHING,
    ESCAPE,
    ROWS_FILE,
    SCHEMA_FILE,
    attributes_dir,
    read_schema,
)
from smartrag.core.kb.config import DEFAULT_MODEL, DEFAULT_PROVIDER, MAX_DESCRIPTION
from smartrag.core.kb.filetypes import ALL_TYPES, FILE_TYPES, OTHER_TEXT, type_patterns, types_of
from smartrag.core.kb.home import DEFAULT_PROJECT
from smartrag.core.kb.lock import read_lock
from smartrag.core.operations import (
    AgentAttribute,
    ChunkSettings,
    EndpointSettings,
    Home,
    RunRow,
    add_source,
    agent_attributes,
    list_projects,
    list_runs,
    list_sources,
    project_of,
    provider_list,
    remove_source,
    update_source,
)
from smartrag.core.util.chunking import CHUNK_TOKENS_HIGH, CHUNK_TOKENS_LOW, ChunkConfig
from smartrag.core.util.embedding.catalog import CUSTOM
from smartrag.core.util.embedding.settings import EmbeddingConfig
from smartrag.interfaces.console.folders import browse
from smartrag.interfaces.console.jobs import Jobs, Kind
from smartrag.interfaces.console.security import (
    SIGN_IN_FAILED,
    ConsoleGuard,
    Sessions,
    cookie_name,
    log,
    sign_in,
    token_matches,
)

_HERE = Path(__file__).parent

TOPICS = (
    ("kbs", "/kbs", "知識ベース一覧"),
    ("settings", "/settings", "設定情報"),
)
KB_SECTIONS = (
    ("basic", "基本情報"),
    ("provider", "埋込APIプロバイダー"),
    ("chunk", "チャンク設定"),
    ("sources", "データソース"),
    ("attributes", "属性"),
    ("index", "インデックス"),
    ("schedule", "スケジュール"),
)
KINDS = {"local": "ローカル", "remote": "リモート"}
FILE_TYPE_LABELS = {
    "text": "テキスト",
    "markdown": "Markdown",
    "html": "HTML",
    "markup": "reStructuredText / AsciiDoc",
    "structured": "JSON / YAML / XML",
    "rtf": "RTF",
    "email": "メール",
    "tabular": "CSV / TSV",
    "excel": "Excel",
    "pdf": "PDF（テキスト層のみ）",
    "word": "Word",
    "powerpoint": "PowerPoint",
    OTHER_TEXT: "その他のテキストファイル（ソースコードなど、中身で判定）",
}
_FILE_TYPE_ROWS = [(key, FILE_TYPE_LABELS[key], FILE_TYPES.get(key, ())) for key in ALL_TYPES]


def _types_label(include: list[str], exclude: list[str]) -> str:
    """How the source list shows a source's file types."""
    types = types_of(include, exclude)
    if types is None:
        parts = [f"含める: {' '.join(include)}" if include else "",
                 f"除く: {' '.join(exclude)}" if exclude else ""]
        return " / ".join(part for part in parts if part)
    if set(types) == set(ALL_TYPES):
        return "すべて"
    return "、".join(FILE_TYPE_LABELS[key].split("（")[0] for key in types)


TYPE_LABELS = {"string": "文字列", "number": "数値", "integer": "整数", "boolean": "真偽値"}
FORMAT_LABELS = {"date": "日付", "date-time": "日時", "uri": "URI"}
BASIC_NOTES = {"file_path": "このサーバー上のファイルのフルパス", "file_type": "ファイルの種類",
               "indexed_at": "索引に入れた日時"}
LINK_NOTE = "元の文書のURL（引用のリンク）"
ROLE_NOTES = {"title": "文書のタイトルとして使います", "link": "引用のリンク（URL）として使います"}


def _attributes_folder(source_path: str, *, schema: bool = True) -> dict[str, Any]:
    """The attributes folder a source folder would have, and what is in it. A source's
    attributes always live in it, in `.attributes/`; a missing one is fine."""
    if not source_path:
        return {"path": "", "state": None, "files": []}
    folder = attributes_dir(Path(source_path).expanduser())
    files = [name for name in (ROWS_FILE, SCHEMA_FILE) if (folder / name).is_file()]
    state = ("missing" if not folder.is_dir()
             else "found" if ROWS_FILE in files else "no_rows")
    info: dict[str, Any] = {"path": str(folder), "state": state, "files": files}
    if schema and SCHEMA_FILE in files:
        warnings: list[str] = []
        try:
            declared = read_schema((folder / SCHEMA_FILE).read_bytes(), warnings)
        except OSError as exc:
            declared = None
            warnings.append(f"{SCHEMA_FILE} cannot be read ({exc.strerror})")
        info["schema"] = [_schema_row(name, spec) for name, spec in (declared or {}).items()]
        info["schema_warnings"] = warnings
    return info


def _schema_row(name: str, spec: dict[str, Any]) -> dict[str, str]:
    """One declared attribute as the schema table shows it, read as sync reads it."""
    notes = []
    if name in ROLE_NOTES:
        notes.append(ROLE_NOTES[name])
    if "format" in spec:
        notes.append(f"形式: {FORMAT_LABELS[spec['format']]}（{spec['format']}）")
    if "enum" in spec:
        notes.append("値: " + "、".join(json.dumps(v, ensure_ascii=False) if not isinstance(v, str)
                                       else v for v in spec["enum"]))
    if name in CLASHING:
        notes.append(f"検索結果では {ESCAPE}{name} になります")
    return {"name": name, "type": f"{TYPE_LABELS[spec['type']]}（{spec['type']}）",
            "description": spec.get("description", ""), "notes": " / ".join(notes)}


def _attribute_groups(listed: list[AgentAttribute],
                      shown: list[str] | None) -> list[tuple[str, list[dict[str, Any]]]]:
    """The attributes agents can be shown, by group. `shown` replaces the saved choice with
    the one just posted, after a refused save."""
    groups: list[tuple[str, list[dict[str, Any]]]] = [("基本属性", []), ("拡張属性", [])]
    for a in listed:
        note = BASIC_NOTES.get(a.name, "") if a.basic else a.description or (
            LINK_NOTE if a.name == "link" else "")
        groups[0 if a.basic else 1][1].append({
            "name": a.name, "shown": a.name in shown if shown is not None else not a.hidden,
            "description": note, "example": a.example or "", "filterable": a.filterable,
            "indexed": a.indexed, "pending": a.pending, "added": _jst(a.added_at)[:10]})
    return groups


def _no_way_to_open(listed: list[AgentAttribute]) -> bool:
    """Whether agents get neither a file path nor a link, so users cannot open a source. A
    link that the next sync brings counts."""
    given = {a.name for a in listed if (a.indexed or a.pending) and not a.hidden}
    return not given & {"file_path", "link"}


JST = timezone(timedelta(hours=9), "JST")
RUN_KINDS = {"new": "新規", "rebuild": "再作成", "update": "更新"}
PAGE_SIZES = (25, 50, 100)
"""Rows per page of the task history; the first is the default."""
RUN_STATES = {"succeeded": "成功", "failed": "失敗", "interrupted": "キャンセル"}


def _jst(moment: datetime | str | None) -> str:
    if moment is None:
        return ""
    if isinstance(moment, str):
        moment = datetime.fromisoformat(moment)
    return moment.astimezone(JST).strftime("%Y-%m-%d %H:%M:%S")


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return ""
    whole = int(seconds)
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}時間{minutes}分{secs}秒"
    return f"{minutes}分{secs}秒" if minutes else f"{secs}秒"


def _run_row(run: RunRow) -> dict[str, Any]:
    """A finished run as the task history shows it."""
    kind = {"reindex": "再作成"}.get(run.operation)
    if kind is None:
        kind = "新規" if run.created_index else "更新"
    state = RUN_STATES[run.state]
    if run.state == "failed":
        detail = run.error or ""
    elif run.state == "succeeded" and run.documents_failed:
        detail = f"失敗 {run.documents_failed} 件"
    else:
        detail = ""
    return {"kind": kind, "started": _jst(run.started_at),
            "duration": _duration(run.took_ms / 1000),
            "paused": _duration(run.paused_ms / 1000) if run.paused_ms >= 1000 else "",
            "finished": _jst(run.finished_at), "chunks": f"{run.chunks_embedded:,}",
            "tokens": f"{run.tokens_estimated:,}", "state": state, "detail": detail}


def _kb_url(home: Home, kb_id: str) -> str:
    return f"/projects/{home.project}/kbs/{quote(kb_id)}"


_KB_ADDRESS = re.compile(r"/projects/[0-9]+/kbs/[a-z0-9_-]+")


def _kb_address(path: str) -> str:
    """The kb's page that an address belongs to, or nothing."""
    found = _KB_ADDRESS.match(path)
    return found[0] if found else ""


def _typed_project(text: str) -> int:
    """The project typed in the new-kb form. Full-width digits are digits too."""
    project = project_of(str(int(text))) if text.isdecimal() and len(text) < 256 else None
    if project is None:
        raise InvalidRequest(f"the project must be a non-negative integer, not {text!r}",
                             {"project": text})
    return project


def _history_page(home: Home, kb_id: str, page: int | None, size: int | None) -> dict[str, Any]:
    """One page of the kb's task history, and what the pager needs."""
    size = size if size in PAGE_SIZES else PAGE_SIZES[0]
    total = list_runs(home, kb_id, limit=0).total
    pages = max(1, -(-total // size))
    page = min(max(1, page or 1), pages)
    runs = list_runs(home, kb_id, offset=(page - 1) * size, limit=size).runs
    return {"rows": [_run_row(run) for run in runs], "total": total, "page": page,
            "pages": pages, "size": size, "sizes": PAGE_SIZES,
            "first": (page - 1) * size + 1 if total else 0,
            "last": (page - 1) * size + len(runs)}


def _job_view(snapshot: dict[str, Any]) -> dict[str, Any]:
    """The running task, formatted for the page and for its 10-second updates."""
    total, done = snapshot["total"], snapshot["done"]
    if snapshot["stopping"]:
        status = "中止しています…"
    elif snapshot["paused"]:
        status = "一時停止中"
    elif snapshot["pausing"]:
        status = "一時停止しています…（処理中の文書が終わると止まります）"
    elif snapshot["waiting"]:
        cause = ("ストレージが応答しない" if snapshot.get("waiting_for") == "storage"
                 else "レート制限の")
        status = f"{cause}ため {int(snapshot['waiting'])} 秒待っています"
    elif total is None:
        status = "ファイルを数えています…"
    else:
        status = f"{done} / {total} ファイル"
        if snapshot["percent"] is not None:
            # Rounded down, so 100% means every file is done.
            status += f"（{int(snapshot['percent'])}%）"
    if snapshot["paused"]:
        remaining = "一時停止中"
    elif snapshot["remaining"] is None:
        remaining = "計算中"
    else:
        remaining = _duration(snapshot["remaining"])
    return {"running": True, "kind": RUN_KINDS[snapshot["kind"]],
            "started": _jst(snapshot["started"]),
            "duration": f"{_duration(snapshot['elapsed'])}（予想残り時間：{remaining}）",
            "percent": None if snapshot["percent"] is None else round(snapshot["percent"], 1),
            "chunks": f"{snapshot['chunks_embedded']:,}",
            "tokens": f"{snapshot['tokens_estimated']:,}",
            "status": status, "stopping": snapshot["stopping"],
            "pausing": snapshot["pausing"]}


def _next_source_id(taken: set[str]) -> str:
    number = 1
    while f"source-{number}" in taken:
        number += 1
    return f"source-{number}"
STATUSES = {"ok": "正常", "locked": "使用中", "config_error": "設定エラー",
            "version_mismatch": "再作成が必要"}
PROVIDER_LABELS = {
    "gotoai": "GotoAI",
    "voyage_ai": "Voyage AI",
    "openai": "OpenAI",
    "google_gemini": "Google Gemini",
    "cohere": "Cohere",
    "mistral": "Mistral",
    "custom": "Custom (OpenAI API compatible)",
}
_NEW_KB = {"project": str(DEFAULT_PROJECT), "kb": "", "title": "", "description": ""}
_CUSTOM_FIELDS = ("custom_base_url", "custom_model", "custom_api_key", "custom_dimensions",
                  "custom_max_input_tokens", "custom_dialect")
_CHUNK_FIELDS = {"chunk_target": "target_tokens", "chunk_max": "max_tokens",
                 "chunk_min": "min_tokens"}
_CHUNK_LABELS = {"chunk_target": "目標トークン数", "chunk_max": "最大トークン数",
                 "chunk_min": "最小トークン数"}


def _default_choice() -> dict[str, Any]:
    """The provider section's values for a new kb: GotoAI, and each provider's first model."""
    models = {p.provider_id: (p.models[0].model_profile_id if p.models else "")
              for p in provider_list().providers}
    models[DEFAULT_PROVIDER] = DEFAULT_MODEL
    defaults = ChunkConfig()
    return {"provider": DEFAULT_PROVIDER, "models": models, "urls": {}, "api_keys": {},
            **dict.fromkeys(_CUSTOM_FIELDS, ""),
            **{field: str(getattr(defaults, name)) for field, name in _CHUNK_FIELDS.items()}}


def _posted_choice(data: Any) -> dict[str, Any]:
    choice = _default_choice()
    choice["provider"] = str(data.get("provider") or DEFAULT_PROVIDER)
    for provider_id in choice["models"]:
        if data.get(f"model_{provider_id}"):
            choice["models"][provider_id] = str(data.get(f"model_{provider_id}"))
    for name in (*_CUSTOM_FIELDS, *_CHUNK_FIELDS):
        choice[name] = str(data.get(name, "")).strip()
    return choice


def _config_choice(embedding: EmbeddingConfig, chunk: ChunkConfig | None) -> dict[str, Any]:
    choice = _default_choice()
    if chunk is not None:
        choice.update({field: str(getattr(chunk, name)) for field, name in _CHUNK_FIELDS.items()})
    provider_id = embedding.provider_id
    choice["provider"] = provider_id
    choice["models"][provider_id] = embedding.model_profile_id
    if embedding.base_url:
        choice["urls"][provider_id] = embedding.base_url
    if embedding.api_key:
        choice["api_keys"][provider_id] = embedding.api_key
    if provider_id == CUSTOM:
        choice.update(custom_base_url=embedding.base_url or "",
                      custom_model=embedding.model_profile_id,
                      custom_api_key=embedding.api_key or "",
                      custom_dimensions=str(embedding.dimensions or ""),
                      custom_max_input_tokens=str(embedding.max_input_tokens or ""),
                      custom_dialect=embedding.dialect or "")
    return choice


def _whole_number(text: str, label: str) -> int | None:
    if not text:
        return None
    if not text.isdigit():
        raise InvalidRequest(f"{label} must be a whole number, not {text!r}")
    return int(text)


def _chunk_settings(choice: dict[str, Any]) -> ChunkSettings:
    """The chunk sizes typed; an empty box keeps the current or default size."""
    return ChunkSettings(**{name: _whole_number(choice[field], _CHUNK_LABELS[field])
                            for field, name in _CHUNK_FIELDS.items()})


def _chosen(choice: dict[str, Any]) -> tuple[str, str, EndpointSettings | None]:
    """The provider, the model and any endpoint settings the section's values name."""
    provider_id = choice["provider"]
    if provider_id != CUSTOM:
        return provider_id, choice["models"].get(provider_id, ""), None
    return provider_id, choice["custom_model"], EndpointSettings(
        base_url=choice["custom_base_url"] or None,
        api_key=choice["custom_api_key"] or None,
        dimensions=_whole_number(choice["custom_dimensions"], "Dimensions"),
        max_input_tokens=_whole_number(choice["custom_max_input_tokens"], "Max Input Tokens"),
        dialect=choice["custom_dialect"] or None)


class SignInRequired(Exception):
    def __init__(self, failed: bool = False, back: str = "") -> None:
        self.failed = failed
        self.back = back


def create_console_app(root: Path, *, token: str, port: int,
                       key_hint: str | None = None, only_project: int | None = None,
                       kb_pages_only: bool = False) -> FastAPI:
    """The console for every project of the home `root`, or for `only_project` alone, which
    no page then names. With `kb_pages_only` there are the kbs' own pages and no way out of
    them: no list, no new-kb form, no settings, no sign-out. `token` signs browsers in;
    `port` names the session cookie; `key_hint` replaces the advice on how to set a
    provider's key.
    No page shows environment variables or where a setting came from: the settings page
    shows only the values in effect that are safe to show."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    jobs = Jobs()
    app.state.jobs = jobs
    sessions = Sessions()
    cookie = cookie_name(port)
    env = Environment(loader=PackageLoader("smartrag.interfaces.console", "templates"),
                      autoescape=select_autoescape(default=True), trim_blocks=True,
                      lstrip_blocks=True)
    env.globals["key_hint"] = (key_hint or "").strip()
    env.globals["one_project"] = only_project is not None
    env.globals["kb_pages_only"] = kb_pages_only
    new_kb = {**_NEW_KB, "project": str(only_project or DEFAULT_PROJECT)}
    templates = Jinja2Templates(env=env)

    def page(request: Request, name: str, status_code: int = 200, **context: Any) -> Response:
        context.setdefault("signed_in", sessions.valid(request.cookies.get(cookie)))
        return templates.TemplateResponse(
            request, name, {"version": __version__, "topics": TOPICS, **context},
            status_code=status_code)

    def signed_in(request: Request) -> None:
        if not sessions.valid(request.cookies.get(cookie)):
            raise SignInRequired(failed=getattr(request.state, SIGN_IN_FAILED, False))

    def kb_page(request: Request, status_code: int = 200, **context: Any) -> Response:
        return page(request, "kb_page.html", status_code, sections=KB_SECTIONS, kinds=KINDS,
                    providers=provider_list().providers, provider_labels=PROVIDER_LABELS,
                    chunk_low=CHUNK_TOKENS_LOW, chunk_high=CHUNK_TOKENS_HIGH,
                    standalone=True, **context)

    def new_kb_page(request: Request, form: dict[str, str], choice: dict[str, Any],
                    error: SmartRAGError | None = None, status_code: int = 200) -> Response:
        return kb_page(request, status_code, kb=None, form=form, choice=choice, error=error,
                       max_description=MAX_DESCRIPTION, default_model=DEFAULT_MODEL)

    def project_home(project: str) -> Home:
        """The project named in a page's address."""
        number = project_of(project)
        if number is None or (only_project is not None and number != only_project):
            raise NotFound(f"no project {project!r}", {"project": project})
        return Home(root, number)

    in_project = Depends(project_home)

    def existing_kb_page(request: Request, home: Home, kb_id: str, status_code: int = 200, *,
                         choice: dict[str, Any] | None = None,
                         chunk_values: dict[str, str] | None = None,
                         **context: Any) -> Response:
        """A kb's page. `choice` replaces the provider fields' values, `chunk_values` the
        chunk sizes' (both as typed, after a refused save); the rest come from the kb."""
        config = home.load(kb_id)
        indexed = config.kind == "local" and bool(
            (status := home.status(kb_id)).index and status.index.exists)
        if config.embedding is not None:
            saved = _config_choice(config.embedding, config.chunk)
            choice = {**saved, **(choice or {}), **{f: saved[f] for f in _CHUNK_FIELDS}}
            choice.update(chunk_values or {})
        context.setdefault("basic", {"title": config.title, "description": config.description})
        if config.kind == "local":
            listed = list_sources(home, kb_id).sources
            context.setdefault("sources", listed)
            context.setdefault("source_types",
                               {s.id: _types_label(s.include, s.exclude) for s in listed})
            context.setdefault("source_attributes", {
                s.id: _attributes_folder(s.root, schema=False)["state"] for s in listed})
            choices = agent_attributes(home, kb_id)
            context["attribute_groups"] = _attribute_groups(
                choices.attributes, context.pop("shown_attributes", None))
            context["attributes_pending"] = any(a.pending for a in choices.attributes)
            context["attributes_unreadable"] = choices.unreadable
            context["no_way_to_open"] = _no_way_to_open(choices.attributes)
            job = jobs.current(home, kb_id)
            context.setdefault("job", _job_view(job.snapshot()) if job else None)
            holder = read_lock(home.kb_dir(kb_id))
            context.setdefault("other_holder", holder if job is None and holder is not None
                               and not holder.stale else None)
            context.setdefault("history", _history_page(
                home, kb_id, context.pop("history_page", None),
                context.pop("history_size", None)))
            viewing = context.pop("viewing_attributes", None)
            if viewing:
                view = next((s for s in listed if s.id == viewing), None)
                if view is None:
                    raise NotFound(f"kb {kb_id!r} has no source {viewing!r}",
                                   {"kb": kb_id, "source": viewing})
                context["attributes_view"] = {"id": view.id, "root": view.root,
                                              "attributes": _attributes_folder(view.root)}
            editing_source = context.pop("editing_source", None)
            if editing_source:
                view = next((s for s in listed if s.id == editing_source), None)
                if view is None:
                    raise NotFound(f"kb {kb_id!r} has no source {editing_source!r}",
                                   {"kb": kb_id, "source": editing_source})
                types = types_of(view.include, view.exclude)
                chosen = context.pop("chosen_types", None)
                context.setdefault("source_edit", {
                    "id": view.id, "root": view.root, "documents": view.documents,
                    "types": chosen if chosen is not None else types or [],
                    "patterns": None if types is not None else _types_label(view.include,
                                                                            view.exclude)})
                context.setdefault("file_types", _FILE_TYPE_ROWS)
            if context.get("adding"):
                context.setdefault("add", {"source_id": _next_source_id({s.id for s in listed}),
                                           "path": "", "types": list(ALL_TYPES)})
                context.setdefault("folder", browse(context["add"]["path"] or None))
                context.setdefault("attributes", _attributes_folder(context["add"]["path"]))
                context.setdefault("file_types", _FILE_TYPE_ROWS)
        return kb_page(request, status_code, kb=config, project=home.project,
                       kb_url=_kb_url(home, kb_id), choice=choice, indexed=indexed,
                       missing_env=config.missing_env(), max_description=MAX_DESCRIPTION,
                       **context)

    @app.exception_handler(SignInRequired)
    async def _sign_in_page(request: Request, exc: SignInRequired) -> Response:
        back = (exc.back or _kb_address(request.url.path)) if kb_pages_only else ""
        return page(request, "sign_in.html", 401, failed=exc.failed, back=back,
                    signed_in=False)

    @app.exception_handler(SmartRAGError)
    async def _error_page(request: Request, exc: SmartRAGError) -> Response:
        context = {"signed_in": False} if kb_pages_only else {}  # no topics to go to
        return page(request, "error.html", exc.status, code=exc.code, message=exc.message,
                    **context)

    @app.post("/sign-in")
    def sign_in_form(request: Request, token_given: str = Form("", alias="token"),
                     back: str = Form("")) -> Response:
        back = _kb_address(back) if kb_pages_only else ""
        if not token_matches(token_given, token):
            log.warning("console sign-in failed from %s",
                        request.client.host if request.client else "-")
            raise SignInRequired(failed=True, back=back)
        if kb_pages_only and not back:
            return sign_in(page(request, "signed_in.html", signed_in=False), sessions, cookie)
        return sign_in(RedirectResponse(back or "/kbs", status_code=303), sessions, cookie)

    above_kbs = APIRouter()

    @above_kbs.post("/sign-out")
    def sign_out(request: Request) -> Response:
        sessions.drop(request.cookies.get(cookie))
        response = RedirectResponse("/", status_code=303)
        response.delete_cookie(cookie, path="/", httponly=True, samesite="strict")
        return response

    @above_kbs.get("/", dependencies=[Depends(signed_in)])
    def first_page() -> Response:
        return RedirectResponse("/kbs", status_code=303)

    @above_kbs.get("/kbs", dependencies=[Depends(signed_in)])
    def kbs_page(request: Request) -> Response:
        groups = []
        projects = ([found.project for found in list_projects(root).projects]
                    if only_project is None else [only_project])
        for project in projects:
            home = Home(root, project)
            if kbs := home.list().kbs:
                groups.append({"project": project, "rows": [
                    {"kb": item, "url": _kb_url(home, item.kb),
                     "holder": read_lock(home.kb_dir(item.kb))
                     if item.status == "locked" else None} for item in kbs]})
        return page(request, "kbs.html", active="kbs", groups=groups,
                    name_projects=only_project is None and any(
                        group["project"] != DEFAULT_PROJECT for group in groups),
                    kinds=KINDS, statuses=STATUSES)

    @above_kbs.get("/new-kb", dependencies=[Depends(signed_in)])
    def kb_new_page(request: Request) -> Response:
        return new_kb_page(request, new_kb, _default_choice())

    @above_kbs.post("/new-kb", dependencies=[Depends(signed_in)])
    async def kb_new_submit(request: Request) -> Response:
        data = await request.form()
        form = {name: str(data.get(name, default)).strip()
                for name, default in new_kb.items()}
        choice = _posted_choice(data)

        def create() -> str:
            project = _typed_project(form["project"])
            if only_project is not None and project != only_project:
                raise InvalidRequest(f"this console works on project {only_project} only",
                                     {"project": project})
            home = Home(root, project)
            provider_id, model_id, endpoint = _chosen(choice)
            home.new(form["kb"], title=form["title"] or None, description=form["description"],
                     provider_id=provider_id, model_profile_id=model_id, endpoint=endpoint,
                     chunk=_chunk_settings(choice))
            return _kb_url(home, form["kb"])

        try:
            url = await run_in_threadpool(create)
        except SmartRAGError as exc:
            return new_kb_page(request, form, choice, exc, exc.status)
        return RedirectResponse(f"{url}?created=1", status_code=303)

    @app.get("/projects/{project}/kbs/{kb_id}", dependencies=[Depends(signed_in)])
    def kb_detail(request: Request, kb_id: str, created: str | None = None,
                  saved: str | None = None, edit: str | None = None,
                  add: str | None = None, added: str | None = None,
                  edit_source: str | None = None, updated: str | None = None,
                  removed: str | None = None,
                  view_attributes: str | None = None, page: int | None = None,
                  size: int | None = None, home: Home = in_project) -> Response:
        return existing_kb_page(request, home, kb_id, created=created is not None, saved=saved,
                                editing=edit, adding=add == "source", added_source=added,
                                added_warnings=[], editing_source=edit_source,
                                updated_source=updated, removed_source=removed,
                                viewing_attributes=view_attributes, history_page=page,
                                history_size=size)

    @app.post("/projects/{project}/kbs/{kb_id}/sources/{source_id}/types",
              dependencies=[Depends(signed_in)])
    async def kb_source_types_submit(request: Request, kb_id: str, source_id: str,
                                     home: Home = in_project) -> Response:
        types = [str(value) for value in (await request.form()).getlist("types")]

        def save() -> None:
            include, exclude = type_patterns(types)
            update_source(home, kb_id, source_id, include=include, exclude=exclude)

        try:
            await run_in_threadpool(save)
        except SmartRAGError as exc:
            return existing_kb_page(request, home, kb_id, exc.status, editing_source=source_id,
                                    chosen_types=types, source_error=exc)
        return RedirectResponse(f"{_kb_url(home, kb_id)}?updated={quote(source_id)}"
                                "#topic-sources", status_code=303)

    @app.post("/projects/{project}/kbs/{kb_id}/sources/{source_id}/remove",
              dependencies=[Depends(signed_in)])
    async def kb_source_remove_submit(request: Request, kb_id: str, source_id: str,
                                      home: Home = in_project) -> Response:
        def remove() -> None:
            remove_source(home, kb_id, source_id)

        try:
            await run_in_threadpool(remove)
        except SmartRAGError as exc:
            return existing_kb_page(request, home, kb_id, exc.status, list_error=exc)
        return RedirectResponse(f"{_kb_url(home, kb_id)}?removed={quote(source_id)}"
                                "#topic-sources", status_code=303)

    @app.post("/projects/{project}/kbs/{kb_id}/sources", dependencies=[Depends(signed_in)])
    async def kb_source_submit(request: Request, kb_id: str, home: Home = in_project) -> Response:
        data = await request.form()
        add: dict[str, Any] = {"source_id": str(data.get("source_id", "")).strip(),
                               "path": str(data.get("path", "")).strip(),
                               "types": [str(value) for value in data.getlist("types")]}
        if data.get("browse") is not None:
            folder = browse(str(data.get("browse")))
        elif data.get("pick") is not None:
            folder = browse(str(data.get("pick")))
            add["path"] = folder.path
        elif data.get("action") == "open":
            folder = browse(add["path"] or None)
        else:
            def save() -> Any:
                include, exclude = type_patterns(add["types"])
                return add_source(home, kb_id, add["source_id"], add["path"],
                                  include=include, exclude=exclude)

            try:
                if not add["path"]:
                    raise InvalidRequest("choose a folder")
                added = await run_in_threadpool(save)
            except SmartRAGError as exc:
                return existing_kb_page(request, home, kb_id, exc.status, adding=True, add=add,
                                        folder=browse(add["path"] or None), source_error=exc)
            if added.warnings:
                return existing_kb_page(request, home, kb_id, added_source=added.source.id,
                                        added_warnings=added.warnings)
            return RedirectResponse(f"{_kb_url(home, kb_id)}?added={quote(added.source.id)}"
                                    "#topic-sources", status_code=303)
        return existing_kb_page(request, home, kb_id, adding=True, add=add, folder=folder)

    @app.post("/projects/{project}/kbs/{kb_id}/basic", dependencies=[Depends(signed_in)])
    def kb_basic_submit(request: Request, kb_id: str, title: str = Form(""),
                        description: str = Form(""), home: Home = in_project) -> Response:
        try:
            home.set(kb_id, title=title, description=description)
        except SmartRAGError as exc:
            return existing_kb_page(request, home, kb_id, exc.status, editing="basic",
                                    basic={"title": title, "description": description},
                                    basic_error=exc)
        return RedirectResponse(f"{_kb_url(home, kb_id)}?saved=basic", status_code=303)

    @app.post("/projects/{project}/kbs/{kb_id}/attributes", dependencies=[Depends(signed_in)])
    async def kb_attributes_submit(request: Request, kb_id: str,
                                   home: Home = in_project) -> Response:
        data = await request.form()
        # Only what the page listed changes: a sync may have added attributes since.
        listed = [str(name) for name in data.getlist("listed")]
        shown = [str(name) for name in data.getlist("shown")]

        def save() -> None:
            home.set(kb_id, hide=[name for name in listed if name not in shown], show=shown)

        try:
            await run_in_threadpool(save)
        except SmartRAGError as exc:
            return existing_kb_page(request, home, kb_id, exc.status, shown_attributes=shown,
                                    attributes_error=exc)
        return RedirectResponse(f"{_kb_url(home, kb_id)}?saved=attributes#topic-attributes",
                                status_code=303)

    @app.post("/projects/{project}/kbs/{kb_id}/embedding", dependencies=[Depends(signed_in)])
    async def kb_embedding_submit(request: Request, kb_id: str,
                                  home: Home = in_project) -> Response:
        choice = _posted_choice(await request.form())

        def save() -> None:
            provider_id, model_id, endpoint = _chosen(choice)
            home.set_embedding(kb_id, provider_id=provider_id, model_profile_id=model_id,
                               endpoint=endpoint)

        try:
            await run_in_threadpool(save)
        except SmartRAGError as exc:
            return existing_kb_page(request, home, kb_id, exc.status, choice=choice,
                                    embedding_error=exc)
        return RedirectResponse(f"{_kb_url(home, kb_id)}?saved=embedding#topic-provider",
                                status_code=303)

    @app.post("/projects/{project}/kbs/{kb_id}/chunk", dependencies=[Depends(signed_in)])
    async def kb_chunk_submit(request: Request, kb_id: str, home: Home = in_project) -> Response:
        data = await request.form()
        values = {field: str(data.get(field, "")).strip() for field in _CHUNK_FIELDS}

        def save() -> None:
            home.set_embedding(kb_id, chunk=_chunk_settings(values))

        try:
            await run_in_threadpool(save)
        except SmartRAGError as exc:
            return existing_kb_page(request, home, kb_id, exc.status, chunk_values=values,
                                    chunk_error=exc)
        return RedirectResponse(f"{_kb_url(home, kb_id)}?saved=chunk#topic-chunk", status_code=303)

    async def start_task(request: Request, home: Home, kb_id: str, build: bool) -> Response:
        try:
            config = home.load(kb_id)
            if config.kind != "local":
                raise InvalidRequest(f"kb {kb_id!r} is remote: its server indexes it",
                                     {"kb": kb_id})
            has_index = bool((status := home.status(kb_id)).index and status.index.exists)
            kind: Kind = ("rebuild" if has_index else "new") if build else "update"
            jobs.start(home, kb_id, kind)
        except SmartRAGError as exc:
            return existing_kb_page(request, home, kb_id, exc.status, index_error=exc)
        return RedirectResponse(f"{_kb_url(home, kb_id)}#topic-index", status_code=303)

    @app.post("/projects/{project}/kbs/{kb_id}/index/build", dependencies=[Depends(signed_in)])
    async def index_build(request: Request, kb_id: str, home: Home = in_project) -> Response:
        return await start_task(request, home, kb_id, build=True)

    @app.post("/projects/{project}/kbs/{kb_id}/index/update", dependencies=[Depends(signed_in)])
    async def index_update(request: Request, kb_id: str, home: Home = in_project) -> Response:
        return await start_task(request, home, kb_id, build=False)

    @app.post("/projects/{project}/kbs/{kb_id}/index/cancel", dependencies=[Depends(signed_in)])
    def index_cancel(kb_id: str, home: Home = in_project) -> Response:
        jobs.cancel(home, kb_id)
        return RedirectResponse(f"{_kb_url(home, kb_id)}#topic-index", status_code=303)

    @app.post("/projects/{project}/kbs/{kb_id}/index/pause", dependencies=[Depends(signed_in)])
    def index_pause(kb_id: str, home: Home = in_project) -> Response:
        jobs.set_paused(home, kb_id, True)
        return RedirectResponse(f"{_kb_url(home, kb_id)}#topic-index", status_code=303)

    @app.post("/projects/{project}/kbs/{kb_id}/index/resume", dependencies=[Depends(signed_in)])
    def index_resume(kb_id: str, home: Home = in_project) -> Response:
        jobs.set_paused(home, kb_id, False)
        return RedirectResponse(f"{_kb_url(home, kb_id)}#topic-index", status_code=303)

    @app.get("/projects/{project}/kbs/{kb_id}/index/status", dependencies=[Depends(signed_in)])
    def index_status(kb_id: str, home: Home = in_project) -> Response:
        job = jobs.current(home, kb_id)
        return JSONResponse(_job_view(job.snapshot()) if job else {"running": False})

    @above_kbs.get("/settings", dependencies=[Depends(signed_in)])
    def settings_page(request: Request) -> Response:
        return page(request, "settings.html", active="settings", home=str(root),
                    home_exists=root.is_dir())

    if not kb_pages_only:
        app.include_router(above_kbs)
    app.mount("/static", StaticFiles(directory=_HERE / "static"), name="static")
    app.add_middleware(ConsoleGuard, token=token, sessions=sessions, cookie=cookie)
    return app
