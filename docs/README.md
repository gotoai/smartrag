# Smart RAG documentation site

The user documentation of Smart RAG: a [Docusaurus](https://docusaurus.io/) site, written in
Japanese first and translated to English.

This file is for maintainers: how to run the site and how its folders are laid out.
Everything the site needs is in `docs/`; the Python package does not use it.

## Run the site locally

It needs Node.js 20 or newer and pnpm 10 or newer. In `docs/`:

```bash
pnpm install
pnpm start                 # Japanese, live reload, http://localhost:3000/smartrag/
pnpm start --locale en     # English, live reload
pnpm build                 # both locales into build/
pnpm serve                 # serve build/ at http://localhost:3000/smartrag/
```

`pnpm start` serves one locale at a time, so the language switcher does nothing there. Run
`pnpm build && pnpm serve` before pushing: the build fails on any broken internal link.

If pnpm reports `Ignored build scripts: <package>`, decide with
`pnpm approve-builds '!<package>'` (deny, the usual answer) or
`pnpm approve-builds '<package>'` (allow), and commit `pnpm-workspace.yaml`.

## Folder layout

```
docs/
├── current/
│   ├── main/                       Japanese pages (default locale, source of truth)
│   │   ├── quickstart.md           served at the site root
│   │   ├── overview.md  installation.md  license.md
│   │   ├── guides/                 one folder per sidebar category,
│   │   └── reference/              each with a _category_.json
│   │       └── cli/                one page per command group
│   └── i18n/
│       ├── ja_jp -> ../main        symlink, so both languages sit under i18n/
│       └── en_us/
│           ├── code.json                        theme UI strings
│           ├── docusaurus-theme-classic/        navbar and footer labels
│           └── docusaurus-plugin-content-docs/
│               ├── current.json                 sidebar category labels
│               └── current/                     English pages, same paths as main/
├── src/css/custom.css              theme overrides (Japanese font stack, colours)
├── static/                         copied as-is to the site root
├── docusaurus.config.ts            site, locale and theme configuration
└── sidebars.ts                     sidebar, generated from current/main
```

| Locale | Folder | URL |
| --- | --- | --- |
| Japanese (default) | `current/main/` | `/smartrag/…` |
| English | `current/i18n/en_us/docusaurus-plugin-content-docs/current/` | `/smartrag/en/…` |

The locale codes stay `ja` and `en` (Docusaurus rejects underscores in locale codes);
`localeConfigs[..].path` maps them to the `ja_jp` and `en_us` folders.

Edit Japanese pages in `current/main/`. Do not run `pnpm write-translations --locale ja`: it
would write through the `ja_jp` symlink into `current/main/`.

## Writing and translating pages

1. Write the Japanese page under `current/main/`. Frontmatter sets the order and names:

   ```yaml
   ---
   sidebar_position: 2
   title: ページタイトル
   sidebar_label: 短いラベル
   description: 検索エンジン向けの説明
   ---
   ```

   A folder becomes a sidebar category; give it a `_category_.json` with its label and
   position.

2. Copy the page to the same relative path under
   `current/i18n/en_us/docusaurus-plugin-content-docs/current/` and translate it, keeping the
   frontmatter keys. A page missing in English falls back to the Japanese one.

3. After adding a category or changing a navbar or footer label, run
   `pnpm write-translations --locale en` and translate the new entries in the JSON files under
   `current/i18n/en_us/`.

A page marked 準備中 / "In preparation" is an outline only. Remove the note when the page is
written, in both languages.

Pages are MDX: a stray `<` or `{` in prose breaks the build (use backticks), and raw HTML needs
JSX-style attributes. Code samples must never contain a real API key.

## Publishing

`.github/workflows/docs.yml` builds the site on every pull request that touches `docs/`.
Publishing is manual: Actions → Docs → Run workflow. It needs Settings → Pages → Source set to
**GitHub Actions**, and takes the site's address from the same settings.
