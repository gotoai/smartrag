import { themes as prismThemes } from "prism-react-renderer";
import type { Config } from "@docusaurus/types";
import type * as Preset from "@docusaurus/preset-classic";

const config: Config = {
  title: "Smart RAG",
  tagline: "どのエージェントからも使えるナレッジソース",
  favicon: "img/favicon.ico",

  // The defaults are the address of a GitHub project site without a custom
  // domain. The Pages workflow sets both from the repository's Pages settings.
  url: process.env.SITE_URL || "https://gotoai.github.io",
  baseUrl: process.env.TARGET_PATH || "/smartrag/",

  organizationName: "gotoai",
  projectName: "smartrag",

  onBrokenLinks: "throw",
  markdown: {
    hooks: { onBrokenMarkdownLinks: "warn" },
  },

  // Japanese is the default locale and is served without a URL prefix;
  // English lives under en/. Locale codes must be hyphenated tags (Intl.Locale
  // rejects underscores); `path` names the folder under current/i18n.
  // See README.md for the folder layout.
  i18n: {
    defaultLocale: "ja",
    locales: ["ja", "en"],
    path: "current/i18n",
    localeConfigs: {
      ja: { label: "日本語", htmlLang: "ja-JP", path: "ja_jp" },
      en: { label: "English", htmlLang: "en-US", path: "en_us" },
    },
  },

  presets: [
    [
      "classic",
      {
        docs: {
          path: "current/main",
          routeBasePath: "/",
          sidebarPath: "./sidebars.ts",
          showLastUpdateTime: true,
        },
        blog: false,
        theme: {
          customCss: "./src/css/custom.css",
        },
      } satisfies Preset.Options,
    ],
  ],

  themeConfig: {
    colorMode: { respectPrefersColorScheme: true },
    navbar: {
      // The logo links to the company site; "Smart RAG" is a separate item so
      // that it links to the docs home instead.
      logo: {
        alt: "GotoAI",
        src: "img/gotoai-logo.png",
        srcDark: "img/gotoai-logo-white.png",
        href: "https://gotoai.com/",
        target: "_blank",
        width: 128,
        height: 32,
      },
      items: [
        { to: "/", label: "Smart RAG", position: "left", className: "navbar__product-title" },
        {
          type: "docSidebar",
          sidebarId: "docs",
          position: "left",
          label: "ドキュメント",
        },
        { type: "localeDropdown", position: "right" },
        {
          href: "https://github.com/gotoai/smartrag",
          label: "GitHub",
          position: "right",
        },
      ],
    },
    footer: {
      style: "dark",
      links: [
        {
          title: "Smart RAG",
          items: [
            { label: "GitHub", href: "https://github.com/gotoai/smartrag" },
            { label: "不具合報告・要望", href: "https://github.com/gotoai/smartrag/issues" },
            { label: "GotoAI", href: "https://gotoai.com/" },
          ],
        },
      ],
      // The English version lives in
      // current/i18n/en_us/docusaurus-theme-classic/footer.json.
      copyright: `Copyright © ${new Date().getFullYear()} <a href="https://gotoai.com/">GotoAI株式会社</a>`,
    },
    prism: {
      theme: prismThemes.github,
      darkTheme: prismThemes.dracula,
      additionalLanguages: ["bash", "json", "yaml"],
    },
  } satisfies Preset.ThemeConfig,
};

export default config;
