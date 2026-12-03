# Vietnamese and English in the app

The local app (`vietquant app`) speaks Vietnamese and English. Everything you read is translated:
navigation, page titles, labels, help text, units, validation errors, empty, loading and error
states, buttons, run statements, key figures, table headers, command-palette entries and toasts.

## Choosing the language

The **Language** switch sits in the sidebar next to the theme switch. The choice is stored on
this device (`localStorage`). On first visit the app uses Vietnamese when `navigator.language`
starts with `vi`, English otherwise. Switching keeps the page you are on and its settings.

## Numbers

Numbers follow the language and are never translated by hand:

| | Vietnamese | English |
|---|---|---|
| Thousands and decimals | `1.234,5` | `1,234.5` |
| Minus sign | `−` (a real minus) | `−` |

Digits are tabular so columns line up. Number fields accept both `.` and `,` as the decimal
mark in Vietnamese and show the localised form. Research Cards are written in the language of the
question, like `vietquant card render`.

## Ask a research question

**Research → Ask a research question** turns a sentence into a plan and a Research Card.

1. Type a question, or pick one of the example questions (they come from the recipe library,
   `GET /api/recipes`, optionally filtered with `?category=`).
2. The plan appears as you type (`POST /api/ask/plan`): the hypothesis, the rejection rule, the
   data, the trial budget and the steps. Nothing has run yet.
3. Run with ⌘/Ctrl + Enter (`POST /api/ask/run`). The server rebuilds the plan from the question
   text, so a client cannot inject steps. The result is a sealed Research Card.
4. Export the card as JSON, HTML or Markdown, or copy the command that reproduces it.

Results are statistics and simulations on synthetic or supplied data, never advice. Requests are
accepted on loopback only, need the app header, and a question is limited to 2,000 characters.

## How the translation works

- One dictionary per language lives in `src/vietquant/app/static/i18n.js`
  (`window.VQ_I18N = { en: {…}, vi: {…} }`). No framework, no network.
- `app.js` reads messages with `t('id', { name: value })`; `{name}` marks a value to insert.
  Counts use `plural(n, 'noun_id')` with `"one|many"` nouns, and prose with embedded markup uses `rich`.
- Known server error codes map to `error_<code>`; any other server message is shown as sent.
- Names that the server sends (strategies, samplers, factor metrics, portfolio methods) are looked up
  as `<prefix>_<name>` and fall back to the server text.
- Dashboards drawn by `viz/assets/dashboard.js` translate their labels from one table when the page
  language is `vi` (`document.documentElement.lang`). Any other language, and standalone HTML
  reports written by the CLI, stay in English. Numbers are always the computed ones.

### Adding or changing a string

1. Add the id to **both** `en` and `vi` in `i18n.js` (keep the keys sorted).
2. Use `t('id')` in `app.js`. Write Vietnamese with full diacritics, in NFC.
3. Run `uv run pytest -q tests/test_app_i18n.py`. It checks that both languages have the same ids,
   that placeholders match, that Vietnamese is NFC, that every id used exists, and that no English
   sentence is left in `app.js` outside the dictionary.

## Limits

- Messages that come from the server stay English unless the error code is mapped.
- The `dashboard.js` table covers the labels and prose of the shipped dashboards; text built from
  new payload fields appears in English until its sentence is added to the table.
