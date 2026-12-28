# Translations

Each language is one file here: `uk.json`, `de.json`, `ja.json` and so on. The keys are the English texts of the
interface, the values are their translations:

```json
{
  "_language": "Deutsch",
  "_english": "German",
  "Generate": "Generieren",
  "Describe the image…": "Beschreibe das Bild…"
}
```

The first translations were made quickly, some by machine, so mistakes are likely. Fixes from people who speak the
language are very welcome.

## Fix a mistake

1. Open your language file on GitHub and press the pencil (Edit) button.
2. Change only the text on the right of the colon; keep the key on the left exactly as it is.
3. Keep `…`, `+`, `[ ]`, `<code>`, file names and words such as LoRA, VAE, ControlNet, Seed, int8 and int4 as they are.
4. Press "Propose changes", then "Create pull request". Say in a line what you fixed.

## Add a language

1. Copy `en.json` to `<code>.json`, where `<code>` is the two-letter language code (`pl`, `ko`, `tr`…).
2. Set `_language` to the language's own name and `_english` to its name in English.
3. Translate the values. A text you leave out shows in English, so a partial file is fine.
4. Add `{ "code": "<code>", "name": "<own name>" }` to `index.json`; this list is the language menu in Settings.
5. Send a pull request.

## The help

The help is one file per language too: `../help/<code>.html`. Change the text between the tags and keep the tags. A name in
double brackets, such as `[[Start]]`, is a button: leave it in English, the program puts in the name the person sees on the screen.
A new language needs its own help file: copy `en.html` and translate it.

## Check

`go test ./web/` (in `release/src/`) checks every file: valid JSON, listed in `index.json`, no keys that are missing from
`en.json` (usually a typo), and it tells how many texts are not translated yet.

`en.json` is the full list of texts. When the interface gets a new text, it is added there first; the other files
can follow later.
