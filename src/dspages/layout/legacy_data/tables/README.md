# Legacy-font tables

Decoding tables of the PDF fonts whose text is typed codes (Preeti, Kruti Dev, Bijoy, cp1251 fonts ...). Code: `src/dspages/layout/legacy_tables.py` (`route(font)`, `decode(font, text)`).

## Files
| file | what |
|---|---|
| `padma/ ml/ punjabi/ tibetan/ preeti.json nudi.json bijoy.json geetanjali.json chains.json charmaps.json` | the published tables (sources and licences in `LICENSES/`) |
| `aliases.json` | font key -> [kind, table]: a font that uses a published table under another name (found by name, by code agreement or by `tools/ocr_tables.py`) |
| `labelled.json`, `labelled_source.json` | glyphs read one by one by hand (`tests/legacy_label`, `tools/export_labelled.py`); they fill only the codes a published table leaves as typed |
| `ocr.json` | tables read from pictures: `{"_scripts", "_done", "_source", family: {code: text}}`; `_source` = `lines` (fitted to text read from pictures, 98-100 % right on known fonts) or `sheet` (two agreeing readings of the glyphs, about 80 %: provisional) |
| `UNICODE_OK.json` | fonts of real Unicode (no table needed) and symbol fonts (no text) |
| `AUDIT.json` | legacy fonts of the corpus that no table decodes (`tools/table_audit.py report`: every non-Latin document read by the reader) |
| `COVERAGE.*`, `INDEX.*`, `CHECK.json` | what is covered (`tools/tables_coverage.py`, `tables_index.py`); CHECK.json is the old own-table check, replaced by `tools/table_audit.py` (archive/info/legacy/audit/tables.parquet) |
| `export/` | every table as `0xCODE<TAB>0xUNICODE[+...]` mapping files + `index.tsv` (`tools/export_tables.py`) |

Order of precedence: published table, then hand labels on the codes it leaves as typed; a font with no published table uses `ocr.json` behind the hand labels.

## Rebuild (from `pages_generation/`)
```
python tools/table_audit.py scan && python tools/table_audit.py decode && python tools/table_audit.py report   # every legacy font through the reader, checked; AUDIT.json
python tools/ocr_tables.py [--docs N --pages N]   # fills aliases / ocr.json / UNICODE_OK.json font by font (resumable: finished fonts are skipped)
python tools/ocr_tables.py --dump FONT            # text-line pictures in .tmp/reads/FONT/ for an agent: texts.json = the text of each picture
python tools/ocr_tables.py --sheet FONT           # glyph sheet (and --sheet2, the independent second one): glyph_texts.json / glyph_texts2.json
python tools/tables_coverage.py && python tools/tables_index.py && python tools/export_tables.py
```
Algorithms: `src/dspages/layout/legacy_fit.py` (fit, gate, published match, language-model explain, decipherment); evidence: `legacy_evidence.py`; tests: `tests/test_legacy_fit.py`.

## State
Fonts of the learned families without a table: 1.4 % of the glyph uses; 58 legacy text fonts of the corpus without a table in 128 documents (the rest are symbol fonts). Own tables checked by `table_check.py`: recognized 24, improved 27, not better 55 (low coverage), no text 49 - treat `sheet` tables as provisional; `tests/legacy_pages/` holds page renders of the fonts that have no glyph sheet and too little text.
