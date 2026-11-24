"""The fragile parts of the seed text pipeline (tools/seed_texts.py, seed_pick.py, ingest.lang.garbled, hand.plan, multilang.filledforms): the places where a run
died, lost its work or dropped good pages."""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))


@pytest.fixture(scope="module")
def ST():
    if not os.environ.get("DSPAGES_ROOT"):
        pytest.skip("needs the corpus environment (DSPAGES_ROOT)")
    import seed_texts  # an import error is a failure, not a skip

    return seed_texts


# --- texts are never lost -------------------------------------------------------------------------------------------------------------------------


def test_load_done_keeps_whole_lines_and_repairs_a_torn_last_line(ST, tmp_path):
    f = tmp_path / "hw.jsonl"
    a, b = dict(path="p/a.pdf", page=1, lang="en", text="x"), dict(path="p/b.pdf", page=2, lang="ja", text="y")
    f.write_text(json.dumps(a) + "\n" + json.dumps(b) + "\n" + '{"path": "p/c.pdf", "pa')  # a kill in the middle of the third line
    done = ST.load_done(f)
    assert set(done) == {("p/a.pdf", 1), ("p/b.pdf", 2)}
    assert f.read_text().endswith("\n") and len(f.read_text().splitlines()) == 2  # the next append starts on a new line
    assert not f.with_suffix(".tmp").exists()


def test_load_done_of_a_missing_file_is_empty(ST, tmp_path):
    assert ST.load_done(tmp_path / "none.jsonl") == {}


def test_a_relabelled_page_is_still_done(ST, tmp_path):
    """The key is (path, page), not the language: a page relabelled en -> kn must not be read again at the next start."""
    f = tmp_path / "hw.jsonl"
    f.write_text(json.dumps(dict(path="p/a.pdf", page=5, lang="kn", text="x")) + "\n")
    assert ("p/a.pdf", 5) in ST.load_done(f)


def test_text_length_follows_the_page_capacity(ST):
    cuts = [ST.cut(f"p/{i}.pdf", i) for i in range(500)]
    assert cuts == [ST.cut(f"p/{i}.pdf", i) for i in range(500)]  # the same page always gets the same length
    assert 300 <= min(cuts) and max(cuts) <= 2.8 * 1000
    assert 600 <= sorted(cuts)[250] <= 1000  # the median is about what a handwritten page holds


# --- the garbled check ------------------------------------------------------------------------------------------------------------------------------


def test_garbled_is_local_and_catches_broken_extractions():
    from dspages.ingest import lang

    assert lang.garbled("some text \udf06 with a lone surrogate " * 5) is True
    assert lang.garbled("1234 .... ---- 5678") is True  # no letters
    for junk in ("\ufffc\n" * 80 + "Chapter one", "=\u2022\u2022\u2022\u00b0\u2022\u2022x\u2022 `\u2022\u2022OK\u2022 " * 12, "\uf012\uf01b\uf009 " * 40):
        assert lang.garbled(junk) is True  # symbol / private-use / replacement characters 
    assert lang.garbled("A page of plain text, with a few \u2022 bullets of a list in it. " * 6) is False
    assert lang.garbled("日本語の文章がここにあります。" * 20) is False  # no spaces, few 'words': not a reason
    assert lang.junk_share("\u2022 first point\n\u2022 second point\n\u2022 third point of the list") < 0.1  # bullets of a real list are not junk


def test_usable_script_switch():
    from dspages.hand import plan

    kn_as_en = dict(text="ಕನ್ನಡ ಪಠ್ಯ " * 30, lang="en", kind="article")
    assert plan.usable(kn_as_en, repeats=True) is False  # the label is wrong: the script test refuses it
    assert plan.usable(kn_as_en, repeats=True, script=False) is True  # the seed flow keeps it (and relabels it)


def test_seed_set_is_not_checked_again_at_plan_time(tmp_path, monkeypatch):
    """load_texts of a seed set (repeats) keeps every passage as read: no second script / Google check (it was an hour of Google calls, then; garbled is local now)."""
    from dspages.hand import plan

    f = tmp_path / "t.jsonl"
    f.write_text("".join(json.dumps(dict(text=f"text {i} " * 20, lang="en", kind="article", doc=f"d{i}")) + "\n" for i in range(3)))
    monkeypatch.setattr(plan, "usable", lambda *a, **k: pytest.fail("usable called for a seed set"))
    assert len(plan.load_texts([str(f)], repeats=True)) == 3


def test_filled_form_skips_only_the_unread_outline_error(monkeypatch, tmp_path):
    from dspages.multilang import filledforms as FF

    make_pdf(str(tmp_path / "f.pdf"), ["Name: ________  Date: ________ " * 3])
    job = (str(tmp_path / "f.pdf"), 0, "en", str(tmp_path), 0)

    def unread(*a, **k):
        raise LookupError("text drawn as paths not read: abc_en_3")

    monkeypatch.setattr(FF, "spots", unread)
    assert FF.prep_one(job) is None  # skipped (and named in the log)

    def other(*a, **k):
        raise LookupError("ICU has no transform")

    monkeypatch.setattr(FF, "spots", other)
    with pytest.raises(LookupError):
        FF.prep_one(job)


# --- reading a page ---------------------------------------------------------------------------------------------------------------------------------


def make_pdf(path, paras):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    for p in paras:
        page.insert_textbox(pymupdf.Rect(72, y, 520, y + 90), p, fontsize=11)
        y += 100
    doc.save(path)
    doc.close()


def test_passage_starts_on_any_block_not_only_a_capitalised_one(tmp_path):
    """A page whose blocks all start in lowercase (or in an uncased script that Python calls lowercase, Georgian) is still a page."""
    from dspages.hand import texts

    pdf = tmp_path / "p.pdf"
    make_pdf(str(pdf), ["and so the story goes on, with many words in a row, " * 4, "then it ends, after a long and winding road home. " * 4])
    t = texts.passage((dict(path=str(pdf), kind="article", doc="d", lang="en", page=1, follow=1, layout=True, native=True, cut=300), 1))
    assert t and len(t["text"]) >= 120


def test_passage_length_follows_cut(tmp_path):
    from dspages.hand import texts

    pdf = tmp_path / "p.pdf"
    make_pdf(str(pdf), [f"Paragraph number {i}. " + "words of the text of a page " * 6 for i in range(8)])
    job = lambda cut: (dict(path=str(pdf), kind="article", doc="d", lang="en", page=1, follow=1, layout=True, native=True, cut=cut), 1)
    short, long = texts.passage(job(300)), texts.passage(job(1500))
    assert len(short["text"]) < len(long["text"])


def test_unread_outlines_read_as_the_text_layer_only_when_asked(monkeypatch):
    """legacy.path_lines raises for outline text nobody has read; a seed page with a real text layer reads as its layer instead (UNREAD_OK)."""
    import pymupdf

    from dspages.layout import legacy

    monkeypatch.setattr(legacy, "path_glyphs", lambda page: [[pymupdf.Rect(0, 0, 5, 5)]] * 60)

    class Page:
        number, parent = 7, type("D", (), {"name": "/x/not_in_the_table.pdf"})()

        def __init__(self, words):
            self.words = words

        def get_text(self, kind):
            return [(0, 0, 1, 1, "w")] * self.words

    with pytest.raises(LookupError, match="paths not read"):
        legacy.path_lines(Page(200))
    tok = legacy.UNREAD_OK.set(True)
    try:
        assert legacy.path_lines(Page(200)) == []  # a text layer of 200 words: read it
        with pytest.raises(LookupError):
            legacy.path_lines(Page(10))  # a page with no real text layer stays unread
    finally:
        legacy.UNREAD_OK.reset(tok)


def test_known_outline_readings_are_unchanged():
    """The 65 readings of the agents match what path_glyphs finds now (the detector was once changed and broke 41 of them)."""
    import glob

    import pymupdf

    from dspages import paths as P
    from dspages.layout import legacy

    known = json.load(open(legacy.PATH_READ))
    checked = 0
    for key, v in list(known.items())[:12]:
        stem, pg = key.rsplit("_", 1)
        f = glob.glob(f"{P.ROOT}/Layouts/pdf/*/{stem}.pdf")
        if not f:
            continue
        with pymupdf.open(f[0]) as doc:
            assert [len(l) for l in legacy.path_glyphs(doc[int(pg)])] == v["glyphs"], key
        checked += 1
    if not checked:
        pytest.skip("corpus not mounted")


# --- the forms --------------------------------------------------------------------------------------------------------------------------------------


def prepared_forms(work, labels=("Name", "Date of birth", "Name")):
    """work/in_0000.json of one form with the given field labels, as filledforms.prepare writes it."""
    work.mkdir(parents=True, exist_ok=True)
    item = dict(form_id="f1", lang="en", image="x.jpg", seed={}, boxes=[dict(i=i, chars=20, h_lines=1, label=l) for i, l in enumerate(labels)])
    (work / "in_0000.json").write_text(json.dumps([item]))
    return item


def test_labels_are_translated_once_per_unique_label_in_one_call(ST, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ST, "tagged_lines", lambda texts, tl, sl="auto": calls.append(list(texts)) or [t.upper() for t in texts])
    work = tmp_path / "forms_work"
    prepared_forms(work)
    ST.english_labels(work)
    assert calls == [["Date of birth", "Name"]]  # three boxes, two unique labels, one batch
    boxes = json.loads((work / "in_0000.json").read_text())[0]["boxes"]
    assert [b["label_en"] for b in boxes] == ["NAME", "DATE OF BIRTH", "NAME"]
    assert not list(work.glob("*.tmp"))


def test_labels_already_translated_are_not_asked_again(ST, tmp_path, monkeypatch):
    monkeypatch.setattr(ST, "tagged_lines", lambda *a, **k: pytest.fail("asked Google again"))
    work = tmp_path / "forms_work"
    item = prepared_forms(work, ("Name",))
    item["boxes"][0]["label_en"] = "name"
    (work / "in_0000.json").write_text(json.dumps([item]))
    ST.english_labels(work)


def run_fill_cpu(tmp_path, monkeypatch, label_en):
    """tools/multilang/forms/fill_cpu.py main() over one prepared form, no rendering: the call into dspages.multilang.formfill must match its signatures."""
    sys.path.insert(0, str(Path(__file__).parents[1] / "tools" / "multilang" / "forms"))
    import fill_cpu

    work = tmp_path / "forms_work"
    item = prepared_forms(work, ("Name", "Date"))
    if label_en:
        for b in item["boxes"]:
            b["label_en"] = b["label"].lower()
        (work / "in_0000.json").write_text(json.dumps([item]))
    (work / "meta.json").write_text(json.dumps({"f1": dict(lang="en", path="p.pdf", page=0)}))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["fill_cpu", str(work), str(out), "10", "--no-render"])
    fill_cpu.main()
    return out


def test_fill_cpu_runs_end_to_end_on_translated_labels(tmp_path, monkeypatch):
    out = run_fill_cpu(tmp_path, monkeypatch, label_en=True)
    answers = json.loads((out / "answers.json").read_text())
    assert set(answers["f1"]) <= {"0", "1"} and answers["f1"]  # a value per field it can fill, keyed by box number


def test_fill_cpu_refuses_untranslated_labels_instead_of_crawling(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="seed_texts.py labels"):
        run_fill_cpu(tmp_path, monkeypatch, label_en=False)


def test_table_of_empty_cells_is_left_out_not_a_crash():
    from dspages.hand import tables

    assert tables.table_block([["", " "], [""]], None, 2.0, 100.0, 100.0, None, 0, 0.0) == ([], [], 0.0)


def test_a_unit_that_measures_negative_gives_no_strokes_not_a_crash():
    """A run of kashida (U+0640) in an Arabic handwriting font measured negative and crashed the whole page (Image.new: width < 0)."""
    from hwsynth import fonts, skeleton

    cands = fonts.FontIndex().candidates("Arabic")
    if not cands:
        pytest.skip("no Arabic handwriting font installed")
    for f in cands[:5]:
        skeleton.glyph(f, "ـ" * 12)  # must not raise


def test_vline_in_place_equals_the_old_transposed_copy():
    """paper.vline draws on the columns of the sheet itself; it used to copy the whole sheet twice per line (a third of the paper's time). Same pixels."""
    import numpy as np

    from dspages.hand import paper

    def old_vline(img, x, y0, y1, col, th, a=0.9):
        t2 = np.ascontiguousarray(img.transpose(1, 0, 2))
        paper.hline(t2, x, y0, y1, col, th, a)
        img[:] = t2.transpose(1, 0, 2)

    base = np.random.default_rng(0).random((200, 300, 3)).astype(np.float32)
    for x, y0, y1, th, a in ((40.3, 0, 200, 1.4, 0.9), (299.5, 10, 190, 2.2, 0.6), (-1.0, 0, 200, 1.0, 0.9), (150.0, 50, 400, 1.7, 0.8)):
        new, old = base.copy(), base.copy()
        paper._R[0] = np.random.default_rng(7)
        paper.vline(new, x, y0, y1, (0.2, 0.3, 0.7), th, a)
        paper._R[0] = np.random.default_rng(7)
        old_vline(old, x, y0, y1, (0.2, 0.3, 0.7), th, a)
        assert np.array_equal(new, old), (x, y0, y1)


def scan_pdf(path, picture):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    if picture:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 80), False)
        pix.set_rect(pix.irect, (230, 230, 230))
        page.insert_image(page.rect, pixmap=pix)
    page.insert_text((72, 100), "A line of text on the page, as an OCR layer or as real print.", fontsize=11)
    doc.save(path)
    doc.close()


def test_a_scan_with_a_text_layer_is_not_a_digital_page(tmp_path):
    """b20d9cafdf0d p1: one picture over the whole page with a hidden OCR text layer on it. mostly_picture is the one test (the page backgrounds
    of the language dataset and the listing of scan pages use it)."""
    import pymupdf

    from dspages.multilang.config import Config
    from dspages.multilang.pages import mostly_picture

    scan_pdf(str(tmp_path / "scan.pdf"), True)
    scan_pdf(str(tmp_path / "digital.pdf"), False)
    cover = Config().max_picture_cover
    with pymupdf.open(tmp_path / "scan.pdf") as a, pymupdf.open(tmp_path / "digital.pdf") as b:
        assert mostly_picture(a[0], cover) is True and mostly_picture(b[0], cover) is False


class FakeStrips:
    """hand.strip of best_fit: a strip as wide as its text, counting what is written (writing a text is the slow part of a filled form)."""

    def __init__(self):
        self.written = []

    def strip(self, text):
        import numpy as np

        self.written.append(text)
        return type("S", (), {"alpha": np.zeros((10, 8 * len(text)))})()


def test_best_fit_writes_the_shorter_option_only_when_the_longer_does_not_fit():
    from dspages.pagegen.forms import best_fit

    full, short = "a long answer of several words", "a long answer"
    hand = FakeStrips()
    assert best_fit(hand, [full, short], 8 * len(full)).alpha.shape[1] == 8 * len(full)
    assert hand.written == [full]  # the longer fits: nothing else is written
    hand = FakeStrips()
    assert best_fit(hand, [short, full], 8 * len(short)).alpha.shape[1] == 8 * len(short)
    assert hand.written == [full, short]  # the longer does not fit: the shorter is written


def test_median_below_equals_numpy_median():
    import numpy as np

    from dspages.pagegen.forms import _median_below

    rng = np.random.default_rng(0)
    for rows in (1, 2, 3, 6, 11, 12):
        row = rng.integers(0, 256, (rows, 500), dtype=np.uint8)
        row[:, :50] = 175  # the limit itself
        assert np.array_equal(_median_below(row, 175), np.median(row, axis=0) < 175), rows


def test_a_language_without_a_line_bank_fills_what_it_can(monkeypatch):
    """'mul' (unknown language, 9 forms) has no line bank: script_of crashed the whole fill run after the labels were translated. The fields that
    need a bank stay empty, the others are filled."""
    from dspages.multilang import formfill as FF

    assert FF.script_of("mul") is None
    item = dict(form_id="f1", boxes=[dict(i=0, chars=12, label="Name", label_en="name"), dict(i=1, chars=30, label="Notes", label_en="notes")])
    answers, prov = FF.fill_form(item, "mul", set())
    assert isinstance(answers, dict) and set(answers) <= {"0", "1"}


def test_clean_expands_latin_ligatures_and_nothing_else():
    from dspages.hand.util import clean

    assert clean("ﬁnd the oﬃce, ﬂow ﬀ ﬆ") == "find the office, flow ff st"
    assert clean("inter­national") == "international"  # the soft hyphen is not printable: dropped
    assert clean("① ½") == "① ½"  # no other compatibility folding


def test_form_pages_read_with_the_text_layer_fallback(monkeypatch, tmp_path):
    """prep_one and fill_window read a form page whose outlines are unread (a logo) through its text layer: 147 of 331 skipped forms."""
    from dspages.layout import legacy
    from dspages.multilang import filledforms as FF

    seen = []
    monkeypatch.setattr(FF, "spots", lambda *a, **k: seen.append(legacy.UNREAD_OK.get()) or (_ for _ in ()).throw(LookupError("paths not read")))
    make_pdf(str(tmp_path / "f.pdf"), ["Name: ________"])
    FF.prep_one((str(tmp_path / "f.pdf"), 0, "en", str(tmp_path), 0))
    assert seen == [True]
