import numpy as np
import pytest

from dspages.paths import corpus_folder, type_dirs


@pytest.mark.parametrize(
    "rel, folder",
    [("pdf/forms/a.pdf", "forms"), ("jpg/tables/a.jpg", "tables"), ("archive/rejected/a.pdf", "archive"), ("pdf", "pdf")],
)
def test_corpus_folder(rel, folder):
    assert corpus_folder(rel) == folder


def test_type_dirs_only_lists_existing_folders(tmp_path):
    (tmp_path / "pdf" / "forms").mkdir(parents=True)
    assert type_dirs("forms", tmp_path) == [tmp_path / "pdf" / "forms"]
    assert type_dirs("maps", tmp_path) == []


def test_document_type_is_page_majority():
    pytest.importorskip("pymupdf")
    from dspages.ingest.classify import vote

    assert vote(["text", "forms", "text"]) == "text"
    assert vote(["tables", "forms"]) == "forms"  # a tie: first in sorted order


def test_boxes_counts_match_merge(tmp_path):
    from dspages.ingest.merge import counts

    z = dict(ids=np.array([[1, 0], [1, 1]]), offsets=np.array([0, 3, 4]), cls=np.array([0, 1, 1, 0]))
    ids, hw, text = counts(z)
    assert hw.tolist() == [1, 1] and text.tolist() == [2, 0] and len(ids) == 2


def test_missing_names_the_incomplete_shards(tmp_path, monkeypatch):
    pytest.importorskip("kaggle")
    from dspages.ingest import kaggle

    monkeypatch.setattr(kaggle, "WORK", tmp_path)
    (tmp_path / "npz" / "r").mkdir(parents=True)
    (tmp_path / "npz" / "r" / "pages_r_00.npz").touch()
    out = tmp_path / "out" / "r"
    (out / "hw").mkdir(parents=True)
    assert kaggle.missing("r") == ["pages_r_00", "embeddings"]
    for f in (out / "hw" / "pages_r_00.npz", out / "scan_pct_pages_r_00.npz", out / "embeddings.npy", out / "ids.npy"):
        f.touch()
    assert kaggle.missing("r") == []


def test_selection_size_filter_either_side(tmp_path):
    from PIL import Image

    from dspages.ingest.select import big_enough

    for (w, h), ok in (((569, 800), False), ((1024, 1300), True), ((1300, 1024), True), ((900, 1440), True), ((1440, 900), True), ((1000, 1400), False)):
        Image.new("L", (w, h)).save(tmp_path / "p.png")
        assert big_enough(tmp_path / "p.png", [0]) == [ok], (w, h)
    assert big_enough(tmp_path / "none.jpg", [0]) == [False]
    import io

    import fitz

    doc = fitz.open()  # a PDF: a page that is one small image, one large image, one of text only
    for size in ((569, 800), (1024, 1440)):
        buf = io.BytesIO()
        Image.new("L", size).save(buf, "png")
        doc.new_page(width=595, height=842).insert_image(fitz.Rect(0, 0, 595, 842), stream=buf.getvalue())
    doc.new_page(width=595, height=842).insert_text((72, 72), "text")
    doc.save(tmp_path / "d.pdf")
    assert big_enough(tmp_path / "d.pdf", [0, 1, 2]) == [False, True, True]
