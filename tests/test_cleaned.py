"""tools/cleaned.py: the flags of a hand-judged check folder (kept jpg = clean, deleted = warped) and the rows of the documents moved out of the corpus."""

import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))


@pytest.fixture(scope="module")
def C():
    if not os.environ.get("DSPAGES_ROOT"):
        pytest.skip("needs the corpus environment (DSPAGES_ROOT)")
    import cleaned

    return cleaned


def test_flag_rows_kept_is_clean_deleted_is_warped(C):
    ix = pd.DataFrame(dict(file=["000000_aaa_p0.jpg", "000001_bbb_p3.jpg"], h=["aaa", "bbb"], page=[0, 3], path=["pdf/x/aaa.pdf", "pdf/x/bbb.pdf"]))
    rows = C.flag_rows("check", ix, {"000000_aaa_p0.jpg"}, "20261125")
    assert [(r[1], r[2], r[3]) for r in rows] == [("clean", "aaa", "0"), ("warped", "bbb", "3")]  # the page is text, as in the table


def test_forget_takes_the_rows_of_the_documents_aside_and_leaves_the_trace(C, monkeypatch, tmp_path):
    db = sqlite3.connect(":memory:")
    db.execute(f"attach database '{tmp_path / 'aside.sqlite'}' as aside")
    db.execute("create table plan (doc text, lang text)")
    db.execute("create table hw_det (doc integer, page integer)")
    db.execute("create table cleaned_trace (doc text)")
    db.executemany("insert into plan values (?, 'en')", [("aaaaaaaaaaaa",), ("bbbbbbbbbbbb",)])
    db.executemany("insert into hw_det values (?, 0)", [(7,), (8,)])
    db.execute("insert into cleaned_trace values ('aaaaaaaaaaaa')")
    monkeypatch.setattr(C.embstore, "manifest", lambda: {7: "pdf/x/aaaaaaaaaaaa_en.pdf", 8: "pdf/x/bbbbbbbbbbbb_en.pdf"})
    assert C.forget(db, {"aaaaaaaaaaaa"}) == {"plan": 1, "hw_det": 1}
    assert db.execute("select doc from plan").fetchall() == [("bbbbbbbbbbbb",)]
    assert db.execute("select count(*) from aside.plan").fetchone()[0] == 1  # kept aside
    assert db.execute("select count(*) from cleaned_trace").fetchone()[0] == 1  # the trace stays
