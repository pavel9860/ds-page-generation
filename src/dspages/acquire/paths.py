"""Where the acquired documents and their bookkeeping live (outside the repo)."""

from pathlib import Path

from ..fillpic.paths import LAYOUTS, MANIFEST_DB, doc_hash  # noqa: F401
from ..paths import CORPUS

CC_ROOT = CORPUS
CC_INDEX = CC_ROOT / "cc_pdf_index"
TOOLS = Path(__file__).resolve().parents[3] / "tools"
WORK = LAYOUTS / "info" / "acquire"
STORE = LAYOUTS / "info" / "acquired"  # staging data (not corpus): pdf/<sha12>.pdf, lens/
DB = MANIFEST_DB  # tables got, placed
