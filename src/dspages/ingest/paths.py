"""Where the ingest of acquired documents lives (outside the repo): store, work dir, the corpus tables it extends."""

from ..fillpic.paths import EMB, INFO, LAYOUTS, MANIFEST_DB  # noqa: F401
from ..paths import CORPUS, HWDET_WEIGHTS  # noqa: F401

WORK = INFO / "ingest"
DB = WORK / "ingest.sqlite"
ACQ = LAYOUTS / "info" / "acquired"  # staging data until `place`: pdf/<sha12>.pdf (dspages.acquire), img/<sha12>.jpg (hard links of the Lens images), lens/
LENS = ACQ / "lens"
ACQ_DB = MANIFEST_DB  # table got of dspages.acquire
PARQUET = INFO / "scan_pct.parquet"
LANG_MODELS = CORPUS / "models" / "langmodels"
