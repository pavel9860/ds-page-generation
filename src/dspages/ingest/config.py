"""Tunable numbers of this package, one section per module."""

# lang

MAX_JUNK = 0.3  # garbled: share of symbol / private-use / replacement characters from which a text is broken

# litefeat
GRID = (8, 6)  # rows x columns of the density grids

# pages
SHARD_PAGES = 10_000

# classify
CLASSIFY_FOLDER_PAGES = 4000  # pages at most per clean folder
CLASSIFY_FOLDS = 5
CLASSIFY_WORKERS = 10

# local
EMBED_BATCH = 5  # pages per step on a CPU
LOG_PAGES = 10  # pages between a progress line (and a save of the embedding)
