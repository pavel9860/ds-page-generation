"""Tunable numbers of this package, one section per module."""

# lang
COMPARABLE = (0.5, 2.0)  # garbled: the English translation's word count / the input's outside this range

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
