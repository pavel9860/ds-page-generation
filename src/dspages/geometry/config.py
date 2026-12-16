"""Tunable numbers of this package, one section per module."""

# strip
MAX_STEPS = 200
MAX_DPHI = 0.2
STEP_TOL = 1e-5  # m: stop when no node moves more than this in a step (a contact switching on and off
REG = 1e-9

# surface
FIT_ITS = 5  # local / global iterations of surface.fit on the page mesh (generated pages: diagonal p99 0.03 %, worst page 0.6 %)
FIT_COARSE = 16  # fit solves first on every 4th node when that coarse mesh has at least this many on its short side
FIT_COARSE_ITS = 50  # and on its coarse mesh first (1/16 of the nodes: the long slides)
FIT_ANCHOR = 1e-2  # weight of each node's hold to its point on the shape, to one spring's
