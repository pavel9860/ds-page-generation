"""Tunable numbers of this package, one section per module."""

# generate
BG_STEP = 4
SHADOW_STEP = 2  # shadow maps from every 2nd node: the 384 px maps cannot resolve the full grid
SS = 4  # taps per photo pixel along its footprint's long axis: no aliasing up to 4 page px per photo px
FLAT_ROUNDS = 6  # _flat_part rounds at most

# photo
AREA_SAMPLES = 6
SHADOW_PX = 384
SHADOW_BIAS_MM = 0.6
PLAIN_PAPER_PROB = 0.05
PLAIN_GRAY_PROB = 0.05
TONE_LEVELS = 4096
CROSS_DEPTH_MM = 1.0  # a crossing deeper than the z-buffer by more is hidden by a fold
