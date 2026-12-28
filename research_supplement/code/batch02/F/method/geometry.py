"""Frozen N15/B geometry. Original simulator centers are continuous indices on pixel centers."""
import numpy as np


def to_feature(points, radii, shape, stride=4):
    """Map native pixel-center indices to feature pixel-center indices; exact 3x resize and padding."""
    height, width = (int(shape), int(shape)) if np.isscalar(shape) else tuple(map(int,shape))
    if (height, width) not in ((96,96), (128,128)):
        raise ValueError(f"Unexpected frozen N15 geometry: {height}x{width}")
    xy = np.asarray(points,dtype=float).reshape(-1,2)
    r = np.asarray(radii,dtype=float).reshape(-1)
    pad = np.array([(384-3*width)//2,(384-3*height)//2])
    return ((xy+.5)*3+pad)/stride-.5, r*3/stride
