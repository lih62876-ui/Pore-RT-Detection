"""Parallel-beam pore projection onto weld radiographs.

Coordinates use object-plane-equivalent pixels, including z. Pixel centres are
at integer x,y. An ellipsoid may rotate within the detector plane. Its c axis
is parallel to the beam. Shape/position/depth values describe the synthetic
geometry, never an inversion of a single radiograph. PSF and sampling belong
to the added signal; the acquired background already has its own response.
"""
from dataclasses import asdict, dataclass
from numbers import Integral

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class Pore:
    x: float
    y: float
    z: float
    a: float
    b: float
    c: float
    angle_deg: float = 0.

    def __post_init__(self):
        if not np.all(np.isfinite(tuple(asdict(self).values()))) or min(self.a, self.b, self.c) <= 0:
            raise ValueError("Pore centre/angle must be finite and all semi-axes positive.")


def layout_pores(kind, cx, cy, *, radius_px=3., aspect_xy=1., aspect_z=1.,
                 spacing_ratio=1., angle_deg=0., depth_gap_px=None, n_cluster=5, seed=0):
    """Create geometric fixtures. a=r, b=r*aspect_xy, c=r*aspect_z.

    Pair centres are spaced by 2*a*spacing_ratio along their rotated a axis.
    A cluster has a central pore and a seeded, jittered ring. Spacing is nominal
    for the ring. Depths default to separate layers. Setting the gap to zero
    permits coalescence; its amount is reported. 'zero' and 'sham' have no pores.
    """
    if kind in ("zero", "sham"):
        return []
    if not np.all(np.isfinite([cx, cy, radius_px, aspect_xy, aspect_z, spacing_ratio, angle_deg])):
        raise ValueError("Nonfinite layout input.")
    if min(radius_px, aspect_xy, aspect_z) <= 0 or spacing_ratio < 0:
        raise ValueError("Invalid radius, aspect or spacing.")
    a, b, c = radius_px, radius_px*aspect_xy, radius_px*aspect_z
    dz = 2*c + 0.5 if depth_gap_px is None else float(depth_gap_px)
    if not np.isfinite(dz) or dz < 0:
        raise ValueError("depth_gap_px must be nonnegative.")
    distance = 2*a*spacing_ratio
    angle = np.deg2rad(angle_deg)
    if kind == "single":
        offsets = [(0., 0.)]
    elif kind == "pair":
        offsets = [(s*distance*np.cos(angle)/2, s*distance*np.sin(angle)/2) for s in (-1, 1)]
    elif kind == "cluster":
        if not isinstance(n_cluster, Integral) or not 3 <= n_cluster <= 64:
            raise ValueError("Use 3..64 pores per cluster.")
        rng = np.random.default_rng(seed)
        n_outer = n_cluster-1
        azimuth = angle + (np.arange(n_outer) + rng.uniform(-.12, .12, n_outer))*2*np.pi/n_outer
        radii = distance * rng.uniform(.88, 1.12, n_outer)
        offsets = [(0., 0.)] + list(zip(radii*np.cos(azimuth), radii*np.sin(azimuth)))
    else:
        raise ValueError("Layout must be single, pair, cluster, zero or sham.")
    return [Pore(float(cx+dx), float(cy+dy), float(c+i*dz), float(a), float(b),
                 float(c), float(angle_deg)) for i, (dx, dy) in enumerate(offsets)]


def _prepare_geometry(shape, pores, supersample, wall_bounds_px):
    if (len(shape) != 2 or not all(isinstance(x, Integral) and x > 0 for x in shape)
            or not isinstance(supersample, Integral) or not 1 <= supersample <= 31):
        raise ValueError("Need a positive 2D shape and integer 1..31 subrays per axis.")
    if wall_bounds_px is not None:
        lo, hi = wall_bounds_px
        if not np.all(np.isfinite([lo,hi])) or not lo < hi:
            raise ValueError("Invalid slab depth bounds.")
    h, w = shape
    cache = []
    for p in pores:
        if not isinstance(p, Pore):
            raise TypeError("pores must contain Pore dataclasses.")
        co, si = np.cos(np.deg2rad(p.angle_deg)), np.sin(np.deg2rad(p.angle_deg))
        rx = np.hypot(p.a*co, p.b*si)
        ry = np.hypot(p.a*si, p.b*co)
        if p.x-rx < -.5 or p.x+rx > w-.5 or p.y-ry < -.5 or p.y+ry > h-.5:
            raise ValueError("Pore lies outside the sampled image. Choose a larger ROI.")
        if wall_bounds_px is not None and (p.z-p.c < lo-1e-10 or p.z+p.c > hi+1e-10):
            raise ValueError("Pore extends beyond specified wall bounds.")
        cache.append((p, co, si))
    return cache


def _project(shape, pores, supersample, wall_bounds_px, kappa):
    pores = list(pores)
    cache = _prepare_geometry(shape, pores, supersample, wall_bounds_px)
    h, w = shape
    occ = np.zeros((len(pores), h, w), dtype=float)
    thickness = np.zeros((h, w), dtype=float)
    coalesced = np.zeros_like(thickness)
    transmission_increment = np.zeros_like(thickness) if kappa is not None else None
    if cache:
        # Evaluate just the common object bounding box; padded full arrays align
        # the exported masks to the original image without constructing a 3-D volume.
        x0 = max(0, int(np.floor(min(p.x - max(p.a,p.b) for p in pores)-.5)))
        x1 = min(w, int(np.ceil(max(p.x + max(p.a,p.b) for p in pores)+.5))+1)
        y0 = max(0, int(np.floor(min(p.y - max(p.a,p.b) for p in pores)-.5)))
        y1 = min(h, int(np.ceil(max(p.y + max(p.a,p.b) for p in pores)+.5))+1)
        roi = np.s_[y0:y1, x0:x1]
        yy, xx = np.ogrid[y0:y1, x0:x1]
        offset = (np.arange(supersample)+.5)/supersample - .5
        weight = 1./(supersample*supersample)
        for dy in offset:
            for dx in offset:
                lows, highs = [], []
                for j, (p, co, si) in enumerate(cache):
                    x, y = xx+dx-p.x, yy+dy-p.y
                    q = ((co*x+si*y)/p.a)**2 + ((-si*x+co*y)/p.b)**2
                    hit = q < 1
                    half = p.c*np.sqrt(np.maximum(0., 1-q))
                    occ[j, y0:y1, x0:x1] += weight*hit
                    lows.append(p.z-half)
                    highs.append(p.z+half)
                if len(cache) == 1:
                    chord = highs[0] - lows[0]
                else:
                    lows, highs = np.stack(lows), np.stack(highs)
                    order = np.argsort(lows, axis=0, kind="stable")
                    starts = np.take_along_axis(lows, order, axis=0)
                    ends = np.take_along_axis(highs, order, axis=0)
                    frontier = ends[0].copy()
                    chord = frontier - starts[0]
                    for k in range(1, len(cache)):
                        chord += np.maximum(0., ends[k]-np.maximum(starts[k], frontier))
                        frontier = np.maximum(frontier, ends[k])
                    # Positive where 3-D voids intersect. Projected overlap alone
                    # does not contribute. Coincident voids count only once.
                    coalesced[roi] += weight*np.maximum(0., (highs-lows).sum(0)-chord)
                thickness[roi] += weight*chord
                if kappa is not None:
                    # Pixel integration must average intensities, not exponents.
                    if kappa*chord.max() > 80:
                        raise ValueError("Transmission ratio unrealistic or unstable. Check units.")
                    transmission_increment[roi] += weight*np.expm1(kappa*chord)
    result = dict(thickness_px=thickness, occupancy=np.clip(occ, 0, 1),
                  instance_masks=occ > 0, coalesced_thickness_px=coalesced)
    if transmission_increment is not None:
        result["transmission_increment"] = transmission_increment
    return result


def project_pores(shape, pores, supersample=3, *, wall_bounds_px=None):
    """Return union ray length, per-pore projected area fractions and binary supports.

    A support is positive if at least one subray hits the pore in the pixel.
    Masks remain K x H x W, including overlap; no single instance-ID image can
    preserve two pores sharing a ray. Wall limits and z use the same pixel unit.
    """
    return _project(tuple(shape), pores, supersample, wall_bounds_px, None)


def _background_noise(bg, support, valid):
    """Robust local adjacent-difference scale. Input spatial correlation affects it."""
    y, x = np.where(support)
    h, w = bg.shape
    if len(x):
        margin = max(12, round(max(np.ptp(x),np.ptp(y))/2))
        sl = np.s_[max(0,int(y.min())-margin):min(h,int(y.max())+margin+1),
                   max(0,int(x.min())-margin):min(w,int(x.max())+margin+1)]
    else:
        sl = np.s_[:, :]
    local = bg[sl]
    ok = valid[sl] & ~support[sl]
    horiz = np.diff(local,axis=1)[ok[:,1:] & ok[:,:-1]]
    vert = np.diff(local,axis=0)[ok[1:,:] & ok[:-1,:]]
    # Subtract direction-specific gradient before pooling to reduce a steady ramp.
    diffs = [a-np.median(a) for a in (horiz, vert) if a.size]
    if not diffs:
        return 0., 0
    both = np.concatenate(diffs)
    return float(1.4826022185*np.median(np.abs(both))/np.sqrt(2)), int(both.size)


def render(background, pores, *, mode="relative", target_cnr=2., sigma_px=1.,
           polarity=1, supersample=3, valid_mask=None, bg_sigma=None, noise_scale=0.,
           seed=0, pixel_pitch_mm=None, delta_mu_per_mm=None, gain=1.,
           reference_chord_px=None, relative_gain_per_px=None, placement_mask=None,
           primary_field=None, photons_per_unit=None, wall_bounds_px=None):
    """Insert a local projected increment into a normalized background [0,1].

    relative: polarity * (target_cnr * bg_sigma / reference_chord_px) * L.
    Reference defaults to the longest nominal central chord of one pore.
    relative_gain_per_px, if given, fixes the absolute display-scale slope.
    The target is specified BEFORE blur/pixel integration, not forced after.
    calibrated: normalized linear intensity B plus PSF * P0 * <exp(kL)-1>,
    with the PSF applied to the complete increment. k=(mu_matrix-mu_gas)*pitch.
    P0 is the supplied primary_field or gain*B. This local approximation
    requires linearized, dark-corrected data and a primary field varying slowly
    at the PSF scale. The scatter increment is neglected. No spectral model.
    noise_scale is an optional, explicitly empirical increment-only perturbation.
    photons_per_unit enables Poisson increments only in calibrated linear data.
    Default noise=0 preserves the background's existing image texture/noise.
    """
    bg = np.asarray(background, dtype=float)
    if bg.ndim != 2 or min(bg.shape) < 2 or not np.isfinite(bg).all() or bg.min() < 0 or bg.max()>1:
        raise ValueError("Provide a finite normalized gray image in [0,1].")
    if mode not in ("relative", "calibrated") or polarity not in (-1,1):
        raise ValueError("Use relative/calibrated mode and polarity +/-1.")
    if (not np.isfinite([sigma_px, noise_scale, gain]).all() or sigma_px < 0
            or noise_scale < 0 or not 0 < gain <= 1):
        raise ValueError("PSF/noise must be nonnegative and primary fraction gain in (0,1].")
    if reference_chord_px is not None and (not np.isfinite(reference_chord_px) or reference_chord_px <= 0):
        raise ValueError("Reference chord must be finite and positive.")
    if relative_gain_per_px is not None and (not np.isfinite(relative_gain_per_px) or relative_gain_per_px < 0):
        raise ValueError("Relative slope must be finite and nonnegative.")
    valid = np.ones(bg.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if valid.shape != bg.shape:
        raise ValueError("Noise-reference mask must match the image.")
    pores = list(pores)
    kappa = None
    if mode == "calibrated":
        if (polarity != 1 or pixel_pitch_mm is None or delta_mu_per_mm is None
                or not np.isfinite([pixel_pitch_mm, delta_mu_per_mm]).all()
                or min(pixel_pitch_mm, delta_mu_per_mm) <= 0 or relative_gain_per_px is not None
                or reference_chord_px is not None):
            raise ValueError("Calibrated mode needs positive pitch, attenuation difference and linear intensity.")
        kappa = pixel_pitch_mm * delta_mu_per_mm
    elif (primary_field is not None or photons_per_unit is not None or gain != 1
          or pixel_pitch_mm is not None or delta_mu_per_mm is not None):
        raise ValueError("Primary field/fraction, photon calibration and attenuation inputs belong to calibrated mode.")
    if photons_per_unit is not None and (not np.isfinite(photons_per_unit) or photons_per_unit <= 0 or noise_scale):
        raise ValueError("Photon scale must be positive and distinct from the empirical noise model.")
    if not np.isfinite(target_cnr) or target_cnr < 0:
        raise ValueError("Invalid reference CNR.")
    proj = _project(bg.shape, pores, supersample, wall_bounds_px, kappa)
    support = proj["thickness_px"] > 0
    n_refs = None
    if bg_sigma is None:
        sigma, n_refs = _background_noise(bg,support,valid)
        sigma_method = "adjacent_difference_MAD_local"
    else:
        sigma = float(bg_sigma)
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError("Invalid supplied background noise scale.")
        sigma_method = "supplied"
    ref = reference_chord_px or (2 * max(p.c for p in pores) if pores else None)
    slope = None
    if mode == "relative":
        if relative_gain_per_px is None:
            if pores and target_cnr > 0 and (sigma <= 0 or (n_refs is not None and n_refs < 16)):
                raise ValueError("Insufficient reference texture; supply a measured positive bg_sigma.")
            slope = target_cnr*sigma/ref if ref else 0.
        else:
            slope = relative_gain_per_px
        delta = polarity * slope * proj["thickness_px"]
    else:
        primary = bg*gain if primary_field is None else np.asarray(primary_field,dtype=float)
        if (primary.shape != bg.shape or not np.isfinite(primary).all() or np.any(primary < 0)
                or (primary_field is not None and gain != 1)):
            raise ValueError("Provide a nonnegative same-shape primary field or a primary fraction, not both.")
        delta = primary * proj.pop("transmission_increment")

    def blur(a):
        return gaussian_filter(a,sigma=sigma_px,mode="constant",cval=0.,truncate=4.) if sigma_px else a.copy()

    expected = blur(delta)
    # Track the geometric PSF envelope even for a zero-amplitude sham location.
    influence = blur(support.astype(float)) > 0
    psf_radius = int(4.*sigma_px + .5)
    iy, ix = np.nonzero(support)
    truncated_psf = bool(iy.size and min(iy.min(), ix.min(), bg.shape[0]-1-iy.max(),
                                         bg.shape[1]-1-ix.max()) < psf_radius)
    if placement_mask is not None:
        placement = np.asarray(placement_mask,dtype=bool)
        if placement.shape != bg.shape or truncated_psf or np.any(influence & ~placement):
            raise ValueError("Pore or its PSF footprint leaves the allowed weld region.")
    inc_noise = np.zeros_like(delta)
    rng = np.random.default_rng(seed)
    if photons_per_unit is not None:
        counts = delta*photons_per_unit
        inc_noise = (rng.poisson(counts)-counts)/photons_per_unit
    elif noise_scale and support.any():
        # A relative-domain perturbation restricted to the void signal.
        inc_noise = rng.normal(size=bg.shape)*noise_scale*np.sqrt(np.abs(delta)*sigma)
    realized = expected + blur(inc_noise)
    linear = bg + realized
    image = np.clip(linear,0.,1.)
    expected_image = np.clip(bg+expected,0.,1.)
    peak = np.abs(expected_image-bg).max()
    actual_peak = np.abs(image-bg).max()
    clipped = ((linear < 0) | (linear > 1)) & influence
    proj["meta"] = {
        "mode":mode, "polarity":int(polarity), "supersample":int(supersample),
        "sigma_px":float(sigma_px), "noise_scale":float(noise_scale),"noise_seed":int(seed),
        "photons_per_unit":photons_per_unit, "bg_sigma":sigma, "bg_sigma_method":sigma_method,
        "bg_noise_difference_pairs":n_refs, "target_cnr":float(target_cnr) if mode=="relative" and relative_gain_per_px is None else None,
        "reference_chord_px":float(ref) if mode=="relative" and ref is not None else None,
        "relative_gain_per_px":slope, "pixel_pitch_mm":pixel_pitch_mm, "delta_mu_per_mm":delta_mu_per_mm,
        "primary_fraction":gain if mode=="calibrated" and primary_field is None else None,
        "parallel_beam":True, "geometry_unit":"object_equivalent_pixel",
        "explicit_primary_field":primary_field is not None,
        "expected_peak_cnr":float(peak/sigma) if sigma>0 else None,
        "realized_peak_cnr":float(actual_peak/sigma) if sigma>0 else None,
        "clipped_influence_fraction":float(clipped.sum()/influence.sum()) if influence.any() else 0.,
        "volume_overlap_detected":bool(np.any(proj["coalesced_thickness_px"]>1e-9)),
        "projected_overlap_pixels":int(np.sum(proj["instance_masks"].sum(axis=0)>1)),
        "psf_truncated_at_image_border":truncated_psf,
        "empty_sampled_pores":int(sum(not m.any() for m in proj["instance_masks"])),
        "wall_bounds_px":list(wall_bounds_px) if wall_bounds_px is not None else None,
        "pore_params":[asdict(p) for p in pores]
    }
    proj.update(image=image, expected_delta=expected, influence_mask=influence)
    return proj
