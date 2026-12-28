"""Map replayed class scores onto saved boxes without guessing a row assignment."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching

BOX_TOL, SCORE_TOL = 0.00025, 0.000002


class AlignmentError(ValueError):
    def __init__(self, details):
        self.details = details
        extra = " ".join(f"{k}={details[k]}" for k in
                         ("maximum_matches", "archive_unmatched_by_tolerance",
                          "replay_unmatched_by_tolerance", "ambiguous_raw_rows")
                         if k in details)
        super().__init__(f"{details['image_id']}: {details['reason']} {extra}".rstrip())


def _link(aa, bb, raw, i, j):
    d = np.abs(aa[i] - bb[j])
    return dict(archive_row=int(i), replay_row=int(j), archive_xyxy=aa[i,:4].tolist(),
                replay_xyxy=bb[j,:4].tolist(), archived_final=float(aa[i,4]),
                replay_final=float(bb[j,4]), replay_raw=float(raw[j]),
                maximum_coordinate_error_px=float(max(d[:4])), final_probability_error=float(d[4]))


def _solve(allowed):
    """Return one maximum matching and edges occurring in at least one perfect matching."""
    n = len(allowed)
    matched = maximum_bipartite_matching(csr_matrix(allowed), perm_type="column")
    if (matched < 0).any():
        return matched, None
    # Contract each edge of the perfect matching. For any unmatched allowed edge,
    # it can replace a matched edge iff it belongs to an alternating cycle.
    owner = np.empty(n, dtype=int)
    owner[matched] = np.arange(n)
    _, lab = connected_components(csr_matrix(allowed[:,matched]), directed=True, connection="strong")
    feasible = allowed & (lab[:,None] == lab[owner][None,:])
    return matched, feasible


def aligned(old_box, old_final, box, final, raw, iid):
    """Return class probabilities in archive order, max coordinate/score errors and moved rows."""
    old_box, old_final, box, final, raw = map(np.asarray, (old_box,old_final,box,final,raw))
    base = dict(image_id=str(iid), box_tolerance_px=BOX_TOL, final_probability_tolerance=SCORE_TOL,
                archive_shape=list(old_box.shape), replay_shape=list(box.shape))

    def fail(reason, **kwargs):
        raise AlignmentError(dict(**base, reason=reason, **kwargs))

    if (old_final.ndim!=1 or old_box.shape!=(len(old_final),4) or
            box.shape!=old_box.shape or final.shape!=old_final.shape or raw.shape!=old_final.shape):
        fail("shape_or_count_mismatch", archive_score_shape=list(old_final.shape),
             replay_final_shape=list(final.shape), replay_raw_shape=list(raw.shape))
    if not all(np.isfinite(x).all() for x in (old_box, old_final, box, final, raw)):
        fail("nonfinite_input")
    if not all(((x>=0) & (x<=1)).all() for x in (old_final,final,raw)):
        fail("probability_outside_unit_interval")
    n = len(raw)
    if n==0:
        return raw.copy(),0.,0.,0
    # Use float64 subtraction to compare the stored floating values against physical tolerances.
    a = np.column_stack((old_box,old_final)).astype(np.float64)
    b = np.column_stack((box,final)).astype(np.float64)
    ai,bi = np.lexsort(a.T[::-1]),np.lexsort(b.T[::-1])
    if np.array_equal(a[ai],b[bi]):
        idx = np.empty(n,dtype=int)
        idx[ai] = bi
        duplicate = np.all(a[ai][1:]==a[ai][:-1],axis=1)
        ambiguous = duplicate & (raw[bi][1:]!=raw[bi][:-1])
        if ambiguous.any():
            j = np.flatnonzero(ambiguous)[0]
            fail("exact_duplicate_different_class_scores",
                 examples=[_link(a,b,raw,ai[j],r) for r in (bi[j],bi[j+1])])
    else:
        delta = np.abs(a[:,None,:]-b[None,:,:])
        tol = np.array([BOX_TOL]*4+[SCORE_TOL])
        allowed = np.all(delta<=tol,axis=2)
        idx, feasible = _solve(allowed)
        if feasible is None:
            rd,cd = allowed.sum(1),allowed.sum(0)
            scaled = np.max(delta/tol,axis=2)
            nr,nc = scaled.argmin(1),scaled.argmin(0)
            rid = np.flatnonzero(idx<0)[:4]
            cid = np.setdiff1d(np.arange(n),idx[idx>=0])[:4]
            fail("no_perfect_matching", maximum_matches=int((idx>=0).sum()), total_rows=n,
                 archive_unmatched_by_tolerance=int((rd==0).sum()), replay_unmatched_by_tolerance=int((cd==0).sum()),
                 archive_with_multiple_choices=int((rd>1).sum()), replay_with_multiple_choices=int((cd>1).sum()),
                 nearest_examples_by_archive=[_link(a,b,raw,r,nr[r]) for r in rid],
                 nearest_examples_by_replay=[_link(a,b,raw,nc[c],c) for c in cid],
                 worst_archive_row_min_scaled_error=float(np.max(scaled.min(1))))
        # Multiple row ID permutations can still imply a unique raw score for every archive row.
        different = feasible & (raw[None,:] != raw[idx][:,None])
        if different.any():
            rid = np.flatnonzero(different.any(axis=1))
            i = rid[0]
            fail("multiple_feasible_class_scores", ambiguous_raw_rows=int(len(rid)), total_rows=n,
                 examples=[_link(a,b,raw,i,r) for r in (idx[i],np.flatnonzero(different[i])[0])])
    return (raw[idx].copy(),float(np.abs(a[:,:4]-b[idx,:4]).max()),
            float(np.abs(a[:,4]-b[idx,4]).max()),int(np.count_nonzero(idx!=np.arange(n))))
