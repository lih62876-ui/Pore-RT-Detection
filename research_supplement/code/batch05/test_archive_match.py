"""Small deterministic alignment checks; optionally inspect the actual uploaded blank-image boxes."""
import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
import sys
import tarfile
import unittest

import numpy as np

from archive_match import aligned, _solve, AlignmentError, BOX_TOL, SCORE_TOL


def boxes(offsets):
    return np.array([[x,1,10,11] for x in offsets], dtype=float).reshape(-1,4)


class Matching(unittest.TestCase):
    def check_error(self,args,reason):
        with self.assertRaises(AlignmentError) as ctx:
            aligned(*args,"case")
        d = json.loads(json.dumps(ctx.exception.details, allow_nan=False))
        self.assertEqual(d["reason"],reason)
        return d

    def test_forced_and_unusable_extra_edge(self):
        # The first archived row has two legal neighbors, but only one participates in
        # the sole full assignment. Requiring degree one for every row would fail here.
        t=BOX_TOL
        a,b=boxes([0.,1.8*t]),boxes([.9*t,-.1*t])
        s=np.array([.5,.5])
        raw,db,ds,k=aligned(a,s,b,s,np.array([.8,.25]),"forced")
        np.testing.assert_array_equal(raw,[.25,.8])
        self.assertLessEqual(db,t)
        self.assertEqual((ds,k),(0.,2))

    def test_hall_failure_without_isolated_vertices(self):
        a,b=boxes([0.,0.,.01]),boxes([.00001,.01,.01])
        s=np.full(3,.5)
        d=self.check_error((a,s,b,s,s),"no_perfect_matching")
        self.assertEqual((d["maximum_matches"],d["archive_unmatched_by_tolerance"],
                          d["replay_unmatched_by_tolerance"]),(2,0,0))

    def test_exact_duplicates(self):
        b,s=boxes([0.,0.]),np.array([.5,.5])
        self.check_error((b,s,b,s,np.array([.5,.4])),"exact_duplicate_different_class_scores")
        np.testing.assert_array_equal(aligned(b,s,b,s,np.array([.4,.4]),"same")[0],[.4,.4])

    def test_cycle_requires_invariance(self):
        a,b=boxes([.1*BOX_TOL,.2*BOX_TOL]),boxes([.3*BOX_TOL,.4*BOX_TOL])
        s=np.full(2,.5)
        self.check_error((a,s,b,s,np.array([.1,.9])),"multiple_feasible_class_scores")
        np.testing.assert_array_equal(aligned(a,s,b,s,np.array([.7,.7]),"safe")[0],[.7,.7])

    def test_zero_and_reordered(self):
        b,s=boxes([]), np.array([])
        self.assertEqual(aligned(b,s,b,s,s,"empty")[0].shape,(0,))
        b,s=boxes([0.,2.,3.]), np.array([.2,.4,.7])
        idx=[2,0,1]
        self.assertTrue(np.array_equal(aligned(b,s,b[idx],s[idx],np.sqrt(s[idx]),"exact")[0],np.sqrt(s)))
        self.check_error((b[:-1],s[:-1],b,s,s),"shape_or_count_mismatch")
        self.check_error((b,s,b,np.array([.2,.4,np.nan]),s),"nonfinite_input")

    def test_out_of_tolerance(self):
        a=boxes([0.,.4])
        s=np.array([.5,.5])
        d=self.check_error((a,s,a,s+[0.,1.1*SCORE_TOL],s),"no_perfect_matching")
        self.assertEqual(d["maximum_matches"],1)
        self.assertGreater(d["nearest_examples_by_archive"][0]["final_probability_error"],SCORE_TOL)

    def test_random_graphs_against_all_permutations(self):
        rng=np.random.default_rng(20261203)
        for n in range(1,7):
            order=np.arange(n)
            perms=np.asarray(list(itertools.permutations(order)))
            for _ in range(60):
                mask=rng.random((n,n))<rng.uniform(.2,.85)
                ref=perms[np.all(mask[order,perms],axis=1)]
                idx,ok=_solve(mask)
                if not len(ref):
                    self.assertIsNone(ok)
                    self.assertTrue((idx<0).any())
                else:
                    true=np.zeros_like(mask)
                    true[order,ref]=True
                    np.testing.assert_array_equal(ok,true)
                    self.assertTrue(np.any(np.all(ref==idx,axis=1)))


def inspect_archive(path):
    target="SIM_G010_blank"
    if hashlib.sha256(path.read_bytes()).hexdigest()!="1fdff80f6965f17d0cef0311f0c733b233c2c9bac61dcd7377987f9250678bd4":
        raise ValueError("Unexpected bundled predictions")
    info={}
    with tarfile.open(path,"r:gz") as archive:
        for seed in (142,242):
            name=f"Pore_RT_N15_Residual384_Results/residual/S{seed}/validation_predictions.npz"
            with np.load(io.BytesIO(archive.extractfile(name).read()),allow_pickle=False) as pred:
                b,s=pred[target+"__boxes"],pred[target+"__scores"]
            a=np.column_stack((b,s)).astype(float)
            normalized=np.max(np.abs(a[:,None,:]-a[None,:,:])/np.array([BOX_TOL]*4+[SCORE_TOL]),axis=2)
            np.fill_diagonal(normalized,np.inf)
            sep=float(normalized.min())
            # With disjoint tolerance sets, one replay candidate cannot match two archive rows.
            assert len(s)==300 and sep>2
            # Known row alignment test using REAL archived geometry and artificial distinct class
            # probabilities (the upload contains no pre-LQE class scores). This does not replay a GPU.
            perm=np.random.default_rng(seed).permutation(len(s))
            tags=np.linspace(0,1,len(s),dtype=np.float64)
            x,db,ds,k=aligned(b,s,b[perm],s[perm],tags[perm],target)
            np.testing.assert_array_equal(x,tags)
            assert db==ds==0
            info[seed]=dict(n=len(s),minimum_archive_row_separation_in_tolerance_units=sep)
    print(json.dumps(dict(image_id=target,archived_geometry_check=info)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path)
    args=parser.parse_args()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Matching))
    if not result.wasSuccessful():
        sys.exit(1)
    if args.archive:
        inspect_archive(args.archive)
