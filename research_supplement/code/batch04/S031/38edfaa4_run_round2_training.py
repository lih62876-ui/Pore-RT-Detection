"""Train the complete registered grid; do not render or evaluate the confirmation set."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
import round2_runtime as r

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'round2_training_v1'

def worker(n,seed,arm,out):
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    original=LogisticRegression.fit
    observed=[]
    def audited_fit(model,X,y,*args,**kwargs):
        if len(X)!=5000 or np.count_nonzero(y==0)!=2500 or np.count_nonzero(y==1)!=2500:
            raise ValueError('Actual fit samples differ from fixed budget')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            fitted=original(model,X,y,*args,**kwargs)
        observed.append(dict(fit_rows=len(X),features=X.shape[1],negative_rows=int(np.sum(y==0)),positive_rows=int(np.sum(y==1)),
            n_iter=[int(v) for v in model.n_iter_],max_iter=model.max_iter,
            convergence_warning=any(issubclass(w.category,ConvergenceWarning) for w in caught),
            warnings=[str(w.message) for w in caught],
            distinct_numeric_fit_vectors=int(len(np.unique(X,axis=0))),
            distinct_numeric_positive_vectors=int(len(np.unique(X[y==1],axis=0))),
            note='Distinct numeric standardized vectors are not independent pores, backgrounds, or source-candidate identities.'))
        return fitted
    LogisticRegression.fit=audited_fit
    start=time.perf_counter()
    try:r.train_one(n,seed,arm,r.DEFAULT_DATA,out,True)
    finally:LogisticRegression.fit=original
    if len(observed)!=1:raise ValueError('Expected exactly one classifier fit')
    r.json_write(out/'fit_audit.json',dict(n_backgrounds=n,seed=seed,arm=arm,elapsed_seconds=time.perf_counter()-start,
        observations=observed,worker_source_sha256=r.sha(Path(__file__))))
    if observed[0]['convergence_warning'] or max(observed[0]['n_iter'])>=observed[0]['max_iter']:
        raise ValueError('Convergence requires review; do not silently change solver settings')

def main():
    if OUT.exists():raise ValueError('Fresh full-grid output required; preserve earlier attempts')
    r.validate_prepared(r.DEFAULT_DATA)
    readiness=json.loads((r.DEFAULT_DATA/'G1_READINESS.json').read_text())
    assert readiness['models_trained']==0 and readiness['models_checked']==27
    grid=pd.read_csv(r.SPEC/'model_runs_27.csv')
    assert len(grid)==27
    OUT.mkdir()
    r.json_write(OUT/'execution_start.json',dict(stage='G2_AUTHORIZED_FULL_GRID',planned_runs=grid.to_dict('records'),
        spec_sha256=r.sha(r.SPEC/'spec.json'),G1_readiness_sha256=r.sha(r.DEFAULT_DATA/'G1_READINESS.json'),
        implementation_freeze_sha256=r.sha(r.DEFAULT_DATA/'implementation_freeze.json'),
        runner_sha256=r.sha(Path(__file__)),parallel_workers=2,no_new_confirmation_images=True,
        no_model_selection_or_early_stopping_by_validation=True,approval='User continued after G1 handoff'))
    env=os.environ.copy()
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[key]='1'
    def one(row):
        folder=OUT/row.run_id;log=OUT/(row.run_id+'.log');start=time.perf_counter()
        cmd=[sys.executable,str(Path(__file__)),'--worker','--n',str(row.n_backgrounds),'--seed',str(row.training_seed),
             '--arm',row.arm,'--out',str(folder)]
        with log.open('w') as stream:
            proc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        return dict(run_id=row.run_id,n_backgrounds=row.n_backgrounds,seed=row.training_seed,arm=row.arm,
            returncode=proc.returncode,elapsed_seconds=time.perf_counter()-start,
            status='COMPLETE' if proc.returncode==0 else 'FAILED_REVIEW_REQUIRED')
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(one,row) for row in grid.itertuples(index=False)]
        for future in concurrent.futures.as_completed(futures):
            result=future.result();results.append(result)
            pd.DataFrame(results).sort_values('run_id').to_csv(OUT/'execution_progress.csv',index=False)
            print(f'{len(results)}/27 {result["run_id"]}: {result["status"]} ({result["elapsed_seconds"]:.1f}s)',flush=True)
    r.json_write(OUT/'execution_finished.json',dict(completed=sum(r['returncode']==0 for r in results),
        failed=sum(r['returncode']!=0 for r in results),new_confirmation_rendered=False))
    if any(r['returncode']!=0 for r in results):raise ValueError('Some runs failed; retain all records for review')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--n',type=int)
    p.add_argument('--seed',type=int);p.add_argument('--arm');p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.worker:worker(a.n,a.seed,a.arm,a.out)
    else:main()
