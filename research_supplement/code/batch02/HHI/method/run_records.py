"""Quality gates and the single verified return archive. Large checkpoints never leave the server."""
import csv, hashlib, io, json, math, os, tarfile, tempfile
from pathlib import Path
K=Path(__file__).resolve().parent
SEEDS=(42,142,242)
NEW=('H0','H','I')
ARMS=('B','C','D','E1','F','N60B',*NEW)
NAME='Pore_RT_H0_H_I384_three_seeds_return.tar.gz'

def require(test,message):
    if not test:raise ValueError(message)

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def load(path):return json.loads(Path(path).read_bytes())

def put(path,info):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    os.replace(tmp,path)

def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write(path,table):
    require(len(table)>0,'Empty '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in table for k in r)))
        writer.writeheader()
        writer.writerows(table)

def train_check(out,a,s):
    directory=out/a/f'S{s}'
    folder=directory/a
    pre=load(directory/'preflight/summary.json')
    require(pre['status']=='passed' and pre['seed']==s and pre['arm']==a and pre['device']=='cuda','Bad preflight '+str(directory))
    j=load(folder/'summary.json')
    require(j['seed']==s and j['trained_epochs']==60 and j['optimizer_updates']==10800 and j['config']['arm']==a,'Incomplete '+str(folder))
    for name,key in (('model.pth','model_sha256'),('best.pth','best_sha256'),('training_view_manifest.csv','manifest_sha256'),('validation_predictions.npz','prediction_sha256')):
        require(sha(folder/name)==j[key],'Changed file '+str(folder/name))
    rec=rows(folder/'loss.csv')
    require(len(rec)==60 and all(int(r['epoch'])==i and math.isfinite(float(r['mean_loss'])) and
            [int(r[k]) for k in ('batches','views','positive_views','blank_views')]==[180,1440,1200,240]
            for i,r in enumerate(rec,1)),'Training budget mismatch '+str(folder))
    if a=='H':
        require(sha(folder/'ppds_train.pth')==j['ppds_train_sha256'],'Auxiliary checkpoint hash mismatch')
        require(all(int(r['gradient_batches'])>=2 and int(r['valid_pairs'])>0 and
             all(math.isfinite(float(r[k])) for k in ('ppds_cls','ppds_rank','aux_grad','det_grad','grad_ratio','grad_cosine'))
             for r in rec),'Missing paired gradient records')
        require(any(float(r['aux_grad'])>0 for r in rec),'No PPDS gradients')
    return j

def cal(out,arm,s):
    return load(out/arm/f'S{s}/Evaluation/calibration.json')['models'][arm]

def collect_checks(out):
    weights=[];pred=[]
    for s in SEEDS:
        for a in ARMS:
            j=cal(out,a,s)
            w=Path(j['weights'])
            require(sha(w)==j['model_sha256'],'Weight changed '+str(w))
            weights.append(dict(seed=s,arm=a,kind='final',path=str(w),sha256=j['model_sha256'],bytes=w.stat().st_size))
            for role,pathkey,dkey in [('panel','panel_predictions','panel_prediction_sha256'),('dev','development_predictions','prediction_sha256'),('confirmation','confirmation_predictions','confirmation_prediction_sha256')]:
                if role=='confirmation' and a not in ('B','E1','I','N60B'):continue
                p=Path(j[pathkey])
                require(sha(p)==j[dkey],'Prediction hash changed '+str(p))
                pred.append(dict(seed=s,arm=a,split=role,path=str(p),sha256=j[dkey],threshold=j['threshold'],bytes=p.stat().st_size))
            if a not in NEW:continue
            summary=train_check(out,a,s)
            require(summary['model_sha256']==j['model_sha256'],'Scoring did not use epoch 60')
            for typ,name in [('best_training_loss','best.pth'),('auxiliary_training_only','ppds_train.pth')]:
                path=out/a/f'S{s}'/a/name
                if path.is_file():weights.append(dict(seed=s,arm=a,kind=typ,path=str(path),sha256=sha(path),bytes=path.stat().st_size))
        signatures={load(out/a/f'S{s}'/a/'initialization.json')['full_initial_sha256'] for a in NEW}
        require(len(signatures)==1,'New detectors did not start from a common state')
        h0=out/'H0'/f'S{s}/H0'
        h=out/'H'/f'S{s}/H'
        for file in ('training_view_manifest.csv','pair_schedule.csv'):
            require(sha(h0/file)==sha(h/file),'H/H0 different '+file)
        logs=[rows(d/'loss.csv') for d in (h0,h)]
        require(all(x['exposure_order_sha256']==y['exposure_order_sha256'] for x,y in zip(*logs,strict=True)),'H/H0 exposure mismatch')
    write(out/'Comparison/weights_on_server.csv',weights)
    write(out/'Comparison/predictions_on_server.csv',pred)

def make_archive(files,temp):
    checks={name:sha(path) for name,path in files.items()}
    with tarfile.open(temp,'w:gz',compresslevel=3) as t:
        for name,path in files.items():
            require(not path.is_symlink() and path.suffix.lower() not in {'.ckpt','.pt','.pth','.safetensors'},'Invalid payload: '+name)
            t.add(path,arcname=name,recursive=False)
        raw=(json.dumps(checks,indent=2,ensure_ascii=False)+'\n').encode('utf8')
        item=tarfile.TarInfo('SHA256.json')
        item.size=len(raw)
        t.addfile(item,io.BytesIO(raw))
    with tarfile.open(temp,'r|gz') as t:
        verified=set()
        for entry in t:
            if entry.name=='SHA256.json':
                require(json.load(t.extractfile(entry))==checks,'Bad manifest')
                continue
            require(hashlib.file_digest(t.extractfile(entry),'sha256').hexdigest()==checks[entry.name],'Write integrity error '+entry.name)
            verified.add(entry.name)
        require(verified==set(files),'Missing results')

def pack(out):
    for name in ('results_zh.md','mean_sd.csv','per_seed.csv','paired_cluster_ci.csv','interaction_ci.csv',
                 'paired_transitions.csv','development_froc_ppds.svg','development_froc_n60.svg','development_froc_historical.svg','features_zh.md','efficiency_summary.csv','representative_cases.csv','weights_on_server.csv'):
        require((out/'Comparison'/name).stat().st_size>0,'Missing comparison output '+name)
    require(load(out/'Comparison/analysis.json')['status']=='nine_arm_paired_complete','No final statistical result')
    files={}
    def add(folder,prefix):
        for path in sorted(folder.rglob('*')):
            rel=path.relative_to(folder)
            if not path.is_file() or any(v.startswith('.') or v in ('__pycache__','chunks','checkpoints','eval_cache','historical_cache','prior_cache') for v in rel.parts):continue
            if path.suffix.lower() in {'.pt','.pth','.safetensors','.tmp','.pyc','.gz','.ckpt','.lock','.tar'}:continue
            files[prefix+'/'+rel.as_posix()]=path
    add(K,'method')
    for arm in (*ARMS,'Visual','Comparison','train_registry'):add(out/arm,arm)
    for name in ('run_identity.json','registration.log','eval_sources.json','analysis.log'):
        if (out/name).is_file():files[name]=out/name
    for row in rows(out/'Comparison/predictions_on_server.csv'):
        if row['split']=='confirmation' and row['arm'] in ('E1','I'):
            files['confirmation/'+row['arm']+'/S'+row['seed']+'/predictions.npz']=Path(row['path'])
    with tempfile.NamedTemporaryFile(dir=out,suffix='.tmp',delete=False) as temp:target=Path(temp.name)
    try:
        make_archive(files,target)
        os.replace(target,out/NAME)
    finally:target.unlink(missing_ok=True)
    result=dict(file=str(out/NAME),sha256=sha(out/NAME),files=len(files),size=(out/NAME).stat().st_size)
    put(out/'return_record.json',result)
    print('RETURN FILE',out/NAME,flush=True)
    print('SHA256',result['sha256'],flush=True)
