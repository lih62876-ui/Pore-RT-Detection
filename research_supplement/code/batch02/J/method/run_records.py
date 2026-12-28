"""Quality gates and the single verified return archive. Large checkpoints never leave the server."""
import csv, hashlib, io, json, math, os, tarfile, tempfile
from pathlib import Path
K=Path(__file__).resolve().parent
SEEDS=(42,142,242)
NEW=('J',)
ARMS=('N60B','J')
NAME='N60_J384_P3_three_seeds_return.tar.gz'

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
    require(j['config_sha256']==sha(folder/'frozen_config.json') and j['loss_sha256']==sha(folder/'loss.csv'),'Training records changed')
    require(j['manifest_sha256']==sha(K/'history'/f'S{s}/training_view_manifest.csv'),'Training slots changed')
    require(j['config']['initialization_state_sha256']==pre['initial']==load(folder/'transfer.json')['J_state_sha256'],'Wrong initialization')
    require(j['main_checkpoint']=='final epoch' and j['config']['arm']==a,'Wrong fitted arm')
    for name,digest in j['additional_sha256'].items():
        require(sha(folder/name)==digest,'Damaged snapshot '+name)
    return j

def cal(out,arm,s):
    return load(out/arm/f'S{s}/Evaluation/calibration.json')['models'][arm]

def make_archive(files,temp):
    checks={name:sha(path) for name,path in files.items()}
    with tarfile.open(temp,'w:gz',compresslevel=3,dereference=True) as t:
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


def check_eval(out,s):
    for a in ARMS:
        base=out/a/f'S{s}'/'Evaluation'
        meta=load(base/'calibration.json');r=cal(out,a,s)
        require(meta['status']=='complete' and int(meta['seed'])==s and r['blank_fp']<=20,'Bad calibration')
        for name,h in {**meta['csv_hashes'],**meta['froc_curve_hashes']}.items():
            require(sha(base/name)==h,'Score mismatch '+name)
        for x,y in [('weights','model_sha256'),('development_predictions','prediction_sha256'),('panel_predictions','panel_prediction_sha256')]:
            require(sha(r[x])==r[y],'Asset mismatch '+r[x])
        if a=='J':
            require(r['threshold']==load(out/a/f'S{s}/frozen_threshold.json')['threshold'],'Unfrozen evaluation')
            require(r['model_sha256']==load(out/a/f'S{s}/J/summary.json')['model_sha256'],'Model mismatch')

def collect_checks(out):
    weights=[];pred=[];structure=[]
    for s in SEEDS:
        j=train_check(out,'J',s)
        check_eval(out,s)
        folder=out/'J'/f'S{s}'
        rec=rows(folder/'J/loss.csv')
        hist=rows(K/'history'/f'S{s}/per_epoch.csv')
        require([r['order_sha256'] for r in rec]==[r['order_sha256'] for r in hist],'Order drift')
        visual=load(out/'Visual'/f'S{s}/done.json')
        require(visual['status']=='complete' and visual['images_per_arm']==2440,'Missing diagnostic pass')
        for a in ARMS:
            r=cal(out,a,s)
            require(visual['model_sha256'][a]==r['model_sha256'],'Wrong visualization model')
            weights.append(dict(arm=a,seed=s,path=r['weights'],sha256=r['model_sha256'],checkpoint='epoch 60',threshold=r['threshold']))
            for x,y in [('development_predictions','prediction_sha256'),('panel_predictions','panel_prediction_sha256')]:
                pred.append(dict(arm=a,seed=s,path=r[x],sha256=r[y],split=x))
        weights.append(dict(arm='J',seed=s,path=str(folder/'J/best.pth'),sha256=j['best_sha256'],
             checkpoint='lowest training loss (not evaluated) epoch '+str(j['best_train_loss_epoch'])))
        timings=rows(out/'Visual'/f'S{s}/timing.csv')
        for r in rows(folder/'preflight/structure.csv'):
            a=r['arm']
            elapsed=[float(x['ms']) for x in timings if x['arm']==a]
            require(len(elapsed)==20,'Timing cohort mismatch')
            r['preflight_inference_ms']=r['inference_ms']
            r['inference_ms']=round(sum(elapsed)/len(elapsed),4)
            r['model_mib']=round(Path(cal(out,a,s)['weights']).stat().st_size/2**20,4)
            m=load(folder/'preflight'/(a+'.json'))
            r['projected_hours_preflight']=r['train_hours']
            r['peak_probe_mib']=r['peak_train_mib']
            if a=='J':
                r['peak_train_mib']=max(float(x['peak_train_mib']) for x in rec)
                duration=sum(float(x['training_seconds']) for x in rec)
                r.update(epoch_seconds=duration/60,train_hours=duration/3600,epoch_source='60 轮实测',activation_offload=any(x['activation_offload']=='True' for x in rec))
            else:r['epoch_source']='同卡预检估算，显存为短批峰值'
            for k in ['epoch_seconds','train_hours','peak_train_mib','macs_G']:r[k]=round(float(r[k]),4)
            r.update(backbone_CHW=str(m['train']['backbone']),decoder_CHW=str(m['train']['decoder_in']),
                     spatial_shapes=str(m['train']['spatial_shapes']),top300_preflight=str(m['train']['top300_counts']))
            structure.append(r)
    write(out/'Comparison/structure.csv',structure)
    write(out/'Comparison/weights_on_server.csv',weights)
    write(out/'Comparison/predictions_on_server.csv',pred)

def pack(out):
    comp=out/'Comparison'
    for name in ('results_zh.md','mechanism_zh.md','summary_zh.md','mean_sd.csv','per_seed.csv','paired_cluster_ci.csv',
                 'paired_change_list.csv','structure.csv','weights_on_server.csv','development_froc.svg','development_froc_curve.csv',
                 'operating_points.csv','froc_operating_points.csv','paired_decomposition.csv','per_scene_all_arms.csv'):
        require((comp/name).stat().st_size>0,'Missing '+name)
    info=load(comp/'evaluation.json')
    require(info['status']=='complete' and info['bootstrap_replicates']==20000,'No complete comparison')
    files={}
    def add(folder,prefix):
        for path in sorted(folder.rglob('*')):
            rel=path.relative_to(folder)
            if not path.is_file() or any(v.startswith('.') or v in ('__pycache__','chunks','checkpoints','eval_cache','prior_cache') for v in rel.parts):continue
            if path.suffix.lower() in {'.pt','.pth','.safetensors','.tmp','.pyc','.gz','.ckpt','.lock','.tar','.zip','.tif','.tiff','.xml'}:continue
            files[prefix+'/'+rel.as_posix()]=path
    add(K,'method')
    for arm in (*ARMS,'Visual','Comparison','failures'):add(out/arm,arm)
    for name in ('run_identity.json','registration.log','eval_sources.json','analysis.log','supervisor.log'):
        if (out/name).is_file():files[name]=out/name
    for row in rows(comp/'predictions_on_server.csv'):
        p=Path(row['path'])
        require(sha(p)==row['sha256'],'Prediction changed')
        if p not in files.values():files['predictions/'+row['arm']+'/S'+row['seed']+'/'+row['split']+'.npz']=p
    with tempfile.NamedTemporaryFile(dir=out,suffix='.tmp',delete=False) as temp:target=Path(temp.name)
    try:
        make_archive(files,target)
        os.replace(target,out/NAME)
    finally:target.unlink(missing_ok=True)
    result=dict(file=str(out/NAME),sha256=sha(out/NAME),files=len(files),size=(out/NAME).stat().st_size)
    put(out/'return_record.json',result)
    print('RETURN FILE',out/NAME,flush=True)
    print('SHA256',result['sha256'],flush=True)
