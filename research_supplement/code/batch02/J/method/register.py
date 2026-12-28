"""Historical N60-B assets. Check before launching the queue, never train a reference."""
import argparse
from pathlib import Path
import os, shutil, tarfile
from eval_j import KIT, need, read, put, sha, sources, rows,calculate

SIGNATURES={'weights':'model_sha256','development_predictions':'prediction_sha256',
            'panel_predictions':'panel_prediction_sha256','confirmation_predictions':'confirmation_prediction_sha256'}
PANEL='0bb30cb18da7208cf89acc6e6c02df940f061df20c0b6ff3ca8d8a235aac8542'


def locate(root,arm,seed,name,rec):
    key=SIGNATURES[name]
    paths=[root/rec[name]]
    S=f'S{seed}'
    if name!='weights':
        for kit in ['Pore_RT_H0_H_I384_Results','Pore_RT_J1_J2_K384_Results']:
            paths.append(root/kit/arm/S/'eval_cache'/(name+'.npz'))
    if name=='weights' and not paths[0].is_file():
        for kit in root.glob('Pore_RT_N60*Results'):
            paths.extend(kit.glob('**/model.pth'))
    for p in paths:
        if p.is_file() and sha(p)==rec[key]:return p
    if name=='weights':
        raise FileNotFoundError(f"Missing registered {arm} {S} weight {paths[0]} (expected {rec[key]}). Restore the historical checkpoint; do not retrain it.")
    return None


def archive_candidates(arm,s,name):
    # Exact members only. No code or unregistered model is extracted.
    S=f'S{s}'
    panel=name=='panel_predictions'
    if arm=='N60B':
        if panel:return [('Pore_RT_NearPair_Spacing_Blur','Pore_RT_NearPair_Spacing_Blur',f'N60/{S}/predictions.npz')]
        if s==42:return [('Pore_RT_N60_B384_S42','N60_B384_S42','n60/validation_predictions.npz')]
        return [('Pore_RT_N60_B384_Replication','N60_B384_three_seeds',f'{S}/n60/validation_predictions.npz')]
    raise ValueError('Unknown reference '+arm)
def archive_recover(root,out,arm,seed,name,rec):
    target=out/arm/f'S{seed}/eval_cache'/(name+'.npz')
    digest=rec[SIGNATURES[name]]
    if target.is_file() and sha(target)==digest:return target
    for pack,label,member in archive_candidates(arm,seed,name):
        for folder in (root/(pack+'_Results'),root):
            archive=folder/(label+'_return.tar.gz')
            if not archive.is_file():continue
            with tarfile.open(archive,'r|gz') as tf:
                for item in tf:
                    if item.name!=member or not item.isfile() or item.size>128*1024**2:continue
                    target.parent.mkdir(parents=True,exist_ok=True)
                    temp=target.with_suffix('.part')
                    with tf.extractfile(item) as fi,temp.open('wb') as fo:shutil.copyfileobj(fi,fo)
                    if sha(temp)==digest:
                        os.replace(temp,target)
                        return target
                    temp.unlink()
    return None



def splitcheck(src):
    lock=read(KIT/'splits.json')
    need(src['panel_digest']==PANEL,'Panel mismatch')
    train=rows(KIT/'data_registration/backgrounds.csv')
    trainids={q['group_id'] for q in train}
    dev={q['workpiece_id'] for q in src['co']['films'].values()}
    panel={q['group_id'] for q in src['conditions']}
    need(trainids==set(lock['train_background_ids']) and dev==set(lock['development_background_ids']) and
         panel==set(lock['confirmation_background_ids']) and len(trainids | dev | panel)==120,'Wrong background partition')
    need(len({q['background_seed'] for q in train})==60 and not
        {q['background_seed'] for q in train}.intersection(str(q['background_seed']) for q in src['conditions']),'Panel background seed overlap')
    need(len(set(lock['donors']))==15 and lock['donors']==read(KIT/'data_registration/summary.json')['donors'],'Wrong donor pool')
    return dict(train=len(trainids),development=len(dev),panel=len(panel),donors=len(lock['donors']),panel_sha256=PANEL)

def register(root,out):
    from p3 import plan,setup
    out.mkdir(exist_ok=True,parents=True)
    ctx=setup(root,'cpu')
    src=sources(root)
    result=splitcheck(src)
    # No refit, no degraded thresholds. A full B replay also validates evaluation dependencies.
    for s,rec in read(KIT/'baseline_paths.json').items():
        seed=int(s)
        plan(seed)
        need(set(rec['fp_by_blank'])==set(src['co']['blanks']),'Development blanks changed')
        assets={}
        for name in ('weights','development_predictions','panel_predictions'):
            p=locate(root,'N60B',seed,name,rec)
            if not p:p=archive_recover(root,out,'N60B',seed,name,rec)
            need(p is not None,'Missing reference '+rec[name]+' or original return archive')
            assets[name]=str(p)
        reg=calculate(src,out,seed,'N60B',Path(assets['development_predictions']),Path(assets['panel_predictions']),
            dict(weights=assets['weights'],model_sha256=rec['model_sha256'],prediction_sha256=rec['prediction_sha256'],source='archived'))
        result[s]=assets
        print('Reused B',s,reg['threshold'],flush=True)
    put(out/'eval_sources.json',result)
    print('Verified 3 N60-B weights, predictions, manifests, panel and original code. Only J may train.',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();register(args.root.resolve(),args.out.resolve())
