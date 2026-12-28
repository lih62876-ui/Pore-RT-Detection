"""Historical assets for H0/H/I. Check before launching the queue, never train a reference."""
import argparse
from pathlib import Path
import os, shutil, tarfile
from eval_rows import KIT, need, read, put, sha, load_confirmation
from evaluate_e import sources, rows

JOBS={'H0':('B','C','D','H0'), 'H':('E1','F','H'), 'I':('N60B','I')}
HISTORY=('B','C','D','E1','F','N60B')
REPLAY=('B','E1','N60B','I')
SIGNATURES={'weights':'model_sha256','development_predictions':'prediction_sha256',
            'panel_predictions':'panel_prediction_sha256','confirmation_predictions':'confirmation_prediction_sha256'}
PANEL='0bb30cb18da7208cf89acc6e6c02df940f061df20c0b6ff3ca8d8a235aac8542'


def locate(root,arm,seed,name,rec):
    key=SIGNATURES[name]
    paths=[root/rec[name]]
    S=f'S{seed}'
    old=root/'Pore_RT_N15_D384_ThreeSeeds_Results'/S
    bc=root/'Pore_RT_N15_BC_NearPair_Replication_Results'/S
    if name=='weights':
        if arm=='B':
            paths.extend([root/f'Pore_RT_N15_E384_MLCE_Results/{S}/prior_cache/model.pth',
                          root/f'Pore_RT_N15_E1_G384_Results/historical_cache/{S}/prior_cache/model.pth'])
        if arm=='C':paths.append(bc/'C/training/model.pth')
    if name=='development_predictions':
        paths.append(root/f'Pore_RT_N15_F384_MLCE/history/{S}/{arm}/Evaluation/validation_predictions.npz')
        if arm in ('B','C'):
            paths.extend([old/arm/'development_predictions.npz',bc/arm/'development_predictions.npz',
                          root/f'Pore_RT_N15_D384_ThreeSeeds_Results/prior_raw_cache/{S}/{arm}/development.npz',
                          root/f'Pore_RT_N15_D384_ThreeSeeds/baselines/{S}/{arm}/development_predictions.npz'])
    if name=='panel_predictions' and arm in ('B','C'):
        paths.extend([root/f'Pore_RT_N15_D384_ThreeSeeds/baselines/{S}/{arm}/panel_predictions.npz',
                      bc/'panel'/arm/'predictions.npz',bc/arm/'panel_predictions.npz',bc/arm/S/'predictions.npz',
                      root/f'Pore_RT_N15_D384_ThreeSeeds_Results/prior_raw_cache/{S}/{arm}/panel.npz'])
        if arm=='B':paths.append(root/f'Pore_RT_NearPair_Spacing_Blur_Results/N15/{S}/predictions.npz')
        if seed==42:paths.append(root/f'Pore_RT_N15_BC_NearPair_S42_Results/{arm}/S42/predictions.npz')
    for p in paths:
        if p.is_file() and sha(p)==rec[key]:return p
    if name=='weights':
        raise FileNotFoundError(f"Missing registered {arm} {S} weight {paths[0]} (expected {rec[key]}). Restore the historical checkpoint; do not retrain it.")
    return None


def archive_candidates(arm,s,name):
    # Exact members only. No code or unregistered model is extracted.
    S=f'S{s}'
    panel=name=='panel_predictions'
    if name=='confirmation_predictions':
        pack,prefix=(('Pore_RT_N60_B384_S42','') if s==42 else ('Pore_RT_N60_B384_Replication',S+'/'))
        member=prefix+'confirmation/'+('N15' if arm=='B' else 'N60')+'_predictions.npz'
        return [(pack,'N60_B384_S42' if s==42 else 'N60_B384_three_seeds',member)]
    if arm=='N60B':
        if panel:return [('Pore_RT_NearPair_Spacing_Blur','Pore_RT_NearPair_Spacing_Blur',f'N60/{S}/predictions.npz')]
        if s==42:return [('Pore_RT_N60_B384_S42','N60_B384_S42','n60/validation_predictions.npz')]
        return [('Pore_RT_N60_B384_Replication','N60_B384_three_seeds',f'{S}/n60/validation_predictions.npz')]
    if arm in ('B','C'):
        file='panel_predictions.npz' if panel else 'development_predictions.npz'
        packs=[('Pore_RT_N15_D384_ThreeSeeds','N15_D384_three_seeds',f'{S}/{arm}/{file}')]
        if s!=42:packs.append(('Pore_RT_N15_BC_NearPair_Replication','N15_BC_NearPair_three_seeds',f'{S}/{arm}/{file}'))
        elif arm=='B' and panel:packs.append(('Pore_RT_NearPair_Spacing_Blur','Pore_RT_NearPair_Spacing_Blur','N15/S42/predictions.npz'))
        elif arm=='C' and panel:packs.append(('Pore_RT_N15_BC_NearPair_S42','N15_BC_NearPair_S42','C/S42/predictions.npz'))
        if not panel:packs.append(('Pore_RT_N15_F384_MLCE','N15_F384_MLCE_three_seeds',f'method/history/{S}/{arm}/Evaluation/validation_predictions.npz'))
        return packs
    package,archive={'D':('Pore_RT_N15_D384_ThreeSeeds','N15_D384_three_seeds'),
                     'E1':('Pore_RT_N15_E1_G384','N15_E1_G384_three_seeds'),
                     'F':('Pore_RT_N15_F384_MLCE','N15_F384_MLCE_three_seeds')}[arm]
    prefix=('' if arm=='D' else arm+'/')+S+'/'
    return [(package,archive,prefix+(f'panel/{arm}/predictions.npz' if panel else arm+'/validation_predictions.npz'))]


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


def linked_inputs(root,src,co):
    # Only identical pixels, identical ROI and identical polarities/ranges can reuse a forward.
    panel=src['panel']; cohort=root/'Pore_RT_N60_B384_S42/confirmation_cohort'
    signature=src['engine'].signature
    panel_files={x['image_id']:x for x in rows(panel/'records.csv')}
    sigs={i:signature(panel,panel_files[i]) for i in src['primary']}
    prior={v:k for k,v in sigs.items()}
    mapping={}
    for iid,film in co['films'].items():
        ref=prior.get(signature(cohort,film))
        if ref:
            mapping[iid]=iid if iid in src['primary'][ref] else ref
    need(len(mapping)>=160 and len({r["workpiece_id"] for r in co['films'].values()})==40,
         "Panel/confirmation overlap differs from the registered N60 cohort")
    return mapping


def register(root,out):
    out.mkdir(parents=True,exist_ok=True)
    src=sources(root)
    need(src['panel_digest']==PANEL,'Wrong nine-cell panel')
    co=load_confirmation(src,root)
    mapping=linked_inputs(root,src,co)
    lock=read(KIT/'eval_lock.json')
    info=dict(lock_sha256=sha(KIT/'eval_lock.json'),panel_sha256=PANEL,confirmation_sha256=src['dev'].CLOCK,
              development_sha256=src['dev'].DLOCK,confirmation_to_panel=mapping,
              note='Retrospective only. Panel and confirmation share the same 40 backgrounds.',
              historical={},pending_forward=[])
    for s,registered in lock.items():
        need(set(registered)==set(HISTORY),'Incomplete historical registration')
        resolved=info['historical'][s]={}
        for arm,rec in registered.items():
            need(set(rec['fp_by_blank'])==set(src['co']['blanks']),"Development calibration IDs changed")
            item=resolved[arm]={}
            for name in SIGNATURES:
                if name not in rec:continue
                found=locate(root,arm,int(s),name,rec)
                if not found:found=archive_recover(root,out,arm,int(s),name,rec)
                if found:item[name]=str(found)
                else:info['pending_forward'].append(f"{arm} S{s} {name}")
            if arm=='E1':info['pending_forward'].append(f"E1 S{s} confirmation_predictions")
    put(out/'eval_sources.json',info)
    print('Verified 18 historical weights, 240 development images, 1080 panel scenes, 40 panel blanks and 480 retrospective images.')
    print('Pending reference forwards:',info['pending_forward'])
    print('Reusable retrospective inputs per new MLCE checkpoint:',len(mapping),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    a=ap.parse_args()
    register(a.root.resolve(),a.out.resolve())
