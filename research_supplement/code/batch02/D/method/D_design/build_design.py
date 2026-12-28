"""Rebuild the train-only D design from frozen S3 inputs. Never fits a model."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile
import numpy as np
from PIL import Image

KIT = Path(__file__).resolve().parent
ROOT = 'Pore_RT_Checkpoint_S3/03_Current/Pore_RT_S1/work/e2_pilot/'
DATA = ROOT+'inputs/N15/'
SOURCE = ROOT+'main_simulation_v1_1/'
PROJECTION = '8b06ccc008d549ba8207844316d1dd762548900f62c9ed83e10b14ef9a19cb47'


def digest(s):
    return hashlib.sha256(s).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))


def csv_save(path, values):
    with path.open('w', encoding='utf8', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(values[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(values)


def image(data):
    with Image.open(io.BytesIO(data)) as im:
        return np.array(im)


def envelope(pores):
    p=pores[0]
    if len(pores)==1:
        return 2*max(p['a'],p['b']),2*min(p['a'],p['b']),None
    q=pores[1]
    require(len(pores)==2 and p['a']==q['a']==p['b']==q['b'],'Expected equal spherical pair')
    dist=math.hypot(q['x']-p['x'],q['y']-p['y'])
    ratio=round(dist/(2*p['a']),2)
    return dist+2*p['a'],2*p['a'],ratio


def summary(values):
    return [round(float(v),3) for v in np.quantile(values,[0,.25,.5,.75,1])]


def make(register, out):
    out.mkdir(parents=True,exist_ok=True)
    (out/'images').mkdir(exist_ok=True)
    (out/'roi').mkdir(exist_ok=True)
    with zipfile.ZipFile(register/'Pore_RT_Checkpoint_20261127_S3.zip') as source, TemporaryDirectory() as folder:
        read=source.read
        code=read(ROOT+'projection.py')
        require(digest(code)==PROJECTION,'Unregistered physical projection code')
        path=Path(folder)/'projection.py'
        path.write_bytes(code)
        spec=importlib.util.spec_from_file_location('frozen_projection',path)
        proj=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=proj
        spec.loader.exec_module(proj)
        hashes=json.loads(read(DATA+'e2_input_audit.json'))['expected_sha256']

        def frozen(rel):
            content=read(DATA+rel)
            require(hashes[rel]==digest(content),rel)
            return content

        original_all=csv_rows(frozen('original/records.csv'))
        original={r['image_id']:r for r in original_all if r['split']=='train'}
        groups={r['workpiece_id'] for r in original.values()}
        augmented={r['image_id']:r for r in csv_rows(frozen('augmented/records.csv'))}
        require(len(original)==180 and len(groups)==15 and all(r['split']=='train' and r['workpiece_id'] in groups for r in augmented.values()),'Frozen N15 train side mismatch')
        def jsonl(name):
            return list(map(json.loads,read(SOURCE+name).decode('utf8').splitlines()))
        oscenes=jsonl('source_scenes.jsonl')
        oscenes_train={s['image_id']:s for s in oscenes if s['image_id'] in original}
        asc={s['pair_id']:s for s in jsonl('pair_scenes.jsonl') if s['group_id'] in groups}
        all_anns=defaultdict(list)
        for part in ('original','augmented'):
            for r in csv_rows(frozen(part+'/instances.csv')):
                all_anns[r['image_id']].append(r)
        signs={group:int(original[group+'_blank']['polarity']) for group in groups}
        train_seeds={s['background_seed'] for s in oscenes_train.values()}
        held=[('original_dev',[{'group_id':s['group_id'],'background_seed':s['background_seed']} for s in oscenes if s['split']=='val'])]
        for name in ('Pore_RT_DFINE_N15_Confirmation','Pore_RT_DFINE_N15_ABC_Confirmation'):
            with zipfile.ZipFile(register/(name+'.zip')) as other:
                held.append((name,json.loads(other.read(name+'/frozen_design.json'))['background_register']))
        confirm=json.loads((register/'Pore_RT_N60_B384_S42/confirmation_cohort/lock.json').read_bytes())['groups']
        held.append(('N60_confirmation',confirm))
        panel=csv_rows((register/'Pore_RT_NearPair_Spacing_Blur/panel/conditions.csv').read_bytes())
        held.append(('nine_cell_panel_ID_and_generator_seed_only',panel))
        leakage=[]
        for name,items in held:
            forbidden_ids={r['group_id'] for r in items}
            forbidden_seeds={int(r['background_seed']) for r in items}
            require(not (groups&forbidden_ids or train_seeds&forbidden_seeds),'Background reuse: '+name)
            leakage.append(dict(cohort=name,backgrounds=len(forbidden_ids),training_group_overlap=0,training_generator_seed_overlap=0))
        require(len(train_seeds)==15,'Training seed count mismatch')
        audit=[]
        eligible={}
        singles=defaultdict(list)
        for part, records in [('original',original),('augmented',augmented)]:
            for iid,r in sorted(records.items()):
                s=oscenes_train[iid] if part=='original' else asc[r['pair_id']]
                ps=s['pores']
                require(len(ps)==len(all_anns[iid]),'Unexpected number of annotations: '+iid)
                if len(ps) not in (1,2):
                    continue
                group=r['workpiece_id']
                blank=image(frozen('original/'+original[group+'_blank']['image_path']))
                if part=='augmented':
                    x,y,w,h=s['crop_xywh']
                    blank=blank[y:y+h,x:x+w]
                im=image(frozen(part+'/'+r['image_path']))
                L,W,ratio=envelope(ps)
                scenario=('wide_single' if L/W>1.00001 else 'round_single') if len(ps)==1 else ('pair_panel_spacing' if ratio in (.55,.85,1.1) else 'pair_wider_spacing')
                sigma=s['recipe']['sigma_px'] if part=='original' else s['sigma_px']
                target=s['recipe']['input_reference_cnr'] if part=='original' else s['input_reference_cnr']
                delta=signs[group]*(im.astype(int)-blank.astype(int))
                row=dict(arm_stream=r['variant'],image_id=iid,group_id=group,scenario=scenario,ratio=ratio,
                         major_px=L,minor_px=W,aspect=L/W,psf_recipe_px=sigma,
                         nominal_input_reference_cnr=target,post_export_peak_delta_dn=int(delta.max()),
                         peak_over_generator_sigma=float(delta.max()/(255*s['sigma'])))
                audit.append(row)
                if part=='augmented' and r['variant']=='physics':
                    if scenario=='round_single':
                        singles[group].append(iid)
                    if scenario=='pair_panel_spacing':
                        eligible[iid]=(r,s,blank,im,row)
        all_design,ann,rr=[],[],[]
        replacements={}
        roi=frozen('augmented/roi/full.png')
        (out/'roi/full.png').write_bytes(roi)
        for group in sorted(groups):
            targets=sorted(i for i,v in eligible.items() if v[0]['workpiece_id']==group)
            donors=sorted(singles[group])
            require(0<len(targets)<=len(donors),'Insufficient swappable singles in '+group)
            for twin,orig_single in zip(targets,donors):
                r,s,bg,im,stats=eligible[twin]
                p,q=s['pores']
                midx,midy=(p['x']+q['x'])/2,(p['y']+q['y'])/2
                theta=math.degrees(math.atan2(q['y']-p['y'],q['x']-p['x']))
                L,W=stats['major_px'],stats['minor_px']
                wide=proj.Pore(midx,midy,p['z'],L/2,W/2,p['c'],theta)
                kw=dict(bg_sigma=s['sigma'],target_cnr=s['input_reference_cnr'],reference_chord_px=s['reference_chord_px'],
                        sigma_px=s['sigma_px'],polarity=signs[group],supersample=9)
                replay=proj.render(bg/255.,[proj.Pore(**p),proj.Pore(**q)],**kw)
                require(np.array_equal(np.rint(replay['image']*255).astype('uint8'),im),'C training twin rendering drift: '+twin)
                single=proj.render(bg/255.,[wide],**kw)
                peak=stats['post_export_peak_delta_dn']
                orig_peak=float(np.max(signs[group]*single['expected_delta'])*255)
                # Freeze the native quantized peak to that of this training twin. No evaluation images enter this calibration.
                require(peak>0 and orig_peak>0 and not single['meta']['psf_truncated_at_image_border'],'Empty or truncated training target')
                gain=peak/orig_peak
                display=bg.astype(float)+255*gain*single['expected_delta']
                require(float(display.min())>=0 and float(display.max())<=255,'Clipped training wide signal')
                pixels=np.rint(display).astype('uint8')
                wide_id=r['pair_id']+'_D_wide'
                require(np.max(signs[group]*(pixels.astype(int)-bg))==peak,'Quantized contrast mismatch')
                mask=single['instance_masks'][0]; yy,xx=np.where(mask)
                require(len(xx)>0,'Unobservable geometry')
                img_path='images/'+wide_id+'.png'
                Image.fromarray(pixels).save(out/img_path)
                rec=dict(r,image_id=wide_id,variant='D_wide',image_path=img_path,pair_id=r['pair_id'])
                rr.append(rec)
                # Use the archived C box convention: half-open integer support of the projected instance mask.
                ann.append(dict(image_id=wide_id,instance_id=1,cx_px=midx,cy_px=midy,radius_px=math.sqrt(wide.a*wide.b),
                                x_min=int(xx.min()),y_min=int(yy.min()),x_max=int(xx.max())+1,y_max=int(yy.max())+1,
                                cluster_id='',cnr='',weak='',cnr_basis='matched_train_pair_peak_not_a_measured_local_CNR'))
                all_design.append(dict(wide_id=wide_id,replaced_source=orig_single,matched_C_twin=twin,group_id=group,
                                       background_seed=oscenes_train[group+'_blank']['background_seed'],ratio=stats['ratio'],
                                       cx_px=midx,cy_px=midy,angle_deg=theta,major_px=L,minor_px=W,aspect=L/W,
                                       equal_psf_px=s['sigma_px'],pair_peak_dn=peak,wide_peak_dn=int(np.max(signs[group]*(pixels.astype(int)-bg))),
                                       render_gain_scale=gain,reference_chord_px=kw['reference_chord_px'],
                                       target_cnr_before_gain=kw['target_cnr'],sigma_normalized=s['sigma'],
                                       pair_signed_integral_dn_px=float(signs[group]*(im.astype(int)-bg).sum()),
                                       wide_signed_integral_dn_px=float(signs[group]*(pixels.astype(int)-bg).sum()),
                                       pair_wide_max_abs_diff_dn=int(np.abs(pixels.astype(int)-im.astype(int)).max()),
                                       pair_wide_changed_pixels=int(np.count_nonzero(pixels!=im)),
                                       identical_export_pixels=int(np.array_equal(pixels,im)),one_label=1,
                                       sha256=digest((out/img_path).read_bytes())))
                replacements[orig_single]=wide_id
        slots=csv_rows(read(ROOT+'round2_spec_v1/view_slots.csv'))
        schedule={}
        for seed in (42,142,242):
            picked=sorted((r for r in slots if r['training_seed']==str(seed) and r['n_backgrounds']=='15'),key=lambda r:(r['stream'],int(r['slot'])))
            hit=Counter()
            generated=[]
            for slot in picked:
                base_slot=slot['stream']=='base_all_arms'
                iid=slot['source_id'] if base_slot else slot['source_id']+'_physics'
                r=(original if base_slot else augmented)[iid]
                count=len(all_anns[iid])
                hit[iid]+=1
                replacement=iid in replacements and hit[iid] in (2,4)
                require(not replacement or (not base_slot and count==1),'Replacement outside original C single slots')
                generated.append(dict(stream=slot['stream'],slot=slot['slot'],original_C_image=iid,
                                      D_image=replacements[iid] if replacement else iid,workpiece_id=r['workpiece_id'],
                                      reference_count=count,changed=int(replacement)))
            n=sum(g['changed'] for g in generated)
            require(len(generated)==1440 and n==66 and sum(g['reference_count']==0 for g in generated)==240,'Wrong budget')
            require(all(hit[i]==4 for i in replacements) and all(sum(r['D_image']==wd for r in generated)==2 for wd in replacements.values()),'Wrong exposure')
            csv_save(out/f'D_view_plan_S{seed}.csv',generated)
            schedule[str(seed)]=dict(views_per_epoch=1440,positive_views=1200,blank_views=240,replaced_single_views=n,
                                     unchanged_double_views=sum(g['reference_count']==2 for g in generated),original_view_sequence_sha256=digest(('\n'.join(g['original_C_image'] for g in generated)+'\n').encode()))
        require(len(rr)==len(ann)==len(all_design)==33 and len({r['image_id'] for r in rr})==33,'Incorrect design size')
        csv_save(out/'records.csv',rr)
        csv_save(out/'instances.csv',ann)
        csv_save(out/'D_training_twins.csv',all_design)
        csv_save(out/'training_distribution.csv',audit)
        counts=[]
        for (stream,kind) in sorted({(r['arm_stream'],r['scenario']) for r in audit}):
            subset=[r for r in audit if r['arm_stream']==stream and r['scenario']==kind]
            entry={'stream':stream,'kind':kind,'n_unique_images':len(subset),'exposures_per_epoch':4*len(subset),
                   'major_px_min_q1_med_q3_max':summary([r['major_px'] for r in subset]),
                   'minor_px_min_q1_med_q3_max':summary([r['minor_px'] for r in subset]),
                   'aspect_min_q1_med_q3_max':summary([r['aspect'] for r in subset]),
                   'paired_peak_DN_min_q1_med_q3_max':summary([r['post_export_peak_delta_dn'] for r in subset]),
                   'psf_recipe_counts':dict(Counter(r['psf_recipe_px'] for r in subset))}
            counts.append(entry)
        report={'design':'C plus matched broad physical single pores, training only','D_training_started':False,
                'training_group_ids':sorted(groups),'n_unique_train_backgrounds':len(groups),'leakage_checks':leakage,
                'sample_counts':counts,'D_matched_images':len(rr),'D_identical_to_pair_after_quantization':sum(r['identical_export_pixels'] for r in all_design),
                'D_pair_wide_max_abs_difference_DN_counts':dict(Counter(r['pair_wide_max_abs_diff_dn'] for r in all_design)),
                'D_nonidentical_pixels_min_q1_med_q3_max':summary([r['pair_wide_changed_pixels'] for r in all_design]),
                'D_psf_counts':dict(Counter(r['equal_psf_px'] for r in all_design)),'D_ratio_counts':dict(Counter(r['ratio'] for r in all_design)),
                'D_peak_difference_max_DN':max(abs(r['wide_peak_dn']-r['pair_peak_dn']) for r in all_design),
                'design_schedule':schedule,'frozen_projection_sha256':PROJECTION}
        (out/'design_QC.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        print('TRAIN-ONLY WIDE D DESIGN',len(rr),schedule,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prior-packages',required=True,type=Path,help='Local directory holding the prior frozen ZIPs and the N60 and panel registrations.')
    p.add_argument('--out',type=Path,default=KIT)
    a=p.parse_args()
    make(a.prior_packages,a.out)
