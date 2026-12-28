"""Prepare independent train-only backgrounds; preserve every original B slot's lesion recipe."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

KIT = Path(__file__).resolve().parent
PREFIX = "Pore_RT_Checkpoint_S3/03_Current/Pore_RT_S1/work/e2_pilot/"
DATA = "inputs/N15/"
GEN = "main_simulation_v1_1/"
GENERATORS = {"projection.py":"8b06ccc008d549ba8207844316d1dd762548900f62c9ed83e10b14ef9a19cb47",
              "dataset.py":"da154aa6b0f3f4414bad2012b3a5c1ab45898739773f191b8b6c87759e0e673b",
              "prepare_main_simulation.py":"791a3d15b6a56045d9904a1f7a4f8dc81a08fe92f119d38d82b382adff6ed86e"}
SLOT_SHA = "e5bbe4863f59074861c5d13e14539753d0ae28dfa390a28617d658fa95b8b2c1"

def sha(b):
    return hashlib.sha256(b).hexdigest()

def require(test, msg):
    if not test:
        raise ValueError(msg)

def rows(b):
    return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))

def write_rows(path, xs):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(xs[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(xs)

def q8(x):
    return np.rint(np.clip(x,0,1)*255).astype(np.uint8)

def pix(b):
    with Image.open(io.BytesIO(b)) as im:
        return np.array(im)

def png(a):
    stream=io.BytesIO()
    Image.fromarray(a).save(stream,format="PNG")
    return stream.getvalue()

def matched_background(seed, sigma):
    # Same ordered random draws as prepare_main_simulation.background. Condition
    # only the white-noise amplitude on the parent scene; draw NEW noise pixels.
    rng=np.random.default_rng(seed)
    yy,xx=np.mgrid[:128,:128]
    rng.uniform(.012,.020)
    bg=(rng.uniform(.40,.51)+rng.uniform(.025,.060)*np.exp(-((yy-rng.uniform(48,80))/rng.uniform(20,35))**2)
        +rng.uniform(.004,.012)*np.sin(xx/rng.uniform(10,24)+rng.uniform(0,6))
        +.020*gaussian_filter(rng.normal(size=xx.shape),rng.uniform(1.3,2.8))
        +rng.normal(0,sigma,xx.shape))
    return np.clip(bg,0,1)

def build(upload,dest):
    dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(upload/'Pore_RT_Checkpoint_20261127_S3.zip') as z, TemporaryDirectory(dir=dest.parent) as t:
        tmp=Path(t)
        read=lambda name:z.read(PREFIX+name)
        for name,digest in GENERATORS.items():
            b=read(name)
            require(sha(b)==digest,name)
            (tmp/name).write_bytes(b)
        sys.path.insert(0,str(tmp))
        import dataset, prepare_main_simulation as gen
        from projection import Pore,render
        historical=upload/'Pore_RT_N15_BlankSampler384_S42'
        spec=importlib.util.spec_from_file_location('old_split_audit',historical/'prepare_confirmation.py')
        previous=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(previous)
        known, seeds, indices, gids, prior=previous.previous(upload,z)
        for folder in [historical/'confirmation_cohort',KIT/'confirmation_cohort']:
            locked=json.loads((folder/'lock.json').read_bytes())
            for g in locked['groups']:
                gids.add(g['group_id']); seeds.add(g['background_seed'])
            for f in (folder/'images').glob('*.png'):
                plane=pix(f.read_bytes())
                known.update([previous.fingerprint(plane),previous.fingerprint(255-plane)])
        full=json.loads(read(GEN+'design.json'))['groups']
        canonical={r['group_id']:r for r in full}
        dev_groups={r['group_id'] for r in full if r['split']=='val'}
        old_inputs=json.loads(read(DATA+'e2_input_audit.json'))['expected_sha256']
        def verified(rel):
            b=read(DATA+rel)
            require(sha(b)==old_inputs[rel],rel)
            return b
        orig=[r for r in rows(verified('original/records.csv')) if r['split']=='train']
        paste=[r for r in rows(verified('augmented/records.csv')) if r['variant']=='paste']
        source={r['image_id']:r for r in orig+paste}
        groups=sorted({r['workpiece_id'] for r in orig})
        require(len(groups)==15 and not (set(groups)&dev_groups),"N15 partition")
        original_scene={s['image_id']:s for s in map(json.loads,read(GEN+'source_scenes.jsonl').splitlines())}
        paste_scene={s['pair_id']:s for s in map(json.loads,read(GEN+'pair_scenes.jsonl').splitlines())}
        provenance={s['pair_id']:s for s in json.loads(verified('donor_provenance.json'))}
        donors_rec=sorted((r for r in orig if r['image_id'].endswith('_single_donor')), key=lambda r:r['workpiece_id'])
        nominal=defaultdict(list)
        for a in rows(verified('original/instances.csv')):
            nominal[a['image_id']].append(a)
        for r in donors_rec:
            for key in ("image_path","roi_path"):
                f=tmp/r[key];f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(verified('original/'+r[key]))
        donors=dataset.collect_donors(tmp,donors_rec,nominal)
        require(len(donors)==15,"B donor library")
        with tarfile.open(upload/'N15_PairedScore384_S42_return.tar.gz') as a:
            bs=a.extractfile('baseline/training_view_manifest.csv').read()
        require(sha(bs)==SLOT_SHA,'Historical slot file')
        slots=rows(bs); counts=Counter(x['image_id'] for x in slots)
        require(set(counts)==set(source) and set(counts.values())=={4},"N15 slots")
        background_list=[]; family={}
        for i,g in enumerate(groups):
            orig_seed=canonical[g]['background_seed']
            original,sigma=gen.background(orig_seed)
            require(np.array_equal(original,matched_background(orig_seed,sigma)),g+" generator replay")
            fam=[]
            for j in range(4):
                num=3*i+j
                name=g if j==0 else f'N60TR_G{num:03d}'
                seed=orig_seed if j==0 else 202612152000+num-1
                if j:
                    require(name not in gids and seed not in seeds,"Training register collision")
                bg=original if j==0 else matched_background(seed,sigma)
                fam.append((name,bg))
                background_list.append(dict(group_id=name,parent_group_id=g,background_seed=seed,
                    replica=j,split='train',generation='original' if not j else 'new_independent_conditioned_white_sigma',
                    white_noise_sigma=sigma,polarity=source[g+'_blank']['polarity'],
                    background_pixels_sha256=sha(q8(bg).tobytes()),views_per_epoch=24))
            family[g]=fam
        require(len(set(r['background_seed'] for r in background_list))==60 and
                len(set(r['background_pixels_sha256'] for r in background_list))==60,'Independent background count')
        image_rows=[]; used_by_id={}; unique_new={}; lookup={}
        protected=set()
        for path in [historical/'confirmation_cohort',KIT/'confirmation_cohort']:
            for f in (path/'images').glob('*.png'):
                frame=pix(f.read_bytes());protected.update([previous.fingerprint(frame),previous.fingerprint(255-frame)])
        for r in rows(verified('original/records.csv')):
            if r['split']!='train':
                frame=pix(verified('original/'+r['image_path']));protected.update([previous.fingerprint(frame),previous.fingerprint(255-frame)])
        with zipfile.ZipFile(dest/'new_images.zip','w',compression=zipfile.ZIP_STORED) as pack:
            for iid,r in sorted(source.items()):
                g=r['workpiece_id']; parent_bg=family[g][0][1]; sign=int(r['polarity'])
                is_base=r['variant']=='original'; section='original' if is_base else 'augmented'
                archived=pix(verified(section+'/'+r['image_path']))
                if is_base:
                    s=original_scene[iid]; recipe=s['recipe'];objs=[Pore(**p) for p in s['pores']]
                    delta=gen.gaussian_increment(parent_bg.shape,objs,recipe['input_reference_cnr'],s['sigma'],recipe['sigma_px'],sign)
                    use=[];peak=float(np.max(np.abs(delta)))
                    def apply(bg):
                        return bg+delta
                else:
                    s=paste_scene[r['pair_id']]; objs=[Pore(**p) for p in s['pores']]
                    x,y,w,h=s['crop_xywh']
                    def crop(bg):
                        return q8(bg)[y:y+h,x:x+w].astype(float)/255
                    physical=render(crop(parent_bg),objs,bg_sigma=s['sigma'],target_cnr=s['input_reference_cnr'],
                        reference_chord_px=s['reference_chord_px'],sigma_px=s['sigma_px'],polarity=sign,supersample=9)
                    peak=float(np.max(np.abs(physical['expected_delta'])))
                    use=provenance[r['pair_id']]['B_donors']
                    def apply(bg):
                        rng=np.random.default_rng(np.random.SeedSequence([202611250500,canonical[g]['index'],int(r['pair_id'].rsplit('A',1)[1])]))
                        result,used=dataset.ordinary_paste(crop(bg),objs,donors,rng,peak,sign)
                        require(used==use,iid+' donor replay')
                        return result
                require(np.array_equal(q8(apply(parent_bg)),archived),iid+' original B replay')
                require(previous.fingerprint(archived) not in protected,'Original N15 vs heldout duplicate')
                for j,(gid,bg) in enumerate(family[g]):
                    newid=gid+iid[len(g):]; lookup[iid,j]=newid
                    image=archived if not j else q8(apply(bg))
                    hpx=previous.fingerprint(image)
                    if j:
                        require(hpx not in known,'Training image duplicates historical split')
                        # Multiple sham paste slots are deliberately the same crop inside a group.
                        require(hpx not in unique_new or unique_new[hpx]==gid,'Cross-background pixel duplicate')
                        unique_new[hpx]=gid; unique_new[previous.fingerprint(255-image)]=gid
                        blob=png(image);info=zipfile.ZipInfo(newid+'.png');pack.writestr(info,blob)
                    image_rows.append(dict(image_id=newid,anchor_image_id=iid,workpiece_id=gid,
                        parent_group_id=g,replica=j,variant=r['variant'],polarity=sign,
                        recipe_kind=(recipe['kind'] if is_base else s['kind']),
                        input_reference_cnr=(recipe if is_base else s)['input_reference_cnr'],
                        sigma_px=(recipe if is_base else s)['sigma_px'],signal_peak=peak,
                        pore_geometry_sha256=sha(json.dumps(s['pores'],sort_keys=True).encode()),
                        instance_count=len(objs),donors='|'.join(d['image_id']+'#'+str(d['instance_id']) for d in use),
                        pixel_sha256=sha(image.tobytes())))
        schedule=[];seen=Counter()
        for s in slots:
            iid=s['image_id'];j=seen[iid];seen[iid]+=1
            newid=lookup[iid,j]
            gid=family[s['workpiece_id']][j][0]
            schedule.append(dict(s,image_id=newid,workpiece_id=gid))
        bgct=Counter(r['workpiece_id'] for r in schedule)
        require(set(bgct.values())=={24} and len(bgct)==60 and len(set(x['image_id'] for x in schedule))==1440,"Train exposures")
        require(sum(int(r['reference_count'])==0 for r in schedule)==240,"Blank exposure")
        write_rows(dest/'backgrounds.csv',background_list)
        write_rows(dest/'scenes.csv',image_rows)
        write_rows(dest/'training_view_manifest.csv',schedule)
        inventory=dict(status="prepared_and_pixel_replayed",training_only=True,
            independent_parent_backgrounds=15,new_independent_backgrounds=45,n_backgrounds=60,
            base_views_per_epoch=720,paste_views_per_epoch=720,positive_views_per_epoch=1200,blank_views_per_epoch=240,
            N15_exposures_each_background_per_epoch=96,N60_exposures_each_background_per_epoch=24,
            source_scenes_replayed=360,new_native_scenes=1080,total_training_slots=1440,
            donors=[r['image_id'] for r in donors_rec],n15_slot_sha256=SLOT_SHA,
            development_ids=sorted(dev_groups),prospective_group_count=40,all_training_backgrounds_distinct=True,
            new_pixel_duplicates_vs_old_cohorts=0,retained_pixel_duplicates_vs_dev_or_frozen_confirmation=0,
            new_background_id_or_seed_overlap_vs_historical_or_confirmation=0,
            earlier_screened_sources=prior,fixed_pixel_generation='Same independent draws as historical background generator conditioned on original white noise sigma. Original/paste replay uses fixed geometry and polarity, same B donor record(s), same PSF and expected signal amplitude.',
            measured_contrast_note='Nominal signal generation and white-noise sigma matched; empirical local CNR can change with the new texture/noise realization.',
            inputs={f:sha((dest/f).read_bytes()) for f in ('backgrounds.csv','scenes.csv','training_view_manifest.csv','new_images.zip')},
            local_original_B_code_sha256=GENERATORS)
        (dest/'summary.json').write_text(json.dumps(inventory,indent=2)+'\n',encoding='utf8')
        print(json.dumps({k:v for k,v in inventory.items() if isinstance(v,int)}))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--upload',required=True,type=Path);ap.add_argument('--dest',required=True,type=Path)
    options=ap.parse_args();build(options.upload.resolve(),options.dest.resolve())
