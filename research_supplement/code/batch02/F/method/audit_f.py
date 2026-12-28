"""Verify prior C pixels and E1-vs-F pair assignments. Read-only on all historical inputs."""
import collections, csv, hashlib, json, os
from pathlib import Path

KIT=Path(__file__).resolve().parent
SEEDS=(42,142,242)
def read(p): return json.loads(p.read_bytes())
def sha(p):
    with p.open("rb") as g: return hashlib.file_digest(g,"sha256").hexdigest()
def need(x,t):
    if not x: raise ValueError(t)
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as h: return list(csv.DictReader(h))
def put(p,data):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,p)
def table(p,data):
    tmp=p.with_suffix(p.suffix+".tmp")
    with tmp.open("w",encoding="utf-8-sig",newline="") as h:
        w=csv.DictWriter(h,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    os.replace(tmp,p)

def audit(pilot,out):
    out.mkdir(exist_ok=True,parents=True)
    lock=read(KIT/'training_lock.json')
    spec={}
    for rel,h in lock['dataset_registry_sha256'].items():
        p=pilot/rel
        if not p.is_file() and (KIT/'reference'/p.name).is_file():
            p=KIT/'reference'/p.name
        need(sha(p)==h,'Historical N15 registry changed: '+str(p))
        spec[p.name]=p
    data=pilot/'inputs/N15'
    ai=read(data/'e2_input_audit.json')
    need(ai['confirmation_inputs']==0 and ai['status']=='N15_INPUTS_BYTE_VERIFIED','Not the original N15 data')
    expected=ai['expected_sha256']
    for rel,h in expected.items():
        need(sha(data/rel)==h,'Changed image, ROI or annotations: '+rel)
    put(out/'frozen_file_hashes.json',expected)
    tr=set(lock['backgrounds'])
    div=[r for r in rows(spec['training_subsets.csv']) if r['n_backgrounds']=='15']
    dev=rows(spec['common_validation_groups.csv'])
    test=rows(spec['heldout_backgrounds.csv'])
    panel=set(lock['panel_groups'])
    val={r['group_id'] for r in dev}
    hold={r['group_id'] for r in test}
    need(len(tr)==15 and tr=={r['group_id'] for r in div} and len(val)==20 and len(panel)==40
         and len(hold)==60 and not tr.intersection(val|panel|hold),'Overlapping or incomplete background registry')
    need(not {x['background_seed'] for x in div}.intersection({x['background_seed'] for x in dev+test}),'Shared source seed')
    original=rows(data/'original/records.csv')
    aug=rows(data/'augmented/records.csv')
    orig={r['image_id']:r for r in original}
    augidx={r['image_id']:r for r in aug}
    need(len(orig)==420 and len(augidx)==360 and not set(orig)&set(augidx),'Image registry mismatch')
    used=set()
    for r in original+aug:
        split=r['split']; name=r['image_id']
        need(split in ('train','val') and r['workpiece_id'] in (tr if split=='train' else val) and
             r['domain']=='demo' and (name in orig or split=='train'),'Wrong background: '+name)
        if split=='train' and name in orig:used.add(name)
    need(len(used)==180 and len(set(orig)-used)==240,'Expected 180 train originals plus 240 development images')
    labels=collections.defaultdict(list)
    for key in ['original','augmented']:
        for r in rows(data/key/'instances.csv'):
            labels[r['image_id']].append({k:v for k,v in r.items() if k!='image_id'})
    def imagehash(name):
        source='original' if name in orig else 'augmented'
        r=orig[name] if name in orig else augidx[name]
        return expected[source+'/'+r['image_path']]
    pairs=[];donors=set()
    for entry in read(data/'donor_provenance.json'):
        pid=entry['pair_id'];b=pid+'_paste';c=pid+'_physics'
        u,v=augidx[b],augidx[c]
        need(all(u[k]==v[k] for k in u if k not in ('image_id','image_path','variant')) and
             u['parent_image_id'] in used and u['pair_id']==pid and u['workpiece_id']==entry['group_id']
             and u['variant']=='paste' and v['variant']=='physics','Unpaired backgrounds '+pid)
        need(labels[b]==labels[c] and len(labels[c])==entry['pores'],'Unpaired geometry '+pid)
        need(entry['physics_sha256']==imagehash(c) and entry['paste_sha256']==imagehash(b),'Unpaired bytes '+pid)
        donors.update(x['image_id'] for x in entry['B_donors'])
        pairs.append(dict(pair_id=pid,workpiece_id=u['workpiece_id'],parent=u['parent_image_id'],pores=len(labels[c]),
                          B_E1=b,C_F=c,paste_sha256=imagehash(b),physics_sha256=imagehash(c),
                          geometry_sha256=hashlib.sha256(json.dumps(labels[c],sort_keys=True).encode()).hexdigest()))
    need(len(set(r['pair_id'] for r in pairs))==180 and len(donors)==15 and donors<=used,'Unexpected transplant pair or donor count')
    table(out/'paired_augmentation.csv',pairs)
    slots=rows(spec['view_slots.csv'])
    results={}
    for s in SEEDS:
        q=str(s)
        order={(r['stream'],int(r['slot'])):r['source_id'] for r in slots if int(r['n_backgrounds'])==15 and int(r['training_seed'])==s}
        plans={}
        for a in ['B','C']:
            p=KIT/f'reference/S{s}/{a}_views.csv'
            need(sha(p)==lock[a+'_manifest_sha256'][q],'Historical manifest changed '+str(p))
            plans[a]=rows(p)
        need(len(order)==len(plans['B'])==len(plans['C'])==1440,'View budget')
        tally=collections.Counter();present=collections.Counter();hp=hashlib.sha256()
        for i,(b,r) in enumerate(zip(plans['B'],plans['C'],strict=True)):
            k=('base_all_arms' if i<720 else 'extra',i%720)
            x=order[k];iid=r['image_id']
            if i<720:
                need(b==r and iid==x and x in used,'Source image change')
            else:
                need(iid==x+'_physics' and b['image_id']==x+'_paste' and
                     all(b[a]==r[a] for a in b if a not in ('variant','image_id')),'Mismatched augmentation slot')
            native=(orig if i<720 else augidx)[iid]
            need((r['stream'],int(r['slot']))==k and r['workpiece_id']==native['workpiece_id'] and
                 r['variant']==native['variant'] and int(r['reference_count'])==len(labels[iid]),'Manifest label mismatch')
            tally[r['workpiece_id']]+=1
            present[iid]+=1
            hp.update((iid+' '+imagehash(iid)+'\n').encode())
        pos=sum(int(x['reference_count'])>0 for x in plans['C'])
        need(pos==1200 and set(tally)==tr and set(tally.values())=={96} and len(present)==360 and set(present.values())=={4},'Exposure mismatch')
        results[q]=dict(C_manifest_sha256=lock['C_manifest_sha256'][q],B_manifest_sha256=lock['B_manifest_sha256'][q],
                         ordered_file_content_sha256=hp.hexdigest(),positive=pos,blank=1440-pos,views_per_background=dict(tally),unique_images=len(present))
    info=dict(status='passed',data_root=str(data),files_verified=len(expected),paired_images=len(pairs),
              training_groups=sorted(tr),validation_groups=sorted(val),panel_groups=sorted(panel),
              registered_holdout_groups=sorted(hold),holdout_pixels_accessed=False,training_test_overlap=[],
              B_only_simulated_donors=sorted(donors),augmentation='C physics, no B donors pasted, no D or N60 samples',seeds=results)
    put(out/'training_input_audit.json',info)
    print('C data audit passed. 15 backgrounds, 180 original + 180 physics images. S42/S142/S242 exposure validated.',flush=True)
    return info
