"""Run the archived paper scripts on a fresh staging copy. No source is overwritten."""
from pathlib import Path
import sys,shutil,hashlib,csv,tempfile,subprocess,os,json,platform
here=Path(__file__).resolve().parent
groups={'design_figures':[1,3],'plot_cases':[2,4,9,10],'statistics_figures':[5,6,7,8,11],'tables':list(range(1,10)),'weak_background':['S1','S3'],'spacing_sensitivity':['S2']}
def files(stem):
 for x in groups[stem]:
  if stem=='tables':yield f'Tables/Table{x}.csv'
  elif type(x)==str:yield 'Supplementary/'+{'S1':'Table_S1_directions.csv','S2':'spacing_sensitivity.csv','S3':'Table_S3_weak_by_background.csv'}[x]
  else:yield f'Figures/Fig{x}.png'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(action):
 jobs=list(groups) if action=='all' else [action]
 if any(k not in groups for k in jobs):raise SystemExit('Choose all or '+' / '.join(groups))
 with (here/'archive_hashes.csv').open(encoding='utf8',newline='') as fp:
  for row in csv.DictReader(fp):
   if digest(here/row['path'])!=row['sha256']:raise ValueError('Historical file differs: '+row['path'])
 base=Path(os.environ.get('PORE_OUTPUT',Path.cwd()/'research_reproduced'))
 base.mkdir(parents=True,exist_ok=True)
 dest=Path(tempfile.mkdtemp(prefix='v2_',dir=base))
 for folder in ['Plotting_Scripts','Evidence_Index']:shutil.copytree(here/folder,dest/folder)
 for folder in ['Tables','Figures','Supplementary']:(dest/folder).mkdir()
 env=dict(os.environ,MPLBACKEND='Agg',MPLCONFIGDIR=str(dest/'.mpl'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONIOENCODING='utf8')
 summary=[]
 for job in jobs:
  subprocess.run([sys.executable,'-B',str(dest/'Plotting_Scripts'/(job+'.py'))],env=env,check=True,cwd=dest)
  for f in files(job):
   orig=here/f;target=dest/f
   assert target.is_file(),f
   eq=digest(orig)==digest(target)
   if eq:outcome='byte_exact'
   elif f.endswith('.png'):
    from PIL import Image
    a,b=[Image.open(p).convert('RGBA') for p in (orig,target)]
    outcome='pixel_exact' if a.size==b.size and a.tobytes()==b.tobytes() else 'render_differs'
   else:
    def rows(p):
     with p.open(encoding='utf-8-sig',newline='') as fp:return list(csv.reader(fp))
    a,b=rows(orig),rows(target)
    outcome='cells_exact' if a==b else 'cells_differ'
   if f.endswith('.png') and not target.with_suffix('.pdf').is_file():raise ValueError('Missing PDF')
   summary.append(dict(file=f,status=outcome,archived_sha256=digest(orig),replayed_sha256=digest(target)))
   print(f,outcome,flush=True)
 with (dest/'verification.csv').open('w',encoding='utf8',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
 print(dest)
 if any(d['status'] in ['cells_differ','render_differs'] for d in summary):raise SystemExit('Output differs. Review verification.csv in reproduction folder.')
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'all')
