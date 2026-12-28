"""Optional source-level recheck for table 1. Reads only the existing simulated training images and registered manifests."""
from pathlib import Path
import tempfile,json,csv,io,hashlib,sys,zipfile,collections
base=Path(sys.argv[1])
old=base/'H0_H_I384_实验结果复核/原始回传'
pilot=base/'MLCE本机预检/local_replay_sources/Pore_RT_Checkpoint_S3/03_Current/Pore_RT_S1/work/e2_pilot'
ee=base/'N15_E多尺度局部对比度实验/服务器结果'
ff=base/'N15_F384_双因素实验/服务器结果'
n=base/'上传服务器数据/Pore_RT_N60_B384_S42'
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
here=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(dir=Path.cwd()) as work:
 W=Path(work)
 code=(here/'unique_historical.py').read_text(encoding='utf-8-sig')
 exec(compile(code,'unique_historical.py','exec'),globals())
 assert js(W/'unique.json')==js(here.parent/'Evidence_Index/unique.json')
 print('Table 1 training counts match every field')
