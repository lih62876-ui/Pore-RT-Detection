# Original v2 tables.py with a portable namespace. Only run in a fresh staging directory.
from pathlib import Path
import csv,json,statistics
root=Path(__file__).resolve().parents[1]
I=W=root/'Evidence_Index'
mm=mt=I/'frozen'
T=root/'Tables'
T.mkdir(exist_ok=True)
def rows(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
ta=[]
tsrc="02_master_tables/"
def add(i,zh,en,columns,rs,note,source):
 assert len(columns) and all(len(r)==len(columns) for r in rs)
 dt=dict(id=i,zh=zh,en=en,columns=columns,rows=rs,note=note,source=source)
 ta.append(dt)
 with (T/f'Table{i}.csv').open('w',newline='',encoding='utf-8-sig') as out:
  a=csv.writer(out);a.writerow(columns);a.writerows(rs)
m={r['arm']:r for r in rows(mt/'table1_all_11_arms_frozen.csv')}
labels=list(m)
deltas={(r['contrast'],r['metric']):r for r in rows(mt/'table2_paired_deltas_and_interactions.csv') if r['scope'] in ['development','panel','panel_blank']}
froc={(r['arm'],r['target_fp_image'],r['metric']):r for r in rows(mt/'table3_froc_all_arms.csv')}
ret={(r['arm'],r['metric']):r for r in rows(mt/'table5_confirmation40_and_early_baselines.csv') if r['part']=='A'}
def ms(r,key='',factor=100,prec=2,sd=True):
 z=key+'_' if key else ''
 return f"{float(r[z+'mean'])*factor:.{prec}f}"+(f"±{float(r[z+'sd'])*factor:.{prec}f}" if sd else '')
def show(x):
 return f"{float(x):.2f}".replace('-','−')
def ci(r):
 return show(r['display_delta'])+' ['+show(r['display_low'])+', '+show(r['display_high'])+']'
tr=js(W/'unique.json')
rr=[]
for k,a in zip(['N15 移植','N15 投影','N15 宽孔','N60 移植'],['B','C','D','N60-B']):
 u=tr[a]
 rr.append([k,str(u[0]),str(u[2]),str(u[3]),str(u[5]),'60' if a!='N60-B' else '240',str(u[1])])
rr.extend([['开发','20','240','—','420','20','—'],['配对面板','40','2,200','—','3,240','40','—'],['回顾确认','40','480','—','840','40','—']])
add(1,'模拟数据的分区、图像构成及训练复用程度','Composition and reuse of simulated radiographs by partition',['分区','背景','图像 ID','唯一输入','标注孔','空白图','每背景视图'],rr,
'图像 ID、标注孔和空白图按各分区图像清单计数。唯一输入按训练预处理后的像素去重，每背景视图为每轮曝光次数。横线表示未列或不适用。面板含 1,080 对单双孔及 40 张共享空白，与回顾确认集共用 40 个背景。','01_methods_and_configs/dataset_splits_audit.csv；Evidence_Index/raw_audit.md')
rr=[
['B','15','移植','原版','无','基线'],
['C','15','投影','原版','无','B'],
['D','15','投影＋宽孔','原版','无','C'],
['E','15','移植','MLCE，10⁻⁴','无','B'],
['E1','15','移植','MLCE，0.1','无','B、E'],
['F','15','投影','MLCE，0.1','无','C、E1'],
['G','15','移植','原版','PCAS','B'],
['H0','15','宽孔配对入批','MLCE，0.1','无','H 的对照'],
['H','15','宽孔配对入批','MLCE，0.1','PPDS','H0'],
['N60-B','60','移植','原版','无','B'],
['I','60','移植','MLCE，0.1','无','N60-B、E1']]
add(2,'检测器、增补方式及预定比较对象','Detector variants, augmentation schemes and comparators',['方案','背景','训练增补','浅层处理及 α₀','辅助监督','比较对象'],rr,
'各组均使用灰度 384×384 输入和 COCO 初始化，批量为 8。每轮 1,440 个视图，训练 60 轮，共更新 10,800 步。移植组均使用来自 15 个模拟训练背景的同一供体库。PCAS、PPDS 仅用于训练。','01_methods_and_configs/methods_registry.csv')
rlist=[]
for a in labels:
 r=m[a]
 rlist.append([a]+[ms(r,key) for key in ['recall','weak_recall','isolated_recall','precision','f1']]+[ms(r,key,1,3,False) for key in ['dev_fp','count_mae']])
add(3,'冻结工作点的开发集检测性能','Development performance at frozen operating points',['方案','总体','弱孔','孤立弱孔','精确率','F1','FP/图','MAE'],rlist,
'前三列指标为召回率，分母依次为 420、104、21。比例为三个种子的均值±样本标准差（%）。误报框数与计数绝对误差按全部 240 图计算，列三种子均值，单位分别为框/图和孔/图。',tsrc+'table1_all_11_arms_frozen.csv')
rr=[]
for a in labels:
 rr.append([a]+[ms(froc[a,b,'recall'],sd=False)+' / '+ms(froc[a,b,'weak_recall'],sd=False) for b in ['0.25','0.5','1','2']])
add(4,'开发全图等误报预算下的总体与弱孔召回率','Overall and weak-pore recall at matched false positives per development image',['方案','0.25 FP/图','0.50 FP/图','1.00 FP/图','2.00 FP/图'],rr,
'单元格为总体 / 弱孔召回率的三种子均值（%）。在 240 张完整图中，各工作点实际误报框数依次为 60、120、240 和 480。此处按各自预算重新读出 FROC 工作点，未改动冻结评价阈值。',tsrc+'table3_froc_all_arms.csv')
rr=[]
for a in labels:
 rr.append([a]+[ms(m[a],key) for key in ['pair_two','wide_local_split','wide_correct_single','strict_joint','pair_correct','exact_joint']]+[ms(m[a],'blank_fp',1,3,False)])
add(5,'同背景真双孔与宽单孔的配对评价','Evaluation of matched true pairs and single wide pores',['方案','双孔完整','宽孔误拆','宽孔单检','严格联合','同时正确','恰好 2+1','FP/空白图'],rr,
'各率均以 1,080 对场景为分母，列三种子均值±样本标准差（%）。宽孔单检要求仅有一个局部框且中心定位正确。同时正确为 PairCorrect。末列为共享的 40 张空白图上每图误报的三种子均值。',tsrc+'table1_all_11_arms_frozen.csv')
rr=[]
for co in ['C−B','D−C','E−B','E1−B','F−C','G−B','H−H0','N60-B−B','I−N60-B','I−E1']:
 rr.append([co]+[ci(deltas[co,k]) for k in ['recall','weak_recall','pair_correct']])
add(6,'冻结工作点的主要配对差及背景聚类区间','Paired differences and background-clustered intervals at frozen thresholds',['对照','总体召回','弱孔召回','PairCorrect'],rr,
'各单元格为前者减后者的三种子平均差 [95% 置信区间]，单位为百分点。开发和面板分别以 20 和 40 个背景为抽样单位，整组配对重抽 20,000 次，未作多重性调整。',tsrc+'table2_paired_deltas_and_interactions.csv')
rr=[]
for k,lbl in [('weak_recall','弱孔召回'),('pair_two','双孔完整定位'),('wide_local_split','宽孔误拆'),('pair_correct','PairCorrect')]:
 rr.append([lbl]+[ci(deltas[co,k]) for co in ['(F−E1)−(C−B)','(I−N60-B)−(E1−B)']])
add(7,'增补方式和背景多样性与浅层增强的交互','Interactions of shallow enhancement with augmentation and background diversity',['指标','(F−E1)−(C−B)','(I−N60-B)−(E1−B)'],rr,
'数值为配对差中差 [95% 置信区间]，单位为百分点。前一列检验物理投影与 MLCE 的交互，后一列检验背景扩增与 MLCE 的交互。误拆率上升代表错误增多。',tsrc+'table2_paired_deltas_and_interactions.csv')
rr=[]
for r in rows(mm/'methods_registry.csv')[-11:]:
 x=[float(z) for z in r['ms_seed42_142_242'].split('/')]
 rr.append([r['arm'],*[f"{int(r[k]):,}" for k in ['total_params','trainable_params','deployed_params']],f"{float(r['inference_GFLOPs_est']):.3f}",f"{statistics.mean(x):.2f}±{statistics.stdev(x):.2f}"])
add(8,'训练与部署参数量、估算计算量及单图推理时间','Training and deployed parameter counts, estimated compute and per-image latency',['方案','训练总参数','可训练参数','部署参数','GFLOPs','P40 耗时（ms）'],rr,
'计算量按部署网络估计。耗时为 FP32 单图推理的三种子均值±样本标准差。E、G 来自各自原轮次，其余九组使用同轮配对测时。跨轮数值只作描述。','01_methods_and_configs/methods_registry.csv')
rr=[]
for a in ['B','E1','N60-B','I']:
 rr.append([a]+[ms(ret[a,k])for k in ['recall','weak_recall','isolated_recall','pair_two','f1']]+[ms(ret[a,k],factor=1,prec=3,sd=False)for k in ['fp_per_image','blank_fp']])
add(9,'冻结开发阈值在 40 个背景上的回顾性评价','Retrospective evaluation on 40 backgrounds with unchanged development thresholds',['方案','总体','弱孔','孤立弱孔','双孔完整','F1','FP/图','FP/空白图'],rr,
'前三列指标为召回率，分母依次为 840、181、34。双孔分母为 80 组。比例列为三种子均值±样本标准差（%）。两列误报均值分别以 480 张全图和 40 张空白图为分母。该批背景已用于配对面板。',tsrc+'table5_confirmation40_and_early_baselines.csv，Part A')
(I/'tables.json').write_text(json.dumps(ta,ensure_ascii=False,indent=2),encoding='utf8')
for t in ta:print(t['id'],t['rows'][0])
