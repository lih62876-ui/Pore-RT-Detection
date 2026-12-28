"""Matched spacing-by-PSF contrasts, with one row per endpoint and model."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def contrasts(rows, name, value, arm, seed, partial):
    blocks = defaultdict(dict)
    for r in rows:
        x=value(r)
        if x is None: continue
        key=(float(r['ratio']),float(r['psf']))
        block=(r['group_id'],r['block_id'])
        if key in blocks[block]: raise ValueError('Duplicate block cell')
        blocks[block][key]=float(x)
    corners=((1.1,1.6),(.55,1.6),(1.1,.6),(.55,.6))
    complete={b:d for b,d in blocks.items() if all(p in d for p in corners)}
    if not partial and len(complete)!=120: raise ValueError('Missing matched corners for '+name)
    if not complete: return None
    by_bg=defaultdict(list)
    effects=[]
    for (bg,_),d in complete.items():
        largeblur=d[corners[0]]-d[corners[1]]
        smallblur=d[corners[2]]-d[corners[3]]
        effects.append((smallblur,largeblur,largeblur-smallblur))
        by_bg[bg].append(largeblur-smallblur)
    return dict(arm=arm,seed=seed,measure=name,blocks=len(effects),backgrounds=len(by_bg),
                spacing_effect_at_sigma_06=mean(row[0] for row in effects),
                spacing_effect_at_sigma_16=mean(row[1] for row in effects),
                difference_of_effects=mean(row[2] for row in effects),
                backgrounds_positive=sum(mean(v)>0 for v in by_bg.values()),
                backgrounds_zero=sum(mean(v)==0 for v in by_bg.values()),
                backgrounds_negative=sum(mean(v)<0 for v in by_bg.values()))

def overview(out, partial):
    images = read_csv(out/'image_metrics.csv')
    if not (out/'model_means.csv').exists(): return ''
    means = {(float(r['ratio']),float(r['psf']),r['arm']):r for r in read_csv(out/'model_means.csv')}
    fields = ('pair_two','pair_n','wide_split','wide_n','blank_fp','blank_n','clue_one','clue_n','specific_clue_one','specific_clue_n')
    results=[]
    lines=['## 间距 × 模糊主表','','每个“主 / 对照”单元格依次为 N15、N60，给出三个种子平均计数及实际分母。灰度测量来自全部 120 个配对场景。各格沿用同一批 40 张空白图。']
    if partial: lines+=['模型栏仅列可复用预测，其分母随条件而变。0 个可评样本以“待推理”标明。']
    lines+=['','| 间距/孔径 | 模糊 σ（像素） | 双孔起伏/噪声中位数 | 较弱孔心实测对比度（灰度级） | 两孔独立定位（主 / 对照） | 宽单孔误拆（主 / 对照） | 空白误报框数（主 / 对照） | 有线索且只中一孔（主 / 对照） |',
        '| ---: | ---: | ---: | ---: | --- | --- | --- | --- |']
    for g in images:
        ratio,psf=float(g['ratio']),float(g['psf'])
        models=[means[ratio,psf,arm] for arm in ('N15','N60')]
        r={k:g[k] for k in ('ratio','psf','n','backgrounds','raw_dip_z_median','paired_contrast_dn_median','paired_contrast_z_median','clue_n','specific_clue_n','same_pixels_n')}
        for arm,m in zip(('N15','N60'),models):
            for key in fields: r[arm+'_'+key]=m[key]
        def cell(num,den):
            return ' · '.join(f"{float(m[num]):.2f}/{m[den]}" if int(m[den]) else '待推理' if den=='wide_n' or den=='pair_n' else '0例' for m in models)
        row=[f'{ratio:.2f}',f'{psf:.1f}',f"{float(g['raw_dip_z_median']):+.3f}",f"{float(g['paired_contrast_dn_median']):.2f}",cell('pair_two','pair_n'),cell('wide_split','wide_n'),cell('blank_fp','blank_n'),cell('clue_one','clue_n')]
        lines.append('| '+' | '.join(row)+' |')
        results.append(r)
    with (out/'factorial_table.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    return '\n'.join(lines)+'\n\n'

def run(out,partial):
    images=read_csv(out/'image_cases.csv')
    res=[contrasts(images,'raw_dip_z',lambda r:float(r['raw_dip_z']),'image','',False),
         contrasts(images,'paired_contrast_z',lambda r:float(r['paired_contrast_z']),'image','',False)]
    if (out/'case_scores.csv').is_file():
        scores=defaultdict(list)
        for r in read_csv(out/'case_scores.csv'): scores[r['arm'],r['seed']].append(r)
        for (arm,seed),g in sorted(scores.items()):
            for key,label,goal in [('hit_count','both_pores',2),('wide_split','wide_false_split',1)]:
                result=contrasts(g,label,lambda r:float(int(r[key])==goal) if r[key]!='' else None,arm,seed,partial)
                if result is not None: res.append(result)
    if not partial and len(res)!=14: raise ValueError('Required model endpoints are missing')
    with (out/'paired_interaction.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=res[0]);w.writeheader();w.writerows(res)
    boundary='\n## 间距与模糊的配对变化\n'
    report=out/'results_zh.md'
    body=report.read_text(encoding='utf-8-sig').split(boundary)[0].rstrip()+ '\n'
    marker='## 原始灰度图的双孔线索'
    if marker in body:
        start,detail=body.split(marker,1)
        start=start.split('## 间距 × 模糊主表',1)[0].rstrip()
        body=start+'\n\n'+overview(out,partial)+marker+detail
    prose=['','同一场景内将间距从 0.55 增至 1.10 倍孔径，分别在轻模糊（σ=0.6 像素）和重模糊（σ=1.6 像素）下计算变化。以下差值先在 120 个相同场景内相减，再取平均。每个背景贡献三个场景。','']
    q=res[0]
    prose.append(f"原图灰度起伏相对于背景噪声的平均间距效应，在轻模糊时为 {q['spacing_effect_at_sigma_06']:+.3f}，在重模糊时为 {q['spacing_effect_at_sigma_16']:+.3f}。重模糊减轻模糊的差值为 {q['difference_of_effects']:+.3f} 个背景噪声标准差。")
    if not partial:
        for arm in ('N15','N60'):
            g=[v for v in res if v['arm']==arm and v['measure']=='both_pores']
            light=100*mean(v['spacing_effect_at_sigma_06'] for v in g)
            heavy=100*mean(v['spacing_effect_at_sigma_16'] for v in g)
            prose.append(f"{arm} 三种子平均，间距增大对应的完整定位率变化在轻模糊时为 {light:+.2f} 个百分点，在重模糊时为 {heavy:+.2f} 个百分点，差值为 {heavy-light:+.2f} 个百分点。")
    else:
        prose.append('现有预测只覆盖各场景的一部分格子。模型的场景内配对变化待补齐前向推理后计算。')
    report.write_text(body+boundary+'\n'.join(prose)+'\n',encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--partial',action='store_true');a=p.parse_args();run(a.out,a.partial)
