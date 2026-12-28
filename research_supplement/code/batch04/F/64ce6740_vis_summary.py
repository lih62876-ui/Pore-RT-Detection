"""Resource contrasts and paired diagnostic readouts. Never re-score or choose detector thresholds."""
import argparse
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import numpy as np
from visual_pair import read,save,js,ARMS,SEEDED,VH,EXTRA,ensure

S=SEEDED
DRAWS=20000
UNIT={'parameters':'count','estimated_gflops':'GFLOPs','model_ms':'ms','inference_peak_mib':'MiB'}
COEF={'C-B':[-1,1,0,0],'E1-B':[-1,0,1,0],'F-C':[0,-1,0,1],'F-E1':[0,0,-1,1],
      'F-B':[-1,0,0,1],'Interaction':[1,-1,-1,1]}

def interval(x):
    x=np.asarray(x);x=x[np.isfinite(x)]
    if len(x)==0:return {'low':None,'high':None,'valid_draws':0}
    l,h=np.quantile(x,[.025,.975])
    return dict(low=float(l),high=float(h),valid_draws=len(x))

def paired_draws(mat,weights,peak=False):
    # mat is arm x seed x background. Resample shared backgrounds, retaining all arms and seeds.
    if peak:
        return np.stack([np.where(weights[:,None,:]>0,x[None,:,:],-np.inf).max(axis=2).mean(axis=1) for x in mat])
    return (mat.mean(axis=1)@weights.T)/weights.shape[1]

def paired_stats(per,draws,metric,units,ngroups,delta=True):
    sums=[]
    for j,arm in enumerate(ARMS):
        vals=per[j]
        sums.append(dict(metric=metric,units=units,kind='arm',name=arm,n_backgrounds=ngroups,
            **{f'S{s}':vals[i] for i,s in enumerate(S)},mean=vals.mean(),sd=vals.std(ddof=1),
            **interval(draws[j])))
    if delta:
        for contrast,coef in COEF.items():
            vals=np.array(coef)@per
            sums.append(dict(metric=metric,units=units,kind='contrast',name=contrast,n_backgrounds=ngroups,
                **{f'S{s}':vals[i] for i,s in enumerate(S)},mean=vals.mean(),sd=vals.std(ddof=1),
                **interval(np.array(coef)@draws)))
    return sums

def resources(out,comp):
    stats={};timing={};all_rows=[]
    for s in S:
        perf=out/'F'/f'S{s}'/'Performance'
        stats[s]=js(perf/'efficiency.json')['models']
        raw=read(perf/'timing_by_background.csv')
        timing[s]={r['group_id']:r for r in raw}
        ensure(len(raw)==len(timing[s])==20,'Expected 20 GPU timing pairs')
        all_rows+=raw
    groups=sorted(timing[42])
    ensure(all(sorted(timing[s])==groups for s in S),'Unpaired timing runs')
    save(comp/'timing_by_background.csv',all_rows)
    per=[];results=[]
    draws=np.random.default_rng(194610).multinomial(20,np.full(20,.05),size=DRAWS)
    for m,u in UNIT.items():
        cols={'model_ms':'_ms','inference_peak_mib':'_peak_mib'}
        mat=np.array([[[float(timing[s][g][a+cols[m]]) if m in cols else float(stats[s][a][m]) for g in groups]
                         for s in S] for a in ARMS])
        ismax=m=='inference_peak_mib'
        value=mat.max(axis=2) if ismax else mat.mean(axis=2)
        for j,a in enumerate(ARMS):
            for t,s in enumerate(S):
                ensure(np.isclose(value[j,t],float(stats[s][a][m])),f'Unpaired efficiency {s} {a} {m}')
                n=20 if m=='model_ms' else 1
                per.append(dict(seed=s,arm=a,metric=m,units=u,numerator=value[j,t]*n,denominator=n,
                             value=value[j,t],aggregation='mean_of_image_medians' if n==20 else 'maximum' if ismax else 'fixed_model'))
        re=paired_draws(mat,draws,ismax) if m in cols else np.repeat(value.mean(1)[:,None],DRAWS,axis=1)
        results+=paired_stats(value,re,m,u,len(groups) if m in cols else 0)
    save(comp/'efficiency_by_seed.csv',per)
    save(comp/'efficiency_summary.csv',results)
    return {(r['metric'],r['name']):r for r in results}

def trajectory(out,comp):
    both=[]
    for s in S:
        for a in EXTRA:
            p=(VH/f'E1_S{s}_alpha_history.csv' if a=='E1' else out/'F'/f'S{s}'/'F/alpha_history.csv')
            rows=read(p)
            ensure([int(x['epoch']) for x in rows]==list(range(61)) and abs(float(rows[0]['alpha'])-.1)<1e-7,
                   f'Expected 0..60 telemetry {s} {a}')
            for r in rows:
                keys=['epoch','alpha','gate_mean','gate_min','gate_max','residual_to_shallow',
                      'branch_3_rms','branch_5_rms','branch_7_rms','branch_grad_l2','alpha_grad_abs']
                both.append(dict(seed=s,arm=a,**{k:r.get(k,'') for k in keys}))
    save(comp/'alpha_branch_history.csv',both)
    return both

def finite(rows,k):
    return [float(r[k]) for r in rows if r[k] not in ('',None) and np.isfinite(float(r[k]))]

def mechanism(out,comp):
    layers=[];pore=[];calls=[];cases=[];selected=[]
    for s in S:
        path=out/'F'/f'S{s}'/'Visual'
        layers+=read(path/'layer_responses.csv');pore+=read(path/'per_pore_mechanism.csv')
        calls+=read(path/'candidate_calls.csv');cases+=read(path/'cases.csv')
    save(comp/'layer_responses.csv',layers)
    save(comp/'per_pore_mechanism.csv',pore)
    save(comp/'candidate_calls.csv',calls)
    save(comp/'isolated_status.csv',cases)
    feature=[];delta=[]
    def summarize(tab,s,a,stage,metric):
        values=finite(tab,metric)
        feature.append(dict(seed=s,arm=a,stage=stage,metric=metric,numerator=sum(values),
                            denominator=len(values),value=np.mean(values) if values else None))
    for s in S:
        for a in ARMS:
            query=lambda r:r['arm']==a and int(r['seed'])==s
            own=[r for r in layers if query(r)]
            for stage in sorted({r['stage'] for r in own}):
                sub=[r for r in own if r['stage']==stage]
                ensure(len(sub)==21,f'Incomplete map set {s} {a} {stage}')
                for metric in ['change_region_excess_norm','positive_region_excess_norm','blank_region_excess_norm',
                               'positive_minus_blank_region_norm','positive_bg_p95_norm','change_bg_p95_norm','blank_texture_scale']:
                    summarize(sub,s,a,stage,metric)
            if a in EXTRA:
                for metric in ['residual_relative_rms','paired_residual_over_shallow_scale','gate_pore','gate_background']:
                    summarize([r for r in pore if query(r)],s,a,'mlce',metric)
            for label in ['positive','blank']:
                for metric in ['rank','score','localized','distance_r']:
                    summarize([r for r in calls if query(r)],s,a,'candidates',label+'_'+metric)
    save(comp/'feature_summary.csv',feature)
    for s in S:
        for ref in ['E1','C','B']:
            for mark in ['改善','退化','持平']:
                subset=[r for r in cases if int(r['seed'])==s and r['F_vs_'+ref]==mark]
                # Fixed independent hash order instead of largest improvement or largest activation.
                chosen=min(subset,key=lambda x:hashlib.sha256(x['image_id'].encode()).hexdigest()) if subset else None
                iid=chosen['image_id'] if chosen else ''
                selected.append(dict(seed=s,contrast='F-'+ref,category=mark,n_cases=len(subset),image_id=iid,
                    figure=f'../F/S{s}/Visual/figures/layers_{iid}.png' if iid else '',
                    branch_figure=f'../F/S{s}/Visual/figures/mlce_{iid}.png' if iid else ''))
    save(comp/'representative_cases.csv',selected)
    return feature,selected
 
def main(out):
    comp=out/'Comparison';comp.mkdir(parents=True,exist_ok=True)
    timing=resources(out,comp)
    curves=trajectory(out,comp)
    features,examples=mechanism(out,comp)
    def perf(m,k,digits=3):
        r=timing[m,k]
        return (f"{r['mean']:.{digits}f} ± {r['sd']:.{digits}f} "
                f"[{r['low']:.{digits}f}, {r['high']:.{digits}f}]")
    def sequence(a,l,k):
        q=[r['value'] for r in features if r['arm']==a and r['stage']==l and r['metric']==k]
        ensure(len(q)==3,f'Missing {a}/{l}/{k}')
        return ' / '.join('缺分母' if v is None else f'{v:.5g}' for v in q)
    def avg(a,l,k):
        q=[r['value'] for r in features if r['arm']==a and r['stage']==l and r['metric']==k]
        return '缺分母' if None in q or not q else f'{np.mean(q):.5g}'
    line=timing['model_ms','F-E1']
    md=['# B、C、E1、F 的特征与推理资源','',
        f"**在同一张 P40 上逐种子配对，F 相对 E1 的单图前向时间平均变化 {line['mean']:+.3f} ms，"
        f"95% 区间为 [{line['low']:+.3f}, {line['high']:+.3f}] ms。**",
        '特征响应只解释实验现象。是否检出以各模型冻结阈值下的正式检测头定位为准。','',
        '## 21 个配对孤立弱孔','',
        '在每个模型和每一层，先用同背景空白图环带估计各通道均值与纹理尺度。含孔图与空白图逐通道相减后取均方根，孔内 13 个固定采样位置的均值减去环带中位数，再除以本层空白纹理尺度，得到下表的变化响应。数值依次为种子 42、142、242 的逐孔均值。','',
        '| 层 | B | C | E1 | F |','|---|---:|---:|---:|---:|']
    for stage,label in [('input','输入灰度'),('shallow','步长 4 增强前'),('fusion_input','步长 16 融合前'),('fusion_output','步长 16 融合后')]:
        md.append('| '+label+' | '+' | '.join(sequence(a,stage,'change_region_excess_norm') for a in ARMS)+' |')
    md+=['','## 增强模块和候选框','',
         '下表分别显示两模型的三种子平均值。候选名次和分数只在一个等效孔半径内存在候选时计算，各项有效分母保留在逐种子表。第 60 轮系数按 42、142、242 的顺序单列。','',
         '| 项目 | E1 | F |','|---|---:|---:|']
    final=[' / '.join(f"{float(r['alpha']):.6f}" for r in curves if r['arm']==a and int(r['epoch'])==60) for a in EXTRA]
    md.append('| 最终 α | '+' | '.join(final)+' |')
    for label,layer,key in [('配对残差相对浅层纹理','mlce','paired_residual_over_shallow_scale'),
             ('增强残差相对浅层范数','mlce','residual_relative_rms'),('孔位门控','mlce','gate_pore'),
             ('环带门控','mlce','gate_background'),('增强后孔内响应超出背景的幅度','enhanced','positive_region_excess_norm'),
             ('增强后背景响应第 95 百分位','enhanced','positive_bg_p95_norm'),
             ('增强后同坐标含孔与空白差','enhanced','positive_minus_blank_region_norm'),
             *[(f'{k}×{k} 分支变化响应','contrast'+str(k),'change_region_excess_norm') for k in (3,5,7)],
             ('最近区域内最高候选分数','candidates','positive_score'),('该候选的图内排名','candidates','positive_rank'),
             ('配对空白同位置最高候选分数','candidates','blank_score')]:
        md.append('| '+label+' | '+' | '.join(avg(a,layer,key) for a in EXTRA)+' |')
    md+=['','[训练轨迹与分支](alpha_branch_history.csv) · [各层逐孔数值](layer_responses.csv) · [逐孔门控](per_pore_mechanism.csv) · [候选分数和名次](candidate_calls.csv) · [逐种子有效分母](feature_summary.csv)','',
        '## 按正式检出变化选例','',
        '同一孔在 E1 未匹配、F 匹配时记为改善，反向记为退化，两者同状态记为持平。每个种子与类别固定选择图像 ID 的 SHA-256 排序首例。无样本的类别原样保留。','',
        '| 种子 | F 相对 E1 | 孔数 / 21 | 图像编号 | 特征与检测 | 增强分支 |','|---|---|---:|---|---|---|']
    for r in examples:
        if r['contrast']!='F-E1':continue
        links=f"[四组](%s) | [两组](%s)"%(r['figure'],r['branch_figure']) if r['image_id'] else '— | —'
        md.append(f"| {r['seed']} | {r['category']} | {r['n_cases']} | {r['image_id'] or '—'} | {links} |")
    md+=['',' · '.join(f'[种子 {s} 全部逐孔图](../F/S{s}/Visual/results_zh.md)' for s in S),
         '[其他对照的选例](representative_cases.csv) · [逐孔状态](isolated_status.csv)','',
         '## 四组运行开销','',
         '同一随机种子的四组在同一张 P40 上以 FP32、单图前向方式交错测试。每组先预热 12 次，再对 20 张开发空白图各测 8 次，取每图中位数的均值。不计文件读写、预处理和后处理。显存为单模型独立前向在 20 张图中的最大已分配量，扣除空载。每项给出三种子均值 ± 样本标准差和以同一背景为单位配对抽样 20,000 次的 95% 区间。该区间只反映当前硬件和当前实测样本的波动。','',
         '| 模型或差值 | 参数 | 估算 GFLOPs | 单图毫秒 | 推理显存 MiB |','|---|---:|---:|---:|---:|']
    for label in [*ARMS,*COEF.keys()]:
        md.append('| '+label+' | '+' | '.join([f"{timing['parameters',label]['mean']:.0f}",f"{timing['estimated_gflops',label]['mean']:.4f}",perf('model_ms',label),perf('inference_peak_mib',label)])+' |')
    md+=['','参数量和计算量来自固定图。C 与 B 同构，复用 B 的计算量估计。固定量区间退化为同一数值。训练预检峰值显存单独留在每个种子的 Performance/efficiency.json 中，历史 C 缺少该项记录。','',
        '[运行开销与差值区间](efficiency_summary.csv) · [各模型逐种子](efficiency_by_seed.csv) · [每个背景的计时原始值](timing_by_background.csv)']
    (comp/'feature_efficiency_zh.md').write_text('\n'.join(md)+'\n',encoding='utf8')
    print('Four-model feature and paired GPU summaries complete',comp)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out.resolve())
