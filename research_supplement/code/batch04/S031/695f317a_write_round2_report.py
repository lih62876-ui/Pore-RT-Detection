"""Assemble Chinese confirmation report from audited results; never change estimates."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import evaluate_round2_confirmation as e
import round2_runtime as r

OUT=e.OUT


def table(df):
    names=list(df.columns)
    lines=['|'+'|'.join(names)+'|','|'+'|'.join(['---']*len(names))+'|']
    lines+=['|'+'|'.join(str(x) for x in row)+'|' for row in df.itertuples(index=False,name=None)]
    return '\n'.join(lines)


def main():
    audit=json.loads((OUT/'independent_audit.json').read_text())
    assert audit['status']=='PASSED'
    quality=json.loads((OUT/'data/generation_audit.json').read_text())
    means=pd.read_csv(OUT/'primary_mean_metrics.csv')
    primary=pd.read_csv(OUT/'confirmatory_contrasts_98_75.csv')
    descriptive=pd.read_csv(OUT/'descriptive_contrasts_95.csv')
    all_models=pd.read_csv(OUT/'all_model_metrics.csv')
    main_table=pd.DataFrame({'训练背景数':means.n_backgrounds,'方法':means.arm,
        '总体召回':means.recall.map(lambda x:f'{x:.2%}'),
        '实测弱孔召回':means.weak_recall.map(lambda x:f'{x:.2%}'),
        '双孔均检出':means.double_hit_rate.map(lambda x:f'{x:.2%}'),
        '实际误报/图':means.fp_per_film.map(lambda x:f'{x:.3f}'),
        '空白图误报/图':means.blank_fp_per_film.map(lambda x:f'{x:.3f}'),
        '孔群计数MAE':means.group_count_mae.map(lambda x:f'{x:.3f}')})
    ci_table=pd.DataFrame({'主要对比':primary.contrast,
        '差异（百分点）':primary.estimate.map(lambda x:f'{100*x:+.3f}'),
        '98.75%区间（百分点）':[f'[{100*x.lower:+.3f}, {100*x.upper:+.3f}]' for x in primary.itertuples()],
        '有效重采样数':primary.valid_replicates,
        '区间下界大于0':primary.supports_positive.map({True:'是',False:'否'})})
    decisions=[]
    for endpoint,name in [('weak','实测弱孔召回'),('double','双孔均检出率')]:
        d=primary.set_index('contrast').loc[endpoint+'_D15']
        interaction=primary.set_index('contrast').loc[endpoint+'_D15_minus_D60']
        if d.lower>0 and interaction.lower>0:
            text=f'{name}：本轮支持15组条件下C相对B的正向检出收益，且收益相对60组更大。'
        elif d.lower>0:
            text=f'{name}：本轮支持15组条件下C相对B的正向检出收益，但不支持该收益在15组相对60组更大。'
        elif interaction.lower>0:
            text=f'{name}：C−B差异在15组相对60组更有利，但15组正向收益未获支持，不能宣称小数据增补有效。'
        else:
            text=f'{name}：本轮未获得15组C相对B正向收益、以及该收益相对60组更大的确认性支持。'
        decisions.append(text)
    costs=descriptive[descriptive.comparison.eq('C_minus_B') &
                      descriptive.metric.isin(['fp_per_film','blank_fp_per_film','group_count_mae'])]
    cost_table=pd.DataFrame({'背景数':costs.n_backgrounds,'指标（C−B）':costs.metric,
        '差异':costs.estimate.map(lambda x:f'{x:+.5f}'),
        '描述性95%区间':[f'[{x.lower:+.5f}, {x.upper:+.5f}]' for x in costs.itertuples()]})
    # Keep every preregistered sensitivity working point, not just favorable cells.
    metrics=list(e.METRICS)
    sensitivity=all_models.groupby(['n_backgrounds','arm','budget','iou'])[metrics].mean().reset_index()
    sensitivity.to_csv(OUT/'all_workpoint_mean_metrics.csv',index=False)
    obj=pd.read_csv(OUT/'data/instances.csv')
    obj['size_bin']=np.where(obj.radius_px<=2,'small_le2',np.where(obj.radius_px<=4,'medium_2to4','large_gt4'))
    size=obj.groupby('size_bin').agg(gt=('instance_id','size'),weak=('weak',lambda a:int(a.eq(1).sum())),
        weak_unknown=('weak',lambda a:int(a.isna().sum()))).reset_index()
    size.to_csv(OUT/'weak_measurement_by_size.csv',index=False)
    logs=[]
    for args in [['-m','unittest','discover','-v'],['-m','unittest','discover','-s','tests','-v']]:
        test=subprocess.run([sys.executable]+args,cwd=e.ROOT,capture_output=True,text=True)
        logs.append(test.stdout+test.stderr)
        assert test.returncode==0
    (OUT/'verification_tests.txt').write_text('\n'.join(logs),encoding='utf-8')
    text=f'''# 第二轮确认结果：基础数据量与增补方法

日期：2026-11-25。G3评分、独立复算和G4结果整理完成。全模拟研究，无真实RT验证。

## 1. 回答的主问题

保持检测器、训练候选预算和评价规则不变，比较15/30/60组基础训练背景下，C物理约束增补相对B普通粘贴是否改善弱孔、双孔检出，且小数据量下的相对收益是否更大。A普通增强为辅助对照。

本轮不是新增拆孔算法，也不是为提高召回率临时更换检测器。C的物理投影只用于训练增补；新确认图沿用高斯主外观，不是用C的同一前向投影器制作测试图。

## 2. 完整性与隔离

- 全部27个模型、81个验证侧阈值沿用G2冻结文件；没有重训、删除种子或重新对齐测试误报。
- 评价程序先通过8项手工样例测试，再记录代码指纹，随后才渲染登记的60背景/720图。详细时间顺序见entry_freeze.json和execution_start.json的关联指纹。
- 1260个真值孔、240组双孔、360个密集孔群；{quality['measured_weak']}个可测弱孔，{quality['weak_unknown']}个弱状态未知孔。未知仍进入总体与密集实例分母。
- 生成侧低强度指数低于固定界限的孔共{quality['low_index_gt']}个，仅作补充终点；不等同实测弱孔或真实可见性。
- 新旧背景种子不重复，720张新图内容哈希互异，与既有源图、增补图及正对照未发现相同像素文件；本轮没有裁剪饱和像素。来源核查不等于真实域外部验证。
- 逐图174960行、逐模型工作点243行均对账；独立重建19440个图像×模型的分数及主工作点匹配，最大分数误差{audit['max_score_error']:.3g}；四个主要区间及全部描述性区间均以另一种聚合实现复算。

## 3. 主工作点结果

阈值在共同验证集按预算1误报/图冻结，测试实际误报不强行等于1。匹配IoU≥0.15。表中先按三个固定模型平均计数、再汇总背景，不把三个模型当作三倍独立背景。

{table(main_table)}

弱状态按尺寸的覆盖情况（不得删除难测小孔）：

{table(size)}

## 4. 登记的四个确认性对比

D15=15组条件下C−B；交互量=D15−D60。差异及区间单位均为百分点。

{table(ci_table)}

'''+ '\n\n'.join(decisions)+f'''

60背景成组配对bootstrap共10000次，同一抽样索引用于全部方法与数据量。四项采用98.75%双侧百分位区间，名义家族调整为Bonferroni式有限样本近似；不是严格误差保证。不显著不是等效，正交互量本身也不是正收益。

## 5. 误报及计数代价

{table(cost_table)}

未预设可接受误报增量或非劣界值，因此不能宣称“没有误报代价”或“误报等效”。检出与误报必须结合报告。孔群计数包含规则允许的局部未匹配候选，不等同正确检出数量。

## 6. 补充结果、局限及停止点

all_workpoint_mean_metrics.csv包含全部预设预算1/0.5/0.25、IoU0.15/0.30/0.50的均值；all_model_metrics.csv保留27模型逐种子原始结果。descriptive_contrasts_95.csv包含C−B、C−A在三档数据量的描述性比较，不能择优升级为确认结论。双孔全漏、仅一孔、两孔均检出的分布、密集实例召回、漏计、合并代理与生成侧低强度召回均有表内字段。

只采用一个固定嵌套训练子集序列、三个固定模型种子和一个高斯模拟外观族；区间条件于这些固定模型，并未覆盖任意训练子集和任意训练随机性。弱孔测量仍有未知，生成侧指数不能取代主终点。未用真实焊缝RT原片校验物理可信性或应用有效性。

本轮按登记规模结束；确认集现在已暴露。不可再用它调参后称独立测试，不因结果追加背景、挑孔间距或换种子。后续优先撰写方法、结果和讨论，不默认新增算法或实验。若未来基于这些结果开发新方法，须另立开发/确认数据边界。

## 7. 文件与复现

重点阅读本报告、confirmatory_contrasts_98_75.csv、primary_mean_metrics.csv、descriptive_contrasts_95.csv和independent_audit.json。完整逐图/逐孔/逐群表与生成配方均已保留。代码及冻结模型、阈值沿用总包，无需另存多份小包。

精简包不重复保存可重建的720张全量PNG及27个预测缓存；图像配方、标签、测量结果、像素哈希和全部结果CSV保留。可在总包根目录运行：

```powershell
python restore_source_pixels.py
python reproduce_round2_confirmation.py --out round2_confirmation_replay
```

第二行仅复算已暴露的同一批结果，不是新测试；输出目录必须不存在。不得覆盖原归档。依赖见requirements_reproduction.txt。若旧源图未恢复，内容重复核查会主动停止，不绕过。
'''
    (OUT/'ROUND2_CONFIRMATION_REPORT_ZH.md').write_text(text,encoding='utf-8')
    draft='''# 第二轮模拟实验：论文结果与讨论补充稿

以下内容只涉及模拟证据，不可写成真实RT验证。数值引用同目录审核通过的结果表。

本研究在固定检测器及训练视图预算下，将基础训练背景数设为15、30和60组，比较普通增强、普通粘贴与物理约束增补。三个档位采用同一预先登记的嵌套训练序列，每个方法训练三个固定随机种子模型，并在共同验证集选择和冻结阈值。所有模型完成冻结后，使用60个新模拟背景构成的720张图像进行一次性确认评价。

主要终点为实测弱孔召回和双孔均检出率，分别比较15组条件下物理约束增补相对普通粘贴的差异，以及该差异相对60组条件的交互量。所有主要比较均使用成组配对bootstrap和预先规定的98.75%区间。

'''+ '\n\n'.join(decisions)+'''

应结合实际误报及计数偏差解释上述检出结果，不能因某一项点估计更高就宣称整体方法更优。当前设计未定义误报非劣界值，因此不能宣称方法改善不以误报为代价。区间包含零也不说明两种方法等效。

本轮结论仅适用于所采用的模拟外观、训练子集和固定模型，无法直接外推到真实焊缝射线图像。测量弱状态未知的孔仍保留在总体评价中，不能以生成侧低强度标签替换该不确定性。结果提示应以“物理约束增补在何种条件下提供收益”为研究问题，而不是预设其必然优于普通粘贴。

完整数值及主要表格：ROUND2_CONFIRMATION_REPORT_ZH.md。此前第一轮结果应保留为独立历史轮次，不与第二轮重新合并计算区间或择优报告。
'''
    (OUT/'MANUSCRIPT_ROUND2_ZH.md').write_text(draft,encoding='utf-8')
    e.verify_entry()
    files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.suffix not in {'.png','.npz'}
                 and p.name!='completion_freeze.json')
    r.json_write(OUT/'completion_freeze.json',dict(status='G3_G4_COMPLETE_REGISTERED_ROUND_CLOSED',
        no_new_fits_or_threshold_changes=True,confirmation_now_exposed=True,
        confirmatory_positive_support_count=int(primary.supports_positive.sum()),
        test_summary='35 orchestration tests plus 25 core tests passed',
        result_and_report_files_sha256={str(p.relative_to(OUT)):r.sha(p) for p in files},
        evaluator_entry_sha256=r.sha(e.ENTRY/'entry_freeze.json'),
        model_freeze_sha256=r.sha(e.TRAIN/'all_models_freeze.json'),
        report_builder_sha256=r.sha(Path(__file__))))
    print(table(main_table));print(table(ci_table));print('\n'.join(decisions))


if __name__=='__main__':main()
