"""Create the bounded development decision from reconciled train/validation tables."""
import sys
sys.dont_write_bytecode=True
import json
from pathlib import Path
import subprocess
import shutil
import numpy as np
import pandas as pd
import check_effective_augmentation as d
import round2_runtime as r


def md(frame):
    columns=list(frame.columns)
    return '\n'.join(['|'+'|'.join(columns)+'|','|'+'|'.join(['---']*len(columns))+'|']+
        ['|'+'|'.join(str(x) for x in row)+'|' for row in frame.itertuples(index=False,name=None)])


def main():
    out=d.OUT
    audit=json.loads((out/'independent_tabular_audit.json').read_text())
    assert audit['status']=='PASSED'
    training=pd.read_csv(out/'train_coverage_by_condition.csv')
    replay=pd.read_csv(out/'fit_sampling_replay.csv')
    images=pd.read_csv(out/'train_image_coverage.csv')
    val=pd.read_csv(out/'validation_stage_mean.csv')
    models=pd.read_csv(out/'validation_stage_metrics.csv')
    mainval=val[val.budget.eq(1)].copy()
    a=training[training.dimension.eq('all')&training.stream.eq('aug')]
    cover=pd.DataFrame({'背景数':a.n_backgrounds,'方法':a.arm,'增补孔数':a['gt'],
        '一对一候选覆盖率':a.candidate_instance_coverage.map(lambda x:f'{x:.2%}'),
        '双孔同时候选覆盖率':a.candidate_pair_coverage.map(lambda x:f'{x:.2%}'),
        '正候选身份数':a.positive})
    sampling=[]
    for (n,arm),t in replay.groupby(['n_backgrounds','arm']):
        eligible=int(images[images.n_backgrounds.eq(n)&images.arm.isin(['shared',arm])].positive.sum())
        sampling.append({'背景数':n,'方法':arm,'可用唯一正候选':eligible,
            '实际抽到唯一正候选（3种子范围）':f'{int(t.unique_positive_candidates.min())}～{int(t.unique_positive_candidates.max())}',
            '正抽取总数/模型':2500,
            '正候选身份覆盖率范围':f'{t.unique_positive_candidates.min()/eligible:.2%}～{t.unique_positive_candidates.max()/eligible:.2%}'})
    stage=pd.DataFrame({'背景数':mainval.n_backgrounds,'方法':mainval.arm,
        '候选一对一覆盖':mainval.raw_recall.map(lambda x:f'{x:.2%}'),
        '最终总体召回':mainval.recall.map(lambda x:f'{x:.2%}'),
        '最终实测弱孔召回':mainval.weak_recall.map(lambda x:f'{x:.2%}'),
        '双孔候选同时覆盖':mainval.raw_double_coverage.map(lambda x:f'{x:.2%}'),
        '最终双孔均检出':mainval.double_hit_rate.map(lambda x:f'{x:.2%}'),
        '实际误报/图':mainval.fp_per_film.map(lambda x:f'{x:.3f}')})
    weak=pd.DataFrame({'背景数':mainval.n_backgrounds,'方法':mainval.arm,
        '可测弱孔数':mainval.weak_gt.astype(int),
        '最终命中（3种子均值）':mainval.weak_tp.map(lambda x:f'{x:.2f}'),
        '漏检且无合格候选':mainval.weak_miss_no_candidate.map(lambda x:f'{x:.2f}'),
        '漏检但有合格候选':mainval.weak_miss_with_candidate.map(lambda x:f'{x:.2f}')})
    c=models[models.budget.eq(1)&models.n_backgrounds.eq(15)&models.arm.eq('C')]
    negative=float(c.negative_kept.mean());fp=float(c.fp.mean());share=negative/fp
    sampled=pd.read_csv(out/'fit_sampling_by_condition.csv')
    n15=sampled[sampled.stream.eq('aug')&sampled.dimension.eq('radius')&sampled.run_id.str.startswith('R2_N15_')]
    n15=n15.assign(arm=n15.run_id.str.extract(r'_([BC])_')[0])
    size=n15.groupby(['arm','condition'])[['gt','sampled_positive_draws','unique_positive_candidates',
        'any_gt_with_sampled_positive']].mean().reset_index()
    size.to_csv(out/'sampled_positive_size_mean.csv',index=False)
    print(md(cover));print(md(pd.DataFrame(sampling)));print(md(stage))
    text=f'''# 有效增补开发检查：结果与单项改进建议

日期：2026年11月26日。范围为已登记训练和共同验证数据；不是新的独立确认实验。

## 1. 决策摘要

本次检查已完成。优先建议下一步开展“训练侧困难负候选与随机负候选混合抽样”的有限开发小试，只改变负候选抽样，保持正候选抽样、生成公式、检测器与训练预算不变。

这是一项待验证的训练改动建议，不是已经找到无收益的唯一原因，也不是已获得检出提升。原先讨论的“按难度分层增加正样本”暂不作为第一优先：15组条件下可用正候选身份已全部抽到，仅改变抽样不能凭空增加缺失的候选或独立正信息。

两轮正式结果保持冻结。本次不新增假设检验，不把验证观察写成C的泛化优势。新小试尚未实施，需要另行冻结参数和获得执行授权。

## 2. 完成范围及核查

- 新入口先通过10项规则测试后记录指纹，再执行检查。
- 训练侧覆盖N15/N60全部B/C配对，共1800个增补图像登记项；加对应基础图共2700行，跨档共享基础图只需提取一次。
- 重放12个已有B/C运行的索引抽样，不拟合；正负各2500、可用类别数和唯一标准化特征数均与原拟合审计一致。
- 验证侧读取全部27模型、240图、3个冻结工作点。6480个图像×模型分数复核，19440行原验证计数逐项对账。
- 独立表格核查通过：完整训练边际分层、12运行抽样、81验证工作点、逐孔漏检分类均一致。
- 运行期保护禁止读取确认结果及N30训练像素，禁止在新输出目录外写入；拟合、阈值选择均设失败保护。训练调用0、阈值选择调用0、新模型0、新确认图0，受保护输入前后指纹一致。

检查入口使用了历史生成登记，但没有重新测量增补CNR，没有改变实测弱孔定义。增补weak列原本为空，因此训练表中增补弱状态未知不代表测量失败，更不能当作这些孔全部是弱孔。

## 3. 增补是否形成候选？

{md(cover)}

N15下B/C增补孔的一对一候选覆盖约65%～67%，双孔同时覆盖60%。N60下也并非全部增补孔有独立候选。因此“生成了孔”与“训练得到一个独立正目标”不相等。候选可偶然来自噪声，覆盖并不保证低误报下可检出。

N15的基本数据候选覆盖为88.57%，N60为85.08%，均高于对应增补图。但基础图128×128与增补图96×96、布局及难度不同，不能把这个差直接当成增补方法劣效。

## 4. 有候选的孔是否被抽到？

{md(pd.DataFrame(sampling))}

N15两臂的全部可用正候选身份都已在每个模型中至少抽中一次。660/662个身份仍不是660/662个独立孔，也不是新增2500个独立正样本；一个孔可贡献多个框，一个框也可能与多个孔重叠。

N60的原实现因可用正槽位少于2500而有放回抽样，只抽中约64%～65%的唯一正候选。此处存在改善覆盖的可能，但不能据此把“只改正候选抽样”认定为15组的主要补救，更不能先证明小数据收益后再选择解释。

训练图像中每个输入半径档的孔数相当，并不表示候选或实际正抽取量平衡。N15增补半径3像素贡献较多正候选；5像素档较少，具体见sampled_positive_size_mean.csv。它说明候选利用会改变原几何分布，不证明重新配平必然有效，也不建议通过删除难例来提高指标。

## 5. 验证侧：候选与最终检出间仍有明显差距

主工作点为已有验证预算1/图，IoU≥0.15。下表全为开发验证结果，不能替代第二轮确认表。

{md(stage)}

全部模型候选完全相同：420个孔可一对一覆盖367个（87.38%），80对双孔可同时覆盖55对（68.75%）。最终总体召回约34%～38%、双孔约20%～24%。367是保留全部候选时的匹配数，同时也保留大量假候选，不能当作低误报下87.38%召回可实现的保证。

每个模型有30个孔根本不存在IoU合格候选；另有23个孔受到同时匹配数限制（390个存在某个重叠候选，但全局最多匹配367个）。不能用“各孔各自有框”替代同时独立定位。

### 实测弱孔漏检分解

{md(weak)}

104个可测弱孔中95个至少有一个合格重叠候选，9个没有。最终仅约5～8个被命中，约87～90个有候选却未被独立匹配。其余125个弱状态未知孔仍保留总体与密集评价，不把95/104的存在性覆盖率冒充弱孔一对一可达上限。

有候选但未匹配可能包括阈值筛除、框竞争及全局匹配重分配，不能将所有差距命名为纯分类错误。细化器或新判别器是否有效也未被本次检查证明。

## 6. 为什么优先考虑困难负候选抽样？

N15-C在240张验证图中，三种子平均有{fp:.2f}次误报，其中{negative:.2f}次来自训练标签规则定义的明确负候选，约占{share:.2%}。明确负候选与任意真值的IoU均低于0.05，因此它们通过阈值后不可能在IoU≥0.15下匹配真值。

验证共有151243个明确负候选，极低的通过比例仍会累积成较多误报；原训练只从负候选池随机抽取2500次。这支持测试“是否应让固定负预算更多覆盖易混淆背景”的假设，但不证明随机抽样就是根因，负池规模大本身也不是采样不足的统计证据。

选择这个方向的依据是：小数据端正候选身份已经全部进入拟合、验证存在明显的有候选漏检，以及误报主要来自明确负候选。与立即增加正难例或更换检测器相比，它是单独可控的训练利用改动。它可能只降低误报，甚至损伤弱孔召回，所以仍须检出与误报一起评价。

## 7. 下一项小试只改一个因素（建议，未执行）

固定原数据、1440视图槽位、正负各2500、候选与7特征及逻辑回归。首先完整重放原抽样，再将正候选身份和抽取次数原封不动保留，只替换部分随机负候选为训练侧评分较高的明确负候选。保留随机负候选，避免只学习少数极端背景。

B和C使用同一选择规则，建议采用与B/C独立的共同冻结A模型规则评分，避免每臂自己挑最有利背景。共同选择器的具体模型/种子、困难比例、重复规则和新随机数须在下一规格冻结，不能边看验证结果边搜索。

范围建议先限定N15、B/C各3种子；原B/C作为固定基线，A仅作已有参照。若要声称对A也公平的通用训练改进，应给A同样的训练改动，另行登记，不把未改A当作等预算新算法比较。

新模型的阈值可以按与原来相同的验证选择规则重新确定，而不是要求不同模型复用相同数字阈值。当前诊断阈值完全未改。开发保留标准须在试验前写清，不能只因FP降低而接受弱孔显著下降，更不能用旧确认集选混合比例。

目前不额外更换候选、特征、分类器、物理公式或弱孔定义。不同时启动正采样改进。验证小试成功后，另登记未见背景确认；本阶段不承诺C相对B优势会变大。若只获得共同训练改进而C−B仍无收益，仍需如实报告。

## 8. 文件、局限与论文同步

input_audit.json和independent_tabular_audit.json保存输入保护和对账。训练逐图、全部边际条件、实际抽样逐图与逐孔存在性、验证逐图和逐孔表均保留。validation_stage_mean.csv为本次验证表，不能与round2_confirmation_v1/primary_mean_metrics.csv混称。

本次是基于固定数据和冻结模型的开发分析，没有因果干预，也没有新增独立验证。它不证明困难负抽样能改善弱孔，不证明所有无收益原因已经找到，不改变原两轮结论。

本次检查到此结束，不追加诊断。将结果同步给本机Codex，只补充开发证据和待验证方向，不把改进写成已实施。下一步为用户审核困难负候选小试规格，再决定是否训练。

精简包继续省略可再生的全量PNG和NPZ缓存。异地重放本检查须先具备原训练/验证像素，不能因缓存缺失而重新训练。replay_effective_augmentation.py提供新目录入口，缺像素时会停止，不自动恢复或改动旧数据。
'''
    (out/'DEVELOPMENT_DECISION_ZH.md').write_text(text,encoding='utf-8')
    shutil.copy2(d.SPEC,out/'DEVELOPMENT_SPEC_V1.md')
    logs=[]
    for args in [['-m','unittest','discover','-v'],['-m','unittest','discover','-s','tests','-v']]:
        proc=subprocess.run([sys.executable]+args,cwd=d.ROOT,capture_output=True,text=True,
            env=dict(__import__('os').environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1'))
        assert proc.returncode==0,proc.stdout+proc.stderr
        logs.append(proc.stdout+proc.stderr)
    (out/'regression_tests.txt').write_text('\n'.join(logs),encoding='utf-8')
    files=sorted(p for p in out.iterdir() if p.is_file() and p.name!='completion.json')
    r.json_write(out/'completion.json',dict(status='BOUNDED_READ_ONLY_DEVELOPMENT_COMPLETE',
        next_direction='propose training-only mixed hard-negative sampling; not implemented',
        new_models=0,new_confirmation_images=0,original_validation_thresholds_unchanged=True,
        files_sha256={p.name:r.sha(p) for p in files},report_builder_sha256=r.sha(Path(__file__))))


if __name__=='__main__':main()
