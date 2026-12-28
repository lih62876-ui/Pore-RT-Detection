"""Read-only synthesis of existing frozen results; no fitting or inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from benchmark import COUNTS, MODEL_ARMS, BOX, load_data, count_image
from evaluate_main_test import verify_freeze
from prepare_main_simulation import scene, KINDS

ROOT = Path(__file__).resolve().parent
PRIMARY = 'gaussian_primary'
ARMS = dict(zip(MODEL_ARMS, ['A', 'B', 'C']))
METRICS = ['recall', 'weak_recall', 'fp_per_film', 'dense_instance_recall',
           'group_count_mae', 'group_deficit_per_group', 'merge_group_rate']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def snapshot():
    files = []
    for name in ['main_simulation_v1_1', 'main_training_v1', 'main_test_spec_v1', 'main_test_v1']:
        files.extend(p for p in (ROOT/name).rglob('*') if p.is_file())
    return {str(p.relative_to(ROOT)):sha(p) for p in files}

def csv(frame, out, name):
    frame.to_csv(out/name, index=False, encoding='utf-8-sig')

def md(frame):
    def fmt(x):
        if pd.isna(x): return '不可计算'
        if isinstance(x, (float, np.floating)): return f'{x:.6f}'
        return str(x)
    return '| ' + ' | '.join(map(str, frame.columns)) + ' |\n|' + '|'.join(['---']*len(frame.columns)) + '|\n' + '\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in frame.itertuples(index=False, name=None))

def ratios(frame):
    return dict(recall=frame.tp.sum()/frame['gt'].sum() if frame['gt'].sum() else np.nan,
                weak_recall=frame.weak_tp.sum()/frame.weak_gt.sum() if frame.weak_gt.sum() else np.nan,
                fp_per_film=frame.fp.sum()/frame.films.sum())

def run(out):
    if out.exists(): raise ValueError('Fresh output directory required')
    verify_freeze(ROOT/'main_simulation_v1_1',ROOT/'main_test_spec_v1/test_spec.json',ROOT/'main_training_v1')
    before = snapshot()
    out.mkdir(parents=True)
    t = pd.read_csv(ROOT/'main_test_v1/test_metrics.csv')
    p = pd.read_csv(ROOT/'main_test_v1/per_image.csv')
    i = pd.read_csv(ROOT/'main_test_v1/per_instance_primary.csv')
    g = pd.read_csv(ROOT/'main_test_v1/per_group_primary.csv')
    assert len(t)==243 and len(p)==58320
    keys=['family','seed','method','budget','iou']
    np.testing.assert_array_equal(p.groupby(keys)[COUNTS].sum().sort_index().to_numpy(),
        t.set_index(keys)[COUNTS].sort_index().to_numpy())
    means=t.groupby(['family','budget','iou','method'],sort=False)[METRICS].mean().reset_index()
    means['arm']=means.method.map(ARMS)
    csv(t,out,'01_all_seed_metrics_243.csv')
    csv(means,out,'02_all_mean_metrics_81.csv')
    csv(means[means.family.eq(PRIMARY)&means.iou.eq(.15)],out,'03_primary_all_budgets.csv')
    csv(means[~means.family.eq(PRIMARY)&means.iou.eq(.15)],out,'04_secondary_all_budgets.csv')
    csv(means[means.iou.ne(.15)],out,'05_iou_sensitivity_same_thresholds.csv')
    # Independently check instance hit totals and group counts against original aggregates.
    for key,part in i.groupby(['family','seed','method']):
        old=t[t.family.eq(key[0])&t.seed.eq(key[1])&t.method.eq(key[2])&t.budget.eq(1.)&t.iou.eq(.15)].iloc[0]
        assert len(part)==old['gt'] and part.hit.sum()==old.tp
        assert part.weak.eq(True).sum()==old.weak_gt
        assert (part.hit&part.weak.eq(True)).sum()==old.weak_tp
        assert part.weak.isna().sum()==old.weak_unknown_gt
        # Unique matched rectangles within each image: one prediction cannot count twice.
        hit=part[part.hit]
        assert not hit.duplicated(['image_id','matched_x_min','matched_y_min','matched_x_max','matched_y_max']).any()
        grp=g[g.family.eq(key[0])&g.seed.eq(key[1])&g.method.eq(key[2])]
        assert len(grp)==old.groups and grp.n_matched.sum()==old.dense_tp
        assert grp.under_count.sum()==old.count_deficit
        assert grp.count_error_signed.abs().sum()==old.count_abs
        assert grp.merge_proxy.sum()==old.merge_groups
    seedcore=[]
    for key,part in g.groupby(['family','seed','method'],sort=False):
        pair=part[part.n_ref.eq(2)]
        seedcore.append(dict(family=key[0],seed=key[1],method=key[2],arm=ARMS[key[2]],
            pairs=len(pair),both_hit_pairs=int(pair.n_matched.eq(2).sum()),
            double_hit_rate=pair.n_matched.eq(2).mean(),dense_groups=len(part),
            dense_gt=int(part.n_ref.sum()),dense_tp=int(part.n_matched.sum()),
            local_calls=int(part.n_local_calls.sum()),
            matched_deficit=int((part.n_ref-part.n_matched).sum()),
            matched_deficit_per_group=(part.n_ref-part.n_matched).mean(),
            signed_local_count_error=part.count_error_signed.mean()))
    core=pd.DataFrame(seedcore)
    csv(core,out,'06_pair_and_count_seed_metrics.csv')
    coremean=core.groupby(['family','method','arm'],sort=False)[['pairs','both_hit_pairs','double_hit_rate',
        'dense_groups','dense_gt','dense_tp','local_calls','matched_deficit','matched_deficit_per_group','signed_local_count_error']].mean().reset_index()
    coremean=coremean.merge(means[means.budget.eq(1.)&means.iou.eq(.15)],on=['family','method','arm'],validate='one_to_one')
    csv(coremean,out,'07_primary_task_metrics_mean.csv')
    # Reconstruct metadata only using the existing frozen scene definition; never render new images.
    design=json.loads((ROOT/'main_simulation_v1_1/design.json').read_text())
    register={x['group_id']:x for x in design['groups'] if x['split']=='test'}
    scenes=pd.read_csv(ROOT/'main_test_v1/test_data/gaussian_primary/scenes.csv')
    meta=[]
    for row in scenes.itertuples():
        _,recipe=scene(register[row.group_id]['index'],KINDS.index(row.scene),128)
        meta.append(dict(image_id=row.image_id,generated_radius_px=recipe['radius_px'],spacing_ratio=recipe['spacing_ratio']))
    metadata=pd.DataFrame(meta)
    csv(metadata,out,'08_reconstructed_existing_geometry_metadata.csv')
    inst=i[i.family.eq(PRIMARY)].merge(metadata,on='image_id',validate='many_to_one')
    weakrows=[]
    for key,part in inst.groupby(['seed','method','generated_radius_px'],sort=True):
        w=part[part.weak.eq(True)]
        weakrows.append(dict(seed=key[0],method=key[1],arm=ARMS[key[1]],generated_radius_px=key[2],
            total_gt=len(part),weak_gt=len(w),weak_tp=int(w.hit.sum()),weak_unknown_gt=int(part.weak.isna().sum()),
            weak_background_groups=w.group_id.nunique(),weak_recall=w.hit.mean() if len(w) else np.nan))
    weakseed=pd.DataFrame(weakrows)
    csv(weakseed,out,'09_exploratory_weak_size_seed.csv')
    weakmean=weakseed.groupby(['generated_radius_px','arm'],sort=True)[['total_gt','weak_gt','weak_tp','weak_unknown_gt','weak_background_groups','weak_recall']].mean().reset_index()
    csv(weakmean,out,'10_exploratory_weak_size_mean.csv')
    pairs=g[g.family.eq(PRIMARY)&g.n_ref.eq(2)].merge(metadata,on='image_id',validate='many_to_one')
    pairrows=[]
    for key,part in pairs.groupby(['seed','method','spacing_ratio'],sort=True):
        pairrows.append(dict(seed=key[0],method=key[1],arm=ARMS[key[1]],spacing_ratio=key[2],
            pairs=len(part),background_groups=part.group_id.nunique(),both_hit_pairs=int(part.n_matched.eq(2).sum()),
            double_hit_rate=part.n_matched.eq(2).mean(),merge_proxy_rate=part.merge_proxy.mean(),
            group_count_mae=part.count_error_signed.abs().mean(),
            mean_matched_count=part.n_matched.mean()))
    pairseed=pd.DataFrame(pairrows)
    csv(pairseed,out,'11_exploratory_pair_spacing_seed.csv')
    pairmean=pairseed.groupby(['spacing_ratio','arm'],sort=True)[['pairs','background_groups','both_hit_pairs',
        'double_hit_rate','merge_proxy_rate','group_count_mae','mean_matched_count']].mean().reset_index()
    csv(pairmean,out,'12_exploratory_pair_spacing_mean.csv')
    contrasts=[]
    for name,frame,dim,metric in [('weak_size',weakmean,'generated_radius_px','weak_recall'),
                                 ('pair_spacing',pairmean,'spacing_ratio','double_hit_rate')]:
        for value,part in frame.groupby(dim):
            v=part.set_index('arm')[metric]
            contrasts.append(dict(analysis=name,stratum=value,metric=metric,
                C_minus_B=float(v['C']-v['B']),C_minus_A=float(v['C']-v['A']),
                status='post_hoc_descriptive_only_no_new_confirmatory_claim'))
    csv(pd.DataFrame(contrasts),out,'13_exploratory_contrasts.csv')
    selfcheck={'aggregate_rows_checked':len(p),'aggregate_metrics_checked':len(t),
        'instance_rows_checked':len(i),'group_rows_checked':len(g),
        'unique_prediction_matches_checked':True,'double_hit_definition':'n_ref=2 and n_matched=2, global one-to-one IoU>=0.15 matching',
        'count_warning':'Local calls include unmatched proposals assigned inside group envelope; not the same as correctly detected instances.',
        'exploratory_status':'Post-hoc descriptive, no new intervals or p-values, no selective subgroups',
        'test_background_groups':20,'training_seeds':[42,142,242]}
    make_cases(out,p,i,g)
    report(out,means,coremean,weakmean,pairmean)
    after=snapshot()
    assert before==after, 'Frozen input bytes changed'
    selfcheck.update(status='PASS',frozen_inputs_unchanged=True,input_files_checked=len(before),
        no_training=True,no_new_inference=True,no_threshold_change=True,no_new_test_images=True,
        analysis_code_sha256=sha(Path(__file__)),input_sha256=before)
    (out/'audit.json').write_text(json.dumps(selfcheck,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in selfcheck.items() if k!='input_sha256'},indent=2))
    print(coremean[coremean.family.eq(PRIMARY)][['arm','double_hit_rate','dense_instance_recall','group_count_mae','matched_deficit_per_group']].to_string(index=False))
    print(weakmean.to_string(index=False));print(pairmean.to_string(index=False))

def make_cases(out,p,i,g):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib import font_manager
    # Rule declared here before looking at the output: all-arm pair success, then C failures.
    grp=g[g.family.eq(PRIMARY)&g.seed.eq(42)]
    allgood=grp[grp.n_ref.eq(2)].groupby('image_id').agg(arms=('method','nunique'),minimum=('n_matched','min'))
    success=sorted(allgood[allgood.arms.eq(3)&allgood.minimum.eq(2)].index)
    w=i[i.family.eq(PRIMARY)&i.seed.eq(42)&i.method.eq(MODEL_ARMS[2])&i.weak.eq(True)&i.hit.eq(False)]
    merge=grp[grp.method.eq(MODEL_ARMS[2])&grp.n_ref.eq(2)&grp.merge_proxy.eq(1)]
    blank=p[p.family.eq(PRIMARY)&p.seed.eq(42)&p.method.eq(MODEL_ARMS[2])&p.budget.eq(1.)&p.iou.eq(.15)&p.scene.eq('blank')&p.fp.gt(0)]
    selected=[]
    for category,ids in [('all_arm_pair_success',success),('C_weak_miss',sorted(w.image_id.unique())),
                         ('C_pair_merge_proxy',sorted(merge.image_id.unique())),('C_blank_false_call',sorted(blank.image_id.unique()))]:
        selected.append(dict(category=category,image_id=ids[0] if len(ids) else None,status='selected' if len(ids) else 'no_qualifying_example'))
    (out/'case_selection.json').write_text(json.dumps(dict(rule='First lexicographic qualifying ID per category; seed42, primary family, budget1, IoU0.15; selected after test exposure; not frequency estimates',selection=selected),indent=2),encoding='utf-8')
    rec,refs=load_data(ROOT/'main_test_v1/test_data'/PRIMARY)
    scores=np.load(ROOT/'main_test_v1'/f'{PRIMARY}_seed42_candidates.npz')
    thresholds=json.loads((ROOT/'main_training_v1/frozen_thresholds.json').read_text())
    cuts={r['method']:np.inf if r['threshold'] is None else r['threshold'] for r in thresholds if r['seed']==42 and r['budget']==1.}
    fig,axes=plt.subplots(4,4,figsize=(13,13),layout='constrained')
    samples={};details=[]
    for n,item in enumerate(selected):
        iid=item['image_id']
        if iid is None:
            for ax in axes[n]:ax.set_axis_off()
            continue
        row=rec[rec.image_id.eq(iid)].iloc[0]
        img=np.array(Image.open(ROOT/'main_test_v1/test_data'/PRIMARY/row.image_path))
        truth=refs[iid];lo,hi=np.quantile(img,[.02,.98])
        boxes=scores[iid+'__boxes'];samples[iid+'__image']=img;samples[iid+'__truth']=truth[BOX].to_numpy(float)
        for j,ax in enumerate(axes[n]):
            ax.imshow(img,cmap='gray',vmin=lo,vmax=hi,interpolation='nearest')
            for b in truth[BOX].to_numpy(float):
                ax.add_patch(Rectangle(b[:2],b[2]-b[0],b[3]-b[1],fill=False,color='red',lw=.8))
            if j:
                method=MODEL_ARMS[j-1];chosen=boxes[scores[iid+'__'+method+'__scores']>=cuts[method]]
                for b in chosen:ax.add_patch(Rectangle(b[:2],b[2]-b[0],b[3]-b[1],fill=False,color='lime',lw=.8))
                observed=count_image(chosen,truth,.15)
                old=p[p.family.eq(PRIMARY)&p.seed.eq(42)&p.method.eq(method)&p.image_id.eq(iid)&p.budget.eq(1.)&p.iou.eq(.15)].iloc[0]
                assert all(observed[c]==int(old[c]) for c in COUNTS)
                ax.set_title(f'{ARMS[method]}: TP={observed["tp"]}, FP={observed["fp"]}',fontsize=10)
                samples[iid+'__'+ARMS[method]+'__final_boxes']=chosen
                details.append(dict(category=item['category'],image_id=iid,arm=ARMS[method],**observed))
            else:ax.set_title('Original + truth',fontsize=10);ax.set_ylabel(item['category'],fontsize=8)
            ax.set_xticks([]);ax.set_yticks([])
        axes[n,0].set_xlabel(iid,fontsize=6)
    fig.suptitle('Same image and display window within each row | Red: truth; green: frozen detections\nFull 128x128 image; seed42 illustrations, not estimates of method superiority',fontsize=12)
    fig.savefig(out/'case_comparison.png',dpi=150);plt.close(fig)
    np.savez_compressed(out/'selected_comparison_cases.npz',**samples)
    csv(pd.DataFrame(details),out,'14_selected_case_counts.csv')

def report(out,means,core,weak,pair):
    primary=means[means.family.eq(PRIMARY)&means.iou.eq(.15)]
    main=core[core.family.eq(PRIMARY)]
    text='''# 第一轮结果整理与有限补充分析（2026-11-25）

## 阅读结论

本次仅汇总既有冻结结果、恢复既有生成几何登记并绘制案例；没有训练、重新推理、调整阈值、改变匹配或生成新测试图片。A/B/C主线不变。三个种子均评价同一20组背景，不能当作60组。

主工作点仍是验证误报预算1/模拟图、IoU>=0.15。预算0.25/0.5为预设次要工作点；IoU0.30/0.50敏感性分析沿用同一阈值。主外观族是高斯，另两族是次要模拟结果，三族共享背景。不能据实测测试误报再次调阈值。

全部81行三种子均值在02_all_mean_metrics_81.csv，全部243行逐种子结果在01_all_seed_metrics_243.csv。比例均为0到1，误报单位为每模拟图，计数误差单位为每孔群。

## 1. 完整主工作点与预算比较（预设评价）

'''
    text+=md(primary[['budget','arm','recall','weak_recall','fp_per_film','dense_instance_recall','group_count_mae','merge_group_rate']])
    text+='''

总体对照没有支持C明确优于B的证据。既有主测试配对区间为总体召回C−B −0.24个百分点，95%区间[−0.87,+0.48]；弱孔差+0.37个百分点，区间[−1.16,+2.01]。不能解释为等效或方法普遍无效。

## 2. 弱孔与密集孔专项指标

双孔均检出率：只取n_ref=2的80对；沿用全图一对一匹配，要求n_matched=2。已核对逐孔命中、不同预测框和孔群记录一致，不是“同一个框覆盖两个中心”就算两孔命中。

每个背景另有3孔及5孔群，因此每个种子主测试有120孔群、320个密集孔实例。局部计数误差根据既有规则把未匹配但落在孔群包络中的候选也计入；数量看似正确不等于位置正确。所以保留原计数MAE，同时补充“真值数−正确匹配数/群”，两者含义不同，后者为新增描述指标。

'''
    text+=md(main[['arm','pairs','both_hit_pairs','double_hit_rate','dense_instance_recall','group_count_mae','group_deficit_per_group','merge_group_rate','matched_deficit_per_group']])
    text+='''

弱孔主测试89个，弱状态未知139个（无法局部测量，仍保留总体与密集指标）；不得将未知当作非弱孔。double_hit_rate不是原冻结主指标，作为由既有匹配明细恢复的描述性指标报告。

## 3. 事后探索：弱孔按生成尺寸

下面尺寸是冻结场景的输入半径参数，单位像素，不是毫米、测得尺寸或可见信号宽度。椭圆单孔也按原输入半径参数分组，不与几何等效半径混用。只分析高斯主测试，不交叉再分噪声、模糊或孔数。weak_gt是每个种子的共同分母，weak_tp为三种子平均命中数，可以是小数；不把分母乘三。弱状态未知数量同时列出。弱孔来自训练阈值的测量分层，不使用文件名中的weak替代。

'''
    text+=md(weak)
    text+='''

必须显示全部尺寸档，包括零弱孔分母的档位；后者标为不可计算。小分母和背景组较少的档位仅描述，不作优势推断。无新增假设检验或显著性筛选。

## 4. 事后探索：双孔按既有间距

spacing_ratio为冻结生成器的投影中心距/(两孔半径之和)，四个既有档位0.55、0.85、1.10、1.55。每档20对、同20个背景，比较的是三种子平均。不同档位还可能伴随不同尺寸/模糊/信号，因此不是保持其他一切不变的纯间距因果试验。

'''
    text+=md(pair)
    text+='''

不挑选C较好的档位代替整体结果；13_exploratory_contrasts.csv列出每一档C−B及C−A差值，全部是事后描述，不能视为独立确认。合并代理率低也可能因完全漏检而非分离更好，须结合双孔均检出和正确匹配数解释。

## 5. 同图案例对照

case_comparison.png四行分别为三方法均成功的双孔、C弱孔漏检、C双孔合并代理、C空白图误报。每类取首个按图像ID排序符合条件的图，种子固定42；类别选择是测试暴露后的探索，不是预注册。若没有符合样例则留空并记明。每行原图、真值、A/B/C均使用同一完整128×128图、同一显示窗口，红真值、绿最终检测。显示可拉伸但推理图未改变。病例按C失败选取不适合估计相对失败频率；提供三方法同时展示以避免隐去其他方法表现。逐例TP/FP重新用既有匹配规则核对，见14_selected_case_counts.csv。

## 6. 当前证据能回答什么

能够回答：在本次简化模拟分布、固定参考检测器和冻结阈值下，没有明确的C优势；能描述弱孔和密集实例的表现及其代价。

不能回答：真实RT效果、毫米级检测能力、工业POD、跨真实域泛化、所有检测器或所有物理生成配置的优劣。当前低召回是重要限制，但不自动把主问题改成提高检测器召回。分层结果不能用来推翻或替代总体对照。

下一步先将本轮方法与结果写入阶段性稿件。是否新增训练数据量实验或更换检测器，须另提最小方案并审核。本次不自动启动任何新实验。已有20组测试背景已暴露；后续修改后的确认需要新的未见数据。

## 文件索引

- 01–05：完整预设工作点及敏感性汇总。
- 06–07：逐种子双孔/计数及专项均值。
- 08：从冻结定义恢复的几何元数据，不含新生成图片。
- 09–13：两项探索性分层、逐种子值及全部差值。
- 14：固定规则案例计数；图及小型NPZ便于复核。
- audit.json：输入指纹前后比较、聚合及一对一匹配核查。
- MANUSCRIPT_STAGE_DRAFT_ZH.md：不含虚构引用的阶段性方法/结果/局限稿。
'''
    (out/'RESULTS_REVIEW_ZH.md').write_text(text,encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out)
