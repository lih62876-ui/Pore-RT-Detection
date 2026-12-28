"""Assemble the Chinese report from verified trained-weight results."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

SEEDS=(42,142,242)
LABELS={
    "recall":"总体召回率", "weak_recall":"弱孔召回率","isolated_recall":"孤立弱孔召回率",
    "precision":"Precision","f1":"F1","dev_fp":"全部开发图实际误报/张","blank_fp":"共享面板空白图误报/张",
    "pair_two":"真双孔完整定位率","wide_local_split":"宽单孔 3r 邻域误拆率","wide_correct_single":"宽单孔正确单检率",
    "joint_success":"原有联合成功率","strict_joint":"严格联合成功率","count_mae":"每张开发图气孔计数 MAE",
}
ORDER=[("development",m) for m in ("recall","weak_recall","isolated_recall","precision","f1","dev_fp","count_mae")]
ORDER += [("panel_blank","blank_fp")]+[("panel",m) for m in ("pair_two","wide_local_split","wide_correct_single","joint_success","strict_joint")]


def read(p):
    return json.loads(p.read_bytes())


def table(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save_table(p,rows):
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def write(p,text):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(text,encoding="utf-8")
    tmp.replace(p)


def engineering(out):
    records=[]
    measurements=[]
    backgrounds=None
    for seed in SEEDS:
        folder=out/f"S{seed}"
        pf=read(folder/"preflight/summary.json")
        if pf["status"]!="passed" or pf["device"]!="cuda" or not pf["rng_unchanged"]:
            raise ValueError("Missing GPU engineering preflight")
        times=sorted(table(folder/"Performance/timing_by_background.csv"),key=lambda r:r["group_id"])
        groups=[r["group_id"] for r in times]
        if len(set(groups))!=20 or (backgrounds is not None and groups!=backgrounds):
            raise ValueError("Unpaired timing backgrounds")
        backgrounds=groups
        m=np.array([[float(r[a+"_ms"]) for a in "BE"] for r in times])
        measurements.append(m)
        for ai,a in enumerate("BE"):
            item=pf["metrics"][a]
            records.append(dict(seed=seed,arm=a,gpu=pf["gpu"],parameters=item["parameters"],
                    trainable=item["trainable_parameters"],estimated_gflops=item["estimated_flops"]/1e9,
                    model_ms=m[:,ai].mean(),train_peak_mib=item["peak_train_mib"],inference_peak_mib=item["peak_inference_mib"]))
    file=out/"Comparison"
    save_table(file/"efficiency_by_seed.csv",records)
    rng=np.random.default_rng(20261213)
    d=np.asarray(measurements)[:,:,1]-np.asarray(measurements)[:,:,0]
    rng.multinomial(40,np.full(40,1/40),size=20000)  # Align with the dev draws of aggregate_e.
    draws=rng.multinomial(20,np.full(20,.05),size=20000)
    ci=np.quantile(draws @ d.mean(axis=0)/20,[.025,.975])
    aggregate=[]
    for key in ("parameters","trainable","estimated_gflops","model_ms","train_peak_mib","inference_peak_mib"):
        b,e=(np.array([r[key] for r in records if r["arm"]==a]) for a in "BE")
        aggregate.append(dict(metric=key,B_mean=b.mean(),B_sd=b.std(ddof=1),E_mean=e.mean(),E_sd=e.std(ddof=1),
                        E_minus_B_mean=(e-b).mean(),E_minus_B_sd=(e-b).std(ddof=1),
                        background_CI_low=ci[0] if key=="model_ms" else "",background_CI_high=ci[1] if key=="model_ms" else ""))
    save_table(file/"efficiency_summary.csv",aggregate)
    return records,aggregate


def feature_evidence(out):
    result=[]
    for s in SEEDS:
        folder=out/f"S{s}/Visual"
        visual=read(folder/"summary.json")
        if visual["status"]!="complete" or visual["cases"]!=21:
            raise ValueError(f"Incomplete paired feature record S{s}")
        v=table(folder/"layer_responses.csv")
        cases=table(folder/"pair_audit.csv")
        validated={r["image_id"] for r in cases if r["status"]=="matched"}
        q={(r["arm"],r["image_id"],r["stage"]):r for r in v if r["image_id"] in validated}
        signal=[];noise=[]
        for iid in sorted(validated):
            before=q["E",iid,"shallow"];after=q["E",iid,"enhanced"]
            scale=float(before["blank_texture_scale"])
            if scale>0:
                signal.append((float(after["change_region_raw"])-float(before["change_region_raw"]))/scale)
                noise.append(float(after["blank_texture_scale"])/scale)
        result.append(dict(seed=s,pairs=visual["strict_pairs"],backgrounds=visual["backgrounds"],
                    improved=visual["class_counts"]["improved"],regressed=visual["class_counts"]["regressed"],
                    unchanged=visual["class_counts"]["unchanged"],alpha_0=visual["alpha_initial"],alpha_60=visual["alpha_final"],
                    nonzero_residual=visual["nonzero_residual_cases"],n_scale=len(noise),
                    median_local_response_delta=float(np.median(signal)) if signal else None,
                    median_blank_texture_ratio=float(np.median(noise)) if noise else None))
    save_table(out/"Comparison/feature_overview.csv",result)
    return result


def main(out):
    c=out/"Comparison"
    analysis=read(c/"analysis.json")
    if analysis["draws"]!=20000 or analysis["seeds"]!=list(SEEDS):
        raise ValueError("Incomplete paired analysis")
    aggregate={(r["scope"],r["metric"]):r for r in table(c/"mean_sd_cluster_ci.csv")}
    per={(r["scope"],r["metric"],int(r["seed"])):r for r in table(c/"per_seed.csv")}
    gpu,resource=engineering(out)
    features=feature_evidence(out)
    def fmt(x,d=2):
        return "未定义" if x is None else f"{float(x):.{d}f}"
    def diff(r):
        f=100 if r["units"]=="fraction" else 1
        return (f"{f*float(r['E_minus_B_mean']):+.2f} "
                f"[{f*float(r['E_minus_B_low']):+.2f}, {f*float(r['E_minus_B_high']):+.2f}]")
    def effect(s,m):
        return diff(aggregate[s,m])
    def value(s,m,key):
        return float(aggregate[s,m][key])
    def gained(s,m):
        return int(aggregate[s,m]["E_minus_B_up"])
    def present(r,a):
        f=100 if r.get("units")=="fraction" else 1
        return f"{f*float(r[a+'_mean']):.2f} ± {f*float(r[a+'_sd']):.2f}"
    weak=aggregate["development","weak_recall"]
    weak_lo=float(weak["E_minus_B_low"])
    weak_hi=float(weak["E_minus_B_high"])
    matched=value("froc_1","weak_recall","E_minus_B_mean")
    convergence=(weak_lo>0 and value("froc_1","weak_recall","E_minus_B_low")>0 and
                 value("panel","strict_joint","E_minus_B_mean")>=0 and value("panel","wide_local_split","E_minus_B_mean")<=0)
    signal_n=sum(r["median_local_response_delta"] is not None and r["median_local_response_delta"]>0 for r in features)
    noise_n=sum(r["median_blank_texture_ratio"] is not None and r["median_blank_texture_ratio"]>1 for r in features)
    candidate=weak_hi>0 and float(weak["E_minus_B_mean"])>0 and matched>0
    root_claim=("在冻结工作点，MLCE 提高了模拟开发集弱孔召回，背景配对区间下限高于零。" if weak_lo>0 else
                "在冻结工作点，MLCE 降低了模拟开发集弱孔召回，背景配对区间上限低于零。" if weak_hi<0 else
                "模拟开发集的背景配对区间包含零，目前无法确认 MLCE 稳定提高弱孔召回。")
    lines=["# Pore_RT · 多尺度局部对比度增强三种子开发实验","",root_claim,"",
        f"**弱孔。** 在 104 个标记弱孔上，E−B 为 {diff(weak)} 个百分点，{gained('development','weak_recall')}/3 个种子增加。"
        +f"其中 21 个孤立弱孔的差值为 {effect('development','isolated_recall')} 个百分点。",
        "", "**局部增强与背景响应。** 三个最终权重的 α 为 "+"、".join(fmt(r["alpha_60"],6) for r in features)
        +"。在背景一致的孤立弱孔上，同一 E 模型增强后减增强前的归一化局部配对响应中位数依次为 "
        +"、".join(fmt(r["median_local_response_delta"],4) for r in features)
        +"；同坐标空白纹理尺度的后/前中位数为 "+"、".join(fmt(r["median_blank_texture_ratio"],4) for r in features)
        +f"。{signal_n}/3 个种子的孔区加孔响应在增强后上升；{noise_n}/3 个种子的空白局部纹理尺度也上升。"
        +"门控、残差和响应轨迹记录了模块的实际作用；仅凭这些观测，无法把最终命中变化细分归因到三个尺度中的某一个。",
        "",f"**实际误报。** 冻结阈值下，240 张完整开发图上的 E−B 为 {effect('development','dev_fp')} 框/张；40 张共享面板空白图为 {effect('panel_blank','blank_fp')} 框/张。"
        +f"补充 FROC 在约 1 个误报/完整开发图时，弱孔召回差为 {effect('froc_1','weak_recall')} 个百分点。",
        "", f"**双孔与宽单孔。** 完整双孔定位变化 {effect('panel','pair_two')} 个百分点，宽单孔误拆变化 {effect('panel','wide_local_split')} 个百分点，"
        +f"严格联合成功变化 {effect('panel','strict_joint')} 个百分点。25 组预登记灰度线索场景的完整定位差为 {effect('clue25','pair_two')} 个百分点。",
        "", "**是否与物理投影 C 结合。** "+("可进入固定配置的 C 与 C+MLCE 配对实验，以检验两种改动能否兼容。" if convergence else
           "弱孔指标有同向变化，但证据尚不足以转入与 C 的联合训练；先保留 E 的开发结果。" if candidate else
           "保留普通移植 B 主基线，本轮结果不足以支持与 C 联合训练。")+"本轮训练只使用普通移植 B 数据，组合效果需单独验证。",
        "","## 冻结工作点的原始计数和配对差","",
        "每格两个计数按 B → E 排列。召回、Precision、F1 和各类成功率以百分数显示，差为百分点；误报与 MAE 保留每图单位。SD 为三个种子的样本标准差。","",
        "|指标|S42|S142|S242|B 均值 ± SD|E 均值 ± SD|E−B 均值 ± SD|E−B [95% CI]|",
        "|---|---|---|---|---:|---:|---:|---:|"]
    for sc,m in ORDER:
        r=aggregate[sc,m];raw=[]
        for s in SEEDS:
            t=per[sc,m,s]
            raw.append(" → ".join(t[a+"_numerator"]+"/"+t[a+"_denominator"] for a in "BE"))
        scale=100 if r["units"]=="fraction" else 1
        lines.append("|"+"|".join([LABELS[m],*raw,present(r,"B"),present(r,"E"),
                        f"{scale*float(r['E_minus_B_mean']):+.2f} ± {scale*float(r['E_minus_B_sd']):.2f}",diff(r)])+"|")
    lines+=["","## FROC 等误报比较","","每个工作点在全部 240 张开发图上按候选分数计算实际误报预算。同分候选一起纳入，取预算内可达到的工作点。各模型的开发空白主阈值仍保持冻结。","",
        "|目标误报/图|B 实际误报/图|E 实际误报/图|总体召回 E−B [95% CI]，百分点|弱孔 E−B|孤立弱孔 E−B|","|---:|---:|---:|---:|---:|---:|"]
    for budget in (.25,.5,1,2):
        sc=f"froc_{budget:g}";r=aggregate[sc,"dev_fp"]
        lines.append("|"+"|".join([str(budget),present(r,"B"),present(r,"E"),effect(sc,"recall"),effect(sc,"weak_recall"),effect(sc,"isolated_recall")])+"|")
    lines+=["","![完整开发图 FROC](development_froc.svg)","","## 正式权重的逐孔响应","",
         "|种子|背景一致/21|新增、丢失、持平|α 初值 → 终值|有残差的孔/21|孔区配对响应变化中位数|空白纹理后/前|代表性热图与分支结果|",
         "|---:|---:|---|---:|---:|---:|---:|---|"]
    for r in features:
        seed=r["seed"]
        lines.append(f"|{seed}|{r['pairs']}/21|{r['improved']}、{r['regressed']}、{r['unchanged']}|{r['alpha_0']:.6g} → {r['alpha_60']:.6g}|"
                     +f"{r['nonzero_residual']}/21|{fmt(r['median_local_response_delta'],4)}|{fmt(r['median_blank_texture_ratio'],4)}|[S{seed}](../S{seed}/Visual/results_zh.md)|")
    lines+=["","同一孔仅计一次。孔区取一个等效半径；同一 E 的前后变化按增强前空白纹理尺度归一化。完整逐孔资料另给各模型各层按自身背景归一化的响应、原始分支及门控值、候选分数和排名。","","## 模型开销","",
        "|指标|B 均值 ± SD|E 均值 ± SD|E−B 均值 ± SD|背景配对 95% CI|","|---|---:|---:|---:|---|"]
    labels=dict(parameters="总参数数",trainable="可训练参数数",estimated_gflops="估算 GFLOPs/图",model_ms="P40 正式权重单图毫秒",
               train_peak_mib="批量 8 训练峰值显存 MiB",inference_peak_mib="预检推理峰值显存 MiB")
    for r in resource:
        interval=f"[{r['background_CI_low']:+.3f}, {r['background_CI_high']:+.3f}]" if r["metric"]=="model_ms" else "与背景抽样无关"
        lines.append("|"+"|".join([labels[r["metric"]],present(r,"B"),present(r,"E"),f"{r['E_minus_B_mean']:+.3f} ± {r['E_minus_B_sd']:.3f}",interval])+"|")
    lines+=["","正式权重耗时在各自单卡用同一批 20 个开发背景、batch=1、FP32、交替顺序测量；预热后每图每臂测 8 次，先取中位数。耗时不含文件读写、预处理、后处理和特征钩子。FLOPs 为相同口径的算术估计，原网络未登记的算子不计，MLCE 的池化和逐点运算纳入增量。","",
        "## 范围与复核","","主分析按模型在 20 张开发空白图上的误报预算定阈值，逐模型实际值见 operating_points.csv。"
        +"主推理取最终第 60 轮；最低训练平均损失轮仅在服务器留档。全部定位采用一个等效孔半径内的一对一中心匹配，近邻双孔要求两个独立候选。",
        "","以背景为单位重采样 20,000 次，三种子与 B/E 始终配对，九格的同背景锚点随背景共同进入样本。主工作点保持阈值；补充 FROC 按每次重采样的实际误报预算重新取点。区间反映这批模拟背景的变异，不代表新工件的性能。",
        "","模型权重路径、SHA-256、最优轮与最终轮保存在 weights_on_server.csv。每种子的预检、网络结构、训练日志、采样清单、原始预测和特征资料均在同一回传包内。"]
    if any(int(t["actual_blank_fp"])!=20 for t in table(c/"operating_points.csv")):
        lines+=["","本次有模型因置信度并列未能恰好达到 20 个开发空白误报，详见 operating_points.csv 的实际数。"]
    write(c/"results_zh.md","\n".join(lines)+"\n")
    print("Chinese report:",c/"results_zh.md")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args().out.resolve())
