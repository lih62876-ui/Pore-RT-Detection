"""Generate the study report only from the completed, paired B/C/D evaluations."""
import csv

NAMES = {"pair_two":"双孔完整定位","wide_local_split":"宽单孔 3r 邻域误拆","wide_two_sites":"宽单孔虚拟双命中",
         "joint_success":"原有联合成功","strict_joint":"严格联合成功","wide_correct_single":"宽单孔正确单检",
         "wide_correct_single_film":"宽单孔正确单检且全图仅一框","blank_fp":"共享空白误报/张","weak_recall":"开发弱孔召回",
         "recall":"开发总体召回","precision":"开发 Precision","f1":"开发 F1","count_mae":"开发每图气孔计数 MAE",
         "pair_alarm_count":"真双孔图阈上框/张","wide_alarm_count":"宽单孔图阈上框/张",
         "dev_alarm_count":"全部开发图阈上框/张","zero_hit":"两孔均未命中","one_hit":"仅一孔命中"}


def make_report(comp, summary, per_seed, thresholds):
    ix={(r["scope"],r["metric"]):r for r in summary}
    raw={(r["scope"],r["metric"],r["seed"]):r for r in per_seed}
    scopes=("panel","panel_blank","development")
    def row(key):
        return next(ix[s,key] for s in scopes if (s,key) in ix)
    def scale(r):
        return 100 if r["units"]=="fraction" else 1
    def effect(r,arm="C",ci=True):
        k="D_minus_"+arm
        f=scale(r)
        num=f"{f*r[k+'_mean']:+.2f}"
        return num+(f" [{f*r[k+'_low']:+.2f}, {f*r[k+'_high']:+.2f}]" if ci else "")
    def effect_sd(r,arm):
        return effect(r,arm,False)+f" ± {scale(r)*r['D_minus_'+arm+'_sd']:.2f}"
    def metric_table(entries):
        grid=["|指标|分子/分母 B→C→D，S42|S142|S242|B 均值 ± SD|C 均值 ± SD|D 均值 ± SD|D−C 均值 ± SD|D−C 95% CI|D−B 均值 ± SD|D−B 95% CI|",
              "|---|---|---|---|---:|---:|---:|---:|---|---:|---|"]
        for r in entries:
            k=r["metric"]; f=scale(r)
            rec=[NAMES[k].replace("全部开发图","全部面板图").replace("开发","面板") if r["scope"]=="panel_films" else NAMES[k]]
            for seed in (42,142,242):
                t=raw[r["scope"],k,seed]
                rec.append(" → ".join(f"{t[a+'_numerator']}/{t[a+'_denominator']}" for a in "BCD"))
            for a in "BCD":
                rec.append(f"{f*r[a+'_mean']:.2f} ± {f*r[a+'_sd']:.2f}")
            for a in ("C","B"):
                rec.extend([effect_sd(r,a),f"[{f*r['D_minus_'+a+'_low']:+.2f}, {f*r['D_minus_'+a+'_high']:+.2f}]"])
            grid.append("|"+"|".join(rec)+"|")
        return grid
    frac_s=lambda x: f"{100*x:.2f}%"
    split,pair,orig,strict,correct,weak = [row(k) for k in
        ("wide_local_split","pair_two","joint_success","strict_joint","wide_correct_single","weak_recall")]
    blank=row("blank_fp")
    fullgain=pair["D_minus_B_mean"]
    cells=[r["scope"] for r in summary if "x" in r["scope"] and r["metric"]=="strict_joint"]
    best=max(cells,key=lambda s:ix[s,"strict_joint"]["D_minus_C_mean"])
    bestline=ix[best,"strict_joint"]
    cell_support=[s for s in cells if ix[s,"strict_joint"]["D_minus_C_low"]>0 and
        ix[s,"wide_local_split"]["D_minus_C_mean"]<0 and ix[s,"pair_two"]["D_minus_B_mean"]>0]
    consistent=split["D_minus_C_high"]<0 and all(x["D_minus_"+a+"_low"]>0 for x in (orig,strict) for a in "BC") and fullgain>0
    lines=["# N15 配对宽单孔训练的三种子结果","","## 研究判断","",
        f"1. **宽单孔误拆。** C 的 3r 邻域误拆率为 {frac_s(split['C_mean'])}，D 为 {frac_s(split['D_mean'])}。D−C 为 {effect(split)} 个百分点，{split['D_minus_C_down']}/3 个种子下降。"
        +("区间支持误拆减少。" if split["D_minus_C_high"]<0 else
          "区间支持误拆增加。" if split["D_minus_C_low"]>0 else "区间包含零，误拆变化的方向仍有不确定性。"),
        f"2. **双孔定位收益。** B、C、D 的完整定位率依次为 {frac_s(pair['B_mean'])}、{frac_s(pair['C_mean'])}、{frac_s(pair['D_mean'])}。D−B 为 {effect(pair,'B')}，D−C 为 {effect(pair)} 个百分点。"
        +("D 的平均定位率达到或超过 C。" if pair["D_minus_C_mean"]>=0 else
          "D 仅保留了 C 相对 B 的部分平均增量。" if fullgain>0 else "D 的平均定位率未高于 B。")
        +"本轮未登记非劣效界值。",
        f"3. **单双孔联合辨别。** 原有联合成功的 D−B、D−C 分别为 {effect(orig,'B')}、{effect(orig)} 个百分点；严格联合成功分别为 {effect(strict,'B')}、{effect(strict)} 个百分点。"
        +("两种联合成功率的均值均高于 B、C。" if all(x["D_minus_"+a+"_mean"]>0 for x in (orig,strict) for a in "BC") else
          "两种联合口径未同时取得相对 B 和 C 的平均净增益。"),
        f"4. **查验整体压低报警的可能。** D 相对 C 的真双孔、宽单孔、开发全图阈上框数变化依次为 "
        +", ".join(effect(row(x),ci=False) for x in ("pair_alarm_count","wide_alarm_count","dev_alarm_count"))
        +f" 框/张。共享空白图变化 {effect(blank)} 框/张。宽单孔正确单检、开发弱孔召回和双孔完整定位分别变化 {effect(correct,ci=False)}、{effect(weak,ci=False)}、{effect(pair,ci=False)} 个百分点。"
        +("正确单检增加，弱孔与双孔定位均未下降，支持辨别改善的解释。" if correct["D_minus_C_mean"]>0 and weak["D_minus_C_mean"]>=0 and pair["D_minus_C_mean"]>=0 and split["D_minus_C_mean"]<0 else
          "阈上框普遍减少，且至少一项真孔定位指标下降，误拆改善若有，也伴随检出代价。" if all(row(x)["D_minus_C_mean"]<0 for x in ("pair_alarm_count","wide_alarm_count","dev_alarm_count")) and min(weak["D_minus_C_mean"],pair["D_minus_C_mean"])<0 else
          "各项方向或幅度不一致，应结合对应分母和区间解释；单看框数变化不能确定机制。"),
        f"5. **间距与模糊。** 严格联合成功 D−C 点估计最高的格为 {best}（间距倍数 × σ），{effect(bestline)} 个百分点，{bestline['D_minus_C_up']}/3 个种子增加。"
        +("同时符合逐格严格联合区间下限高于零、平均误拆下降且 D 定位高于 B 的格为 "+"、".join(cell_support)+"。" if cell_support else
          "九格中没有同时显示严格联合区间下限高于零、平均误拆下降且完整定位高于 B 的条件。")
        +"九格共用背景，逐格区间未作多重比较调整。",
        "6. **训练背景扩增。** "+("可把 D 固定后在新的独立模拟背景上复核，再决定是否单独测试扩增训练背景。" if consistent else
          "本轮建议保留 N15 训练条件。现有对照不足以为追加训练背景提供直接依据。")
        +"B、C、D 在本实验中均使用相同的 15 个训练背景，无法从这组三臂对照估计 D 对背景数量的依赖。",
        "", "## 三个模型的完整对照", "",
        "结果来自模拟图。表内比例均值用百分数，比例差用百分点。框数和计数误差沿用框/张或孔/张。"
        +"表中每个种子保留自身分母。F1 的分子为 2TP，分母为预测数加真值数。","",""]
    lines+=metric_table([row(k) for k in ("pair_two","wide_local_split","wide_two_sites","joint_success","strict_joint",
       "wide_correct_single","wide_correct_single_film","blank_fp","weak_recall","recall","precision","f1","count_mae",
       "pair_alarm_count","wide_alarm_count","dev_alarm_count")])
    lines+=["","## 面板全图级检测与计数","",
        "每种子 2,200 图，由 1,080 张双孔图、1,080 张宽单孔图、40 张共享空白组成，共 3,240 个真孔。双孔图使用两个独立的中心匹配，宽单孔图至多匹配一个真孔。全图全部多余报警均计入 FP。",""]
    lines+=metric_table([ix["panel_films",key] for key in ("recall","precision","f1","count_mae","dev_alarm_count")])
    lines+=["","## 九格配对面板","",
      "各格每种子 120 对。各列为 D−C 均值和背景配对 95% 区间；最后一列保留 D 对普通移植 B 的定位差。单位为百分点。","",
      "|间距 × σ|双孔完整定位|宽单孔误拆|宽单孔虚拟双命中|原有联合|严格联合|宽单孔正确单检|双孔定位 D−B|",
      "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in cells:
        lines.append("|"+"|".join([s]+[effect(ix[s,k]) for k in
          ("pair_two","wide_local_split","wide_two_sites","joint_success","strict_joint","wide_correct_single")]
          +[effect(ix[s,"pair_two"],"B")])+"|")
    for s,title in (("clue25","25 组有灰度线索的场景"),("identical29","29 组真双孔与宽单孔像素相同的场景")):
        lines+=["","## "+title,"",
                ("间距 1.10、σ=0.6。逐例结果见 clue25_detail.csv。" if s=="clue25" else
                 "间距 0.55、σ=1.6。相同输入的输出一致性记录与逐例结果见 identical29_detail.csv。这个子集检验重复推理及几何判据，不提供区分两种物体的图像信息。"),""]
        lines+=metric_table([ix[s,k] for k in
                 ("zero_hit","one_hit","pair_two","wide_local_split","wide_two_sites","joint_success","strict_joint","wide_correct_single")])
    with (comp/"identical29_detail.csv").open(encoding="utf-8-sig",newline="") as stream:
        records=list(csv.DictReader(stream))
    lines+=["","像素相同的 29 对中，下面统计两次输出的候选坐标和分数均逐字节一致的对数。B 复用历史相同输入的预测；C 与 D 对登记的宽单孔图另做前向。","",
           "|种子|B 相同/29|C 相同/29|D 相同/29|","|---:|---:|---:|---:|"]
    for seed in (42,142,242):
        rr=[r for r in records if int(r["seed"])==seed]
        counts=[sum(int(r[a+"_scores_equal"])==1 and int(r[a+"_boxes_equal"])==1 for r in rr) for a in "BCD"]
        lines.append("|"+str(seed)+"|"+"|".join(f"{n}/29" for n in counts)+"|")
    with (comp/"clue25_detail.csv").open(encoding="utf-8-sig",newline="") as stream:
        records=list(csv.DictReader(stream))
    lines+=["","25 组线索场景中从一孔到两孔及反向的逐场景翻转数如下。","",
           "|种子|B→D 一变二|B→D 二变一|C→D 一变二|C→D 二变一|","|---:|---:|---:|---:|---:|"]
    for seed in (42,142,242):
        rr=[r for r in records if int(r["seed"])==seed]
        counts=[sum(int(r[a+"_pair_hits"])==first and int(r["D_pair_hits"])==second for r in rr)
                for a in ("B","C") for first,second in ((1,2),(2,1))]
        lines.append("|"+str(seed)+"|"+"|".join(map(str,counts))+"|")
    lines+=["","## 阈值与计数口径","","|种子|模型|冻结阈值|开发空白误报框/图数|","|---:|---|---:|---:|"]
    for t in thresholds:
        lines.append(f"|{t['seed']}|{t['model']}|{t['threshold']:.10g}|{t['actual_blank_fp']}/{t['n_blank']}|")
    if any(int(t["actual_blank_fp"])!=20 for t in thresholds):
        lines.extend(["","**工作点差异。** 开发空白分数并列使部分模型无法精确达到 20 框。表中保留未超过 20 的最近可达误报数，涉及这些模型的差值应结合实际工作点解释。"])
    lines+=["","- 双孔完整定位要求两个不同阈上候选在各自真孔的一个等效半径内一对一匹配。宽单孔的虚拟双命中在相同两个虚拟孔位上使用同一匹配规则。",
      "- 原有联合成功要求真双孔完整定位且宽单孔未形成虚拟双命中。严格联合成功要求真双孔完整定位且宽单孔 3r 邻域内少于两个阈上框；宽单孔正确单检还要求唯一邻域报警正确命中宽单孔，另报全图仅一框的更严格结果。",
      "- 面板 40 张共享空白图每种子各统计一次。弱孔召回以原开发集 104 个已标记弱孔为分母。总体召回、Precision、F1 和每图计数 MAE 在全部 240 张开发图（420 个真孔）计，包含空白图。MAE 为每图阈上框总数与真孔总数的绝对差的平均值。",
      "- SD 为三个种子间样本标准差。每次以背景为单位有放回抽样，保留同背景全部锚点、九个条件、三模型和三个种子。面板使用 40 个背景，开发集使用自身的 20 个背景；分子分母重新求和后按种子计算差，再对三个种子取均值。共 20,000 次，取 2.5% 与 97.5% 分位点。区间反映固定种子及阈值下的背景不确定性。",
      "- 每种子配置、权重位置与输入哈希在 S42、S142、S242 目录。逐图/逐孔结果见各自 Evaluation 目录；各格逐种子原始分子分母、均值/SD、D−C 与 D−B 区间及逐组翻转计数见 Comparison 下的 CSV。",
      "", "本报告仅覆盖本次既有模拟面板和开发集。"]
    (comp/"results_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
