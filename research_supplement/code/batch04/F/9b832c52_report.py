"""Write the Chinese report from the four observed arms and their paired contrasts."""
import argparse
import csv
from pathlib import Path

ARMS = ("B", "C", "E1", "F")
SEEDS = (42, 142, 242)
CTS = ("C-B", "E1-B", "F-C", "F-E1", "F-B", "Interaction")
CT_NAMES = ("C − B", "E1 − B", "F − C", "F − E1", "F − B", "交互")
DEV = "development"
MAIN = [
    (DEV, "recall", "总体召回率"), (DEV, "weak_recall", "弱孔召回率"),
    (DEV, "isolated_recall", "孤立弱孔召回率"), (DEV, "multi_weak_recall", "多孔图弱孔召回率"),
    (DEV, "precision", "精确率"), (DEV, "f1", "F1"), (DEV, "dev_fp", "开发图误报框/张"),
    ("panel_blank", "blank_fp", "面板空白误报框/张"),
    ("panel", "pair_two", "双孔完整定位率"), ("panel", "wide_local_split", "宽单孔邻域误拆率"),
    ("panel", "wide_two_sites", "宽单孔虚拟双命中率"), ("panel", "wide_correct_single", "宽单孔正确单检率"),
    ("panel", "joint_success", "联合成功率"), ("panel", "strict_joint", "严格联合成功率"),
    (DEV, "count_mae", "开发图计数 MAE"), ("panel_films", "count_mae", "面板 2,200 张计数 MAE")]
FROC = ("froc_0.25", "froc_0.5", "froc_1", "froc_2")


def table_read(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main(out):
    comp = out / "Comparison"
    avg = {(r["scope"],r["metric"],r["arm"]):r for r in table_read(comp/"mean_sd.csv")}
    effect = {(r["scope"],r["metric"],r["contrast"]):r for r in table_read(comp/"paired_cluster_ci.csv")}
    raw = {(r["scope"],r["metric"],r["arm"],int(r["seed"])):r for r in table_read(comp/"per_seed.csv")}
    op = {(r["model"],int(r["seed"])):r for r in table_read(comp/"operating_points.csv")}
    ramp = {(r["model"],int(r["seed"]),float(r["budget"])):r for r in table_read(comp/"froc_operating_points.csv")}

    def pct(r):
        return r["units"] == "fraction"

    def fmt(r, field="mean", signed=False):
        val = float(r[field]) * (100 if pct(r) else 1)
        digits = 2 if pct(r) else 3
        sign = "+" if signed else ""
        if abs(val)<.5*(10**-digits):
            val = 0.
        return f"{val:{sign}.{digits}f}"

    def mean_sd(sc, metric, arm):
        r = avg[sc,metric,arm]
        return fmt(r)+" ± "+fmt(r,"sd")

    def rate(sc, metric, arm):
        r = avg[sc,metric,arm]
        return fmt(r)+("%" if pct(r) else "")

    def ci(sc, metric, ct):
        r = effect[sc,metric,ct]
        return fmt(r, signed=True)+" ["+fmt(r,"low",True)+", "+fmt(r,"high",True)+"]"

    def triplet(sc, metric, arm, num_only=False):
        rr = [raw[sc,metric,arm,s] for s in SEEDS]
        return "、".join(r["numerator"] if num_only else r["numerator"]+"/"+r["denominator"] for r in rr)

    def interpretation(sc, metric, ct):
        r = effect[sc,metric,ct]
        direction = 1 if r["direction"] == "higher" else -1
        pair = sorted(direction*float(r[x]) for x in ("low","high"))
        if pair[0] > 1e-12:
            return 1
        if pair[1] < -1e-12:
            return -1
        return 0

    def delta(sc, metric, ct):
        return float(effect[sc,metric,ct]["mean"])

    def brief(sc,metric,ct):
        r = effect[sc,metric,ct]
        up = int(r["up"])
        dn = int(r["down"])
        return ci(sc,metric,ct)+f"（{up} 升、{dn} 降、{3-up-dn} 平）"

    def lead(path):
        if not path.is_file():
            return ""
        for row in path.read_text(encoding="utf-8-sig").splitlines():
            if row.strip().startswith("**"):
                return row.strip()
        return ""

    lines = []
    def add(text):
        lines.extend((text.strip(),""))
    def table(names, data):
        def row(x):
            if len(x)!=len(names):
                raise ValueError("Header/column count")
            return "| "+" | ".join(map(str,x))+" |"
        lines.append(row(names))
        lines.append(row(["---"]+["---:"]*(len(names)-1)))
        lines.extend(row(x) for x in data)
        lines.append("")
    def leader(sc,metric):
        eligible = [(arm,float(avg[sc,metric,arm]["mean"])) for arm in ARMS]
        fn = min if avg[sc,metric,"B"]["direction"] == "lower" else max
        target = fn(val for _,val in eligible)
        best = [a for a,v in eligible if abs(v-target) < 1e-12]
        return "、".join(best)+"（"+rate(sc,metric,best[0])+"）"

    # Report the two assigned FROC points together and retain both secondary points.
    focus = ("froc_0.5","froc_1")
    focus_values = [delta(sc,"weak_recall","F-B") for sc in focus]
    focus_evidence = [interpretation(sc,"weak_recall","F-B") for sc in focus]
    strict = delta("panel","strict_joint","F-B")
    split = delta("panel","wide_local_split","F-B")
    panel_fp = delta("panel_blank","blank_fp","F-B")
    detected = delta(DEV,"weak_recall","F-B")
    if min(focus_values)>1e-12:
        trend = "在两个重点误报水平下，F 的弱孔平均召回率都高于 B。"
    elif max(focus_values)<-1e-12:
        trend = "在两个重点误报水平下，F 的弱孔平均召回率都低于 B。"
    elif max(focus_values)<=1e-12:
        trend = "在两个重点误报水平下，F 都没有比 B 多检出弱孔。"
    else:
        trend = "F 相对 B 的弱孔平均收益随误报水平变化，两个重点工作点未同时改善。"
    supported = sum(x==1 for x in focus_evidence)
    adverse = sum(x==-1 for x in focus_evidence)
    if supported==0 and adverse==0:
        trend += "两个配对区间都包含零。"
    elif supported==2:
        trend += "两个配对区间的下限都高于零。"
    elif adverse==2:
        trend += "两个配对区间的上限都低于零。"
    else:
        trend += f"其中 {supported} 个工作点的区间支持改善，{adverse} 个支持下降，其余区间包含零。"
    cost = []
    if split > 1e-12: cost.append("宽单孔误拆率上升")
    if strict < -1e-12: cost.append("严格联合成功率下降")
    if panel_fp > 1e-12: cost.append("面板空白误报增加")
    if cost:
        cost_text = "冻结阈值下，相对 B 还观察到"+"、".join(cost)+"。"
    else:
        cost_text = "冻结阈值下，F 的宽单孔误拆和面板空白误报均值未超过 B，严格联合成功率均值未降低。"

    if (out/"SYNTHETIC_TEST_F_EQUALS_E1.txt").exists():
        add("**仅用于统计程序回归测试。F 以已有 E1 替代，以下数据不得作为 F 实验结果。**")
    add("# Pore_RT｜物理投影与多尺度局部对比度增强的双因素消融")
    add("**以每张完整开发图 0.5 和 1.0 个误报为重点。"+trend+"** "+cost_text+"以下均为模拟开发结果。所有主评价均使用第 60 轮模型。")
    add("## 一、研究判断")
    add("**1. 综合表现。** 本轮未预设综合加权分数。四组中，总体召回率最高为"+leader(DEV,"recall")+
        "，弱孔召回率最高为"+leader(DEV,"weak_recall")+"，F1 最高为"+leader(DEV,"f1")+
        "，严格联合成功率最高为"+leader("panel","strict_joint")+"，面板空白误报最低为"+
        leader("panel_blank","blank_fp")+"。不能用单项排名宣布综合胜出。")
    r = effect[DEV,"weak_recall","F-B"]
    if int(r["up"])==3 and interpretation(DEV,"weak_recall","F-B")==1:
        stable = "冻结阈值下的弱孔收益在三个种子上方向一致，配对区间也支持本批模拟背景上的改善。"
    elif int(r["up"])==3:
        stable = "三个种子的弱孔均有增加，但按背景计算的区间仍包含零。"
    else:
        stable = "三个种子未能一致提高冻结阈值下的弱孔召回率。"
    add("**2. F 对 B。** "+stable+"按 42、142、242 的顺序，B 命中 "+triplet(DEV,"weak_recall","B")+
        "，F 命中 "+triplet(DEV,"weak_recall","F")+"。总体召回变化 "+brief(DEV,"recall","F-B")+
        "，弱孔召回变化 "+brief(DEV,"weak_recall","F-B")+"。率的差均为百分点，方括号内为 95% 置信区间。")
    for i, ref, description in ((3,"E1","在 MLCE 检测器上将普通移植换成物理投影"),
                                (4,"C","在物理投影数据上增加 MLCE")):
        ct = "F-"+ref
        direction = {1:"区间支持弱孔召回改善。",0:"弱孔召回的区间包含零，额外收益仍不确定。",
                     -1:"区间支持弱孔召回下降。"}[interpretation(DEV,"weak_recall",ct)]
        add(f"**{i}. F 对 {ref}。** "+description+"，总体召回变化 "+ci(DEV,"recall",ct)+
            "，弱孔召回变化 "+brief(DEV,"weak_recall",ct)+"，F1 变化 "+ci(DEV,"f1",ct)+"。"+direction)
    def interaction_text(sc, m):
        val = interpretation(sc,m,"Interaction")
        return {1:"区间支持有利交互", -1:"区间支持不利交互", 0:"区间含零"}[val]
    add("**5. 交互作用。** 冻结弱孔召回的交互项为 "+ci(DEV,"weak_recall","Interaction")+"，"+
        interaction_text(DEV,"weak_recall")+"。严格联合成功率交互项为 "+ci("panel","strict_joint","Interaction")+
        "，"+interaction_text("panel","strict_joint")+"。0.5 和 1.0 框/图时，弱孔交互项依次为 "+
        "、".join(ci(x,"weak_recall","Interaction") for x in focus)+"。F 单独超过 B 不能证明两项改动互相增强。")
    add("**6. 宽单孔与双孔。** 宽单孔误拆率变化分别为 F − E1 "+ci("panel","wide_local_split","F-E1")+
        "、F − C "+ci("panel","wide_local_split","F-C")+"。相对 B，双孔完整定位变化 "+
        ci("panel","pair_two","F-B")+"，严格联合成功变化 "+ci("panel","strict_joint","F-B")+
        "，面板空白误报变化 "+ci("panel_blank","blank_fp","F-B")+" 框/张。面板沿用开发阈值，不在面板上重新对齐误报。")
    add("**7. 等误报弱孔检出。** 每张完整开发图 0.5、1.0 框时，F 相对 B 分别变化 "+
        "、".join(brief(x,"weak_recall","F-B") for x in focus)+"。"+trend)
    best_cell = max(((sc,delta(sc,"strict_joint","F-B")) for sc,m,ct in effect
                     if "x" in sc and m=="strict_joint" and ct=="F-B"), key=lambda x:x[1])[0]
    strat = lead(comp/"pore_strata_zh.md")
    strat = strat.replace("**冻结阈值下的分层差异。** ","")
    add("**8. 尺寸、局部 CNR 与成像条件。** "+strat+" 九格中，F 相对 B 的严格联合成功率变化最大值位于 "+
        best_cell.replace("x"," 倍孔径、σ = ")+" 像素，变化 "+ci(best_cell,"strict_joint","F-B")+
        "。分层结果只用于定位差异来源，详见[逐孔分层复核](pore_strata_zh.md)。")
    positive = min(focus_values)>1e-12 and detected>1e-12
    if positive and not cost:
        recommendation = "先将 B、F 的第 60 轮模型及开发阈值固定，在未参与选择的新模拟背景上复核弱孔与严格联合成功率。"
        ready = "值得开展新模拟背景确认，进入确认前保持训练与阈值不变。"
    elif cost and positive:
        recommendation = ("优先复核 F 新增双孔定位对应的宽单孔误拆，检查第二个候选的来源，再决定是否保留组合。" if split>0 or strict<0
                          else "优先对照 B 与 F 在相同背景上的新增误报，核查弱孔收益与背景误报的关系。")
        ready = "暂缓独立确认，先厘清已经观察到的代价。"
    else:
        recommendation = "保留 B，先在已保存的 104 个弱孔记录中区分 F 失去候选和已有候选分数不足的病例，优先处理占比更高的一类。"
        ready = "现有结果不足以把 F 定为待确认方案，保留全新模拟背景。"
    add("**9. 是否扩大到 N60。** 当前四组只使用 N15，无法估计背景数与组合的交互，暂不优先扩大训练背景。")
    add("**10. 是否进入新背景确认。** "+ready+" "+recommendation+" 以上为研究建议，本轮未使用新的最终独立测试集。")

    add("## 二、训练与评价口径")
    table(["训练增补","D-FINE-N 原版","D-FINE-N + MLCE"], [
          ["普通移植","B，复用","E1，复用"],["物理投影","C，复用","F，本轮训练"]])
    add("N15 的 15 个训练背景固定。每轮 1,440 个视图中含孔 1,200 个、空白 240 个。灰度输入 384×384，每批 8 个视图，训练 60 轮共 10,800 次更新。F 复用 C 的图像和 E1 的步长 4 增强模块，α 初值为 0.1。")
    add("同一真孔与候选的中心距离不超过一个等效半径。每个候选至多使用一次，先最大化匹配数量，再最小化归一化距离。开发集 240 张图共含 420 个真孔，104 个已标记弱孔中有 21 个孤立弱孔、83 个多孔场景弱孔。未知强弱的真孔计入总体召回，不进入弱孔分母。")
    add("每个模型在相同的 20 张开发空白图上选取不超过 20 框的最大可达误报数，然后冻结阈值。九格共 1,080 组真双孔与配对宽单孔，40 张面板空白只计一次。每组真双孔完整定位要求两个候选分别命中两孔。宽单孔 3r 邻域至少两框即误拆，只有一框且命中宽孔中心容许区才算正确单检。联合成功要求双孔完整定位且对应宽单孔未同时命中两个虚拟孔位。严格联合成功要求双孔完整定位且宽单孔 3r 邻域少于两框，r 为真双孔中单个孔的半径。")
    add("下表各格依次列出冻结阈值、开发空白误报数/20、面板空白误报数/40。")
    table(["模型", *[f"S{s}" for s in SEEDS]], [[a,*[
        f"{float(op[a,s]['threshold']):.6f} · {op[a,s]['actual_blank_fp']}/20 · "+
        raw["panel_blank","blank_fp",a,s]["numerator"]+"/40" for s in SEEDS]] for a in ARMS])
    add("## 三、冻结工作点")
    add("各格为三种子均值 ± 样本标准差。除框/张、孔/张外，率均用百分数。计数 MAE 为每张图预测框数与真孔数之差的绝对值再取平均。")
    table(["指标", *ARMS], [[label,*[mean_sd(sc,m,a) for a in ARMS]] for sc,m,label in MAIN])
    add("### 原始分子与分母")
    add("每格依次列出种子 42、142、242。F1 的分子为 2 倍真阳性数，分母为预测框数加真孔数。同一批孔和背景被三个种子重复评价，不合并分母。")
    table(["指标",*ARMS], [[label,*[triplet(sc,m,a) for a in ARMS]] for sc,m,label in MAIN])
    add("### 配对对比和交互作用")
    add("交互项直接计算 (F − E1) − (C − B)。值为正表示 MLCE 条件下的物理投影效应在数值上更大。召回、精确率、F1 和联合成功率升高有利，误报、误拆、虚拟双命中和 MAE 降低有利。以下差和区间保留原符号，率的差用百分点。")
    for jj in ((0,1,2),(3,4,5)):
        table(["指标",*[CT_NAMES[j] for j in jj]], [[label,*[ci(sc,m,CTS[j]) for j in jj]] for sc,m,label in MAIN])
    add("## 四、完整开发图等误报 FROC")
    add("按全部 240 张开发图的误报总数计算。每个模型在每个预算下保留满足上限的最多候选，不拆分同分候选。阈值只用于开发集曲线，不用于面板。下表按种子顺序列出每档实际误报框总数，目标为 60、120、240、480。")
    table(["预算（框/张）", *ARMS],[[sc[5:],*[
        "、".join(ramp[a,s,float(sc[5:])]["fp"] for s in SEEDS) for a in ARMS]] for sc in FROC])
    select = [(sc,m,label) for sc in FROC for _,m,label in MAIN[:4]]
    table(["预算和指标", *ARMS,"F − B [95% CI]","交互 [95% CI]"],
          [[sc[5:]+" "+label,*[mean_sd(sc,m,a) for a in ARMS],ci(sc,m,"F-B"),ci(sc,m,"Interaction")]
            for sc,m,label in select])
    add("### 逐种子弱孔检出数")
    add("每个种子的分母均为 104。新增和丢失按同一图像和同一孔 ID 计算。")
    pores = table_read(comp/"pore420_four_arms.csv")
    pairs = []
    for sc in FROC:
        for seed in SEEDS:
            cohort = [r for r in pores if int(r["seed"])==seed and r["weak"]=="1"]
            flags = {a:[int(r[a+"_froc"+sc[5:]+"_hit"]) for r in cohort] for a in ARMS}
            hits = [sum(flags[a]) for a in ARMS]
            if len(cohort)!=104 or hits!=[int(raw[sc,"weak_recall",a,seed]["numerator"]) for a in ARMS]:
                raise ValueError("Per-pore FROC vs. grouped weak counts disagree")
            gained = sum(y>x for x,y in zip(flags["B"],flags["F"]))
            lost = sum(y<x for x,y in zip(flags["B"],flags["F"]))
            pairs.append([sc[5:],seed,*hits,gained,lost,f"{gained-lost:+d}"])
    table(["预算","种子",*ARMS,"F 对 B 新增","丢失","净差"],pairs)
    add("![四组完整开发图 FROC](development_froc.svg)")
    add("### 等误报下的四项单因素差值")
    table(["预算和指标", *CT_NAMES[:4]], [[sc[5:]+" "+label,*[ci(sc,m,k) for k in CTS[:4]]] for sc,m,label in select])
    add("## 五、双孔间距 × 模糊")
    add("间距按孔径倍数计，σ 按原图像素计。每格 120 个锚点。25 组灰度线索场景取自 1.10 倍孔径、σ 为 0.6 的格子。29 组同像素场景取自 0.55 倍孔径、σ 为 1.6 的格子。子集已计入九格。")
    cells = [f"{x:.2f}x{y:.1f}" for x in (.55,.85,1.1) for y in (.6,1,1.6)] + ["clue25","identical29"]
    for m,title in (("pair_two","双孔完整定位率"),("wide_local_split","宽单孔邻域误拆率"),
                    ("strict_joint","严格联合成功率")):
        add("### "+title)
        table(["间距 × σ",*ARMS,"F − B [95% CI]","交互 [95% CI]"],[
            [{"clue25":"有线索 / 25","identical29":"同像素 / 29"}.get(sc,sc.replace("x"," × ")),
              *[mean_sd(sc,m,a) for a in ARMS],ci(sc,m,"F-B"),ci(sc,m,"Interaction")] for sc in cells])
    add("## 六、特征、运行开销及统计口径")
    add(lead(comp/"feature_efficiency_zh.md")+" 详见[特征响应、代表性图例和运行开销](feature_efficiency_zh.md)。辅助特征用于解释机制，检出与误报均由原检测头计算。")
    add("配对 Bootstrap 分别抽取 20 个开发背景与 40 个面板背景，各重复 20,000 次。每次对所有模型和三个种子同时使用同一批背景，保留背景内全部锚点和九格条件。先在每个种子内按重采样后的分子和分母重算指标，再对三个种子的配对差或交互项取平均，取 2.5% 和 97.5% 分位数。冻结评价不改变阈值。FROC 在每次背景重采样中重新匹配误报预算。分母为零的重采样不进入该指标区间，实际有效次数见表。区间描述当前三个模型种子下的背景不确定性，未校正多重比较。")
    add("附表的率和差以 0 至 1 的比例或相应差值存储。")
    add("[逐种子分子分母和区间](per_seed.csv) · [三种子均值和标准差](mean_sd.csv) · [逐种子配对差](paired_delta_by_seed.csv) · [配对区间](paired_cluster_ci.csv) · [交互作用](interaction_ci.csv)")
    add("[冻结阈值](operating_points.csv) · [开发逐图](dev_films_four_arms.csv) · [逐孔分层](pore_strata_zh.md) · [104 个弱孔](weak104_four_arms.csv) · [新增与丢失](paired_transitions.csv) · [FROC 阈值与计数](froc_operating_points.csv) · [曲线明细](development_froc_curve.csv)")
    add("[逐场景配对](per_scene_four_arms.csv) · [共享空白](blank_fp_four_arms.csv) · [25 组线索](clue25_detail.csv) · [29 组同像素](identical29_detail.csv)")
    add("[面板逐图计数](panel_films_four_arms.csv) · [服务器权重记录](weights_on_server.csv) · [训练数据一致性核查](../provenance/training_input_audit.json)")
    target = comp/"results_zh.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    print("Chinese report complete",target,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out.resolve())
