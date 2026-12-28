"""Write Chinese results using only registered metrics and fixed ratios."""
from aggregate_e import SEEDS, RATIOS, PSFS
from evaluate_e import rows, read, need
from froc_e import BUDGETS

NAMES = dict(recall="总体召回", weak_recall="弱孔召回", isolated_recall="孤立弱孔召回",
    multi_weak_recall="多孔图弱孔召回", precision="精确率", f1="F1", dev_fp="全图误报/张",
    blank_fp="空白误报/张", count_mae="计数 MAE", pair_two="双孔完整定位",
    wide_local_split="宽单孔误拆", wide_correct_single="宽单孔正确单检",
    wide_two_sites="宽孔虚拟双命中", joint_success="原联合成功", strict_joint="严格联合成功",
    pair_correct="PairCorrect", exact_joint="局部恰好 2+1",
    pair_local_count="双孔局部框/图", wide_near_count="宽单孔局部框/图",
    pair_alarm_count="双孔全图框/图",wide_alarm_count="宽单孔全图框/图")
DEV = ("recall","weak_recall","isolated_recall","multi_weak_recall","precision","f1","dev_fp","count_mae")
PANEL = ("pair_correct","exact_joint","strict_joint","joint_success","pair_two","wide_local_split",
         "wide_correct_single","wide_two_sites","pair_local_count","wide_near_count","pair_alarm_count","wide_alarm_count")
ARMS=("B","C","D","E1","F","N60B","H0","H","I")
SMALL=("B","E1","N60B","I")
HCT=("H-H0","H-E1","H-B")
ICT=("I-E1","I-N60B","I-B","Interaction")
FOCUS=("pair_correct","strict_joint","wide_local_split","pair_two")
PORES=("recall","weak_recall","isolated_recall","multi_weak_recall")


def label(s):
    return s.replace("N60B","N60-B").replace("Interaction","交互")


def contrast_name(s):
    return s.replace("-"," − ").replace("N60B","N60-B").replace("Interaction","交互")


def scale(r):
    return 100 if r["units"]=="fraction" else 1


def value(r,field="mean",change=False):
    f=scale(r)
    return format(f*r[field],("+" if change else "")+(".2f" if f==100 else ".3f"))


def pair(r):
    return f'{value(r,change=True)} [{value(r,"low",True)}, {value(r,"high",True)}]'


def fmt(r):
    return value(r)+" ± "+value(r,"sd")


def verdict(r):
    if r["low"]>1e-12:
        return "区间完全在零以上"
    if r["high"]<-1e-12:
        return "区间完全在零以下"
    return "区间含零"


def signs(r):
    return f'{r["up"]} 升、{r["down"]} 降、{3-r["up"]-r["down"]} 平'


def mk_table(lines,header,content):
    def line(items):
        need(len(items)==len(header),"Report columns changed")
        return "| "+" | ".join(map(str,items))+" |"
    lines.extend([line(header),line(["---"]+["---:"]*(len(header)-1))])
    lines.extend(line(row) for row in content)
    lines.append("")


def explain_ppds(out,lines):
    lines.extend(["### 辅助训练信号","",
        "分类和排序准确率只反映训练对。按末 10 轮有效训练对计算两种准确率，梯度诊断按有效采样批次取均值。"
        "梯度比以加权辅助梯度范数除以原检测梯度范数。余弦小于零表示两个损失在相应批次对共享参数的梯度方向有冲突。",""])
    reg=read(out/"train_registry"/"summary.json")
    lines.extend([f"输入核查共 {reg['training_pairs']} 对，真正参与辅助监督 {reg['valid_unique_pairs']} 对。"
                  f"预处理后每对存在 {reg['changed_pixels_range'][0]} 至 {reg['changed_pixels_range'][1]} 个差异像素。"
                  "输入相同时不施加配对损失。详见[训练对的输入差异](../train_registry/pair_input_differences.csv)。","",
                  "H0 和 H 每轮保留原 420 个双孔视图，66 个宽单孔视图等量替换同数圆单孔视图。"
                  "H 在步长 4 增强特征上使用相同几何的 7 × 7 ROIAlign。"
                  "每个有效配对批次额外损失为 0.1 × [平均二分类损失 + 0.5 × softplus(0.5 − 双孔 logit + 宽单孔 logit)]。",""])
    records=[]
    for s in SEEDS:
        log=rows(out/"H"/f"S{s}"/"H"/"loss.csv")
        need(len(log)==60 and [int(x["epoch"]) for x in log]==list(range(1,61)), "Incomplete H trace")
        z=log[-10:]
        den=sum(int(x["valid_pairs"]) for x in z)
        samples=sum(int(x["gradient_batches"]) for x in z)
        def wt(k,by,count):
            return sum(float(x[k])*int(x[by]) for x in z)/count
        rec=[s,den,samples]
        rec += [f"{100*wt(k,'valid_pairs',den):.2f}%" for k in ("ppds_accuracy","ppds_order_accuracy")]
        rec += [f"{wt(k,'gradient_batches',samples):.5g}" for k in ("det_grad","aux_grad","grad_ratio","grad_cosine")]
        records.append(rec)
    mk_table(lines,["种子","有效对次","抽样批次","分类准确","排序正确","检测梯度","加权辅助梯度","梯度比","余弦"],records)
    lines.extend(["以上诊断不参与正式评分。正式检测只使用单张输入与原检测头。逐轮损失、梯度和训练对数见各 H 种子的 "
                  + "、".join(f"[S{s}](../H/S{s}/H/loss.csv)" for s in SEEDS)+"。",""])


def render(out,comp,res):
    raw={(r["scope"],r["metric"],r["arm"],r["seed"]):r for r in res.individual}
    estimates={(r["scope"],r["metric"],r["arm"]):r for r in res.means}
    intervals={(r["scope"],r["metric"],r["contrast"]):r for r in res.intervals}
    changes={(r["scope"],r["metric"],r["reference"],r["model"],r["seed"]):r for r in res.transitions}
    def signed(sc,meas,ct):
        return pair(intervals[sc,meas,ct])
    def counts(sc,m,a):
        return [raw[sc,m,a,s]["numerator"] for s in SEEDS]
    def fraction(sc,m,a,s):
        rec=raw[sc,m,a,s]
        return f'{rec["numerator"]}/{rec["denominator"]}'
    def triplet(sc,m,a):
        return "、".join(fraction(sc,m,a,s) for s in SEEDS)
    def narrative(sc,m,ct):
        r=intervals[sc,m,ct]
        unit=" 个百分点" if scale(r)==100 else (" 孔/张" if m=="count_mae" else " 框/张")
        return f"{NAMES[m]} {pair(r)}{unit}，{signs(r)}，{verdict(r)}。"
    def endpoint_table(lines,armset,scope,metrics):
        mk_table(lines,["指标",*[label(a) for a in armset]],
                 ([NAMES[m],*[fmt(estimates[scope,m,a]) for a in armset]] for m in metrics))
    def contrast_table(lines,cset,keys):
        mk_table(lines,["指标",*[contrast_name(a) for a in cset]],
                 ([name,*[signed(sc,m,a) for a in cset]] for sc,m,name in keys))
    bullets=[]
    hp=intervals["panel","pair_correct","H-H0"]
    hs=intervals["panel","wide_local_split","H-H0"]
    ht=intervals["panel","pair_two","H-H0"]
    hw=intervals["panel","wide_correct_single","H-H0"]
    if hp["low"]>1e-12:
        bullets.append("背景配对区间支持 H 比 H0 更常同时正确识别单双孔。")
    elif hp["high"]< -1e-12:
        bullets.append("H 的 PairCorrect 低于 H0，背景配对区间完全在零以下。")
    else:
        bullets.append("H 对 H0 的 PairCorrect 差值区间含零，尚不能确认配对辅助监督提升了检测头的联合辨别能力。")
    if hs["mean"]<0 and (ht["mean"]<0 or hw["mean"]<0):
        bullets.append("误拆均值下降，同时双孔定位或宽孔正确单检下降，需警惕报警减少带来的表面改善。")
    elif hs["mean"]<0:
        bullets.append("误拆均值下降，双孔完整定位与宽单孔正确单检均值均未下降。")
    else:
        bullets.append("宽单孔误拆均值未下降。")
    i1=[intervals[k,"weak_recall","Interaction"] for k in ("froc_0.5","froc_1")]
    if all(r["low"]>1e-12 and r["up"]==3 for r in i1):
        synergy="两个预定重点误报水平的交互项在三个种子上均为正，区间也均在零以上，支持在当前模拟开发条件下进一步复核正向交互。"
    else:
        synergy="两个预定重点误报水平尚未同时呈现三个种子同向、配对区间均高于零的正交互。仅凭 I 高于 B 不能认定背景扩增和 MLCE 具有可重复的协同收益。"
    intro=[
        "# Pore_RT｜配对单双孔监督与背景扩增实验","",
        "本轮采用模拟数据。H 与 H0 比较配对监督，I 与 N60-B 比较扩大背景后 MLCE 的增量。以下区间均为按背景配对的 95% 置信区间。","",
        "## 首要结果","",
        "**H 对 H0。** "+narrative("panel","pair_correct","H-H0")+"".join(bullets),"",
        narrative("panel","strict_joint","H-H0")+narrative("panel","wide_local_split","H-H0")+narrative("panel","pair_two","H-H0"),"",
        "**I 对 N60-B。** 按全部开发图匹配误报，每图 0.50 框时"+narrative("froc_0.5","weak_recall","I-N60B")
        +"每图 1.00 框时"+narrative("froc_1","weak_recall","I-N60B")+"在已用确认背景上沿用开发阈值，"
        +narrative("confirmation","weak_recall","I-N60B")+narrative("confirmation","blank_fp","I-N60B"),"",
        "**背景数量与 MLCE 的交互。** 每图 0.50 和 1.00 框下，弱孔召回交互差分别为 "
        +signed("froc_0.5","weak_recall","Interaction")+"、"+signed("froc_1","weak_recall","Interaction")+" 个百分点。"+synergy,""]
    lines=intro
    lines.extend(["## 设计与可比范围","",
        "B 为 N15 普通移植，供体是 15 个模拟孔。C 用物理投影。D 在 C 上等量加入 33 张配对宽单孔的 66 个视图。"
        "E1 和 F 分别在 B 与 C 上加入步长 4 的 MLCE。N60-B 沿用普通移植、扩大到 60 个训练背景。"
        "H0 和 H 都在 D 的数据上采用配对批次与 E1 主体，H 加入训练期 PPDS。I 在 N60-B 上使用 E1 主体，未加入 PPDS。","",
        "H − H0 用于评价 PPDS。H0 相对 E1 同时改变增补方式、宽单孔组成和批次组织。H0 相对 D 还改变检测器与批次组织。"
        "I − E1 衡量 MLCE 下增加背景的影响，I − N60-B 衡量 N60 下 MLCE 的影响。交互项按 (I − N60-B) − (E1 − B) 同步计算。","",
        "各模型灰度 384 输入，同一 COCO 初始化方式与 60 轮预算。每轮 1,440 个视图，含孔 1,200、空白 240。"
        "单卡每批 8 个视图，共 10,800 个更新。H0 与 H 的训练对都计入原预算。"
        "各模型在同一批 20 张开发空白图上取总误报不超过 20 的最大可达工作点，随后冻结阈值。"
        "匹配限于一个等效半径，最大化一对一匹配数后最小化中心距离。所有正式检测指标来自原检测头。","",
        "## 开发与面板冻结工作点","",
        "每格为三个种子均值 ± 样本标准差。率为百分数，误报和局部报警为框/张，计数 MAE 为孔/张。"
        "开发图共 240 张、420 个真孔。104 个已标记弱孔中孤立弱孔 21 个、多孔图弱孔 83 个。125 个强弱未知孔只进入总体分母。",""])
    endpoint_table(lines,ARMS,"development",DEV)
    lines.extend(["九格面板每格 120 组，共 1,080 组双孔与宽单孔，40 张共享空白每张只计一次。r 为真双孔中一个孔的半径。","",
      "- 双孔完整定位需要两个不同候选分别命中两个真孔。宽单孔 3r 内至少两个报警记为误拆。宽孔正确单检须 3r 内恰有一框，且该框命中宽孔的等效半径范围。",
      "- 原联合成功要求完整定位且宽单孔未在两个虚拟孔位同时命中。严格联合成功要求完整定位且配对宽单孔在 3r 内少于两框。",
      "- **PairCorrect** 要求双孔完整定位并且对应宽单孔正确单检。漏掉宽单孔不得计入。局部恰好 2+1 额外要求双孔 3r 内恰好两个报警且分别命中两孔。",""])
    endpoint_table(lines,ARMS,"panel",PANEL)
    endpoint_table(lines,ARMS,"panel_blank",("blank_fp",))
    lines.extend(["以下按 42、142、242 顺序列出原始计数。三次评价的是同一批场景。累加仅用于复核历史总组次。",""])
    mk_table(lines,["模型","弱孔 / 104","PairCorrect / 1,080","累计组次","局部恰好 2+1 / 1,080","面板空白 / 40"],
        ([label(a),triplet("development","weak_recall",a),triplet("panel","pair_correct",a),
          str(sum(counts("panel","pair_correct",a)))+"/3240",triplet("panel","exact_joint",a),triplet("panel_blank","blank_fp",a)] for a in ARMS))
    lines.extend(["历史 PairCorrect 复算与登记值一致。B 232、C 220、E1 205、F 184 组次。分母按每个种子 1,080 组进入统计。",""])
    lines.extend(["## H 与 H0 的配对辨别效果","",
        "下表为三种子配对差及 95% 区间。率用百分点，框数、MAE 保留原单位。所有差值都按前者减后者计算，误报、误拆、计数误差降低有利。",""])
    primary=[("panel",m,NAMES[m]) for m in PANEL]+[("panel_blank","blank_fp","面板空白误报/张")]+[
        ("development",m,NAMES[m]) for m in DEV]
    contrast_table(lines,HCT,primary)
    lines.extend(["### 同一孔、同一配对组的改变","",
        "新增与丢失均按同一目标 ID 比较。误拆纠正指对照发生误拆、实验模型未误拆。宽孔从误拆变为漏检也属于纠正，需结合正确单检及 PairCorrect 判断。",""])
    def trans(sc,me,base,a,s,split=False):
        x=changes[sc,me,base,a,s]
        return f'{x["lost"]} / {x["gained"]}' if split else f'{x["gained"]} / {x["lost"]}'
    rec=[]
    for a,b in (("H","H0"),("H","E1"),("H","B"),("I","E1"),("I","N60B"),("I","B")):
        for s in SEEDS:
            def row(sc,m,flip=False):
                return trans(sc,m,b,a,s,flip)
            rec.append([label(a)+" − "+label(b),s,row("development","weak_recall"),row("panel","pair_two"),
                        row("panel","wide_local_split",True),row("panel","pair_correct"),row("panel","exact_joint")])
    mk_table(lines,["比较","种子","弱孔增/失","完整双孔增/失","误拆纠正/新增","PairCorrect 增/失","2+1 增/失"],rec)
    # Relate changed split counts to true single and double detections.
    matched=rows(comp/"per_scene_all_arms.csv")
    split=[]
    for seed in SEEDS:
        old=[r for r in matched if int(r["seed"])==seed and int(r["H0_wide_local_split"]) and not int(r["H_wide_local_split"])]
        singles=sum(int(r["H_wide_correct_single"]) for r in old)
        no_box=sum(int(r["H_wide_near_count"])==0 for r in old)
        lost_double=sum(int(r["H0_pair_two"]) and not int(r["H_pair_two"]) for r in old)
        both=sum(int(r["H_pair_correct"]) for r in old)
        split.append([seed,len(old),singles,no_box,len(old)-singles-no_box,both,lost_double])
    lines.extend(["### H 纠正误拆后是否仍定位到真孔","",
                  "以 H0 误拆、H 不再误拆的配对组为分母。前三种宽孔状态互斥。后两列分别核实联合正确与原有双孔定位是否丢失。",""])
    mk_table(lines,["种子","纠正组","宽孔正确单检","宽孔邻域零框","宽孔一框未命中","PairCorrect","丢失完整双孔"],split)
    explain_ppds(out,lines)
    lines.extend(["### 间距和模糊","",
        "每格来自相同的 120 个锚点。25 组特有凹谷线索出自 1.10 倍孔径、σ = 0.6，29 组同像素对照出自 0.55 倍孔径、σ = 1.6。二者已在主表内，不另加分母。下表为 H − H0。",""])
    cells=[(f"{x:.2f}x{y:.1f}",f"{x:.2f} × {y:.1f}") for x in RATIOS for y in PSFS]+[
           ("clue25","线索 / 25"),("identical29","同像素 / 29")]
    mk_table(lines,["间距 × σ",*[NAMES[m] for m in FOCUS]],
             ([title,*[signed(sc,m,"H-H0") for m in FOCUS]] for sc,title in cells))
    eq=rows(comp/"identical29_detail.csv")
    neq=sum(1 for z in eq for a in ARMS if z[a+"_scores_equal"]!="1" or z[a+"_boxes_equal"]!="1")
    lines.extend([f"同像素对照的逐框位置或分数存在逐位差异的记录为 {neq} / {len(eq)*len(ARMS)} 组次。"
                  "分母包含同一场景在不同模型和种子上的重复评价。详见[逐组记录](identical29_detail.csv)。",""])
    lines.extend(["## 背景数量与 MLCE","",
        "冻结阈值下检查 I 相对 E1、N60-B 和原始 B 的检测结果。交互列是两种训练背景条件下 MLCE 增量的配对差。",""])
    contrast_table(lines,ICT,primary)
    lines.extend(["### 同等开发图误报下的召回","",
        "对全部 240 张开发图重新按预算取工作点。目标总误报依次为 60、120、240、480 框，实际总数见下表。"
        "若并列导致未达到预算，保留不超过上限的最大可达值。这里的工作点不用于面板或确认集。",""])
    frocs=[(f"froc_{x:g}",f"{x:.2f}") for x in BUDGETS]
    mk_table(lines,["预算",*[label(a) for a in ARMS]],
        ([name,*["、".join(map(str,counts(sc,"dev_fp",a))) for a in ARMS]] for sc,name in frocs))
    mk_table(lines,["预算与指标",*[label(a) for a in ARMS]],
        ([name+" "+NAMES[m],*[fmt(estimates[sc,m,a]) for a in ARMS]] for sc,name in frocs for m in PORES))
    for title,cset in (("H 的配对差",HCT),("I 的配对差和交互",ICT)):
        lines.extend(["#### "+title,""])
        contrast_table(lines,cset,[(sc,m,name+" "+NAMES[m]) for sc,name in frocs for m in PORES])
    lines.extend(["![配对监督实验的开发集 FROC](development_froc_ppds.svg)","",
                  "![增加训练背景的开发集 FROC](development_froc_n60.svg)","",
                  "[历史五组曲线](development_froc_historical.svg) · [曲线逐种子数据](development_froc_curve.csv) · "
                  "[工作点和实际计数](froc_operating_points.csv)","",
                  "### 已用 40 个模拟背景的回顾性确认","",
                  "沿用 20 张开发空白图确定的各模型阈值，未在确认集重新选阈值。这批 40 个背景已用于此前实验，"
                  "与本轮九格面板共享背景和空白图，结果分开列出，不合并样本量，也不作为全新独立测试。"
                  "共有 480 张图、840 个孔，弱孔 181 个，其中 34 个孤立弱孔。邻近双孔 80 组，0.55 与 0.85 倍孔径各 40 组。",""])
    reg=rows(comp/"confirmation_thresholds.csv")
    rec=[]
    for r in reg:
        s,a=int(r["seed"]),r["model"]
        def cnum(m,sc="confirmation"):
            return fraction(sc,m,a,s)
        rec.append([label(a),s,f'{float(r["confirmation_threshold"]):.9g}',r["development_blank_fp"]+"/20",
            cnum("blank_fp"),value(raw["confirmation","blank_fp",a,s],"value"),
            cnum("weak_recall"),cnum("isolated_recall"),cnum("pair_two"),
            cnum("pair_two","confirmation_pair055"),cnum("pair_two","confirmation_pair085")])
    mk_table(lines,["模型","种子","冻结阈值","开发空白误报","确认空白误报","框/空白图","弱孔","孤立弱孔","完整双孔","0.55 D","0.85 D"],rec)
    disagree=sum(int(r["n_blank_counts_different_from_panel"]) for r in reg)
    if disagree:
        lines.extend([f"注意，面板与确认两次推理在同一空白图上的报警数有 {disagree} 条模型、种子、背景记录不一致。"
                      "两批均保留各自实测值，需检查两次预测，勿将差异计作额外背景。",""])
    endpoint_table(lines,SMALL,"confirmation",[*DEV,"blank_fp","pair_two"])
    contrast_table(lines,ICT,[("confirmation",m,NAMES[m]) for m in (*DEV,"blank_fp","pair_two")]+[
        ("confirmation_pair055","pair_two","0.55 D 完整双孔"),("confirmation_pair085","pair_two","0.85 D 完整双孔")])
    lines.extend(["### 不同背景上的弱孔稳定性","",
        "先将同一背景内每个种子的命中数相减，再在种子间取均值并按正负计数。分母只含有已知弱孔的背景。按背景的方向统计与按孔数加权的主结果分别列出。",""])
    rec=[]
    for role,sc in (("开发","development"),("回顾确认","confirmation")):
        t=rows(comp/(sc+"_by_background.csv"))
        bg=sorted({r["group_id"] for r in t if int(r["n_weak"])})
        for j,k in (("I","E1"),("I","N60B"),("I","B")):
            change=[sum(int(r["weak_tp"])*(1 if r["model"]==j else -1)
                 for r in t if r["group_id"]==g and r["model"] in (j,k)) for g in bg]
            rec.append([role,label(j)+" − "+label(k),len(bg),sum(v>0 for v in change),
                        sum(v<0 for v in change),sum(v==0 for v in change)])
    mk_table(lines,["数据","比较","背景数","增加","减少","不变"],rec)
    lines.extend(["## 逐孔分层与统计说明","",
        "先完成同图一对一匹配，再按冻结真值分层。各轴之间有重叠，分层结果只用于描述差异。"
        "孔径单位为原图像素。实测局部 CNR 按历史弱孔标记及已有分组展示，未测得者保留为未知，σ 为模糊档位。",""])
    tags={"D<=4":"≤4","4<D<=8":"4 到 8（不含 4）","D>8":">8","unknown":"未知","single":"单孔",
          "weak <0.5":"弱孔 <0.5","weak >=0.5":"弱孔 ≥0.5","nonweak <1.5":"非弱孔 <1.5","nonweak >=1.5":"非弱孔 ≥1.5",
          "cluster3":"三孔","cluster5":"五孔"}
    axes={"diameter_group":"孔径","cnr_bin":"局部 CNR","spacing_stratum":"布局","blur_sigma_px":"模糊 σ"}
    for pop,name in (("weak","已标记弱孔"),("all","全部气孔")):
        lines.extend(["### "+name,""])
        rec=[]
        for r in rows(comp/"strata_index.csv"):
            if r["cohort"]!=pop:
                continue
            rec.append([axes[r["axis"]],tags.get(r["stratum"],r["stratum"]),r["n_pores"],r["n_backgrounds"],
                        *[signed(r["scope"],"pore_recall",ct) for ct in ("H-H0","I-E1","I-N60B")]])
        mk_table(lines,["分层","档位","孔数","背景数","H − H0","I − E1","I − N60-B"],rec)
    lines.extend(["### 统计口径与可复核资料","",
        "每次重复按背景成组配对抽样，共 20,000 次。开发集 20 个背景，面板与回顾确认使用相同的 40 个背景抽样序列。"
        "每个背景保留全部种子、方法和场景。每次先按种子汇总分子和分母，再计算配对差和交互项，取三种子平均。"
        "区间为重采样分布的 2.5% 与 97.5% 分位数。FROC 在每次开发集重采样内重新匹配误报预算。"
        "若某层在抽样中无分母，则跳过该次并登记有效次数。区间只描述当前三个种子下的背景不确定性，未校正多重比较。","",
        "CSV 中率按 0 至 1 存储。N60B 是模型 N60-B，Interaction 为 I − N60B − E1 + B。"
        "各个种子都在同一批场景上评价，不能将累计组次当作独立样本。","",
        "- [逐种子计数与区间](per_seed.csv) · [均值与样本标准差](mean_sd.csv) · [逐种子差值](paired_delta_by_seed.csv) · [配对差和区间](paired_cluster_ci.csv) · [交互作用](interaction_ci.csv)",
        "- [冻结阈值](operating_points.csv) · [确认集阈值核对](confirmation_thresholds.csv) · [已用背景分项](confirmation_by_background.csv) · [开发背景分项](development_by_background.csv)",
        "- [新增丢失和误拆纠正](paired_transitions.csv) · [逐孔变化](pore420_changes.csv) · [逐场景变化](panel_changes.csv) · [确认集逐孔变化](confirmation_pores_changes.csv)",
        "- [完整面板](per_scene_all_arms.csv) · [共享空白](blank_fp_all_arms.csv) · [25 组灰度线索](clue25_detail.csv) · [29 组同像素](identical29_detail.csv)",
        "- [开发逐孔](pore420_all_arms.csv) · [分层逐种子](pore_strata_by_seed.csv) · [分层差值区间](pore_strata_ci.csv) · [开发逐图](dev_films_all_arms.csv)",
        "- [特征与训练资源](features_zh.md) · [模型资源明细](efficiency_summary.csv) · [典型场景](representative_cases.csv) · [权重登记](weights_on_server.csv) · [预测登记](predictions_on_server.csv)",""])
    (comp/"results_zh.md").write_text("\n".join(lines),encoding="utf-8")
