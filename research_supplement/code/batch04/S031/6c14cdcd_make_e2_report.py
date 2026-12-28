from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "training_e2_01"
means = pd.read_csv(OUT / "primary_mean_metrics_4.csv")
gate = pd.read_csv(OUT / "retention_checks_12.csv")
audit = json.loads((OUT / "training_audit.json").read_text())

lines = [
"# E2困难负候选混合抽样开发结果",
"",
"日期为2026年11月26日。12个模型训练、验证和结果核查完成。本次固定50/50混合负抽样未通过预设开发保留条件。",
"",
"## 授权、设计与比较",
"",
"用户在预检交付后明确回复“好的，进入下一步”，授权按E2 v2执行12个模型。训练未更改代码、抽样文件、模型设置或保留规则。首次完整运行成功，未重试、改比例或换种子。",
"",
"N15训练背景，B/C两臂，种子42、142、242。每臂原抽样基线及混合抽样各3模型。全部模型在同一预检冻结环境下重新拟合。沿用三个历史N15-A参数导出作为共同选择器。比较使用同一已暴露开发验证集20背景240图，共420孔、104可测弱孔、125弱状态未知孔、80对双孔和120个密集组。",
"",
"预算1误报/图、IoU0.15为主要工作点。模型分别按原规则在验证集选择阈值；测试确认数据未进入本次拟合、选阈值或保留判断。所有值为三个固定种子汇总。",
"",
"## 主工作点结果",
"",
"|方法|总体召回%|弱孔召回%|双孔均检出%|误报/图|孔群计数MAE|",
"|---|---:|---:|---:|---:|---:|",
]
for row in means.itertuples(index=False):
    label = row.arm + ("原抽样基线" if row.kind == "baseline" else "混合负抽样")
    lines.append(f"|{label}|{100*row.recall:.2f}|{100*row.weak_recall:.2f}|{100*row.double_hit_rate:.2f}|{row.fp_per_film:.4f}|{row.group_count_mae:.4f}|")
lines += ["", "## 新减同环境基线", "",
          "|方法|总体召回，百分点|弱孔召回，百分点|双孔均检出，百分点|误报/图|孔群计数MAE|",
          "|---|---:|---:|---:|---:|---:|"]
for arm in "BC":
    part = means[means.arm.eq(arm)].set_index("kind")
    delta = part.loc["improved", ["recall","weak_recall","double_hit_rate","fp_per_film","group_count_mae"]] - part.loc["baseline", ["recall","weak_recall","double_hit_rate","fp_per_film","group_count_mae"]]
    lines.append(f"|{arm}|{100*delta.recall:+.3f}|{100*delta.weak_recall:+.3f}|{100*delta.double_hit_rate:+.3f}|{delta.fp_per_film:+.5f}|{delta.group_count_mae:+.5f}|")
lines += ["", "B误报平均减少0.03056/图，未达到至少减少0.05/图的门槛。C减少0.10278/图，达到该项门槛。两臂各三个种子误报均下降，同时弱孔、双孔及总体召回均下降，计数MAE均增大。两臂的总体召回下降均超过允许的0.5个百分点。", "",
          "## 预设保留条件", "",
          "|条件|B|C|", "|---|---|---|"]
labels = {
"fp_per_film": "平均误报减少至少0.05/图",
"fp_seed_direction": "至少2/3种子误报下降",
"weak_recall": "弱孔召回均值不降低",
"double_hit_rate": "双孔均检出均值不降低",
"recall": "总体召回下降≤0.5个百分点",
"group_count_mae": "孔群计数MAE不增加"}
for key, label in labels.items():
    values = [bool(gate[gate.arm.eq(arm)&gate.metric.eq(key)].iloc[0].passed) for arm in "BC"]
    lines.append("|"+label+"|"+"|".join("通过" if v else "未通过" for v in values)+"|")
lines += ["", "**总体保留判定为未通过。** 按规格结束当前50/50小试，不启动新确认，不自动扩展到N30/N60或搜索其他比例。这个结果只适用于本次候选、选择器、抽样规则、固定种子及开发数据。尚不足以推断其他困难负采样策略的效果。", "",
          "## 完整C−B描述", "",
          "|指标|新基线C−B|混合负抽样C−B|差异的变化|",
          "|---|---:|---:|---:|"]
for key, label in [("recall","总体召回，百分点"),("weak_recall","弱孔召回，百分点"),
                   ("double_hit_rate","双孔均检出，百分点"),("fp_per_film","误报/图"),
                   ("group_count_mae","孔群计数MAE")]:
    differences = {}
    factor = 100 if key in ["recall","weak_recall","double_hit_rate"] else 1
    for kind in ["baseline", "improved"]:
        sub = means[means.kind.eq(kind)].set_index("arm")
        differences[kind] = (sub.loc["C",key]-sub.loc["B",key])*factor
    lines.append(f"|{label}|{differences['baseline']:+.5f}|{differences['improved']:+.5f}|{differences['improved']-differences['baseline']:+.5f}|")
lines += ["", "C−B的各指标变化方向不一致，且共同训练改动未满足保留条件。上述差异为开发描述，不构成物理增补优越性或独立确认结论。两轮正式模拟结论继续分别报告。",
"",
"## 工程与结果核查",
"",
"- 12次拟合均为5000行、7特征、正负各2500，无收敛警告，无达到800次迭代上限。实际迭代15—24次。",
"- 2880个图像×模型导出分数重构通过，108行工作点、25920行逐图、45360行逐孔和12960行孔群记录对账通过。",
"- 6个新原抽样基线的导出参数与历史对应模型逐值相同。该数值复现记录不能补足历史实际拟合环境的来源证明，本次配对比较仍以新拟合基线为准。",
"- 输入与预检冻结文件哈希未改变，实际拟合12次，新阈值记录36个（包含可能的null记录）。",
"",
"## 数据边界与科学解释",
"",
"本次为全模拟、已暴露验证集上的开发小试，包含验证阈值选择。没有新增独立确认数据或真实RT验证。工程保留门槛是点估计规则，本次未开展新的显著性检验。",
"",
"结果表明本次固定混合负抽样伴随误报减少和目标检出损失。当前结果不能据此定位失败机制。额外选择器评分开销保存在预检记录，各模型拟合及验证耗时保存在各自completion.json。",
"",
"## 文件入口",
"",
"- primary_mean_metrics_4.csv与primary_seed_metrics_12.csv为主要工作点均值和全部种子结果。",
"- all_metrics_108.csv保存全部模型、三个预算和三个IoU。",
"- B_paired_differences.csv、C_paired_differences.csv及C_minus_B_contrasts.csv保存配对差和全部描述性对比。",
"- retention.json、retention_checks_12.csv及training_audit.json保存判定与核查。",
"- 各模型目录保存导出模型、阈值、预测缓存、逐图/实例/组计数、拟合审计。",
"- completion.json为训练完成时的冻结记录，training_audit.json为后续无拟合复核。阶段包PACKAGE_SHA256.json覆盖训练、核查和报告。",
]
(OUT / "E2_RESULTS_ZH.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
(ROOT / "START_HERE_E2_ZH.md").write_text("""# E2小试已完成

2026年11月26日。

请先阅读training_e2_01/E2_RESULTS_ZH.md，再看primary_mean_metrics_4.csv和retention_checks_12.csv。

12个模型已实际训练并通过结果核查。当前50/50混合负抽样未通过预设保留条件，本小试结束。B/C误报下降，同时检出损失和计数误差增大。旧确认结果未进入本次开发判断。

根目录E2_STATUS_ZH.md、E2_README_ZH.md及preflight_e2内记录是训练之前的预检节点。它们保存“尚未训练”的历史状态，当前完成状态见training_e2_01/completion.json及training_audit.json。

本包包含预检时的全部输入、代码与记录，另增12模型、全部开发评价、无拟合核查及报告。首次预检交付包保留。
""",encoding="utf-8")
print((OUT / "E2_RESULTS_ZH.md").read_text())
