"""Report only attached measurements. Accuracy from the training-only head is diagnostic."""
import argparse, statistics
from pathlib import Path
import numpy as np
from run_records import NEW,ARMS,SEEDS,load,rows,write,require

def main(out):
    comp=out/'Comparison';comp.mkdir(exist_ok=True)
    def concat(name):return [x for s in SEEDS for x in rows(out/f'Visual/S{s}/{name}.csv')]
    ex=concat('representative_cases');metrics=concat('efficiency');timing=concat('timing')
    require(len(ex)==36 and len(metrics)==27 and len(timing)==540,'Incomplete visual jobs')
    write(comp/'representative_cases.csv',ex)
    write(comp/'efficiency_by_seed.csv',metrics)
    write(comp/'timing_by_background.csv',timing)
    ids=sorted({r['image_id'] for r in timing})
    require(len(ids)==20,'Different timing backgrounds')
    draws=np.random.default_rng(20261217).integers(20,size=(20000,20))
    summary=[]
    def show(a):return 'N60-B' if a=='N60B' else a
    def fmt(values):
        values=np.asarray(values)
        by_seed=values.mean(1)
        ci=np.quantile(values.mean(0)[draws].mean(1),[.025,.975])
        return dict(S42=by_seed[0],S142=by_seed[1],S242=by_seed[2],mean=by_seed.mean(),sd=by_seed.std(ddof=1),low=ci[0],high=ci[1])
    matrices={}
    for a in ARMS:
        rec={int(t['seed']):t for t in metrics if t['arm']==a}
        for k in ('params','gflops','inference_mib'):
            mat=np.array([[float(rec[s][k])]*20 for s in SEEDS])
            matrices[(a,k)]=mat
        selected={(int(x['seed']),x['image_id']):float(x['ms']) for x in timing if x['arm']==a}
        matrices[(a,'ms')]=np.asarray([[selected[s,i] for i in ids] for s in SEEDS])
    doc=['# 推理开销、训练梯度与成对特征示例','',
         '每个种子在同一张 P40 上轮换测试九组第 60 轮模型。输入为 20 张开发空白图，单图 FP32，预热 12 次，每张轮换 9 次取中位数，不含读取、预处理和后处理。模型仅载入部署权重，H 的 PPDS 训练头未参与任何推理。计算量沿用历史固定图估算。显存为单模型相对空载的最大已分配量。区间按图像背景配对重采样 20,000 次，描述当前设备和种子下的波动。','',
         '| 模型 | 部署参数 | GFLOPs | 单图毫秒，均值 ± 标准差 | 峰值显存 MiB |','|---|---:|---:|---:|---:|']
    for a in ARMS:
        stats={k:fmt(matrices[(a,k)]) for k in ('params','gflops','ms','inference_mib')}
        for k,v in stats.items():summary.append(dict(arm=a,metric=k,**v))
        doc.append(f"| {show(a)} | {int(stats['params']['mean']):,} | {stats['gflops']['mean']:.4f} | {stats['ms']['mean']:.3f} ± {stats['ms']['sd']:.3f} | {stats['inference_mib']['mean']:.2f} |")
    for a,b in [('H','H0'),('H','E1'),('H','B'),('I','E1'),('I','N60B'),('I','B'),('Interaction',None)]:
        for k in ('params','gflops','ms','inference_mib'):
            z=(matrices[a,k]-matrices[b,k] if b else matrices['I',k]-matrices['N60B',k]-matrices['E1',k]+matrices['B',k])
            summary.append(dict(arm=a+'-'+b if b else a,metric=k,**fmt(z)))
    write(comp/'efficiency_summary.csv',summary)
    doc.extend(['','## 训练资源与 PPDS 诊断','',
            '表中时间仅含正式训练批次。梯度比是加权辅助损失与检测损失对共享主干的梯度范数之比，在梯度裁剪前采集。每轮对有效配对批次的首、中、末三批记录。辅助分类正确率只反映训练子任务，不能代替正式检测指标。','',
            '| 方案 | 种子 | 分钟 | 峰值 MiB | 末轮 α | 配对分类正确率，末轮 | 梯度比中位数 | 梯度余弦均值 |','|---|---:|---:|---:|---:|---:|---:|---:|'])
    training=[]
    for a in NEW:
        for s in SEEDS:
            folder=out/a/f'S{s}'/a
            log=rows(folder/'loss.csv')
            tr=dict(arm=a,seed=s,training_minutes=sum(float(x['training_seconds']) for x in log)/60,
                    peak_train_mib=max(float(x['peak_train_mib']) for x in log),
                    alpha_last=float(log[-1]['alpha']),total_batches=sum(int(x['batches']) for x in log))
            extra='— | — | —'
            if a=='H':
                grad=rows(folder/'ppds_gradients.csv')
                require(len(grad)>=120,'Incomplete PPDS gradient diagnostics')
                tr.update(accuracy_last=float(log[-1]['ppds_accuracy']),ratio=float(np.median([float(x['grad_ratio']) for x in grad])),
                          cosine=statistics.mean(float(x['grad_cosine']) for x in grad),grad_samples=len(grad),
                          valid_pairs=sum(int(x['valid_pairs']) for x in log))
                extra=f"{tr['accuracy_last']:.2%} | {tr['ratio']:.6g} | {tr['cosine']:.4f}"
            training.append(tr)
            doc.append(f"| {a} | {s} | {tr['training_minutes']:.2f} | {tr['peak_train_mib']:.2f} | {tr['alpha_last']:.6f} | {extra} |")
    write(comp/'training_resources.csv',training)
    doc.extend(['','## 改善、退化和持平样本','',
        'H 与 H0 按 PairCorrect 选取单双孔对。I 与 E1、N60-B 按冻结开发阈值下的弱孔正式匹配选取。每个种子、对照及结果类别按场景键 SHA-256 排序取第一项，缺少的类别显示为零。','',
        '先对完整单张图像前向，再依据坐标裁出展示区域。青圈为真孔中心，红十字为冻结阈值后的候选中心。步长 4 取主干第一阶段输出，步长 16 取编码器融合后输出。热图为含孔和同背景空白特征的逐位置通道均方根差，除以各模型本层空白特征的空间标准差尺度。每行对照共享色标，深蓝到橙色表示响应由低到高。图像局部对比度拉伸只用于显示。背景残余差异和同时出现的其他孔可影响热图。','',
        '| 比较 | 种子 | 类别 | 数量 | 场景与图例 |','|---|---:|---|---:|---|'])
    names=dict(gain='改善',loss='退化',both='均成功',neither='均未成功')
    for r in ex:
        link='—'
        if r['figure']:
            require((out/r['figure']).is_file(),'Image missing')
            link=f"[{r['case']}](../{r['figure']})"
        doc.append(f"| {r['arm']} 对 {show(r['reference'])} | {r['seed']} | {names[r['label']]} | {r['n']}/{r['denominator']} | {link} |")
    doc.extend(['','[逐图计时](timing_by_background.csv) · [配对资源汇总](efficiency_summary.csv) · [训练资源](training_resources.csv) · [样本清单](representative_cases.csv)',''])
    (comp/'features_zh.md').write_text('\n'.join(doc),encoding='utf8')
    print('Feature report, resources and timing verified',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out.resolve())
