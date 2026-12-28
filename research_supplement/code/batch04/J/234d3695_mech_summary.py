"""Summarize frozen diagnostic readouts by seed, never treating the three passes as independent."""
from collections import defaultdict
import statistics
import csv
from pathlib import Path
from run_records import rows,write,require,SEEDS,ARMS,load


def _queries(v,s):
    data=rows(v/'query_shares.csv')
    result=[]
    for arm in ARMS:
        for role,scene,den in [('dev',None,240),('dev','blank',20),('panel','pair',1080),('panel','wide',1080),('panel','blank',40)]:
            selected=[x for x in data if x['arm']==arm and x['role']==role and (not scene or x['scene']==scene)]
            n=sum(int(x['n']) for x in selected)
            require(n==den,'mechanism support '+str((arm,role,scene,n)))
            r=dict(seed=s,arm=arm,cohort=role+'_'+(scene or 'all'),images=n)
            for k in ['fraction_s','fraction_final_top10_s']:
                for stride in ['8','16','32']:
                    r[k+stride]=sum(float(z[k+stride])*int(z['n']) for z in selected)/n
                require(abs(sum(r[k+q] for q in ['8','16','32'])-1)<1e-6,'Non-conserved query fractions')
            result.append(r)
    return result


def _features(v,s):
    data=defaultdict(dict)
    with (v/'feature_sites.csv').open(encoding='utf-8-sig',newline='') as f:
        for x in csv.DictReader(f):
            if x['cohort']=='isolated21':
                data[x['arm'],x['layer']][x['image_id']]=float(x['paired_excess'])
    result=[]
    for layer in ['s4','s8','s16','s32','pre8','pre16','pre32','post8','post16','post32']:
        b=data.get(('N60B',layer),{})
        j=data['J',layer]
        require(len(j)==21 and (not b if layer in ('pre8','post8') else b.keys()==j.keys()),'Unpaired mechanism feature sites')
        result.append(dict(seed=s,layer=layer,n_sites=21,B_median=statistics.median(b.values()) if b else '',
            J_median=statistics.median(j.values()),median_site_delta=statistics.median(j[i]-b[i] for i in b) if b else '',
            J_higher=sum(j[i]>b[i] for i in b) if b else ''))
    return result


def _local(v,s):
    local=rows(v/'local_queries_J.csv')
    g=[r for r in local if r['cohort']=='isolated21']
    require(len(g)==21,'local trace support')
    def p3(r):return r.get('local_source_stride')=='8'
    return dict(seed=s,total=21,available=sum(int(r['local_queries'])>0 for r in g),
                p3=sum(map(p3,g)),p3_blank=sum(r.get('blank_local_source_stride')=='8' for r in g),
                gain=sum(r['outcome']=='gain' for r in g),
                gain_p3=sum(r['outcome']=='gain' and p3(r) for r in g),
                loss=sum(r['outcome']=='loss' for r in g))


def _characteristics(changes,s):
    for name,select in [('all',lambda r:True),('weak',lambda r:r['weak']=='1'),
            ('isolated_weak',lambda r:r['isolated']=='1'),
            ('multiple_weak',lambda r:r['weak']=='1' and r['isolated']=='0')]+[
              (key+'='+x,lambda r,x=x,key=key:r[key]==x)
              for key in ['diameter_px','cnr_bin','blur_sigma_px','spacing_stratum','scene'] for x in sorted({r[key] for r in changes})]:
        subset=[r for r in changes if select(r)]
        b=sum(int(x['N60B_hit']) for x in subset)
        gain=sum(x['outcome']=='gain' for x in subset)
        loss=sum(x['outcome']=='loss' for x in subset)
        yield dict(seed=s,stratum=name,n=len(subset),B_hits=b,B_misses=len(subset)-b,J_hits=b+gain-loss,
                    gained=gain,lost=loss,net=gain-loss,recovered_fraction=gain/(len(subset)-b) if len(subset)>b else '',
                    lost_fraction=loss/b if b else '',net_per_site=(gain-loss)/len(subset) if subset else '')


def aggregate(out):
    out=Path(out)
    target=out/'Comparison'
    target.mkdir(exist_ok=True,parents=True)
    queries=[];features=[];local=[];texture=[];profile=[];grad=[]
    pore=defaultdict(dict)
    for s in SEEDS:
        v=out/'Visual'/f'S{s}'
        require(load(v/'done.json')['status']=='complete','Missing mechanism readout')
        queries+=_queries(v,s)
        features+=_features(v,s)
        local.append(_local(v,s))
        changes=rows(v/'pore_changes.csv')
        profile.extend(_characteristics(changes,s))
        for r in changes:pore[r['image_id'],r['instance_id']][s]=r
        log=rows(out/'J'/f'S{s}'/'J/loss.csv')
        n=sum(int(r['batches']) for r in log)
        require(n==10800,'incomplete training history')
        grad.append(dict(seed=s,updates=n,nonzero=sum(int(r['P3_nonzero_steps']) for r in log),
            mean_L2=sum(float(r['P3_grad_mean'])*int(r['batches']) for r in log)/n,
            max_L2=max(float(r['P3_grad_max']) for r in log)))
        for role in ('dev','panel'):
            g=[r for r in rows(v/'background_texture.csv') if r['role']==role]
            for q in range(1,5):
                group=[r for r in g if int(r['texture_quartile'])==q]
                n=sum(int(r['n_images']) for r in group)
                require(n==(60 if role=='dev' else 10),'wrong texture strata')
                delta=[int(r['delta_fp']) for r in group]
                texture.append(dict(seed=s,cohort=role,quartile=q,n_images=n,n_backgrounds=len(group),
                    B_fp=sum(int(r['fp_B']) for r in group),J_fp=sum(int(r['fp_J']) for r in group),
                    positive_delta=sum(max(0,k) for k in delta),delta_per_image=sum(delta)/n))
    stable=[]
    require(len(pore)==420,'Mismatched pore support')
    for (iid,k),obs in sorted(pore.items()):
        require(set(obs)==set(SEEDS),'Missing pore key')
        ref=obs[SEEDS[0]]
        stable.append(dict(image_id=iid,instance_id=k,group_id=ref['group_id'],weak=ref['weak'],isolated=ref['isolated'],
            **{f'S{s}':r['outcome'] for s,r in obs.items()},
            **{event:sum(r['outcome']==event for r in obs.values()) for event in ('gain','loss')}))
    for name,records in [('query',queries),('paired_features',features),('local',local),('texture',texture),
                         ('strata',profile),('grad',grad),('identity',stable)]:
        write(target/f'mechanism_{name}.csv',records)
    md=['# P3 特征传递与检出变化','','## 梯度和候选来源','',
        '梯度取自 encoder.input_proj.0.conv.weight 在裁剪前的二范数。查询占比以全部 240 张开发图为分母，每张取编码器选择的 300 个查询。另列解码后得分前十的查询来源。','',
        '|种子|P3 梯度非零步数|平均梯度范数|B 来自 P4|J 来自 P3|J 来自 P4|J 前十来自 P3|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for g in grad:
        s=g['seed']
        b,j=[x for x in queries if x['seed']==s and x['cohort']=='dev_all']
        md.append(f"|{s}|{g['nonzero']}/{g['updates']}|{g['mean_L2']:.4g}|{b['fraction_s16']:.2%}|{j['fraction_s8']:.2%}|{j['fraction_s16']:.2%}|{j['fraction_final_top10_s8']:.2%}|")
    md+=['','## 同一批 21 个孤立弱孔','',
        '两模型逐层响应均以配对空白图的通道空间方差归一化。在孔区和邻域环带分别计算含孔与空白的特征向量差的归一化均方根，再取孔区减环带。下表为同一孔 J 减 B 的差值中位数。','',
        '|种子|骨干 s4|骨干 s8|骨干 s16|骨干 s32|融合前 s16|融合后 s16|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for s in SEEDS:
        by={r['layer']:r for r in features if r['seed']==s}
        md.append('|'+str(s)+'|'+'|'.join(format(by[t]['median_site_delta'],'.4g') for t in ('s4','s8','s16','s32','pre16','post16'))+'|')
    md+=['','同位空白、双孔和宽孔的特征明细见各 Visual/S*/feature_sites.csv。新增 P3 融合路径缺少 B 的同层输出，该位置仅列 J 的绝对归一化响应。','']
    for r in local:
        md.append(f"- S{r['seed']} 新增 {r['gain']} 孔、丢失 {r['loss']} 孔。J 的 21 个孔中，{r['available']} 个孔在 1r 内有候选，其中 {r['p3']} 个的最高分查询来自 P3，新增孔中有 {r['gain_p3']} 个属于此情形。配对空白同坐标的最高分查询来自 P3 的有 {r['p3_blank']} 个。")
    md+=['','候选来源与正式命中分开报告。特征在编码器内已融合，查询来源不能独自解释因果。','',
        '## 检出增减与背景纹理','']
    for key,title in [('all','全部'),('weak','弱孔'),('isolated_weak','孤立弱孔'),('multiple_weak','多孔图弱孔')]:
        rec=[r for r in profile if r['stratum']==key]
        md.append('- '+title+f"（每个种子 {rec[0]['n']} 个）按 42、142、242 的顺序，新增/丢失分别为 "+'、'.join(f"{r['gained']}/{r['lost']}" for r in rec)+'。')
    md+=['',f"420 个孔中，三个种子都新增的有 {sum(r['gain']==3 for r in stable)} 个，都丢失的有 {sum(r['loss']==3 for r in stable)} 个。尺寸、局部 CNR、间距、场景及模糊分层见 mechanism_strata.csv，找回率和丢失率各以 B 漏检孔和已检孔为分母。"]
    for role,title in [('dev','开发集全图'),('panel','面板空白图')]:
        values=[statistics.mean(x['delta_per_image'] for x in texture if x['cohort']==role and x['quartile']==q) for q in range(1,5)]
        md+=['',title+'按对应空白图的邻接灰度差均方根从低到高分为四组，各组每图净误报差的三种子均值分别为 '+'、'.join(f'{x:+.3f}' for x in values)+'。']
    md+=['','同一批图像在三个种子间重复使用，以上为描述性结果。误报纹理分层不用于选阈值或认定因果。热力图按新增、丢失、均成功、均失败分别选例，空组不制图。详见各 Visual/S*/mechanism_zh.md 与 representative_cases.csv。']
    (target/'mechanism_zh.md').write_text('\n'.join(md)+'\n',encoding='utf8')
