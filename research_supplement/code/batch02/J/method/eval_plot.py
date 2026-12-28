"""Self-contained SVG graphics. Inward ticks on numbered axes, four-sided frame."""
from html import escape
import numpy as np
from evaluate_e import write_rows

INK='#162F42'
PALETTE={'N60B':('#007F77','none'),'J':('#C55310','7,3')}
MAPPED=('N60B','J')
def start(w,h,title,subtitle):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<g font-family="Arial,DejaVu Sans,sans-serif" fill="{INK}">',
            txt(40,37,title,22,bold=True),txt(40,62,subtitle,14)]

def txt(x,y,s,size=13,anchor="start",bold=False,extra=""):
    return f'<text x="{x:.3f}" y="{y:.3f}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 400}" {extra}>{escape(str(s))}</text>'

def path(d,color=INK,sw=1,dash="none"):
    return f'<path d="{d}" stroke="{color}" fill="none" stroke-width="{sw}" stroke-dasharray="{dash}" stroke-linejoin="round"/>'

def legend(svg,l,t,name,color,dash):
    svg.extend([path(f"M{l} {t} h37",color,2.7,dash),txt(l+46,t+5,name,15,bold=True)])

def axes(svg,x,y,w,h,fn,fy,xt,yt,hdr,xlabel,ylabel,dp=0):
    svg.extend([txt(x,y-18,hdr,16,bold=True),
        txt(0,0,ylabel,14,"middle",extra=f'transform="translate({x-51} {y+h/2}) rotate(-90)"'),
        txt(x+w/2,y+h+44,xlabel,14,"middle")])
    for s in xt:svg.extend([path(f"M{fn(s)} {y+h} v-6"),txt(fn(s),y+h+20,f"{s:g}",13,"middle")])
    for s in yt:svg.extend([path(f"M{x} {fy(s)} h6"),txt(x-8,fy(s)+4,f"{s:.{dp}f}",13,"end")])
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="{INK}" stroke-width="1.2"/>')

def finish(svg,dest):
    svg.append("</g></svg>")
    dest.write_text("\n".join(svg),encoding="utf8")

def plot_froc(comp,curves,seeds,arms,tag,population):
    films,gt,weak,iso=population
    label="Development" if tag=="development" else "Retrospective confirmation"
    svg=start(1190,875,"FROC   /   "+label,
        f"{films} simulated images    ·    three paired seeds    ·    thresholds retain whole score ties")
    for i,arm in enumerate(MAPPED):
        legend(svg,105+174*i,92,"N60-B" if arm=="N60B" else arm,*PALETTE[arm])
    # Plot each mean step at the average *attained* FP/image, including non-exact score ties.
    grid=np.arange(films*2+1,dtype=int)
    raw=[]
    for ip,(name,col,n) in enumerate((("All pores",0,gt),("All labelled weak pores",2,weak),
            ("Isolated weak pores",3,iso),("Weak pores in multi-pore images",4,weak-iso))):
        x=85+581*(ip%2);y=148+373*(ip//2);w=486;h=266
        lines={}
        for arm in MAPPED:
            xs=[]; hits=[]
            for seed in seeds:
                v=curves[seed,arm]
                idx=np.searchsorted(v[:,1],grid,side="right")-1
                xs.append(v[idx,1])
                hits.append(v[idx,col] if col<4 else v[idx,2]-v[idx,3])
            xx=np.mean(xs,axis=0)/films
            yy=np.mean(hits,axis=0)/n
            lines[arm]=(xx,yy*100)
            for j,g in enumerate(grid):
                row=dict(population=name,model=arm,n_gt=n,n_images=films,budget=g/films,
                         mean_actual_fp=xx[j],mean_recall=yy[j])
                for k,seed in enumerate(seeds):
                    row[f"S{seed}_fp"]=int(xs[k][j])
                    row[f"S{seed}_tp"]=int(hits[k][j])
                raw.append(row)
        vmax=min(100,max(20,10*np.ceil((max(np.max(v[1]) for v in lines.values())+1)/10)))
        fn=lambda f:x+f*w/2
        fy=lambda r:y+h-r*h/vmax
        for f in (.5,1.):svg.append(path(f"M{fn(f)} {y} v{h}","#bbcacc",1,"3,4"))
        axes(svg,x,y,w,h,fn,fy,[0,.25,.5,1,1.5,2],np.arange(0,vmax+1,10),
             f"{name}  (n = {n})","Actual false positives per image","Recall (%)")
        for arm,(xx,yy) in lines.items():
            steps=[f"M{x} {fy(yy[0]):.3f}"]
            for j in np.flatnonzero(np.diff(yy))+1:
                steps.append(f"H{fn(xx[j]):.3f} V{fy(yy[j]):.3f}")
            steps.append(f"H{fn(xx[-1]):.3f}")
            co,dash=PALETTE[arm]
            svg.append(path(" ".join(steps),co,2.0,dash))
            for f in (.5,1):
                k=int(f*films)
                svg.append(f'<circle cx="{fn(xx[k]):.3f}" cy="{fy(yy[k]):.3f}" r="3" fill="{co}"/>')
    finish(svg,comp/(tag+"_froc.svg"))
    write_rows(comp/(tag+"_froc_curve.csv"),raw)

