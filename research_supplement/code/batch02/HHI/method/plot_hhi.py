"""Render exact step FROCs over all attainable budgets in the predeclared 0–2 FP range."""
import csv
import numpy as np


def plot_froc(out, curves, seeds, arms):
    series = []
    for key, members, title in (
        ("ppds", ("B","E1","H0","H"), "PPDS and its matched control"),
        ("n60", ("B","E1","N60B","I"), "Training backgrounds × MLCE"),
        ("historical", ("B","C","D","E1","F"), "Historical N15 models"),
    ):
        _panel(out,curves,seeds,members,title,key,series)
    with (out/"development_froc_curve.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["population","model","n_gt","budget_fp_per_film",*[f"S{s}" for s in seeds],"mean_recall"])
        writer.writerows(series)


def _panel(out,curves,seeds,arms,heading,key,series):
    colors = {"B":"#37435C", "C":"#B46801", "D":"#547B21", "E1":"#0069A0", "F":"#A9396D",
              "H0":"#C15E05","H":"#00825A","I":"#00825A","N60B":"#C15E05"}
    dashes = {"B":"5,3", "C":"9,3", "D":"3,3", "E1":"7,2,2,2","F":"none","H0":"9,3","H":"none","I":"none","N60B":"9,3"}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="840" viewBox="0 0 1120 840">',
           '<rect width="1120" height="840" fill="white"/>',
           '<g font-family="Arial,DejaVu Sans,sans-serif" fill="#1e3548">',
           f'<text x="60" y="37" font-size="22" font-weight="bold">FROC  /  {heading}</text>',
           '<text x="60" y="61" font-size="14">240 simulated images  /  Three paired seeds</text>']
    for a, arm in enumerate(arms):
        x = 580 + 105*a
        label = "N60-B" if arm=="N60B" else arm
        svg += [f'<path d="M{x} 44 h40" fill="none" stroke="{colors[arm]}" stroke-dasharray="{dashes[arm]}" stroke-width="3"/>',
                f'<text x="{x+49}" y="50" font-size="15" font-weight="bold">{label}</text>']
    grid = np.unique(np.concatenate([c[:,1] for c in curves.values()] + [np.array([0,60,120,240,480])]))
    grid = grid[grid<=480]
    for panel,(title, idx, n) in enumerate([("All pores",0,420), ("All weak pores",2,104),
                ("Isolated weak pores",3,21), ("Weak pores in multi-pore scenes",4,83)]):
        left = 82 + 538*(panel%2)
        top = 122 + 374*(panel//2)
        w, h = 460, 270
        svg += [f'<text x="{left}" y="{top-17}" font-weight="bold" font-size="16">{title}   (n = {n})</text>',
                f'<text transform="translate({left-49} {top+h/2}) rotate(-90)" font-size="14" text-anchor="middle">Recall (%)</text>',
                f'<text x="{left+w/2}" y="{top+h+43}" text-anchor="middle" font-size="14">False positives per development image</text>']
        values = {}
        for arm in arms:
            stack = []
            for s in seeds:
                points = curves[s,arm]
                at = np.searchsorted(points[:,1], grid, side="right")-1
                hits = points[at,idx] if idx<4 else points[at,2]-points[at,3]
                stack.append(hits/n)
            avg = np.mean(stack, axis=0)
            values[arm] = avg
            for j, x in enumerate(grid):
                if key=="ppds" or arm not in ("B","E1"):
                    series.append([title,arm,n,x/240,*[v[j] for v in stack],avg[j]])
        ymax = min(100, max(20, 10*np.ceil(max(x.max() for x in values.values())*10)))
        for xt in [0,.25,.5,1,1.5,2]:
            x = left+xt*w/2
            if xt in (.5,1):
                svg += [f'<path d="M{x} {top} v{h}" stroke="#c1cbd1" stroke-dasharray="3,4"/>']
            svg += [f'<path d="M{x} {top+h} v-6" stroke="#142837"/>',
                    f'<text x="{x}" y="{top+h+19}" text-anchor="middle" font-size="13">{xt:g}</text>']
        for yt in np.arange(0,ymax+1,10 if ymax<=60 else 20):
            y = top+h*(1-yt/ymax)
            svg += [f'<path d="M{left} {y} h6" stroke="#142837"/>',
                    f'<text x="{left-8}" y="{y+4}" text-anchor="end" font-size="13">{yt:g}</text>']
        for arm, curve in values.items():
            path = [f"M{left} {top+h*(1-curve[0]*100/ymax):.3f}"]
            for x, y, old in zip(grid[1:],curve[1:],curve[:-1]):
                if y != old:
                    path.append(f"H{left+x*w/480:.3f} V{top+h*(1-y*100/ymax):.3f}")
            path.append(f"H{left+w}")
            svg.append(f'<path d="{" ".join(path)}" fill="none" stroke-linejoin="round" stroke="{colors[arm]}" stroke-dasharray="{dashes[arm]}" stroke-width="2.3"/>')
        svg.append(f'<rect x="{left}" y="{top}" width="{w}" height="{h}" fill="none" stroke="#142837"/>')
    svg.append('</g></svg>')
    (out/f"development_froc_{key}.svg").write_text("\n".join(svg),encoding="utf-8")
