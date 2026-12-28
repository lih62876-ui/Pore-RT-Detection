"""Controlled projection experiment on a procedural, synthetic weld-like background."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks

from projection import Pore, render


def synthetic_background(seed, n=73):
    rng=np.random.default_rng(seed)
    yy,xx=np.mgrid[:n,:n]
    structure=gaussian_filter(rng.normal(size=(n,n)),2.2)
    noise=.014*rng.normal(size=(n,n))+.02*structure
    return np.clip(.49+.032*np.exp(-((yy-n/2)/17)**2)+.006*np.sin(.14*xx)+noise,0,1),.014


def add_scene(background, pores, target, psf, noise_sigma):
    result=render(background,pores,mode="relative",target_cnr=target,sigma_px=psf,polarity=1,
                  reference_chord_px=6.,bg_sigma=noise_sigma,noise_scale=0.,supersample=5,seed=118)
    return result


def save_image(ax, img, *, vmin=.455, vmax=.57):
    ax.imshow(img,cmap="gray",vmin=vmin,vmax=vmax,interpolation="nearest")
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)


def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)


def run(out,seed):
    if out.exists():
        raise ValueError("Choose a new output directory")
    out.mkdir(parents=True)
    background, noise_sigma=synthetic_background(seed)
    center=36.
    weak_rows=[]; pair_rows=[]; arrays={"background":background}
    fig,axes=plt.subplots(2,4,figsize=(9.3,4.25),height_ratios=[2,1],layout="constrained")
    for j,target in enumerate([0.,.8,1.7,3.2]):
        p=[Pore(center,center,0.,3.,3.,3.)]
        result=add_scene(background,p,target,.95,noise_sigma)
        img=np.asarray(result["image"]);delta=np.asarray(result["expected_delta"])
        save_image(axes[0,j],img[14:59,14:59])
        axes[0,j].set_title("Zero signal" if target==0 else f"Input CNR {target:g}")
        axes[1,j].plot(np.arange(-12,13),delta[36,24:49]/noise_sigma,color="#087c77",lw=2)
        axes[1,j].set(xlim=(-12,12),ylim=(-.1,3.6),xlabel="Offset (px)")
        if j==0:axes[1,j].set_ylabel("Signal / sigma")
        else:axes[1,j].tick_params(labelleft=False)
        arrays[f"single_{j}"]=img;arrays[f"single_delta_{j}"]=delta
        weak_rows.append(dict(input_reference_cnr=target,expected_peak_over_sigma=delta.max()/noise_sigma,
                              radius_px=3,psf_sigma_px=.95))
    fig.suptitle("One pore at fixed size and blur  |  synthetic background",fontweight="bold")
    fig.savefig(out/"weak_series.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(2,4,figsize=(9.3,4.25),height_ratios=[2,1],layout="constrained")
    for j,ratio in enumerate([.55,.85,1.1,1.55]):
        # Distinct bodies in depth; projected centre distance = ratio * diameter.
        gap=6*ratio
        p=[Pore(center-gap/2,center,-4.,3.,3.,3.),Pore(center+gap/2,center,4.,3.,3.,3.)]
        result=add_scene(background,p,2.8,1.30,noise_sigma)
        img=np.asarray(result["image"]);delta=np.asarray(result["expected_delta"]);prof=delta[36]/noise_sigma
        peaks,_=find_peaks(prof,prominence=.01*max(prof))
        dip=1-prof[36]/max(prof) if len(peaks)>=2 else np.nan
        save_image(axes[0,j],img[14:59,14:59])
        axes[0,j].set_title(f"Spacing / D = {ratio:g}")
        axes[1,j].plot(np.arange(-12,13),prof[24:49],color="#087c77",lw=2)
        axes[1,j].axvline(-gap/2,ls=":",c="#ad6037",lw=.8);axes[1,j].axvline(gap/2,ls=":",c="#ad6037",lw=.8)
        axes[1,j].set(xlim=(-12,12),ylim=(-.1,3.8),xlabel="Offset (px)")
        if j==0:axes[1,j].set_ylabel("Signal / sigma")
        else:axes[1,j].tick_params(labelleft=False)
        arrays[f"pair_{j}"]=img;arrays[f"pair_delta_{j}"]=delta
        pair_rows.append(dict(spacing_over_diameter=ratio,spacing_px=gap,psf_sigma_px=1.3,physical_pores=2,
                              profile_peaks=len(peaks),fractional_valley_depth=dip,expected_peak_over_sigma=max(prof)))
    fig.suptitle("Two pores at different depths  |  fixed exposure and blur",fontweight="bold")
    fig.savefig(out/"pair_series.png",dpi=160);plt.close(fig)
    groups=[
        [Pore(36.,36.,0.,3.,3.,3.)],
        [Pore(33.5,36.,-4.,3.,3.,3.),Pore(38.5,36.,4.,3.,3.,3.)],
        [Pore(x,y,8.*i,3.2,2.5,3.,ang) for i,(x,y,ang) in enumerate(
            [(30,33,28),(35,34,0),(39,37,42),(32,39,80),(36,40,12)])]]
    fig,axes=plt.subplots(3,3,figsize=(6.6,6.7),layout="constrained")
    for i,pores in enumerate(groups):
        result=add_scene(background,pores,3.2,.9,noise_sigma)
        sl=np.s_[20:53,20:53]
        axes[i,0].imshow(result["thickness_px"][sl],cmap="magma",vmin=0,vmax=12,interpolation="nearest")
        axes[i,1].imshow(np.sum(result["instance_masks"],axis=0)[sl],cmap="viridis",vmin=0,vmax=2,interpolation="nearest")
        save_image(axes[i,2],result["image"][sl])
        axes[i,0].set_ylabel(["Single","Pair","Cluster"][i])
        for ax in axes[i]:ax.set_xticks([]);ax.set_yticks([])
    for ax,title in zip(axes[0],["Ray length (0-12 px)","Mask count (0-2+)","Rendered image"]):ax.set_title(title)
    fig.suptitle("Forward model and latent instance labels  |  synthetic",fontweight="bold")
    fig.savefig(out/"projection_gallery.png",dpi=155);plt.close(fig)
    # A rigid translation in z cannot be inferred from this parallel-beam image.
    initial=groups[1]
    shifted=[Pore(p.x,p.y,p.z+18,p.a,p.b,p.c) for p in initial]
    z_error=float(np.max(np.abs(add_scene(background,initial,2.8,1.3,noise_sigma)["expected_delta"]-
                                add_scene(background,shifted,2.8,1.3,noise_sigma)["expected_delta"])))
    if z_error>1e-7 or np.max(np.abs(arrays["single_delta_0"]))>1e-7:
        raise RuntimeError("Depth invariance or zero-signal control failed")
    write_csv(out/"weak_profile.csv",weak_rows);write_csv(out/"pair_profile.csv",pair_rows)
    np.savez_compressed(out/"paired_arrays.npz",**arrays)
    (out/"provenance.json").write_text(json.dumps(dict(domain="procedural_synthetic",seed=seed,
        reference_chord_px=6.,sigma_reference=noise_sigma,common_background=True,
        z_translation_max_error=z_error,profile="noise-free centre-line signal / chosen sigma",
        peak_rule="scipy find_peaks; prominence 1 percent of maximum profile; demonstration only"),indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=71);a=p.parse_args();run(a.out,a.seed)
