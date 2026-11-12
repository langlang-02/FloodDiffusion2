"""Export readable physical and executed-semantic comparison figures."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_branch(path,title):
    data=json.loads(path.read_text());assert data['complete']
    lookup={(r['epoch'],r['mode']):r for r in data['summary']};epochs=sorted({key[0] for key in lookup})
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    settings=[('fell','Fall rate (%)',100),('survival_s','Survival time (s)',1),('recovery_fraction','Return to unforced trajectory (%)',100),('tmr/top1','Executed TMR Top-1 (%)',100),('omg/top1','Executed OMG Top-1 (%)',100),('mean_root_speed_m_s','Executed root speed (m/s)',1)]
    modes=[('open_clean','Open / no kick','#2c7bb6','--'),('open_push','Open / 100 N','#2c7bb6','-'),('closed_clean','Feedback / no kick','#d7191c','--'),('closed_push','Feedback / 100 N','#d7191c','-')]
    for ax,(metric,label,scale) in zip(axes.flat,settings):
        for mode,name,color,style in modes:
            values=[lookup[e,mode]['metrics'].get(metric) for e in epochs]
            if any(v is None or v['mean'] is None for v in values):continue
            y=np.array([v['mean'] for v in values])*scale
            lo=np.array([v['ci95'][0] for v in values])*scale;hi=np.array([v['ci95'][1] for v in values])*scale
            ax.errorbar(epochs,y,yerr=[np.maximum(y-lo,0),np.maximum(hi-y,0)],label=name,color=color,linestyle=style,marker='o',capsize=3,alpha=.9)
        ax.set_ylabel(label);ax.set_xlabel('Additional training epoch (0 = branch initializer)');ax.set_xticks(epochs);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle(title+'\n64 prompts × 3 seeds; 32 s; 100 N for 0.1 s; 95% prompt-cluster bootstrap CI',fontsize=13)
    fig.savefig(path.parent/'comparison.png',dpi=180);fig.savefig(path.parent/'comparison.pdf');plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--parent',required=True);a=p.parse_args();root=Path(a.parent)
    plot_branch(root/'summary.json','Self-rollout (no extra Gaussian history noise); initializer: FD2 epoch100 EMA')
    plot_branch(root/'noise/summary.json','Gaussian history noise only (std0.1); initializer: FD2 epoch386 raw weights')

if __name__=='__main__':main()
