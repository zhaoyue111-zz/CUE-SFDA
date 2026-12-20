#!/usr/bin/env python3
"""Generate publication-ready schematic and offline neighborhood ablation figures."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'analysis/hierarchical_dice_self_training/figures'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'figure.dpi':150,'savefig.dpi':300})

def save(fig,name):
    fig.savefig(OUT/f'{name}.png',bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/f'{name}.svg',bbox_inches='tight',facecolor='white')
    plt.close(fig)

def framework():
    fig,ax=plt.subplots(figsize=(13,5.8));ax.set_xlim(0,13);ax.set_ylim(0,6);ax.axis('off')
    def box(x,y,w,h,title,body,color):
        p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.03,rounding_size=0.12',linewidth=1.4,edgecolor=color,facecolor=color+'18')
        ax.add_patch(p);ax.text(x+w/2,y+h-.28,title,ha='center',va='top',weight='bold',color=color,fontsize=11)
        ax.text(x+.16,y+h-.68,body,ha='left',va='top',linespacing=1.45,fontsize=9,color='#20242a')
    def arrow(a,b,label=None):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=14,linewidth=1.5,color='#667085'))
        if label:ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.16,label,ha='center',fontsize=8,color='#475467')
    box(.25,3.45,2.5,1.85,'Image-level route','Global pairwise foreground Dice\nQcase = 0.2 CII + 0.8 CPP\nTrain101: High 59 / Low 42','#277da1')
    box(.25,.55,2.5,1.9,'Pixel-level reliability','Class-aware Local Dice\nForeground kernel 1, background 5\nImage/Prompt weights 0.2 / 0.8','#6a4c93')
    box(3.7,3.45,2.55,1.85,'Case sampler','E2 / E3: High 75%, Low 25%\nUniform within selected group\nPartner: uniform over fit81','#f9844a')
    box(3.7,.55,2.55,1.9,'Voxel supervisor','Separate foreground and background\nOtsu reliability masks\nNo cross term','#9b5de5')
    box(7.2,2.0,2.25,2.05,'P3a training','Primary case controls update\nHigh-region BCE + Dice\nInternal validation every 30 iters','#43aa8b')
    box(10.25,2.0,2.45,2.05,'Model selection','Fit81: training updates\nValidation20: best checkpoint\nTest44: one final evaluation','#577590')
    arrow((2.8,4.35),(3.65,4.35))
    arrow((2.8,1.5),(3.65,1.5))
    arrow((6.3,4.2),(7.15,3.5))
    arrow((6.3,1.5),(7.15,2.55))
    arrow((9.5,3.0),(10.2,3.0))
    ax.text(6.5,5.55,'Two-level quality guidance for source-free target adaptation',ha='center',fontsize=15,weight='bold',color='#172b4d')
    ax.text(6.5,.12,'Offline GT is used only on fitting cases for pixel-metric selection and on validation20 for checkpoint selection; Test44 remains sealed until the final task.',ha='center',fontsize=8.5,color='#475467')
    save(fig,'Fig1_framework')

def neighborhoods():
    d=pd.read_csv(ROOT/'analysis/hierarchical_dice_self_training/offline_protocol_summary.csv')
    d=d[(d.scope=='fit81')&(d.metric=='H_classaware')&(d.variant=='I0.2_T0.8_C0')].copy()
    labels=d.config.tolist();colors=['#277da1','#43aa8b','#90be6d','#f9c74f','#f9844a','#9b5de5']
    panels=[('Multi_view_union_Error_case_macro_AUROC','Union AUROC'),('Multi_view_union_Error_case_macro_AUPRC','Union AUPRC'),('Prediction_foreground_FP_case_macro_AUROC','Foreground FP AUROC'),('Prediction_background_FN_case_macro_AUROC','Background FN AUROC'),('reliable_fg_accuracy_micro','Reliable foreground accuracy'),('reliable_tp_retention_micro','Reliable TP retention')]
    fig,axes=plt.subplots(2,3,figsize=(13,7));
    for ax,(col,title) in zip(axes.flat,panels):
        vals=pd.to_numeric(d[col],errors='coerce').values
        ax.bar(labels,vals,color=colors,edgecolor='white',linewidth=.6)
        ax.set_title(title,loc='left',weight='bold');ax.set_ylim(0,1.02);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        ax.tick_params(axis='x',labelsize=9)
        for i,v in enumerate(vals):
            if pd.notna(v):ax.text(i,v+.018,f'{v:.3f}',ha='center',va='bottom',fontsize=8)
    fig.suptitle('Fit81 offline neighborhood ablation (class-aware Local Dice, Image/Prompt 0.2/0.8)',x=.06,ha='left',fontsize=14,weight='bold')
    fig.text(.06,.015,'U1–U6 = foreground/background kernels 1:1, 3:3, 5:5, 3:5, 3:7, 1:5. Local kernel selected by the predeclared balanced fit81 score: U6 (1:5).',fontsize=9,color='#475467')
    fig.tight_layout(rect=(0,.05,1,.94));save(fig,'Fig2_neighborhood_ablation')

if __name__=='__main__':
    framework();neighborhoods();print(f'Wrote offline figures to {OUT}')
