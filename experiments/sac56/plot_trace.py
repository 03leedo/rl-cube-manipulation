"""Static diagnostic figures for the offline simulation report."""
import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path
import os,sys
from tables import *
for file in ('malgun.ttf','malgunbd.ttf'):
    fm.fontManager.addfont('/mnt/c/Windows/Fonts/'+file)
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':11,'text.color':'#142839','axes.labelcolor':'#284657','xtick.color':'#506479','ytick.color':'#506479'})
out=Path(os.environ['OUT'])
chosen=sys.argv[1] if len(sys.argv)>1 else 'mix60'
v=dict(rows())
def label(k):
    if k=='mix60':return '동작 보정 후 6만'
    return ('기준 동작 유지 학습 ' if k.startswith('anchor') else '지연 학습 ' if k.startswith('lagged') else '기존 조건 학습 ')+str(int(''.join(c for c in k if c.isdigit()))//10)+'만'
def trace():
    fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True)
    fig.subplots_adjust(left=.092,right=.962,bottom=.135,top=.82,hspace=.38)
    fig.text(.05,.942,'첫 실물 시험의 큐브 위치로 시작한 모의시험',weight='bold',fontsize=19)
    fig.text(.05,.896,'MuJoCo   /   큐브 (297.6, 9.9) mm   /   추가 지연 150 ms   /   카메라 가림 1.58~21.76초',color='#586a7c')
    for k,file,tag,color in [('original60','free_sac_56','기존 6만','#b65824'),(chosen,'free_sac_56_mix' if chosen=='mix60' else 'selected',label(chosen),'#066b82')]:
        d=np.loadtxt('runs/'+file+'_mj.csv',delimiter=',',skiprows=1)
        t=d[:,0];z=d[:,3]*1000
        gap=1000*np.linalg.norm(d[:,1:3]-d[:,6:8],axis=1)
        event=v[k][48]['release']
        for ax,y in zip(axes,[np.degrees(d[:,4]),gap,z]):
            ax.plot(t,y,c=color,lw=1.7,label=tag,alpha=.94)
            if event is not None:
                ax.scatter(event,np.interp(event,t,y),c=color,edgecolors='white',linewidth=1,s=53,zorder=5)
    for ax,title in zip(axes,['손목 회전각 (도)','집게 중심과 큐브 사이의 수평 거리 (mm)','집게 중심 높이 (mm)']):
        ax.set_title(title,loc='left',weight='bold',fontsize=11)
        ax.axvspan(1.58,21.76,color='#eef3f7',zorder=-3)
        ax.grid(axis='y',color='#d8e0e6',lw=.6)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.set_xlim(0,24);ax.set_xticks(np.arange(0,25,2))
    axes[1].axhline(40,c='#7a8a98',ls='--',lw=1)
    axes[-1].set_xlabel('정책 시작 후 경과 시간 (초)')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,frameon=False,loc='upper right',bbox_to_anchor=(.975,.878))
    fig.text(.05,.035,'점은 큐브를 처음 내려놓은 시점입니다. 회색 영역은 카메라 가림, 점선은 후퇴 평가에 쓴 수평 거리 40 mm입니다.',fontsize=10,color='#506479')
    fig.savefig(out/'wrist-comparison.png',dpi=150)
    plt.close(fig)
if __name__=='__main__':trace()
