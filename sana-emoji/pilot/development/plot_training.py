"""Produce standalone measured training curves and interval statistics."""
import json,statistics,math,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/'sana-emoji/pilot/runs/openmoji_continuous_rank4_v1'
OUT=RUN/'experiment_records';OUT.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(OUT/'matplotlib_cache')
sys.path.insert(0,str(ROOT/'sana-emoji/pilot/plot_vendor'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    data=[json.loads(s) for s in (RUN/'loss.jsonl').read_text().splitlines()]
    assert [r['step'] for r in data]==list(range(1,201))
    assert all(math.isfinite(r['loss']) and math.isfinite(r['gradient_norm']) and r['gradient_norm']>0 and r['changed_tensors']>0 for r in data)
    stats=[]
    for low,high in [(1,10),(11,50),(51,100),(101,200),(1,200)]:
        values=[r for r in data if low<=r['step']<=high]
        stats.append({'interval':f'{low}-{high}','updates':len(values),'mean_loss':statistics.mean(r['loss'] for r in values),'median_loss':statistics.median(r['loss'] for r in values),'min_loss':min(r['loss'] for r in values),'max_loss':max(r['loss'] for r in values),'mean_gradient_norm':statistics.mean(r['gradient_norm'] for r in values),'max_gradient_norm':max(r['gradient_norm'] for r in values),'mean_step_seconds':statistics.mean(r['seconds'] for r in values),'sum_step_seconds':sum(r['seconds'] for r in values),'sampled_peak_driver_bytes':max(r['peak_driver_bytes'] for r in values)})
    (OUT/'interval_statistics.json').write_text(json.dumps(stats,indent=2)+'\n')
    x=[r['step'] for r in data];loss=[r['loss'] for r in data]
    fig,axes=plt.subplots(3,1,figsize=(10,10),sharex=True,layout='constrained')
    axes[0].plot(x,loss,alpha=.4,color='#176582',linewidth=.9,label='Per-step velocity MSE')
    axes[0].plot(x,[statistics.mean(loss[max(0,i-9):i+1]) for i in range(len(loss))],color='#c65102',linewidth=2,label='Trailing 10-step mean')
    axes[0].set_ylabel('Training loss');axes[0].legend();axes[0].set_title('Sana 600M rank-4 LoRA: 192-image pilot, 200 cumulative updates')
    axes[1].plot(x,[r['gradient_norm'] for r in data],color='#657d20');axes[1].set_ylabel('Gradient norm\n(before clipping)')
    axes[2].plot(x,[r['seconds'] for r in data],color='#6a4c93');axes[2].set_ylabel('Training step (s)');axes[2].set_xlabel('Cumulative optimizer update')
    for ax in axes:
        for step in [10,50,100,200]:ax.axvline(step,color='gray',linestyle=':',linewidth=.8)
        ax.grid(alpha=.2)
    fig.savefig(OUT/'training_curves.png',dpi=180);fig.savefig(OUT/'training_curves.svg');plt.close(fig)
    (OUT/'plot_environment.json').write_text(json.dumps({'matplotlib':matplotlib.__version__,'note':'Isolated plotting dependencies; training packages unchanged'},indent=2))
    print(json.dumps(stats,indent=2))

if __name__=='__main__':main()
