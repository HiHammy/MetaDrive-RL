"""Plot a bounded validation trace, preserving simulator truth as diagnostic only."""
import argparse, csv
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('trace',type=Path)
    args=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with args.trace.open(newline='',encoding='utf8') as fh:
        rows=list(csv.DictReader(fh))
    if not rows: raise SystemExit('No trace rows')
    x=[int(r['policy_decision']) for r in rows]
    fig, axs=plt.subplots(2,1,figsize=(11,6),sharex=True)
    for axis,i in zip(axs,(1,2)):
        axis.plot(x,[float(r[f'true_index_{i}']) for r in rows],label='Simulator true observation',lw=1,alpha=.8)
        axis.plot(x,[float(r[f'policy_index_{i}']) for r in rows],label='Policy-visible observation',lw=.9,alpha=.8)
        m=[j for j,r in enumerate(rows) if r['flag_missing']=='1']
        axis.scatter([x[j] for j in m],[float(rows[j][f'policy_index_{i}']) for j in m],s=6,label='Masked decision',alpha=.65)
        axis.set_ylabel(f'Lane index {i}')
        axis.grid(alpha=.2)
    axs[0].legend(loc='best',fontsize=8)
    axs[-1].set_xlabel('Policy decision number (sample)')
    fig.suptitle('MetaDrive lane observations: simulator truth vs masked policy input')
    fig.tight_layout()
    dest=args.trace.with_suffix('.png')
    fig.savefig(dest,dpi=150)
    print(f'Plot saved: {dest}')
if __name__=='__main__': main()
