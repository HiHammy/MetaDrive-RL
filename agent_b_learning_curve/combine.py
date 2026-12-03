"""Combine completed B/C validation learning-curve CSV files; no model loads or training."""
from __future__ import annotations
import csv
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent.parent
RESULTS=ROOT/'results'
B=RESULTS/'b20_checkpoint_learning_curve'/'B20_Checkpoint_Validation_Results.csv'
C=RESULTS/'c20_checkpoint_learning_curve'/'C20_Checkpoint_Validation_Results.csv'
OUT=RESULTS/'bc20_checkpoint_learning_curve'
STEPS=(20480,204800,409600,614400,819200,1024000,1228800,1433600,1638400,1843200,2007040)

def read_csv(path,agent):
    if not path.is_file():raise RuntimeError(f'Missing {agent} evaluation CSV: {path}; let the queue finish.')
    with path.open(encoding='utf-8-sig',newline='') as f: source=list(csv.DictReader(f))
    vals={}
    for r in source:
        seed=int(r['seed']);step=int(r['training_steps']); k=(seed,step)
        if k in vals:raise RuntimeError(f'Duplicate {agent} result: {k}')
        if not (0<=seed<20 and step in STEPS):raise RuntimeError(f'Unexpected {agent} record: {k}')
        if int(r['episodes'])!=50:raise RuntimeError(f'Invalid episodes for {agent} {k}')
        success=float(r['success_pct'])
        if not (0<=success<=100 and math.isfinite(success)):
            raise RuntimeError(f'Bad success: {agent} {k}')
        vals[k]=success
    expected={(s,st) for s in range(20) for st in STEPS}
    if set(vals)!=expected:
        missing=expected-set(vals)
        raise RuntimeError(f'{agent} still incomplete: {len(vals)}/220; missing {sorted(missing)[:8]}')
    return vals

def moments(vals):
    mean=sum(vals)/len(vals)
    sd=math.sqrt(sum((v-mean)**2 for v in vals)/(len(vals)-1))
    return mean,sd

def svg(b,c,stats):
    w,h=1260,720;left,right,top,bottom=105,55,85,85
    xx=lambda st: left+((st/1e6)/2.08)*(w-left-right)
    yy=lambda pct: top+(100-pct)/100*(h-top-bottom)
    s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1260 720">',
       '<rect width="1260" height="720" fill="white"/>',
       '<text x="105" y="35" font-family="Arial" font-weight="bold" font-size="26" fill="#17252c">MetaDrive validation success throughout training</text>',
       '<text x="105" y="60" font-family="Arial" font-size="14" fill="#526472">Agents B and C · 20 seeds each · 50 validation scenarios per checkpoint · fixed lane-state dropout</text>']
    for val in range(0,101,10):
        y=yy(val);s.append(f'<line x1="{left}" y1="{y:.2f}" x2="{w-right}" y2="{y:.2f}" stroke="#e7edf2"/>')
        s.append(f'<text x="{left-15}" y="{y+4:.2f}" text-anchor="end" font-family="Arial" font-size="13" fill="#526472">{val}</text>')
    for xmark in (0,.5,1.0,1.5,2.0):
        x=xx(xmark*1e6)
        s.append(f'<text x="{x:.2f}" y="{h-bottom+30}" text-anchor="middle" font-family="Arial" font-size="13" fill="#526472">{xmark:.1f}M</text>')
    s.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{h-bottom}" stroke="#778b98"/>')
    s.append(f'<line x1="{left}" y1="{h-bottom}" x2="{w-right}" y2="{h-bottom}" stroke="#778b98"/>')
    for agent,data,color in [('B',b,'#b55f24'),('C',c,'#126b99')]:
        for seed in range(20):
            coords=' '.join(f'{xx(st):.1f},{yy(data[(seed,st)]):.1f}' for st in STEPS)
            s.append(f'<polyline points="{coords}" fill="none" stroke="{color}" opacity=".13" stroke-width="1.2"/>')
        toppts=' '.join(f'{xx(st):.1f},{yy(min(100,mean+sd)):.1f}' for st,mean,sd in [(st,*stats[st][agent]) for st in STEPS])
        botpts=' '.join(f'{xx(st):.1f},{yy(max(0,mean-sd)):.1f}' for st,mean,sd in reversed([(st,*stats[st][agent]) for st in STEPS]))
        s.append(f'<polygon points="{toppts} {botpts}" fill="{color}" opacity=".13"/>')
        coords=' '.join(f'{xx(st):.1f},{yy(stats[st][agent][0]):.1f}' for st in STEPS)
        s.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="4"/>')
        for st in STEPS:s.append(f'<circle cx="{xx(st):.1f}" cy="{yy(stats[st][agent][0]):.1f}" r="3.6" fill="{color}"/>')
    s+=['<text x="635" y="692" text-anchor="middle" font-family="Arial" font-size="16" fill="#17252c">Training steps</text>',
        '<text transform="translate(32 354) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="16" fill="#17252c">Validation destination success (%)</text>',
        '<line x1="790" y1="105" x2="842" y2="105" stroke="#b55f24" stroke-width="4"/>',
        '<text x="852" y="110" font-family="Arial" font-size="14" fill="#17252c">Agent B · PPO</text>',
        '<line x1="790" y1="131" x2="842" y2="131" stroke="#126b99" stroke-width="4"/>',
        '<text x="852" y="136" font-family="Arial" font-size="14" fill="#17252c">Agent C · Recurrent PPO</text>',
        '<text x="790" y="164" font-family="Arial" font-size="12" fill="#526472">Faint lines = individual seeds; shading = ±1 SD</text>',
        '<text x="105" y="710" font-family="Arial" font-size="12" fill="#526472">No step-zero checkpoint exists. Checkpoints are independently evaluated on the same validation scenario IDs.</text>',
        '</svg>']
    target=OUT/'BC20_MatchedCheckpoint_LearningCurves.svg';target.write_text('\n'.join(s),encoding='utf-8');return target

def main():
    b=read_csv(B,'B');c=read_csv(C,'C');OUT.mkdir(parents=True,exist_ok=True)
    stats={};details=[];aggregates=[]
    for st in STEPS:
        bvals=[b[(seed,st)] for seed in range(20)]
        cvals=[c[(seed,st)] for seed in range(20)]
        bm,bs=moments(bvals);cm,cs=moments(cvals)
        stats[st]={'B':(bm,bs),'C':(cm,cs)}
        aggregates.append({'training_steps':st,'B_mean_success_pct':bm,'B_seed_sd_pp':bs,'C_mean_success_pct':cm,'C_seed_sd_pp':cs,'B_minus_C_pp':bm-cm})
        for seed in range(20):
            details.append({'seed':seed,'training_steps':st,'B_success_pct':b[(seed,st)],'C_success_pct':c[(seed,st)],'difference_pp':b[(seed,st)]-c[(seed,st)]})
    for name,rows in [('BC20_Success_BySeed_AndCheckpoint.csv',details),('BC20_Mean_Comparison.csv',aggregates)]:
        with (OUT/name).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    path=svg(b,c,stats)
    print(f'PASS: complete B+C results: 440 checkpoints × 50 episodes; combined SVG: {path}')
    print('Final mean success:',f"B={stats[STEPS[-1]]['B'][0]:.2f}%",f"C={stats[STEPS[-1]]['C'][0]:.2f}%")
    print('All outputs:',OUT)

if __name__=='__main__':main()
