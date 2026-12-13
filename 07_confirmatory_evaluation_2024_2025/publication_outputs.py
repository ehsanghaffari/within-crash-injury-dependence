"""Render aggregate-only reporting tables and vector figures, no model fitting."""
from pathlib import Path
import csv
from xml.sax.saxutils import escape


def render(run, results):
    run=Path(run)
    rows=[]
    for r in results:
        name='–'.join(map(str,r['years']))
        rows.append({'period':name,'n_all':r['n_all'],'n_multi':r['n_multi'],
                     'joint_NLL_IND':r['joint_NLL_IND'],'joint_NLL_D2':r['joint_NLL_D2'],
                     'joint_NLL_gain_pct':100*r['joint_NLL_relative_gain'] if r['joint_NLL_relative_gain'] is not None else None,
                     'joint_NLL_diff':r['joint_NLL_IND_minus_D2'],'joint_NLL_CI_low':r['joint_NLL_CI'][0],'joint_NLL_CI_high':r['joint_NLL_CI'][1],
                     'count_RPS_IND':r['count_RPS_IND'],'count_RPS_D2':r['count_RPS_D2'],
                     'count_RPS_gain_pct':100*r['count_RPS_relative_gain'] if r['count_RPS_relative_gain'] is not None else None,
                     'count_RPS_diff':r['count_RPS_IND_minus_D2'],'count_RPS_CI_low':r['count_RPS_CI'][0],'count_RPS_CI_high':r['count_RPS_CI'][1],
                     'IND_bias_pp':100*r['IND_signed_bias'],'D2_bias_pp':100*r['D2_signed_bias'],
                     'bias_reduction_pct':100*r['relative_absolute_bias_reduction'] if r['relative_absolute_bias_reduction'] is not None else None,
                     'statistical_criteria_met':r['all_statistical_criteria_met'],
                     'technical_criteria_met':r.get('all_technical_criteria_met'),
                     'primary_confirmatory_success':r.get('primary_confirmatory_success')})
    with (run/'primary_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    vals=[100*v for r in results for k in ['IND_bias_CI','D2_bias_CI'] for v in r[k]]
    lo=min(0,*vals); hi=max(0,*vals); pad=max(.05,(hi-lo)*.1); lo-=pad; hi+=pad
    X=lambda v: 205+(v-lo)/(hi-lo)*490
    lines=['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="340" viewBox="0 0 760 340">','<rect width="760" height="340" fill="white"/>','<g font-family="Arial,sans-serif" font-size="13" fill="#222">','<text x="24" y="26" font-size="17" font-weight="bold">Severe-crash aggregation bias</text>','<text x="24" y="47">Conservative M2, complete multiperson crashes; paired bootstrap 95% CIs</text>',f'<line x1="{X(0)}" x2="{X(0)}" y1="65" y2="270" stroke="#666" stroke-dasharray="4 4"/>']
    for i,r in enumerate(results):
        yy=95+64*i; label=escape('–'.join(map(str,r['years'])))
        lines.append(f'<text x="24" y="{yy+4}">{label}</text>')
        for j,(m,c) in enumerate([('IND','#606060'),('D2','#176b88')]):
            y=yy+19*j; v=100*r[m+'_signed_bias']; a,b=[100*z for z in r[m+'_bias_CI']]
            lines.extend([f'<text x="120" y="{y+4}">{m}</text>',f'<line x1="{X(a)}" x2="{X(b)}" y1="{y}" y2="{y}" stroke="{c}" stroke-width="2"/>',f'<circle cx="{X(v)}" cy="{y}" r="4" fill="{c}"/>'])
    for j in range(6):
        v=lo+(hi-lo)*j/5; x=X(v); lines.append(f'<text x="{x}" y="290" text-anchor="middle">{v:.2f}</text>')
    lines.extend(['<line x1="205" x2="695" y1="271" y2="271" stroke="#222"/>','<text x="450" y="315" text-anchor="middle">Signed probability bias (percentage points)</text>','</g></svg>'])
    (run/'aggregation_bias.svg').write_text('\n'.join(lines),encoding='utf-8')
