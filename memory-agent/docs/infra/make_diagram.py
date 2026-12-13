"""Infra system diagram for the writeup: writes infra.svg next to this script.

    python memory-agent/docs/infra/make_diagram.py
    # PNG (2x): google-chrome --headless --hide-scrollbars --force-device-scale-factor=2 \\
    #   --window-size=1820,995 --screenshot=infra.png file://$PWD/infra.svg
Dashed = planned, in progress or reserve. Keep it in step with the infra (budget.py, modal/, hfjobs/, ondevice/).
"""
import html
from pathlib import Path
W,H=1820,995
out=[]
def esc(s): return html.escape(s)
C={'data':('#eff6ff','#2563eb'),'train':('#f5f3ff','#7c3aed'),'reward':('#fff7ed','#ea580c'),
   'eval':('#ecfdf5','#059669'),'ship':('#fdf2f8','#db2777'),'store':('#fefce8','#ca8a04'),'guard':('#f8fafc','#475569')}
def card(x,y,w,h,kind,num,title,badge):
    bg,st=C[kind]
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{bg}" fill-opacity="0.55" stroke="{st}" stroke-opacity="0.35" stroke-width="1.5"/>')
    out.append(f'<circle cx="{x+26}" cy="{y+28}" r="13" fill="{st}"/><text x="{x+26}" y="{y+33}" text-anchor="middle" class="num">{num}</text>')
    out.append(f'<text x="{x+48}" y="{y+34}" class="h">{esc(title)}</text>')
    bw=len(badge)*7.4+22
    out.append(f'<rect x="{x+18}" y="{y+52}" width="{bw}" height="24" rx="12" fill="{st}"/><text x="{x+18+bw/2}" y="{y+68.5}" text-anchor="middle" class="badge">{esc(badge)}</text>')
def box(x,y,w,h,kind,title,lines=(),dashed=False,shape='rect'):
    bg,st=C[kind]
    d=' stroke-dasharray="6 4"' if dashed else ''
    if shape=='db':
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="#fff" stroke="{st}" stroke-width="1.6"{d}/>')
        out.append(f'<path d="M{x} {y+12} Q{x+w/2} {y+26} {x+w} {y+12}" fill="none" stroke="{st}" stroke-width="1.2" opacity=".6"/>')
    else:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#fff" stroke="{st}" stroke-width="1.6"{d}/>')
    ty=y+24 if lines else y+h/2+5
    out.append(f'<text x="{x+14}" y="{ty}" class="bt">{esc(title)}</text>')
    for i,l in enumerate(lines):
        out.append(f'<text x="{x+14}" y="{ty+19+i*17}" class="bs">{esc(l)}</text>')
def arrow(pts,label=None,lx=None,ly=None,dashed=False,both=False,color='#64748b',anchor='middle'):
    d='M'+' L'.join(f'{a} {b}' for a,b in pts)
    da=' stroke-dasharray="5 4"' if dashed else ''
    ms=' marker-start="url(#ah)"' if both else ''
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.7"{da} marker-end="url(#ah)"{ms}/>')
    if label:
        tw=len(label)*6.3+10
        bx = lx-tw/2 if anchor=='middle' else lx-5
        out.append(f'<rect x="{bx}" y="{ly-12}" width="{tw}" height="17" rx="4" fill="#fff" opacity=".92"/>')
        out.append(f'<text x="{lx}" y="{ly+1}" text-anchor="{anchor}" class="al">{esc(label)}</text>')

# title
out.append(f'<text x="30" y="44" class="title">From an open 4B model to a private memory assistant: the infrastructure it took</text>')
out.append(f'<text x="30" y="70" class="sub">Qwen3-4B-Instruct-2507 trained to save, update, forget and use what you tell it · as built for the Halo competition, Dec 2026</text>')

Y0=100; CH=630
# 1 DATA
card(30,Y0,310,CH,'data','1','Data','ConvoMem + augmentation')
box(50,Y0+96,270,62,'data','ConvoMem personas',['multi-session chats (HF dataset)'],shape='db')
box(50,Y0+176,270,62,'data','Firecrawl',['real recipes for proactive probes'])
box(50,Y0+256,270,80,'data','Teacher: gpt-oss-120b',['Nebius Token Factory','Baseten as backup endpoint'])
box(50,Y0+356,270,80,'data','build · augment · clean',['~2k train / 300 held-out test','cleaned SFT set (v2)'])
box(50,Y0+456,270,98,'guard','Data guards',['contamination: train vs eval','answer-prior floor','PII report (Presidio)'])
arrow([(185,Y0+158),(185,Y0+176)])
arrow([(185,Y0+238),(185,Y0+256)])
arrow([(185,Y0+336),(185,Y0+356)])
arrow([(185,Y0+436),(185,Y0+456)])

# 2 SFT
card(380,Y0,240,430,'train','2','SFT','Modal · 1× H100')
box(400,Y0+150,200,100,'train','LoRA SFT',['on filtered teacher runs','Qwen3-4B-Instruct-2507','Halo image'])

# 3 RL
card(660,Y0,520,CH,'train','3','GRPO (RL)','Modal · 2× H200 in one container')
box(680,Y0+96,215,62,'train','vLLM rollout server',['GPU 1 · serves the policy'])
box(945,Y0+96,215,62,'train','GRPO trainer',['GPU 0 · LoRA updates'])
arrow([(895,Y0+120),(945,Y0+120)],both=True)
out.append(f'<text x="920" y="{Y0+178}" text-anchor="middle" class="al">localhost</text>')
box(680,Y0+210,215,100,'train','Memory environment',['multi-turn episodes','5 tools over a JSON store','save · update · forget · search'])
arrow([(787,Y0+158),(787,Y0+210)],both=True)
out.append(f'<rect x="935" y="{Y0+200}" width="235" height="262" rx="12" fill="{C["reward"][0]}" stroke="{C["reward"][1]}" stroke-opacity=".5"/>')
out.append(f'<text x="951" y="{Y0+223}" class="h2">Reward</text>')
box(950,Y0+234,205,86,'reward','Code checks',['probe pass rate','leaks · memory budget','reason bonus'])
box(950,Y0+332,205,116,'reward','OpenRouter LLM judge',['decisions endpoint','judge-only probes','invented memory','false forgetting'])
arrow([(895,Y0+260),(935,Y0+260)])
arrow([(1052,Y0+200),(1052,Y0+158)])
box(680,Y0+340,215,96,'guard','Launch guards',['detached launch + start check','desktop alert on failure','auto-resume on preemption'])
box(680,Y0+470,340,80,'train','Reserve: Hugging Face Jobs',['resumes from the shared checkpoints','partner-job watchdog · only with your go'],dashed=True)
out.append(f'<text x="680" y="{Y0+584}" class="note">One container: two Modal containers could not reach each other,</text>')
out.append(f'<text x="680" y="{Y0+601}" class="note">so vLLM and the trainer share one 2× H200 machine.</text>')

# 4 EVAL
card(1220,Y0,290,CH,'eval','4','Evals + ablations','Modal · 1× H100 vLLM')
box(1240,Y0+90,250,80,'eval','MemScore, 3 seeds',['base · SFT · SFT+RL','replies re-judged (OpenRouter)'])
box(1240,Y0+180,250,80,'eval','Test sets',['300 held-out memops episodes','ConvoMem slice · private persona splits'])
box(1240,Y0+270,250,170,'eval','Baselines, same memory tools',['OpenAI gpt-5-mini · GPT-6 Luna','GPT-5 (reference subset)','Mistral Large · Ministral 8B','Nebius gpt-oss-120b · Qwen3-30B','Meta Model API: Muse Spark 1.3','Baseten: Muse Spark Open (partial)'])
box(1240,Y0+462,250,62,'guard','White Circle',['live safety layer of the demo chat'],dashed=True)
box(1240,Y0+534,250,62,'guard','IFEval regression gate',['fails on a >2-point drop'])

# 5 SHIP
card(1550,Y0,240,CH,'ship','5','On-device + demo','Mac · Lovable · Baseten')
box(1565,Y0+96,210,128,'ship','On-device (M5 Pro Mac)',['trained LoRA merged, then','MLX 4-bit · GGUF Q4_K_M','~90 tok/s · ~4.8 GB RAM','memory stays on the laptop'])
box(1565,Y0+270,210,100,'ship','Demo chat app',['built with Lovable','live memory panel','explain / forget in UI'])
box(1565,Y0+410,210,62,'ship','Baseten endpoint',['fine-tuned model, web demo'],dashed=True)
box(1565,Y0+492,210,62,'ship','Offline mock · Nebius',['no-GPU fallbacks for the app'])
arrow([(1670,Y0+224),(1670,Y0+270)],'local server',1677,Y0+251,anchor='start')
arrow([(1670,Y0+410),(1670,Y0+370)],dashed=True)
arrow([(1565,Y0+523),(1557,Y0+523),(1557,Y0+340),(1565,Y0+340)],dashed=False)

# cross-stage arrows
arrow([(320,Y0+505),(355,Y0+505),(355,Y0+200),(400,Y0+200)])
arrow([(320,Y0+530),(640,Y0+530),(640,Y0+260),(680,Y0+260)],'RL episodes',470,Y0+534)

HY=752
box(380,HY,1410,58,'store','Hugging Face',[],shape='rect')
out.append(f'<text x="520" y="{HY+34}" class="bs">private bucket halo-runs: checkpoints every 10 min, resumable on Modal or HF Jobs · private repos: datasets, LoRA adapters</text>')
arrow([(500,Y0+250),(500,HY)],'LoRA',505,HY-30,anchor='start')
arrow([(1052,HY),(1052,Y0+462)],'init from SFT',1058,HY-14,anchor='start')
arrow([(1160,Y0+140),(1200,Y0+140),(1200,HY)])
arrow([(1365,HY),(1365,Y0+596)],'pull adapter',1371,HY-14,anchor='start')

BY=834
out.append(f'<rect x="30" y="{BY}" width="1760" height="96" rx="14" fill="#f8fafc" stroke="#475569" stroke-dasharray="6 4" stroke-width="1.5"/>')
out.append(f'<text x="52" y="{BY+32}" class="h">Budget guard · runs before every paid job, across all providers</text>')
out.append(f'<text x="52" y="{BY+56}" class="bs">budget.py: live spend from Modal, OpenRouter and Firecrawl APIs; a ledger for the rest. Blocks at 80% where the console has no hard cap (HF, OpenAI), 90% elsewhere; per-purpose caps and reserves.</text>')
out.append(f'<text x="52" y="{BY+76}" class="bs">Credits: Modal $230 · HF $150 · Nebius · OpenAI · Mistral · Meta · Baseten $100 each · OpenRouter $15 · Firecrawl 11.4k · White Circle $500.</text>')
LY=965
out.append(f'<line x1="30" y1="{LY}" x2="70" y2="{LY}" stroke="#64748b" stroke-width="1.7" marker-end="url(#ah)"/><text x="80" y="{LY+5}" class="bs">running</text>')
out.append(f'<line x1="160" y1="{LY}" x2="200" y2="{LY}" stroke="#64748b" stroke-width="1.7" stroke-dasharray="5 4" marker-end="url(#ah)"/><text x="210" y="{LY+5}" class="bs">planned, in progress or reserve</text>')
out.append(f'<text x="1790" y="{LY+5}" text-anchor="end" class="note">Training data uses open-weight generators only.</text>')

svg=f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="#64748b"/></marker>
<style>text{{font-family:Inter,Helvetica,Arial,sans-serif;fill:#0f172a}}
.title{{font-size:24px;font-weight:700}} .sub{{font-size:14px;fill:#475569}}
.h{{font-size:17px;font-weight:700}} .h2{{font-size:14px;font-weight:700;fill:#9a3412}} .num{{font-size:14px;font-weight:700;fill:#fff}}
.badge{{font-size:12px;font-weight:600;fill:#fff}} .bt{{font-size:14px;font-weight:650}} .bs{{font-size:12.5px;fill:#334155}}
.al{{font-size:11.5px;fill:#475569;font-weight:500}} .note{{font-size:12px;fill:#64748b;font-style:italic}}</style></defs>
<rect width="100%" height="100%" fill="#fff"/>
{chr(10).join(out)}
</svg>'''
(Path(__file__).resolve().parent / 'infra.svg').write_text(svg)
