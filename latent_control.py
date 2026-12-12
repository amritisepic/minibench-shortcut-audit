"""Control for latent_steps.py: do those changes really reach the model, and what does break it?

    python get_data.py --weights
    python latent_control.py          a few minutes on CPU, 72 prompts from levels 1, 3 and 5

"margin" is the score of the right answer minus the score of the wrong one (above 0 = right).
"latent change" is how far the 4 latent vectors moved, relative to their own size.
"theirs" runs the published _predict_batch unchanged, to confirm our loop gives the same answers (no margin recorded).
"""
import json,sys,collections,os
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent; ROOT=HERE/'upstream/Geometric-Reasoner-124M/demo'
sys.dont_write_bytecode=True; sys.path.insert(0,str(ROOT/'models/pytorch'))
import sophontic_geometric_reasoning as S
from holodiff.v5_chain_forward import _build_v5_attention_mask as M,_forward_blocks as F
from holodiff.v5_phase3_data import build_v5_phase3_batch as B
from get_data import WEIGHTS
torch.set_num_threads(os.cpu_count() or 4); torch.manual_seed(1); dev=torch.device('cpu'); model,tok,mx=S._load_model(WEIGHTS,dev)
rows=[json.loads(l) for l in open(ROOT/'data/curriculum/test-curriculum.jsonl',encoding='utf8')]
cells=collections.defaultdict(list)
for r in rows: cells[(r['ext']['x-demo-level-ordinal'],r['family'])].append(r)
pairs=[r for (l,f),v in sorted(cells.items()) if l in(1,3,5) for r in v[-2:]]
T=[]
for w in('True','False'): T.append([next(i for i in range(50257) if tok.decode([i])==w)])
print('token ids',T,'max length',mx)
C=collections.defaultdict(list); OUT=collections.defaultdict(list)
def noise(v): z=torch.randn_like(v); return z/z.norm(dim=-1,keepdim=True)*v.norm(dim=-1,keepdim=True)
with torch.inference_mode():
  for r in pairs:
    lat={}
    for s in('original','perturbed'):
        x=r[s]; b=B(tok,[{'question':x['prompt'],'answer':None,'task':'_'}],max_total_len=mx,inference=True,device=dev); n=int(b['seq_lengths'][0])
        ids=b['input_ids'][:,:n];am=b['attention_mask'][:,:n];lp=b['latent_positions'][0].tolist();ap=int(b['answer_position'][0]);m=M(1,n,attention_mask=am,device=dev)
        e0=model._encode_inputs(ids,attention_mask=am).clone(); e=e0.clone()
        for p in lp: h=F(model,e,m); e=e.clone(); e[0,p]=h[0,p-1]
        lat[s]=(e0,e,m,lp,ap,ids,x)
    for s,o in(('original','perturbed'),('perturbed','original')):
        e0,e,m,lp,ap,ids,x=lat[s]
        L=e[0,lp]; var={'normal':e,'no_update':e0}
        a=e.clone(); a[0,lp]=noise(L); var['noise']=a
        a=e.clone(); a[0,lp]=lat[o][1][0,lat[o][3]]; var['swap']=a
        a=e.clone(); a[0,lp]=0; var['zero']=a
        q=lp[0]; k=list(range(max(0,q-12),q-8)); a=e.clone(); a[0,k]=noise(a[0,k]); var['noise on 4 question words']=a
        a=e.clone(); a[0,:q]=noise(a[0,:q]); var['noise on whole puzzle, latents kept']=a
        g,w=(T[0][-1],T[1][-1]) if x['answer']=='True' else (T[1][-1],T[0][-1])
        for kk,v in var.items():
            lg=model.lm_head(F(model,v,m)[0,ap]); word=tok.decode([int(lg.argmax())]).strip(); OUT[kk].append((word,r['pair_id'],float(lg[g]-lg[w])>0)); C[kk].append((float(lg[g]-lg[w]),word==x['answer'],float((v[0,lp]-e[0,lp]).norm()/e[0,lp].norm())))
        C['theirs'].append((0,S._predict_batch(model,tok,[x['prompt']],mx,dev)[0]==x['answer'],0))
for k,v in C.items():
    d=sorted(a for a,_,_ in v); print(f"{k:38} right {sum(b for _,b,_ in v)}/{len(v)}  margin min {d[0]:.2f} median {d[len(d)//2]:.2f}  latent change {sum(c for *_,c in v)/len(v):.2f}x")
print("\nComparing only the True and False scores, whatever word came out on top:")
for k,v in OUT.items():
    P=collections.defaultdict(list); [P[i].append(b) for _,i,b in v]
    print(f"{k:38} right {sum(b for *_,b in v)}/{len(v)}  both sides of a pair right {sum(map(all,P.values()))}/{len(P)}  output was not True/False {sum(w not in('True','False') for w,*_ in v)}")
