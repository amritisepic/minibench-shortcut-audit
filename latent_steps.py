"""Do the model's 4 latent "reasoning" passes matter? Same weights, same puzzles, latents interfered with.

    python get_data.py --weights
    python latent_steps.py

  normal     the published procedure
  no_update  skip all 4 feedback passes, leaving the placeholder tokens in (one ordinary GPT-2 pass)
  noise      replace the 4 latent vectors with random vectors of the same size
  swap       use the latent vectors from the paired puzzle, which has the opposite answer
"""
import json,sys,collections,time,os
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent; ROOT=HERE/'upstream/Geometric-Reasoner-124M/demo'
sys.dont_write_bytecode=True; sys.path.insert(0,str(ROOT/'models/pytorch'))
import sophontic_geometric_reasoning as S
from holodiff.v5_chain_forward import _build_v5_attention_mask as M,_forward_blocks as F
from holodiff.v5_phase3_data import build_v5_phase3_batch as B
from get_data import WEIGHTS
PER=4   # pairs per level and family; levels 1,3,5,7,10
out=HERE/'outputs/latent_steps.jsonl'; out.parent.mkdir(exist_ok=True)
torch.set_num_threads(os.cpu_count() or 4); torch.manual_seed(0)
dev=torch.device('cpu'); model,tok,mx=S._load_model(WEIGHTS,dev)
rows=[json.loads(l) for l in open(ROOT/'data/curriculum/test-curriculum.jsonl',encoding='utf8')]
cells=collections.defaultdict(list)
for r in rows: cells[(r['ext']['x-demo-level-ordinal'],r['family'])].append(r)
pairs=[r for (l,f),v in sorted(cells.items()) if l in(1,3,5,7,10) for r in v[-PER:]]
@torch.inference_mode()
def run(prompt,mode,lat=None):
    b=B(tok,[{'question':prompt,'answer':None,'task':'_'}],max_total_len=mx,inference=True,device=dev); n=int(b['seq_lengths'][0])
    ids=b['input_ids'][:,:n];am=b['attention_mask'][:,:n];lp=b['latent_positions'][0].tolist()
    m=M(1,n,attention_mask=am,device=dev); e=model._encode_inputs(ids,attention_mask=am)
    if mode in('normal','swapsrc'):
        for p in lp:
            h=F(model,e,m); e=e.clone(); e[0,p]=h[0,p-1]
    elif mode=='noise':
        e=e.clone(); z=torch.randn(4,e.shape[-1]); e[0,lp]=z/z.norm(dim=1,keepdim=True)*lat.norm(dim=1,keepdim=True)
    elif mode=='swap': e=e.clone(); e[0,lp]=lat
    lg=model.lm_head(F(model,e,m)[0,int(b['answer_position'][0])])
    return tok.decode([int(lg.argmax())]).strip(), e[0,lp].clone()
t=time.time(); C=collections.defaultdict(list)
with open(out,'w') as f:
    for r in pairs:
        o,p=r['original'],r['perturbed']; a,la=run(o['prompt'],'normal'); b,lb=run(p['prompt'],'normal')
        for s,x,own,other,nm in(('original',o,la,lb,a),('perturbed',p,lb,la,b)):
            res={'normal':nm,'no_update':run(x['prompt'],'no_update')[0],'noise':run(x['prompt'],'noise',own)[0],'swap':run(x['prompt'],'swap',other)[0]}
            f.write(json.dumps(dict(pair=r['pair_id'],side=s,gold=x['answer'],**res))+'\n'); f.flush()
            for k,v in res.items(): C[k].append((r['pair_id'],v==x['answer']))
for k,v in C.items():
    P=collections.defaultdict(list); [P[i].append(g) for i,g in v]
    print(f"{k:10} answers right {sum(g for _,g in v)}/{len(v)}   pairs both right {sum(map(all,P.values()))}/{len(P)}")
print(round(time.time()-t),'s')
