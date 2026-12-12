"""Make small, logically controlled edits to frozen puzzles and run Sophontic's released model on them.

    python get_data.py --weights
    python altered_puzzles.py           about an hour on a 12-core CPU
    python score_results.py outputs/altered_answers.jsonl

N is a made-up group that appears nowhere else in the puzzle, so a clue about N cannot change the right answer.
  base          untouched puzzle (all families except C4)
  ends          untouched C4 puzzle
  ctrl          add "Every N is [not] <a word the puzzle never uses>."
  decoy_before  add "Every N is <the opposite of the clue> <asked word>." before the real clue
  decoy_after   the same, after the real clue
  decoy_same    add "Every N is <the same as the clue> <asked word>." before the real clue
  nochain       delete every "X is a Y" link (C1, D3). The puzzle can no longer be answered.
  stranger      move the named person into N instead (C1, D3). The puzzle can no longer be answered.
  mid           C4 only: ask about two groups inside the comparison chain, not its two ends
For nochain and stranger, "gold" is the OLD answer, so a match means the model did not notice.
"""
import json,random,re,sys,collections,time,os
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent; ROOT=HERE/'upstream/Geometric-Reasoner-124M/demo'; sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'models/pytorch'))
import sophontic_geometric_reasoning as S
from get_data import WEIGHTS
PER=8   # pairs per level and family; levels 1,3,5,7,10
out=HERE/'outputs/altered_answers.jsonl'; out.parent.mkdir(exist_ok=True)
torch.set_num_threads(os.cpu_count() or 4)
rows=[json.loads(l) for l in open(ROOT/'data/curriculum/test-curriculum.jsonl',encoding='utf8')]
PROPS=sorted({r[s]['prompt'].rstrip('.').split()[-1] for r in rows if r['family'] in('C1','C2','D1','D3') for s in('original','perturbed')})
NEW=['glemp','drost','quand','blisk','frand','smolt','trund','plisk']; 
def ins(ctx,s,lo,hi,rng): i=rng.randint(lo,hi); return ctx[:i]+[s]+ctx[i:]
def opp(a): return 'False' if a=='True' else 'True'
items=[]
cells=collections.defaultdict(list)
for r in rows: cells[(r['ext']['x-demo-level-ordinal'],r['family'])].append(r)
for (lv,fam),rs in sorted(cells.items()):
    if lv not in(1,3,5,7,10): continue
    for r in rs[:PER]:
        for side in('original','perturbed'):
            p=r[side]['prompt'];g=r[side]['answer'];rng=random.Random(r['pair_id']+side)
            c,q=p.split(' True or false: ');ctx=c.rstrip('.').split('. ')
            def add(cond,ctx2,gold,q2=q): items.append(dict(pair=r['pair_id'],side=side,level=lv,family=fam,cond=cond,gold=gold,prompt='. '.join(ctx2)+'. True or false: '+q2))
            assert not any(n in p.lower() for n in NEW)
            n1,n2=rng.sample(NEW,2)
            if fam=='C4':
                add('ends',ctx,g)
                cmp=[re.match(r'(\w+) are (\w+) than (\w+)$',s) for s in ctx]; cmp=[m for m in cmp if m]
                nxt={m[1].lower():m[3].lower() for m in cmp}; top=(set(nxt)-set(nxt.values())).pop(); order=[top]
                while order[-1] in nxt: order.append(nxt[order[-1]])
                if len(order)>=4:
                    sing=lambda w: w[:-2] if w.endswith('uses') else w[:-1]
                    i,j=sorted(rng.sample(range(1,len(order)-1),2)); a,b=(i,j) if side=='original' else (j,i)
                    m=re.match(r'(\w+) is \w+ than (\w+)\.$',q)
                    ctx2=[s for s in ctx if not re.match(rf'({m[1]}|{m[2]}) is an? ',s)]
                    art=lambda w:'an' if w[0] in 'aeiou' else 'a'
                    A,B=sing(order[a]),sing(order[b])
                    ctx2+=[f'{m[1]} is {art(A)} {A}',f'{m[2]} is {art(B)} {B}']
                    add('mid',ctx2,'True' if a<b else 'False')
                continue
            prop=q.rstrip('.').split()[-1]
            hit=[k for k,s in enumerate(ctx) if s.split()[-1]==prop]
            if fam=='D2': hit=[k for k in hit if ' both ' in ctx[k]]
            k=hit[0]; neg=' not ' in ctx[k]; end=max(i for i,s in enumerate(ctx) if not re.match(r'[A-Z]\w+ is an? \w+$',s))+1
            subj=f'Every {n1}' if fam!='D2' else f'Every thing that is both a {n1} and a {n2}'
            sent=lambda ng,pr: f"{subj} is {'not ' if ng else ''}{pr}"
            unused=rng.choice([x for x in PROPS if x not in p] or ['heavy','round','clean','soft'])
            add('base',ctx,g)
            add('ctrl',ins(ctx,sent(not neg,unused),0,k,rng),g)
            add('decoy_before',ins(ctx,sent(not neg,prop),0,k,rng),g)
            add('decoy_after',ins(ctx,sent(not neg,prop),k+1,max(k+1,end),rng),g)
            add('decoy_same',ins(ctx,sent(neg,prop),0,k,rng),g)
            if fam in('C1','D3'):
                ent=q.split()[0]
                link=lambda s: bool(re.match(r'(Every|Each) \w+ is an? \w+$',s)) or (re.match(r'(\w+) are (\w+)$',s) and s.split()[-1] not in PROPS)
                add('nochain',[s for s in ctx if not link(s)],g)
                add('stranger',[s for s in ctx if not s.startswith(ent+' is a')]+[f'{ent} is a {n1}'],g)
dev=torch.device('cpu'); model,tok,mx=S._load_model(WEIGHTS,dev)
items=[x for x in items if len(tok.encode(x['prompt']))<mx-12] if hasattr(tok,'encode') else items
items.sort(key=lambda x:len(x['prompt'])); print('prompts',len(items),flush=True)
t=time.time()
with open(out,'w',encoding='utf8') as f:
    for i in range(0,len(items),8):
        b=items[i:i+8]
        for x,o in zip(b,S._predict_batch(model,tok,[x['prompt'] for x in b],mx,dev)):
            x['out']=o; x['ok']=o==x['gold']; f.write(json.dumps(x)+'\n')
        f.flush()
        if i%400==0: print(i,round(time.time()-t),flush=True)
