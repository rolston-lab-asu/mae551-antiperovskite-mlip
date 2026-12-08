import json,sys,collections
sys.path.insert(0,'scripts')
from collections import Counter,defaultdict
import numpy as np
order=["Li","Na","K","O","S","Se","Te","H","B","C","N","F","Cl","Br","I"]
from math import gcd
from functools import reduce
def comp(sp):
    c=Counter(sp);g=reduce(gcd,c.values());c={k:v//g for k,v in c.items()}
    return "".join(f"{e}{c[e] if c[e]>1 else ''}" for e in order if e in c)
by=defaultdict(list)
for l in open('data/frames.jsonl'):
    fr=json.loads(l)
    if 'aimd' in fr['run']: continue
    by[fr['run']].append((fr['step'],comp(fr['species']),float(np.linalg.norm(np.array(fr['forces']),axis=1).max())))
FAM={
'F1 Na3OX':['Na3OCl','Na3OBr','Na3OI','Na3OF'],
'F2 Na3SX':['Na3SCl','Na3SBr','Na3SI'],
'F3 Na3SeX':['Na3SeCl','Na3SeBr','Na3SeI'],
'F4 Na3TeX':['Na3TeCl','Na3TeBr','Na3TeI'],
'F5 Li3OX':['Li3OCl','Li3OBr','Li3OI'],
'F6 K3OX':['K3OCl','K3OBr','K3OI'],
'F7 K2OHX':['K2OHCl','K2OHBr','K2OHI'],
'F8 Na2OHX':['Na2OHCl','Na2OHBr','Na2OHI'],
'F10 SCN':['Na3OSCN','Na3S2CN','Na2OSHCN'],
}
allc=set(c for r in by.values() for _,c,_ in r)
refs={'K2O','KBr','KCl','KI','KOH','Li2O','LiBr','LiCl','LiI','Na2O','Na2S','Na2Se','Na2Te','NaBF4','NaBr','NaCN','NaCl','NaF','NaH','NaH2N','NaH4B','NaI','NaO2N','NaO3N','NaOH','NaSCN'}
used=set(x for v in FAM.values() for x in v)
FAM['F9 non-SCN anion variants']=['Na2O3HN','Na2O4HN','Na2OH3N','Na2OH5B','Na2OHBF4','Na2OHCN','Na3O2H','Na3O2SN','Na3O3N','Na3O3SN','Na3O4N','Na3OBF4','Na3OCN','Na3OH','Na3OH2N','Na3OH4B','Na3SBF4']
from itertools import chain
targets=list(chain.from_iterable(FAM.values()))
assert len(targets)==len(set(targets)) and not set(targets)&refs and set(targets)|refs==allc
assert (len(targets),len(refs),len(allc))==(45,26,71),(len(targets),len(refs),len(allc))
rows=[]
for fam,cs in FAM.items():
    cs=set(cs); pool=gap=idt=0; ft=ff=fm=fmf=0; runs=0
    for run,fr in by.items():
        fr.sort(); c=fr[0][1]; n=len(fr)
        if c in cs:
            runs+=1; ft+=n; ff+=sum(1 for *_,m in fr if m>1e-3)
            if n==1: keep=fr
            elif n>=5: keep=fr[int(round(.8*n)):]
            else: keep=[]
            fm+=len(keep); fmf+=sum(1 for *_,m in keep if m>1e-3)
            continue
        if n==1: idt+=1; continue
        if n<5: pool+=n; continue
        i70,i80=int(round(.7*n)),int(round(.8*n)); pool+=i70; gap+=i80-i70; idt+=n-i80
    rows.append((fam,len(cs),runs,ft,ff,fm,fmf,pool,idt))
print(f"{'family':22s} ncomp runs  frames force_fr matched matched_force pool_after seen_test")
for r in rows: print(f"{r[0]:22s} {r[1]:5d} {r[2]:4d} {r[3]:7d} {r[4]:8d} {r[5]:7d} {r[6]:13d} {r[7]:10d} {r[8]:9d}")
