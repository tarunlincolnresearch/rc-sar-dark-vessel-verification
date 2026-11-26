import re, collections, numpy as np
from pathlib import Path
from PIL import Image
R = Path('data/RCShip-1.0'); D = 128
def ids(s):
    return [re.sub(r'\D','',l.strip().replace('\\','/').split('/')[-1].rsplit('.',1)[0]) for l in open(R/f'ImageSets/Main/{s}.txt') if l.strip()]
info = {}
for f in (R/'SubAnnotations').glob('*.xml'):
    t = f.read_text(errors='replace')
    fn = (re.search(r'<filename>(.*?)</filename>', t, re.S) or [None,''])[1]
    p = re.search(r'(S1[AB]_\S+?_\d{6}_[0-9A-F]{6}_[0-9A-F]{4})', fn)
    bx = [tuple(map(int,m)) for m in re.findall(r'<xmin>(\d+)</xmin>\s*<ymin>(\d+)</ymin>\s*<xmax>(\d+)</xmax>\s*<ymax>(\d+)</ymax>', t)]
    if p: info[f.stem] = (p[1], bx)
S = {s: [i for i in ids(s) if i in info] for s in ('train','val','test')}
print({s: len(v) for s, v in S.items()})
def load(i):
    a = np.asarray(Image.open(R/f'JPEGSubImages/{i}.jpg').convert('L').resize((D,D), Image.BILINEAR), np.float32).ravel()
    a -= a.mean(); n = np.linalg.norm(a); return a/n if n > 0 else a
def boxmatch(A, B):
    if not A: return 1.0 if not B else 0.0
    def iou(a, b):
        ix = max(0, min(a[2],b[2])-max(a[0],b[0])); iy = max(0, min(a[3],b[3])-max(a[1],b[1])); i = ix*iy
        return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)
    return sum(any(iou(a,b) > 0.8 for b in B) for a in A)/len(A)
byprod = collections.defaultdict(list)
for i in S['train']: byprod[info[i][0]].append(i)
cache = {}
def vec(i):
    if i not in cache: cache[i] = load(i)
    return cache[i]
for s in ('val', 'test'):
    best = {}
    groups = collections.defaultdict(list)
    for i in S[s]: groups[info[i][0]].append(i)
    for prod, q in groups.items():
        tr = byprod.get(prod, [])
        if not tr:
            for i in q: best[i] = (0.0, None, 0.0)
            continue
        Bm = np.stack([vec(j) for j in tr]); Am = np.stack([load(i) for i in q])
        C = Am @ Bm.T
        for r, i in enumerate(q):
            k = int(C[r].argmax()); j = tr[k]
            best[i] = (float(C[r,k]), j, boxmatch(info[i][1], info[j][1]))
    c = np.array([v[0] for v in best.values()])
    print(f'\n=== {s} vs train ({len(best)} tiles) - best-match pixel correlation')
    for lo, hi in [(-1,.5),(.5,.8),(.8,.9),(.9,.95),(.95,.98),(.98,.995),(.995,1.01)]:
        k = [i for i,v in best.items() if lo <= v[0] < hi]
        bm = sum(best[i][2] == 1.0 for i in k)
        print(f'  corr [{lo:5.3f},{hi:5.3f}): {len(k):5d} tiles | of which all boxes identical: {bm:5d}')
    dup = {i for i,v in best.items() if v[0] >= .98 and v[2] == 1.0}
    near = {i for i,v in best.items() if v[0] >= .95 or v[2] == 1.0}
    nb = lambda K: sum(len(info[i][1]) for i in K)
    print(f'  confirmed duplicates (corr>=.98 & same boxes): {len(dup)} tiles, {nb(dup)} boxes')
    print(f'  near-duplicates (corr>=.95 or same boxes):    {len(near)} tiles, {nb(near)} boxes')
    if s == 'test':
        L = [i for i in S['test'] if i not in dup]; St = [i for i in S['test'] if i not in near]
        open('data/clean_test_lenient.txt','w').write('\n'.join(L))
        open('data/clean_test_strict.txt','w').write('\n'.join(St))
        print(f'  -> clean_test_lenient.txt: {len(L)} tiles, {nb(L)} boxes')
        print(f'  -> clean_test_strict.txt : {len(St)} tiles, {nb(St)} boxes')
