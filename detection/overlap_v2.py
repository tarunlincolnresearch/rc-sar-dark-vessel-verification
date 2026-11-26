import re, collections, numpy as np
from pathlib import Path
from PIL import Image
R = Path('data/RCShip-1.0'); T = 1024
def ids(s):
    out=[]
    for l in open(R/f'ImageSets/Main/{s}.txt'):
        l=l.strip().replace('\\','/')
        if l: out.append(re.sub(r'\D','',l.split('/')[-1].rsplit('.',1)[0]))
    return out
info, bad = {}, []
for f in (R/'SubAnnotations').glob('*.xml'):
    t = f.read_text(errors='replace')
    fn = (re.search(r'<filename>(.*?)</filename>', t, re.S) or [None,''])[1].strip()
    p = re.search(r'(S1[AB]_\S+?_\d{6}_[0-9A-F]{6}_[0-9A-F]{4})', fn)
    b = re.search(r'_b(\d+)', fn)
    xy = re.search(r'__(\d+)_+(\d+)\.\w+$', fn)
    boxes = [tuple(map(int,m)) for m in re.findall(r'<xmin>(\d+)</xmin>\s*<ymin>(\d+)</ymin>\s*<xmax>(\d+)</xmax>\s*<ymax>(\d+)</ymax>', t)]
    if not (p and b and xy): bad.append((f.stem, fn)); continue
    info[f.stem] = dict(prod=p[1], burst=b[1], x=int(xy[1]), y=int(xy[2]), boxes=boxes, fn=fn)
print(f'parsed {len(info)} xml, unparsed {len(bad)}'); [print('  unparsed:',*x) for x in bad[:5]]
S = {s: [i for i in ids(s) if i in info] for s in ('train','val','test')}
for s in S: print(f'{s}: {len(ids(s))} listed, {len(S[s])} parsed, products {len({info[i]["prod"] for i in S[s]})}, boxes {sum(len(info[i]["boxes"]) for i in S[s])}')
idx = collections.defaultdict(list)
for i in S['train']: idx[(info[i]['prod'], info[i]['burst'])].append(i)
def ov(a, c):
    ox = max(0, min(a['x'],c['x'])+T - max(a['x'],c['x'])); oy = max(0, min(a['y'],c['y'])+T - max(a['y'],c['y']))
    return ox*oy/(T*T)
for s in ('val','test'):
    pt = {info[i]['prod'] for i in S['train']}; ps = {info[i]['prod'] for i in S[s]}
    print(f'\n=== train vs {s}: shared products {len(pt & ps)} of {len(ps)}')
    mx, partner = {}, {}
    for i in S[s]:
        cands = idx.get((info[i]['prod'], info[i]['burst']), [])
        best = max(((ov(info[i], info[j]), j) for j in cands), default=(0, None))
        mx[i], partner[i] = best
    bins = [('0%',lambda v:v==0),('0-25%',lambda v:0<v<.25),('25-50%',lambda v:.25<=v<.5),('50-99%',lambda v:.5<=v<1),('100%',lambda v:v>=1)]
    for name, fnc in bins:
        k = [i for i in S[s] if fnc(mx[i])]
        print(f'  max overlap {name:>7}: {len(k):5d} tiles, {sum(len(info[i]["boxes"]) for i in k):5d} boxes')
    if s == 'test':
        clean = [i for i in S[s] if mx[i] == 0]
        open('data/clean_test_ids.txt','w').write('\n'.join(clean))
        print(f'  -> wrote {len(clean)} zero-overlap test ids to data/clean_test_ids.txt')
        full = sorted([i for i in S[s] if mx[i] >= 1], key=int)[:4]
        for i in full:
            j = partner[i]
            a = np.asarray(Image.open(R/f'JPEGSubImages/{i}.jpg').convert('L'), float)
            c = np.asarray(Image.open(R/f'JPEGSubImages/{j}.jpg').convert('L'), float)
            r = np.corrcoef(a.ravel(), c.ravel())[0,1]
            print(f'\n  test#{i} vs train#{j} | {info[i]["prod"][17:32]} b{info[i]["burst"]} ({info[i]["x"]},{info[i]["y"]})')
            print(f'    pixel corr {r:.3f}  mean|diff| {np.abs(a-c).mean():.1f}')
            print(f'    test boxes  {info[i]["boxes"]}\n    train boxes {info[j]["boxes"]}')
