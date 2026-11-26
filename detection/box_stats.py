import sys
from pathlib import Path
import numpy as np
from PIL import Image

root = Path(sys.argv[1])
print(f"{'split':<7}{'imgs':>7}{'boxes':>7}{'b/img':>7} | "
      f"{'w_px p50':>9}{'h_px p50':>9}{'ar p50':>8} | "
      f"{'w p25':>7}{'w p75':>7}{'h p25':>7}{'h p75':>7} | {'area p50':>9}")
for s in ("train", "val", "test"):
    ld = root/"labels"/s
    idd = root/"images"/s
    if not ld.is_dir():
        continue
    ws, hs = [], []
    nimg = nbox = 0
    dims = {}
    for lp in sorted(ld.glob("*.txt")):
        nimg += 1
        if nimg <= 40:
            ip = next((idd/f"{lp.stem}{e}" for e in (".jpg", ".png")
                       if (idd/f"{lp.stem}{e}").exists()), None)
            if ip:
                with Image.open(ip) as im:
                    dims[im.size] = dims.get(im.size, 0) + 1
        for ln in lp.read_text().splitlines():
            p = ln.split()
            if len(p) < 5:
                continue
            nbox += 1
            ws.append(float(p[3])*1024)
            hs.append(float(p[4])*1024)
    w, h = np.array(ws), np.array(hs)
    ar = h/np.maximum(w, 1e-9)
    q = lambda a, p: round(float(np.percentile(a, p)), 1)
    print(f"{s:<7}{nimg:>7}{nbox:>7}{nbox/max(nimg,1):>7.2f} | "
          f"{q(w,50):>9}{q(h,50):>9}{q(ar,50):>8.2f} | "
          f"{q(w,25):>7}{q(w,75):>7}{q(h,25):>7}{q(h,75):>7} | {q(w*h,50):>9}")
    print(f"       image sizes (first 40): {dims}")
