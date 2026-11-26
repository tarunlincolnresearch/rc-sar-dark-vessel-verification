import time, glob, cv2, torch
from ultralytics import YOLO
ims = [cv2.imread(f) for f in sorted(glob.glob('data/yolo_provided/images/test/*.jpg'))[:50]]
for n, w in [('YOLO11s', 'runs/yolo11s_15659/weights/best.pt'), ('YOLO11m', 'v2/runs/v2_15729/weights/last.pt')]:
    m = YOLO(w); from ultralytics.utils.torch_utils import get_flops; info = (None, sum(p.numel() for p in m.model.parameters()), None, get_flops(m.model, 640))
    print(f'{n}: params {info[1]/1e6:.2f}M | GFLOPs {info[3]:.1f} @640 = {info[3]*(1024/640)**2:.1f} @1024', flush=True)
    for dev, k in [('0', 200), ('cpu', 20)]:
        for i in range(10): m.predict(ims[i % 50], imgsz=1024, device=dev, verbose=False)
        if dev == '0': torch.cuda.synchronize()
        t = time.perf_counter()
        for i in range(k): r = m.predict(ims[i % 50], imgsz=1024, device=dev, verbose=False)
        if dev == '0': torch.cuda.synchronize()
        dt = (time.perf_counter() - t) / k
        print(f'  {"GPU A6000" if dev=="0" else "CPU 8-core"}: end-to-end {dt*1e3:.1f} ms/tile ({1/dt:.1f} FPS) | network-only {r[0].speed["inference"]:.1f} ms', flush=True)
