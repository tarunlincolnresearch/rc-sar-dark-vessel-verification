from ultralytics import YOLO
W = {'y11s': 'runs/yolo11s_15659/weights/best.pt', 'y11m': 'v2/runs/v2_15729/weights/last.pt'}
for tag, w in W.items():
    for s in (512, 640, 768, 896, 1024):
        r = YOLO(w).val(data='data/yolo_provided/data.yaml', split='test', imgsz=s, batch=16, conf=0.001, iou=0.7,
                        save_json=True, plots=False, project='runs/scale_test', name=f'{tag}_{s}', exist_ok=True, verbose=False)
        print(f'RESULT {tag} imgsz={s}: AP50={r.box.map50:.4f} AP50-95={r.box.map:.4f} AP75={r.box.map75:.4f} P={r.box.mp:.4f} R={r.box.mr:.4f}', flush=True)
