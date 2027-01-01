@echo off
echo start 1...
python get_fps.py --weights "runs/detect/train/yolo26n/weights/best.pt"

echo start 2...
python get_fps.py --weights "runs/detect/train/yolov13n/weights/best.pt"

echo start 3...
python get_fps.py --weights "runs/detect/train/yolo12n/weights/best.pt"

echo start 4...
python get_fps.py --weights "runs/detect/train/yolo11n/weights/best.pt"

echo start 5...
python get_fps.py --weights "runs/detect/train/yolov10n/weights/best.pt"

echo start 6...
python get_fps.py --weights "runs/detect/train/yolov9t/weights/best.pt"

echo start 7...
python get_fps.py --weights "runs/detect/train/yolov8n/weights/best.pt"

echo start 8...
python get_fps.py --weights "runs/detect/train/ghostnet/weights/best.pt"

echo start 9...
python get_fps.py --weights "runs/detect/train/yolo-worldv2/weights/best.pt"

echo start 10...
python get_fps.py --weights "runs/detect/train/rtdetr/weights/best.pt"

echo start 11...
python get_fps.py --weights "runs/detect/train/yolov13-2-C3SCS/weights/best.pt"

echo start 12...
python get_fps.py --weights "runs/detect/train/yolov13-3-C3SCS-SimHyperACE/weights/best.pt"

echo start 13...
python get_fps.py --weights "runs/detect/train/yolov13-4-C3SCS-SimHyperACE-DCLA/weights/best.pt"

echo end
pause


