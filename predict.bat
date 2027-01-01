@echo off

echo start 2...
python predict.py --weights "runs/detect/train/yolov13-3-C3SCS-SimHyperACE/weights/best.pt" --name "predict/predict/yolov13-3-C3SCS-SimHyperACE"

echo start 3...
python predict.py --weights "runs/detect/train/yolov13-4-C3SCS-SimHyperACE-DCLA/weights/best.pt" --name "predict/predict/yolov13-4-C3SCS-SimHyperACE-DCLA"

echo end
pause


