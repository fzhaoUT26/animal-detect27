
@echo off
echo start 1...
python predict.py --weights "runs/detect/train/yolov13-2-C3SCS/weights/best.pt" --name "predict/predict_nolabels_noconf/yolov13-2-C3SCS"

echo start 2...
python predict.py --weights "runs/detect/train/yolov13-3-C3SCS-SimHyperACE/weights/best.pt" --name "predict/predict_nolabels_noconf/yolov13-3-C3SCS-SimHyperACE"

echo start 3...
python predict.py --weights "runs/detect/train/yolov13-4-C3SCS-SimHyperACE-DCLA/weights/best.pt" --name "predict/predict_nolabels_noconf/yolov13-4-C3SCS-SimHyperACE-DCLA"

echo end
pause



