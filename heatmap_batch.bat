@echo off
echo start 1...
python heatmap_batch.py --weights "runs/detect/train/yolov13-2-C3SCS/weights/best.pt" --name "heatmap" --subdir2 "yolov13-2-C3SCS" --show_result --show_target_labels --show_target_labels_conf

echo start 2...
python heatmap_batch.py --weights "runs/detect/train/yolov13-3-C3SCS-SimHyperACE/weights/best.pt" --name "heatmap" --subdir2 "yolov13-3-C3SCS-SimHyperACE" --show_result --show_target_labels --show_target_labels_conf

echo start 3...
python heatmap_batch.py --weights "runs/detect/train/yolov13-4-C3SCS-SimHyperACE-DCLA/weights/best.pt" --name "heatmap" --subdir2 "yolov13-4-C3SCS-SimHyperACE-DCLA" --show_result --show_target_labels --show_target_labels_conf

echo start 4...
python heatmap_batch.py --weights "runs/detect/train/yolov13-2-C3SCS/weights/best.pt" --name "heatmap_nolabels_noconf" --subdir2 "yolov13-2-C3SCS"

echo start 5...
python heatmap_batch.py --weights "runs/detect/train/yolov13-3-C3SCS-SimHyperACE/weights/best.pt" --name "heatmap_nolabels_noconf" --subdir2 "yolov13-3-C3SCS-SimHyperACE"

echo start 6...
python heatmap_batch.py --weights "runs/detect/train/yolov13-4-C3SCS-SimHyperACE-DCLA/weights/best.pt" --name "heatmap_nolabels_noconf" --subdir2 "yolov13-4-C3SCS-SimHyperACE-DCLA"

echo end
pause