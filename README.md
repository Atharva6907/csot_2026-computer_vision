# CSoT'26 Computer Vision Track — IIT Delhi CAIC Summer of Tech 2026

Weekly progression through computer vision fundamentals to a final multi-object tracking pipeline for dense crowd detection, built as part of DevClub IIT Delhi's CSoT'26.

## Week-by-Week Progress

### Foundations: Neural Networks & CNNs
- Built neural networks from scratch to understand core deep learning fundamentals
- Built a custom VGG-inspired CNN and a from-scratch ResNet-18 on the EuroSAT dataset (10-class satellite imagery, 64×64), reaching 98.17% validation accuracy
- Training setup: AdamW optimizer, CosineAnnealingLR with warmup, label smoothing (0.1), best-checkpoint saving

### Transfer Learning
- Explored transfer learning with pretrained models, comparing frozen-head vs. full fine-tuning variants
- Identified and worked around a BatchNorm running-stats subtlety when freezing layers with `requires_grad=False`

### Object Detection
- Moved to object detection using YOLO and other pretrained models as a foundation for downstream tracking

### Multi-Object Tracking — Week 4
- Built SORT from scratch (Kalman Filter for motion prediction + Hungarian Algorithm for detection-to-track assignment)
- Built ByteTrack from scratch to handle low-confidence detections and occlusion
- Best result: 40 ID switches at `track_thresh=0.5`

### Final Pipeline — Dense Crowd Detection
- Combined YOLOv8 detection with Kalman Filter–based tracking (BoT-SORT/ByteTrack) for pedestrian tracking across multi-sequence crowd benchmark data
- Improved tracking recall using SAHI (sliced inference) and threshold tuning
- Evaluated using the leaderboard metric: (2×IDF1 + HOTA) / 3
- Output in MOT format (10-column tracking files)

## Tech Stack
Python, PyTorch, YOLOv8, ByteTrack, OpenCV, NumPy, SciPy (Hungarian Algorithm)
