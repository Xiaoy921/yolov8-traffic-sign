from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n.pt')

# 训练模型（交通标志数据集）
results = model.train(
    data='traffic_sign.yaml',
    epochs=100,
    batch=16,
    imgsz=640,
    device=0  # 使用GPU训练
)
