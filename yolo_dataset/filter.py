import fiftyone as fo
import fiftyone.utils.yolo as fouy

# 1) 从 YOLO 标注导入数据集
dataset = fouy.load_yolo_detection_dataset(
    dataset_dir="datasets/your_yolo_ds",
    split="train",                 # or "val"
    classes=["classA","classB",...],
    label_field="ground_truth"     # 存放 GT 的字段名
)

# 2) 加载模型预测（先用 yolo predict 生成预测 JSON/TXT，再读入）
# 假设你已把预测解析成 FiftyOne 的 Detections()，字段名用 "predictions"
# 示例：sample["predictions"] = fo.Detections(detections=[...]); sample.save()

# COCO 风格评测（支持 IoU 门槛扫描）
results = dataset.evaluate_detections(
    "predictions",
    gt_field="ground_truth",
    eval_key="eval",
    iou=0.5,  # 或者 0.75 / 0.5:0.95 自己循环
)

# 视图：只看漏检（FN）
view_fn = dataset.filter_labels("ground_truth", fo.ViewField("eval") == "fn")

# 视图：只看误检（FP）
view_fp = dataset.filter_labels("predictions", fo.ViewField("eval") == "fp")

# 视图：低 IoU（匹配到了但不准）
view_low_iou = dataset.filter_labels(
    "predictions", fo.ViewField("eval_iou") < 0.5
)
