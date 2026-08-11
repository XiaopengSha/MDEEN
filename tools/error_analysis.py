import argparse
import csv
import datetime
import json
import os
import sys
import warnings
from collections import defaultdict

import cv2
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from nanodet.data.batch_process import stack_batch_img
from nanodet.data.collate import naive_collate
from nanodet.data.dataset import build_dataset
from nanodet.model.arch import build_model
from nanodet.util import cfg, load_config, load_model_weight, mkdir


class PrintLogger:
    def log(self, msg):
        print(msg)

    def info(self, msg):
        print(msg)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run NanoDet inference and export detection error cases."
    )
    parser.add_argument("--config", required=True, help="Config yml path.")
    parser.add_argument(
        "--model",
        default=None,
        help="Checkpoint path. Required unless --results-json is provided.",
    )
    parser.add_argument(
        "--results-json",
        default=None,
        help="Existing prediction json from tools/test.py or this script.",
    )
    parser.add_argument("--task", default="val", choices=["val", "test"])
    parser.add_argument("--out-dir", default=None, help="Directory to save reports.")
    parser.add_argument(
        "--img-path",
        default=None,
        help="Override cfg.data.val.img_path without editing the config file.",
    )
    parser.add_argument(
        "--ann-path",
        default=None,
        help="Override cfg.data.val.ann_path without editing the config file.",
    )
    parser.add_argument("--device", default=None, help="cuda:0, cuda:1 or cpu.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--score-thr",
        type=float,
        default=0.05,
        help="Confidence threshold for case analysis. Default follows NanoDet post_process.",
    )
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--loc-iou", type=float, default=0.1)
    parser.add_argument("--max-vis", type=int, default=100)
    parser.add_argument("--no-vis", action="store_true")
    parser.add_argument("--save-predictions", action="store_true")
    return parser.parse_args()


def xywh_to_xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def xyxy_to_xywh(box):
    return [box[0], box[1], box[2] - box[0], box[3] - box[1]]


def bbox_iou(box, boxes):
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    box = np.asarray(box, dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32)
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    iw = np.maximum(ix2 - ix1, 0.0)
    ih = np.maximum(iy2 - iy1, 0.0)
    inter = iw * ih
    area1 = max((box[2] - box[0]) * (box[3] - box[1]), 0.0)
    area2 = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 0.0)
    union = area1 + area2 - inter
    return inter / np.maximum(union, 1e-6)


def mkdirs(path):
    os.makedirs(path, exist_ok=True)
    return path


def get_output_dir(args):
    if args.out_dir:
        return args.out_dir
    name = os.path.splitext(os.path.basename(args.config))[0]
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join("workspace", "error_analysis", "{}_{}".format(name, stamp))


def build_loader(args):
    dataset = build_dataset(cfg.data.val, args.task)
    batch_size = args.batch_size or cfg.device.batchsize_per_gpu
    workers = args.workers if args.workers is not None else cfg.device.workers_per_gpu
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        collate_fn=naive_collate,
        drop_last=False,
    )
    return dataset, loader


def load_detector(args, device):
    model = build_model(cfg.model)
    ckpt = torch.load(args.model, map_location=lambda storage, loc: storage)
    if "state_dict" not in ckpt:
        raise KeyError("Checkpoint must contain a 'state_dict' key.")
    load_model_weight(model, ckpt, PrintLogger())
    if cfg.model.arch.backbone.name == "RepVGG":
        deploy_config = cfg.model
        deploy_config.defrost()
        deploy_config.arch.backbone.update({"deploy": True})
        deploy_config.freeze()
        deploy_model = build_model(deploy_config)
        from nanodet.model.backbone.repvgg import repvgg_det_model_convert

        model = repvgg_det_model_convert(model, deploy_model)
    return model.to(device).eval()


def preprocess_batch(batch, device):
    batch_imgs = batch["img"]
    if isinstance(batch_imgs, list):
        batch_imgs = [img.to(device) for img in batch_imgs]
        batch["img"] = stack_batch_img(batch_imgs, divisible=32)
    return batch


def run_inference(model, loader, device):
    results = {}
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            batch = preprocess_batch(batch, device)
            preds = model(batch["img"])
            dets = model.head.post_process(preds, batch)
            results.update(dets)
            if (idx + 1) % 20 == 0:
                print("Processed {} batches".format(idx + 1))
    return results


def load_results_json(path, dataset):
    with open(path, "r") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        return {
            int(img_id): {int(label): boxes for label, boxes in dets.items()}
            for img_id, dets in raw.items()
        }
    results = defaultdict(lambda: defaultdict(list))
    for det in raw:
        img_id = int(det["image_id"])
        cat_id = int(det["category_id"])
        if cat_id not in dataset.cat2label:
            continue
        label = dataset.cat2label[cat_id]
        box = xywh_to_xyxy(det["bbox"])
        score = float(det["score"])
        results[img_id][label].append(box + [score])
    return {img_id: dict(dets) for img_id, dets in results.items()}


def flatten_predictions(dets, score_thr):
    preds = []
    for label, boxes in dets.items():
        for box in boxes:
            if float(box[4]) < score_thr:
                continue
            preds.append(
                {
                    "label": int(label),
                    "bbox": [float(v) for v in box[:4]],
                    "score": float(box[4]),
                }
            )
    preds.sort(key=lambda x: x["score"], reverse=True)
    return preds


def summarize_predictions(results, dataset, score_thr):
    dataset_ids = {int(img_id) for img_id in dataset.img_ids}
    result_ids = {int(img_id) for img_id in results.keys()}
    raw_boxes = 0
    kept_boxes = 0
    max_score = 0.0
    for dets in results.values():
        for boxes in dets.values():
            raw_boxes += len(boxes)
            for box in boxes:
                score = float(box[4])
                max_score = max(max_score, score)
                if score >= score_thr:
                    kept_boxes += 1
    overlap_ids = dataset_ids & result_ids
    print(
        "Prediction diagnostics: images_with_predictions={}, dataset_images={}, "
        "matched_image_ids={}, raw_boxes={}, boxes_after_score_thr={}, max_score={:.4f}".format(
            len(result_ids),
            len(dataset_ids),
            len(overlap_ids),
            raw_boxes,
            kept_boxes,
            max_score,
        )
    )
    if raw_boxes > 0 and kept_boxes == 0:
        warnings.warn(
            "All predictions are filtered by --score-thr. Try a lower threshold, "
            "for example --score-thr 0.01."
        )
    if len(result_ids) > 0 and len(overlap_ids) == 0:
        warnings.warn(
            "Prediction image_id values do not match dataset annotation image ids. "
            "Please make sure --results-json and --ann-path come from the same split."
        )


def get_gt(dataset, idx):
    img_info = dataset.get_per_img_info(idx)
    ann = dataset.get_img_annotation(idx)
    gts = []
    for gt_idx, (bbox, label) in enumerate(zip(ann["bboxes"], ann["labels"])):
        gts.append(
            {
                "gt_idx": gt_idx,
                "label": int(label),
                "bbox": [float(v) for v in bbox],
            }
        )
    return img_info, gts


def class_name(class_names, label):
    if 0 <= label < len(class_names):
        return class_names[label]
    return str(label)


def analyze_image(preds, gts, img_info, class_names, args):
    matched_gt = {}
    pred_records = []
    case_records = []
    gt_boxes = [g["bbox"] for g in gts]
    gt_labels = [g["label"] for g in gts]

    for pred_idx, pred in enumerate(preds):
        same_candidates = [
            (gt_idx, gt)
            for gt_idx, gt in enumerate(gts)
            if gt["label"] == pred["label"] and gt_idx not in matched_gt
        ]
        if same_candidates:
            ious = bbox_iou(pred["bbox"], [gt["bbox"] for _, gt in same_candidates])
            best_pos = int(np.argmax(ious))
            best_iou = float(ious[best_pos])
            best_gt_idx, best_gt = same_candidates[best_pos]
        else:
            best_iou = 0.0
            best_gt_idx, best_gt = None, None

        if best_gt is not None and best_iou >= args.match_iou:
            matched_gt[best_gt_idx] = pred_idx
            pred_records.append(
                {
                    "type": "true_positive",
                    "pred": pred,
                    "gt": best_gt,
                    "iou": best_iou,
                }
            )
            continue

        all_ious = bbox_iou(pred["bbox"], gt_boxes)
        if len(all_ious) > 0:
            max_any_idx = int(np.argmax(all_ious))
            max_any_iou = float(all_ious[max_any_idx])
            max_same_iou = 0.0
            max_same_idx = None
            for gt_idx, (iou, label) in enumerate(zip(all_ious, gt_labels)):
                if label == pred["label"] and iou > max_same_iou:
                    max_same_iou = float(iou)
                    max_same_idx = gt_idx
        else:
            max_any_idx = None
            max_any_iou = 0.0
            max_same_iou = 0.0
            max_same_idx = None

        if max_same_iou >= args.match_iou and max_same_idx in matched_gt:
            case_type = "duplicate"
            ref_gt = gts[max_same_idx]
            ref_iou = max_same_iou
        elif (
            max_any_idx is not None
            and max_any_iou >= args.match_iou
            and gt_labels[max_any_idx] != pred["label"]
        ):
            case_type = "classification_error"
            ref_gt = gts[max_any_idx]
            ref_iou = max_any_iou
        elif max_same_iou >= args.loc_iou:
            case_type = "localization_error"
            ref_gt = gts[max_same_idx]
            ref_iou = max_same_iou
        else:
            case_type = "background_false_positive"
            ref_gt = None
            ref_iou = max_any_iou

        pred_records.append(
            {"type": case_type, "pred": pred, "gt": ref_gt, "iou": ref_iou}
        )
        case_records.append(
            make_case_record(img_info, case_type, pred, ref_gt, ref_iou, class_names)
        )

    for gt_idx, gt in enumerate(gts):
        if gt_idx in matched_gt:
            continue
        case_records.append(
            make_case_record(img_info, "missed", None, gt, 0.0, class_names)
        )

    return pred_records, case_records, matched_gt


def make_case_record(img_info, case_type, pred, gt, iou, class_names):
    pred_label = pred["label"] if pred is not None else None
    gt_label = gt["label"] if gt is not None else None
    return {
        "image_id": int(img_info["id"]),
        "file_name": img_info["file_name"],
        "case_type": case_type,
        "pred_label": pred_label,
        "pred_name": class_name(class_names, pred_label) if pred_label is not None else "",
        "gt_label": gt_label,
        "gt_name": class_name(class_names, gt_label) if gt_label is not None else "",
        "score": pred["score"] if pred is not None else "",
        "iou": iou,
        "pred_bbox": pred["bbox"] if pred is not None else "",
        "gt_bbox": gt["bbox"] if gt is not None else "",
    }


def update_class_stats(stats, record):
    case_type = record["case_type"]
    pred_label = record["pred_label"]
    gt_label = record["gt_label"]
    if case_type == "true_positive":
        stats[gt_label]["tp"] += 1
    elif case_type == "missed":
        stats[gt_label]["missed"] += 1
    elif case_type == "classification_error":
        stats[pred_label]["classification_fp"] += 1
        stats[gt_label]["classification_fn"] += 1
    elif case_type == "localization_error":
        stats[pred_label]["localization_fp"] += 1
    elif case_type == "duplicate":
        stats[pred_label]["duplicate_fp"] += 1
    elif case_type == "background_false_positive":
        stats[pred_label]["background_fp"] += 1


def serialize_predictions(results, dataset):
    rows = []
    for img_id, dets in results.items():
        for label, boxes in dets.items():
            cat_id = dataset.cat_ids[int(label)]
            for box in boxes:
                rows.append(
                    {
                        "image_id": int(img_id),
                        "category_id": int(cat_id),
                        "bbox": [float(v) for v in xyxy_to_xywh(box[:4])],
                        "score": float(box[4]),
                    }
                )
    return rows


def write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def draw_box(img, bbox, color, text, thickness=2):
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    h, w = img.shape[:2]
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    if text:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.45
        txt_size = cv2.getTextSize(text, font, scale, 1)[0]
        y0 = max(y1 - txt_size[1] - 4, 0)
        cv2.rectangle(img, (x1, y0), (x1 + txt_size[0] + 4, y0 + txt_size[1] + 4), color, -1)
        cv2.putText(img, text, (x1 + 2, y0 + txt_size[1] + 1), font, scale, (255, 255, 255), 1)


def save_visualization(dataset, img_info, pred_records, case_records, class_names, out_path):
    img_path = os.path.join(dataset.img_path, img_info["file_name"])
    img = cv2.imread(img_path)
    if img is None:
        warnings.warn("Can not read image: {}".format(img_path))
        return False

    for record in pred_records:
        pred = record["pred"]
        gt = record["gt"]
        case_type = record["type"]
        if case_type == "true_positive":
            color = (255, 128, 0)
        elif case_type == "classification_error":
            color = (0, 0, 255)
        elif case_type == "localization_error":
            color = (0, 165, 255)
        elif case_type == "duplicate":
            color = (255, 0, 255)
        else:
            color = (0, 0, 180)
        text = "{} {:.2f}".format(class_name(class_names, pred["label"]), pred["score"])
        draw_box(img, pred["bbox"], color, text, thickness=2)
        if gt is not None and case_type != "true_positive":
            draw_box(
                img,
                gt["bbox"],
                (0, 180, 0),
                "GT {}".format(class_name(class_names, gt["label"])),
                thickness=1,
            )

    for record in case_records:
        if record["case_type"] == "missed":
            draw_box(
                img,
                record["gt_bbox"],
                (0, 255, 0),
                "MISS {}".format(record["gt_name"]),
                thickness=2,
            )

    mkdirs(os.path.dirname(out_path))
    return cv2.imwrite(out_path, img)


def main(args):
    load_config(cfg, args.config)
    cfg.defrost()
    cfg.update({"test_mode": args.task})
    if args.img_path is not None:
        cfg.data.val.img_path = args.img_path
    if args.ann_path is not None:
        cfg.data.val.ann_path = args.ann_path
    cfg.freeze()

    if args.results_json is None and args.model is None:
        raise ValueError("--model is required when --results-json is not provided.")

    out_dir = get_output_dir(args)
    mkdir(0, out_dir)
    vis_dir = mkdirs(os.path.join(out_dir, "vis"))

    dataset, loader = build_loader(args)
    class_names = dataset.class_names

    if args.results_json:
        print("Loading predictions from {}".format(args.results_json))
        results = load_results_json(args.results_json, dataset)
    else:
        device_name = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        device = torch.device(device_name)
        print("Running inference on {}".format(device))
        model = load_detector(args, device)
        results = run_inference(model, loader, device)

    summarize_predictions(results, dataset, args.score_thr)

    if args.save_predictions:
        write_json(
            os.path.join(out_dir, "predictions_coco.json"),
            serialize_predictions(results, dataset),
        )

    image_rows = []
    case_rows = []
    class_stats = defaultdict(lambda: defaultdict(int))
    vis_candidates = []
    total_counts = defaultdict(int)

    for idx in range(len(dataset)):
        img_info, gts = get_gt(dataset, idx)
        img_id = int(img_info["id"])
        preds = flatten_predictions(results.get(img_id, {}), args.score_thr)
        pred_records, image_cases, matched_gt = analyze_image(
            preds, gts, img_info, class_names, args
        )

        for gt in gts:
            class_stats[gt["label"]]["gt"] += 1
        for record in pred_records:
            update_class_stats(
                class_stats,
                make_case_record(
                    img_info,
                    record["type"],
                    record["pred"],
                    record["gt"],
                    record["iou"],
                    class_names,
                ),
            )
        for record in image_cases:
            if record["case_type"] == "missed":
                update_class_stats(class_stats, record)

        counts = defaultdict(int)
        for record in pred_records:
            counts[record["type"]] += 1
        for record in image_cases:
            if record["case_type"] == "missed":
                counts["missed"] += 1
        for key, value in counts.items():
            total_counts[key] += value

        error_score = (
            counts["missed"] * 3
            + counts["classification_error"] * 2
            + counts["localization_error"] * 2
            + counts["background_false_positive"]
            + counts["duplicate"]
        )
        row = {
            "image_id": img_id,
            "file_name": img_info["file_name"],
            "num_gt": len(gts),
            "num_pred": len(preds),
            "true_positive": counts["true_positive"],
            "missed": counts["missed"],
            "classification_error": counts["classification_error"],
            "localization_error": counts["localization_error"],
            "duplicate": counts["duplicate"],
            "background_false_positive": counts["background_false_positive"],
            "error_score": error_score,
        }
        image_rows.append(row)
        case_rows.extend(image_cases)

        if error_score > 0:
            vis_candidates.append((error_score, img_info, pred_records, image_cases))

    image_rows.sort(key=lambda x: x["error_score"], reverse=True)
    case_rows.sort(key=lambda x: (x["image_id"], x["case_type"]))

    class_rows = []
    for label, name in enumerate(class_names):
        stat = class_stats[label]
        fp = (
            stat["classification_fp"]
            + stat["localization_fp"]
            + stat["duplicate_fp"]
            + stat["background_fp"]
        )
        tp = stat["tp"]
        gt = stat["gt"]
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / gt if gt > 0 else 0.0
        class_rows.append(
            {
                "label": label,
                "class_name": name,
                "gt": gt,
                "tp": tp,
                "missed": stat["missed"],
                "classification_fp": stat["classification_fp"],
                "classification_fn": stat["classification_fn"],
                "localization_fp": stat["localization_fp"],
                "duplicate_fp": stat["duplicate_fp"],
                "background_fp": stat["background_fp"],
                "precision": "{:.6f}".format(precision),
                "recall": "{:.6f}".format(recall),
            }
        )

    write_csv(
        os.path.join(out_dir, "image_summary.csv"),
        image_rows,
        [
            "image_id",
            "file_name",
            "num_gt",
            "num_pred",
            "true_positive",
            "missed",
            "classification_error",
            "localization_error",
            "duplicate",
            "background_false_positive",
            "error_score",
        ],
    )
    write_csv(
        os.path.join(out_dir, "case_details.csv"),
        case_rows,
        [
            "image_id",
            "file_name",
            "case_type",
            "pred_label",
            "pred_name",
            "gt_label",
            "gt_name",
            "score",
            "iou",
            "pred_bbox",
            "gt_bbox",
        ],
    )
    write_csv(
        os.path.join(out_dir, "class_summary.csv"),
        class_rows,
        [
            "label",
            "class_name",
            "gt",
            "tp",
            "missed",
            "classification_fp",
            "classification_fn",
            "localization_fp",
            "duplicate_fp",
            "background_fp",
            "precision",
            "recall",
        ],
    )
    write_json(
        os.path.join(out_dir, "summary.json"),
        {
            "config": args.config,
            "model": args.model,
            "results_json": args.results_json,
            "task": args.task,
            "score_thr": args.score_thr,
            "match_iou": args.match_iou,
            "loc_iou": args.loc_iou,
            "num_images": len(dataset),
            "num_error_images": len(vis_candidates),
            "counts": dict(total_counts),
            "class_names": class_names,
        },
    )

    if not args.no_vis and args.max_vis > 0:
        vis_candidates.sort(key=lambda x: x[0], reverse=True)
        for rank, (_, img_info, pred_records, image_cases) in enumerate(
            vis_candidates[: args.max_vis], start=1
        ):
            stem = os.path.splitext(os.path.basename(img_info["file_name"]))[0]
            out_path = os.path.join(vis_dir, "{:04d}_{}_{}.jpg".format(rank, img_info["id"], stem))
            save_visualization(dataset, img_info, pred_records, image_cases, class_names, out_path)

    print("Saved error analysis to {}".format(os.path.abspath(out_dir)))


if __name__ == "__main__":
    main(parse_args())
