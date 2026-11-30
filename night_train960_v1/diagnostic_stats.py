"""Recall and error diagnostics by pedestrian height (not an AP implementation)."""
import numpy as np


CONFIDENCES = (0.10, 0.25)
HEIGHT_BINS = ((0, 32, 'h_lt32'), (32, 64, 'h_32_64'),
               (64, 128, 'h_64_128'), (128, float('inf'), 'h_ge128'))


def box_array(boxes):
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


def iou_matrix(gt, pred):
    gt, pred = box_array(gt), box_array(pred)
    lt = np.maximum(gt[:, None, :2], pred[None, :, :2])
    rb = np.minimum(gt[:, None, 2:], pred[None, :, 2:])
    inter = np.maximum(rb - lt, 0).prod(axis=2)
    ga = np.maximum(gt[:, 2:] - gt[:, :2], 0).prod(axis=1)
    pa = np.maximum(pred[:, 2:] - pred[:, :2], 0).prod(axis=1)
    return inter / np.maximum(ga[:, None] + pa[None, :] - inter, 1e-12)


def match_by_confidence(iou, scores, threshold):
    """Match predictions to GT one-to-one in descending confidence order."""
    gt_match = np.full(iou.shape[0], -1, dtype=np.int64)
    pred_match = np.full(iou.shape[1], -1, dtype=np.int64)
    for pi in np.argsort(-np.asarray(scores), kind='stable'):
        available = np.flatnonzero((gt_match < 0) & (iou[:, pi] >= threshold))
        if available.size:
            gi = available[np.argmax(iou[available, pi])]
            gt_match[gi], pred_match[pi] = pi, gi
    return gt_match, pred_match


def summarize_record(record, confidence):
    gt = box_array(record['gt_xyxy'])
    pred = np.asarray(record['pred_xyxy_conf'], dtype=np.float64).reshape(-1, 5)
    pred = pred[pred[:, 4] >= confidence]
    overlaps = iou_matrix(gt, pred[:, :4])
    gt50, pred50 = match_by_confidence(overlaps, pred[:, 4], .50)
    gt75, pred75 = match_by_confidence(overlaps, pred[:, 4], .75)
    best_gt = overlaps.max(axis=1) if len(pred) else np.zeros(len(gt))
    best_pred = overlaps.max(axis=0) if len(gt) else np.zeros(len(pred))
    heights = gt[:, 3] - gt[:, 1]
    row = dict(name=record['name'], confidence=confidence, gt=len(gt), predictions=len(pred),
               tp50=int((gt50 >= 0).sum()), tp75=int((gt75 >= 0).sum()),
               fp50=int((pred50 < 0).sum()), fn50=int((gt50 < 0).sum()))
    row['fn_no_overlap_ge_0p1'] = int(((gt50 < 0) & (best_gt < .1)).sum())
    row['fn_overlap_0p1_to_0p5'] = int(((gt50 < 0) & (best_gt >= .1) & (best_gt < .5)).sum())
    row['fn_match_conflict_ge_0p5'] = int(((gt50 < 0) & (best_gt >= .5)).sum())
    row['fp_background_candidate'] = int(((pred50 < 0) & (best_pred < .1)).sum())
    row['fp_localization_candidate'] = int(((pred50 < 0) & (best_pred >= .1) & (best_pred < .5)).sum())
    row['fp_duplicate_or_conflict'] = int(((pred50 < 0) & (best_pred >= .5)).sum())
    row['negative_image'] = int(len(gt) == 0)
    row['negative_image_with_fp'] = int(len(gt) == 0 and len(pred) > 0)
    row['negative_image_fp'] = len(pred) if len(gt) == 0 else 0
    for low, high, label in HEIGHT_BINS:
        mask = (heights >= low) & (heights < high)
        row[label + '_gt'] = int(mask.sum())
        row[label + '_tp50'] = int((mask & (gt50 >= 0)).sum())
        row[label + '_tp75'] = int((mask & (gt75 >= 0)).sum())
    details = []
    for gi, box in enumerate(gt):
        label = next(label for low, high, label in HEIGHT_BINS if low <= heights[gi] < high)
        details.append(dict(name=record['name'], confidence=confidence, gt_index=gi,
                            x1=float(box[0]), y1=float(box[1]), x2=float(box[2]), y2=float(box[3]),
                            height_original_px=float(heights[gi]), height_bin=label,
                            detected_iou50=int(gt50[gi] >= 0), detected_iou75=int(gt75[gi] >= 0),
                            best_iou_any_prediction=float(best_gt[gi])))
    return row, details


def safe_ratio(a, b):
    return float(a / b) if b else None


def summarize(records, model, image_size):
    image_rows, gt_rows, summary_rows = [], [], []
    for confidence in CONFIDENCES:
        rows = []
        for record in records:
            row, details = summarize_record(record, confidence)
            row = dict(model=model, imgsz=image_size, **row)
            rows.append(row)
            gt_rows.extend(dict(model=model, imgsz=image_size, **x) for x in details)
        image_rows.extend(rows)
        numeric = [k for k in rows[0] if k not in {'model', 'imgsz', 'name', 'confidence'}]
        total = {k: sum(r[k] for r in rows) for k in numeric}
        total = dict(model=model, imgsz=image_size, confidence=confidence, images=len(rows), **total)
        total.update(precision_iou50=safe_ratio(total['tp50'], total['predictions']),
                     recall_iou50=safe_ratio(total['tp50'], total['gt']),
                     recall_iou75=safe_ratio(total['tp75'], total['gt']),
                     negative_image_fp_rate=safe_ratio(total['negative_image_with_fp'], total['negative_image']),
                     false_positives_per_negative_image=safe_ratio(total['negative_image_fp'], total['negative_image']))
        for _, _, label in HEIGHT_BINS:
            for suffix in ('50', '75'):
                total[label + '_recall' + suffix] = safe_ratio(total[label + '_tp' + suffix], total[label + '_gt'])
        summary_rows.append(total)
    return summary_rows, image_rows, gt_rows
