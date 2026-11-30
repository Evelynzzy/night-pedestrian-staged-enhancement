"""Validator that also captures predicted boxes for diagnostics; AP is unchanged."""
from pathlib import Path
import numpy as np
import torch
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import ops


class CaptureValidator(DetectionValidator):
    def __init__(self, *args, capture_sink, **kwargs):
        self.capture_sink = capture_sink
        super().__init__(*args, **kwargs)

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for i, prediction in enumerate(preds):
            item = self._prepare_batch(i, batch)
            if item['cls'].numel() and torch.any(item['cls'] != 0):
                raise RuntimeError('Expected only the pedestrian class in GT.')
            if prediction['cls'].numel() and torch.any(prediction['cls'] != 0):
                raise RuntimeError('Expected only the pedestrian class in predictions.')
            gt = ops.scale_boxes(item['imgsz'], item['bboxes'].clone(),
                                 item['ori_shape'], item['ratio_pad']).float().cpu().numpy()
            boxes = ops.scale_boxes(item['imgsz'], prediction['bboxes'].clone(),
                                    item['ori_shape'], item['ratio_pad']).float().cpu().numpy()
            scores = prediction['conf'].float().cpu().numpy()[:, None]
            self.capture_sink.append(dict(name=Path(item['im_file']).name,
                                          original_hw=list(map(int, item['ori_shape'])),
                                          network_hw=list(map(int, item['imgsz'])),
                                          gt_xyxy=gt.tolist(),
                                          pred_xyxy_conf=np.concatenate((boxes, scores), axis=1).tolist()))
