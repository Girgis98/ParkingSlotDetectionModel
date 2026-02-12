import torch
from torchmetrics import Metric

class ParkingMetrics(Metric):
    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)

        self.add_state("tp", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("fp", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("fn", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("tn", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        # preds, target: (B, 6, 16, 16)

        # Permute to (B, H, W, 6)
        preds = preds.permute(0, 2, 3, 1)
        target = target.permute(0, 2, 3, 1)

        # Target Positive Mask (Confidence > 0, since target is 0.5)
        target_pos_mask = target[..., 0] > 0
        target_neg_mask = ~target_pos_mask

        # Predicted Positive Mask
        pred_pos_mask = preds[..., 0] > 0

        # Attribute matching thresholds
        coord_thresh = 0.3125
        cos_thresh = 0.92
        sin_thresh = 0.3

        x_match = torch.abs(preds[..., 1] - target[..., 1]) <= coord_thresh
        y_match = torch.abs(preds[..., 2] - target[..., 2]) <= coord_thresh
        cos_match = torch.abs(preds[..., 3] - target[..., 3]) <= cos_thresh
        sin_match = torch.abs(preds[..., 4] - target[..., 4]) <= sin_thresh

        # Shape match (sign check)
        shape_match = (preds[..., 5] > 0) == (target[..., 5] > 0)

        all_attr_match = x_match & y_match & cos_match & sin_match & shape_match

        # TP: Target is Positive AND Pred is Positive AND Attributes Match
        tp_mask = target_pos_mask & pred_pos_mask & all_attr_match

        # FN: Target is Positive AND (Pred is Negative OR Attributes Mismatch)
        fn_mask = target_pos_mask & (~tp_mask)

        # FP: Pred is Positive AND (Target is Negative OR Attributes Mismatch)
        # Note: If target is positive but attrs mismatch, it counts as both FN (missed true object) and FP (predicted wrong object).
        fp_mask = (target_neg_mask & pred_pos_mask) | (target_pos_mask & pred_pos_mask & (~all_attr_match))

        # TN: Target is Negative AND Pred is Negative
        tn_mask = target_neg_mask & (~pred_pos_mask)

        self.tp += tp_mask.sum().float()
        self.fn += fn_mask.sum().float()
        self.fp += fp_mask.sum().float()
        self.tn += tn_mask.sum().float()

    def compute(self):
        epsilon = 1e-7
        accuracy = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + epsilon)
        precision = self.tp / (self.tp + self.fp + epsilon)
        recall = self.tp / (self.tp + self.fn + epsilon)
        f1 = 2 * (precision * recall) / (precision + recall + epsilon)
        return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}
