import torch
import torch.nn as nn

class ParkingLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss(reduction='none')

    def forward(self, output, target):
        # output: (B, 6, 16, 16)
        # target: (B, 6, 16, 16)

        # Channel 0: Confidence
        # Channels 1-5: Regression attributes

        # Flatten spatial dimensions for easier indexing
        # Permute to (B, H, W, C)
        output_perm = output.permute(0, 2, 3, 1) # (B, 16, 16, 6)
        target_perm = target.permute(0, 2, 3, 1) # (B, 16, 16, 6)

        # Identify positive and negative samples based on target confidence
        # Positive: confidence > 0 (target is 0.5)
        # Negative: confidence <= 0 (target is -0.5)
        pos_mask = target_perm[..., 0] > 0
        neg_mask = ~pos_mask

        loss_pos = 0.0
        loss_neg = 0.0

        # Loss for positive samples: All channels (confidence + regression)
        if pos_mask.sum() > 0:
            # Select positive samples from output and target
            # shape: (N_pos, 6)
            pos_output = output_perm[pos_mask]
            pos_target = target_perm[pos_mask]

            # MSE on all channels
            loss_pos = self.mse(pos_output, pos_target).mean()

        # Loss for negative samples: Only confidence channel (channel 0)
        if neg_mask.sum() > 0:
            # Select negative samples
            # shape: (N_neg, 6) -> select channel 0 -> (N_neg)
            neg_output_conf = output_perm[neg_mask][..., 0]
            neg_target_conf = target_perm[neg_mask][..., 0]

            # MSE on confidence only
            loss_neg = self.mse(neg_output_conf, neg_target_conf).mean()

        return loss_pos + loss_neg
