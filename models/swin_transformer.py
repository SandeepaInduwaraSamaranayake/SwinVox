# -*- coding: utf-8 -*-
#
# Developed by Sandeepa Samaranayake <sandeepasamaranayake@outlook.com>

import torch
import torch.nn as nn
import timm
from torch.utils.checkpoint import checkpoint
import logging

class SwinTransformer(nn.Module):
    def __init__(self, cfg, in_channels=3, img_size=224, pretrained=True):
        super(SwinTransformer, self).__init__()
        self.cfg = cfg
        self.img_size = img_size

        # Load pretrained Swin Tiny Transformer
        # Instead of just the final feature map, we can specify a list of stage indices (e.g., [0, 1, 2, 3]) 
        # to extract multi-scale features from different depths(stages) of the Swin Transformer.
        self.model = timm.create_model(
            'swin_tiny_patch4_window7_224',
            pretrained=pretrained,
            features_only=True, # return only the feature maps from the backbone, without the classification head.
            out_indices=self.cfg.NETWORK.SWIN_T_STAGES  # Use config stages - multi-scale features
        )

        # Replace the patch embedding ONLY for non-RGB input. Replacing it for RGB would
        # silently discard the pretrained weights.
        if in_channels != 3:
            original_proj = self.model.patch_embed.proj
            new_proj = nn.Conv2d(in_channels, original_proj.out_channels,
                                 kernel_size=original_proj.kernel_size,
                                 stride=original_proj.stride,
                                 padding=original_proj.padding)
            if pretrained:
                with torch.no_grad():
                    n = min(in_channels, 3)
                    new_proj.weight.zero_()
                    new_proj.weight[:, :n] = original_proj.weight[:, :n]
                    if in_channels > 3:
                        new_proj.weight[:, 3:] = original_proj.weight.mean(dim=1, keepdim=True)
                    new_proj.bias.copy_(original_proj.bias)
            self.model.patch_embed.proj = new_proj

        # Output channels and spatial dims
        # number of output channels for each selected stage from the Swin Transformer
        self.out_channels = [self.model.feature_info.channels()[i] for i in range(len(self.cfg.NETWORK.SWIN_T_STAGES))]
        # calculates the corresponding spatial resolution (height/width) for each selected stage
        self.out_spatial = [self.img_size // (4 * 2**i) for i in self.cfg.NETWORK.SWIN_T_STAGES]  # e.g., stage 3: 14, stage 4: 7

        # Layer normalization for each stage
        # Layer Normalization helps stabilize training and improve performance by normalizing activations across the feature dimension
        self.layer_norm = nn.ModuleList([
            nn.LayerNorm([self.out_channels[i], self.out_spatial[i], self.out_spatial[i]])
            for i in range(len(self.cfg.NETWORK.SWIN_T_STAGES))
        ])
        # dropout layer is included to prevent overfitting by randomly setting a fraction of input units to zero during training
        self.dropout = nn.Dropout(0.05)

    def forward(self, x):
        # Resize input if needed because SwinT expects fixed size image.
        # if the input image x is not already at the expected img_size (224x224), it is resized using bilinear interpolation. 
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = torch.nn.functional.interpolate(x, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)

        # Extract features
        if self.cfg.TRAIN.GRAD_CHECKPOINT and self.training and torch.is_grad_enabled():
            features = checkpoint(self.model, x, use_reentrant=False)
        else:
            features = self.model(x)  # list of [batch_size, H, W, C]

        # Process each stage
        final_features = []
        for i, feat in enumerate(features):
            # Permute (reorders the dimensions) to [batch_size, C, H, W]
            feat = feat.permute(0, 3, 1, 2)  # [batch_size, C, H, W]
            # Apply normalization and dropout
            feat = self.layer_norm[i](feat)
            feat = self.dropout(feat)
            # The processed feature map is added to final_features list.
            final_features.append(feat)

        if not self.cfg.NETWORK.USE_SWIN_T_MULTI_STAGE:
          # return last element of the list as a single tensor
          return final_features[-1]     # [batch_size, C_i, H_i, W_i]
        return final_features           # List of [batch_size, C_i, H_i, W_i]
