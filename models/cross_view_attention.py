# -*- coding: utf-8 -*-
#
# Developed by Sandeepa Samaranayake <sandeepasamaranayake@outlook.com>

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

class CrossViewAttention(nn.Module):
    def __init__(self, cfg, in_channels):
        super(CrossViewAttention, self).__init__()
        self.cfg = cfg
        # 'legacy'      : original behaviour, only for checkpoints trained with it
        # 'fixed_scale' : same weights; correct softmax scale and no dropped border
        self.mode = cfg.NETWORK.ATTENTION_MODE
        # Set for multi-view testing of a single-view model, whose Q/K were never trained.
        self.independent_views = False
        self.in_channels = in_channels # number of channels in the input feature maps
        self.num_heads = cfg.NETWORK.CROSS_ATT_NUM_HEADS # number of attention heads
        self.reduced_channels = in_channels // cfg.NETWORK.CROSS_ATT_REDUCTION_RATIO  # channel dimension is reduced for efficiency
        self.attention_spatial_downsample_ratio = cfg.NETWORK.ATT_SPATIAL_DOWNSAMPLE_RATIO # optional spatial downsampling of the feature maps

        # Ensure reduced_channels is divisible by num_heads
        assert self.reduced_channels % self.num_heads == 0, f"reduced_channels ({self.reduced_channels}) must be divisible by num_heads ({self.num_heads})"
        self.head_dim = self.reduced_channels // self.num_heads

        # Downsample for Q, K, V
        # This is a depthwise convolution : each input channel is convoluted with its own filter.
        # efficiently reduces the spatial dimensions of the input features that will be used to compute Query (Q), Key (K), and Value (V) matrices
        if self.attention_spatial_downsample_ratio > 1:
            self.downsample_qkv = nn.Conv2d(
                in_channels, in_channels,
                kernel_size=self.attention_spatial_downsample_ratio,
                stride=self.attention_spatial_downsample_ratio,
                groups=in_channels
            )
        else:
            self.downsample_qkv = None

        # QKV Projection
        # This 1x1 convolution projects the input features into three separate feature maps for Query (Q), Key (K), and Value (V).
        self.qkv_conv = nn.Conv2d(in_channels, 3 * self.reduced_channels, kernel_size=1)
        # Applied to the attention scores to normalize them into a probability distribution, ensuring they sum to 1 along the 
        # dimension over which attention is computed (in this case, across views)
        self.softmax = nn.Softmax(dim=-1)

        # Projection Back to in_channels
        # After the attention mechanism, the attended (weighted) values, which have reduced_channels, are projected back to the original in_channels.
        self.proj_conv = nn.Conv2d(self.reduced_channels, in_channels, kernel_size=1)

        # Feed-Forward Network (reduced expansion for efficiency)
        # This FFN allows the model to perform additional non-linear transformations on the attended features.
        self.ffn = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=1)
        )

        # BatchNorm and Dropout
        self.batch_norm = nn.BatchNorm2d(in_channels) # Normalizes the features to stabilize and accelerate training
        self.dropout = nn.Dropout(0.1) # Regularization technique to prevent overfitting

    def forward(self, x):
        # Input: [batch_size, n_views, channels, height, width]
        # Input reshaping
        batch_size, n_views, channels, height, width = x.size()
        x_flat_views = x.view(batch_size * n_views, channels, height, width)

        # Downsample Q, K, V
        # reduce spatial dimensions
        if self.downsample_qkv:
            x_down = x_flat_views
            if self.mode != 'legacy':
                # Pad so the last row/column are not silently dropped (7x7 -> 8x8 -> 4x4).
                r = self.attention_spatial_downsample_ratio
                x_down = F.pad(x_down, (0, (-width) % r, 0, (-height) % r), mode='replicate')
            x_for_qkv = self.downsample_qkv(x_down) # [batch_size * n_views, channels, new_h, new_w]
            new_height, new_width = x_for_qkv.shape[2:]
        else:
            x_for_qkv = x_flat_views
            new_height, new_width = height, width

        # QKV Projection
        # x_for_qkv features are projected into concatenated Query, Key, and Value features qkv
        qkv = self.qkv_conv(x_for_qkv)                                 # [batch_size * n_views, 3 * reduced_channels, new_h, new_w]
        # qkv tensor is split along the channel dimension into individual q, k, and v tensors.
        q, k, v = torch.split(qkv, [self.reduced_channels] * 3, dim=1) # Each: [batch_size * n_views, reduced_channels, new_h, new_w]

        # Reshape for Multi-Head Attention
        q = q.view(batch_size, n_views, self.num_heads, self.head_dim * new_height * new_width)  # [batch_size, n_views, num_heads, head_dim * new_h * new_w]
        k = k.view(batch_size, n_views, self.num_heads, self.head_dim * new_height * new_width)
        v = v.view(batch_size, n_views, self.num_heads, self.head_dim, new_height, new_width)    # [batch_size, n_views, num_heads, head_dim, new_h, new_w]

        # Compute Attention Scores
        q = q.permute(0, 2, 1, 3)                                    # [batch_size, num_heads, n_views, head_dim * new_h * new_w]
        k = k.permute(0, 2, 3, 1)                                    # [batch_size, num_heads, head_dim * new_h * new_w, n_views]
        # 
        # Scale by the key length; it must not depend on the number of views.
        scale = self.head_dim * (n_views if self.mode == 'legacy' else new_height * new_width)
        attention_scores = torch.matmul(q, k) / scale**0.5  # [batch_size, num_heads, n_views, n_views]
        # THIS IS CROSS-VIEW ATTENTION
        # Softmax is applied across the last dimension (n_views), meaning for each query view, its attention weights to all other views sum to 1.
        attention_scores = self.softmax(attention_scores)
        if self.independent_views:
            attention_scores = torch.eye(n_views, device=x.device, dtype=attention_scores.dtype
                                         ).expand(batch_size, self.num_heads, n_views, n_views)

        # Apply Attention
        v = v.permute(0, 2, 1, 3, 4, 5)                              # [batch_size, num_heads, n_views, head_dim, new_h, new_w]
        v = v.reshape(batch_size, self.num_heads, n_views, -1)       # [batch_size, num_heads, n_views, head_dim * new_h * new_w]
        # The attention scores are multiplied with the value features. This essentially performs a weighted average of 
        # the value features from all views for each query view, based on the computed attention scores.
        attended_values = torch.matmul(attention_scores, v)          # [batch_size, num_heads, n_views, head_dim * new_h * new_w]
        attended_values = attended_values.view(batch_size, self.num_heads, n_views, self.head_dim, new_height, new_width)
        attended_values = attended_values.permute(0, 2, 1, 3, 4, 5)  # [batch_size, n_views, num_heads, head_dim, new_h, new_w]
        attended_values = attended_values.reshape(batch_size, n_views, self.reduced_channels, new_height, new_width)

        # Project Back to in_channels
        attended_values = attended_values.view(batch_size * n_views, self.reduced_channels, new_height, new_width)
        attended_values = self.proj_conv(attended_values)            # [batch_size * n_views, in_channels, new_h, new_w]

        # Upsample if Downsampled
        # If spatial downsampling was applied earlier, the features are now upsampled back to the original height, width.
        if self.downsample_qkv:
            attended_values = F.interpolate(
                attended_values, size=(height, width), mode='bilinear', align_corners=False
            )

        # Residual Connection
        # Reshaped back to per-view structure.
        attended_values = attended_values.view(batch_size, n_views, self.in_channels, height, width)
        # Residual (skip) connection adds the original input x back to the attended features.
        # Helps preserve information from the original features and aids training stability.
        attended_values = attended_values + x  # Skip connection

        # Feed-Forward Network
        # FFN is standard practice in Transformer blocks for further refinement and regularization.
        attended_values_flat = attended_values.view(batch_size * n_views, self.in_channels, height, width)
        attended_values_flat = self.ffn(attended_values_flat)
        attended_values = attended_values_flat.view(batch_size, n_views, self.in_channels, height, width)

        # BatchNorm and Dropout for model stability 
        attended_values_flat = attended_values.view(batch_size * n_views, self.in_channels, height, width)
        attended_values_flat = self.batch_norm(attended_values_flat)
        attended_values_flat = self.dropout(attended_values_flat)
        attended_values = attended_values_flat.view(batch_size, n_views, self.in_channels, height, width)

        return attended_values


class SpatialCrossViewAttention(nn.Module):
    """Ablation: attention across views at each spatial location.

    Pre-norm residual transformer block. Both output projections start at zero, so an
    untrained module is exactly the identity. It is skipped for a single view.
    Permutation equivariant in the view dimension.
    """
    def __init__(self, cfg, in_channels):
        super().__init__()
        dim = in_channels // cfg.NETWORK.CROSS_ATT_REDUCTION_RATIO
        self.norm1 = nn.LayerNorm(in_channels)
        self.reduce = nn.Linear(in_channels, dim)
        self.attention = nn.MultiheadAttention(dim, cfg.NETWORK.CROSS_ATT_NUM_HEADS, batch_first=True)
        self.expand = nn.Linear(dim, in_channels)
        self.norm2 = nn.LayerNorm(in_channels)
        self.ffn = nn.Sequential(nn.Linear(in_channels, dim), nn.GELU(), nn.Linear(dim, in_channels))
        for layer in (self.expand, self.ffn[2]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        b, v, c, h, w = x.shape
        if v == 1:
            return x
        tokens = x.permute(0, 3, 4, 1, 2).reshape(b * h * w, v, c)
        q = self.reduce(self.norm1(tokens))
        tokens = tokens + self.expand(self.attention(q, q, q, need_weights=False)[0])
        tokens = tokens + self.ffn(self.norm2(tokens))
        return tokens.reshape(b, h, w, v, c).permute(0, 3, 4, 1, 2).contiguous()
