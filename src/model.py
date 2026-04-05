"""
src/model.py
------------
ONE model. That's it.

EfficientNet-B4 Siamese UNet via segmentation-models-pytorch.
- Shared weights for pre and post image encoders (Siamese)
- Three output heads: damage (4 class), flood (binary), change (binary)
- MC Dropout for uncertainty estimation (same model, just dropout ON at inference)

Install: pip install segmentation-models-pytorch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import config as cfg


class ARESModel(nn.Module):
    """
    Siamese EfficientNet-B4 UNet for bi-temporal disaster damage assessment.

    Architecture:
        - One shared encoder (EfficientNet-B4, pretrained on ImageNet)
        - Both pre and post images pass through the SAME encoder weights
        - Decoder processes post-event features
        - Difference features fed to change/damage heads
        - Three prediction heads: damage (4 class), flood (binary), change (binary)

    Args:
        encoder_name : SMP encoder string (default efficientnet-b4)
        dropout_p    : Dropout probability (used for uncertainty estimation too)
    """

    def __init__(
        self,
        encoder_name: str = None,
        dropout_p:    float = None,
    ):
        super().__init__()
        enc  = encoder_name or cfg.ENCODER
        dp   = dropout_p    or cfg.DROPOUT

        # ── Shared encoder (Siamese — one instance, used twice in forward) ──
        self.encoder = smp.encoders.get_encoder(
            enc,
            in_channels = 3,
            depth       = 5,
            weights     = cfg.ENCODER_W,
        )
        enc_channels = self.encoder.out_channels   # e.g. (3, 48, 32, 56, 160, 448) for B4

        # ── UNet decoder (processes POST-event features) ──────────────────
        self.decoder = smp.decoders.unet.decoder.UnetDecoder(
            encoder_channels = enc_channels,
            decoder_channels = (256, 128, 64, 32, 16),
            n_blocks         = 5,
            use_batchnorm    = True,
        )

        last_ch = 16   # output channels of the last decoder stage

        # ── Task heads ─────────────────────────────────────────────────────
        # Damage head — uses fused (post + diff) features → 4 classes
        self.damage_head = nn.Sequential(
            nn.Dropout2d(p=dp),
            nn.Conv2d(last_ch * 2, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 4, 1),   # 4 damage classes: no-damage/minor/major/destroyed
        )

        # Flood head — binary: flooded or not
        self.flood_head = nn.Sequential(
            nn.Dropout2d(p=dp),
            nn.Conv2d(last_ch, 1, 1),
        )

        # Change head — binary: changed or not
        self.change_head = nn.Sequential(
            nn.Dropout2d(p=dp),
            nn.Conv2d(last_ch * 2, 1, 1),
        )

    def _encode(self, x):
        """Run image through the shared encoder."""
        return self.encoder(x)

    def forward(self, pre, post):
        """
        Args:
            pre  : [B, 3, H, W] pre-disaster image tensor
            post : [B, 3, H, W] post-disaster image tensor

        Returns dict:
            damage : [B, 4, H, W] logits (4 damage classes)
            flood  : [B, 1, H, W] logits (binary)
            change : [B, 1, H, W] logits (binary)
        """
        H, W = pre.shape[-2:]

        # Siamese encoding — same weights applied to both
        pre_feats  = self._encode(pre)    # list of 6 feature maps
        post_feats = self._encode(post)

        # Decode post-event features
        post_decoded = self.decoder(*post_feats)   # [B, 16, H, W]
        pre_decoded  = self.decoder(*pre_feats)    # [B, 16, H, W]

        # Difference feature (captures what changed between pre and post)
        diff = torch.abs(post_decoded - pre_decoded)   # [B, 16, H, W]

        # Concatenate post + diff for damage and change heads
        fused = torch.cat([post_decoded, diff], dim=1)   # [B, 32, H, W]

        # Compute all three outputs
        damage_out = self.damage_head(fused)            # [B, 4, H, W]
        flood_out  = self.flood_head(post_decoded)      # [B, 1, H, W]
        change_out = self.change_head(fused)            # [B, 1, H, W]

        # Upsample back to input size if decoder downsampled
        def _up(t):
            return F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False) \
                if t.shape[-2:] != (H, W) else t

        return {
            "damage": _up(damage_out),
            "flood":  _up(flood_out),
            "change": _up(change_out),
        }


# ── MC Dropout uncertainty (no separate file needed) ─────────────────────────

def enable_dropout(model):
    """Turn dropout ON during inference for MC Dropout uncertainty sampling."""
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.train()


@torch.no_grad()
def predict_with_uncertainty(model, pre, post, n_samples=15, device="cpu"):
    """
    Run N forward passes with dropout enabled.
    Returns mean prediction and pixel-wise uncertainty (std dev).

    Args:
        model     : ARESModel instance
        pre, post : [1, 3, H, W] tensors (single image, batch=1)
        n_samples : number of MC samples (more = better uncertainty estimate)
        device    : "cpu" or "cuda"

    Returns dict:
        damage_mean  : [1, 4, H, W]
        uncertainty  : [1, 1, H, W]  0=certain, 1=very uncertain
    """
    model.eval()
    enable_dropout(model)

    pre  = pre.to(device)
    post = post.to(device)

    damage_preds = []
    for _ in range(n_samples):
        out = model(pre, post)
        damage_preds.append(torch.softmax(out["damage"], dim=1).unsqueeze(0))

    stack       = torch.cat(damage_preds, dim=0)   # [N, 1, 4, H, W]
    mean_pred   = stack.mean(0)                    # [1, 4, H, W]
    uncertainty = stack.std(0).mean(1, keepdim=True)  # [1, 1, H, W]

    return {"damage_mean": mean_pred, "uncertainty": uncertainty}


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Building ARESModel ...")
    model = ARESModel()

    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n:,}")

    # Test forward pass
    model.eval()
    pre  = torch.randn(2, 3, 512, 512)
    post = torch.randn(2, 3, 512, 512)
    with torch.no_grad():
        out = model(pre, post)

    for k, v in out.items():
        print(f"  {k:8s}: {tuple(v.shape)}")

    print("\nModel OK — ready to train.")