import torch
import torch.nn as nn
import torch.nn.functional as F

DILS = (1, 2, 4, 8, 16, 32)
RF = 1 + 2 * sum(DILS)  # 127


class Block(nn.Module):
    def __init__(self, d, dil, p):
        super().__init__()
        self.dil = dil
        self.conv = nn.Conv1d(d, d, 3, dilation=dil)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(p)

    def forward(self, x):  # x [N, d, T]; left zero-pad only -> causal
        y = self.conv(F.pad(x, (2 * self.dil, 0)))
        y = F.gelu(self.norm(y.transpose(1, 2)).transpose(1, 2))
        return x + self.drop(y)


class TCN(nn.Module):
    def __init__(self, f_dim=84, d=128, heads=4, drop=0.1):
        super().__init__()
        self.inp = nn.Linear(f_dim, d)
        self.blocks = nn.ModuleList(Block(d, k, drop) for k in DILS)
        self.cross = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True)
        self.head = nn.Linear(d, 4)

    def forward(self, x, mask=None):
        """x [B, K, T, F]; mask [B, K] True for real speakers -> logits [B, K, T, 4]"""
        B, K, T, _ = x.shape
        h = self.inp(x).reshape(B * K, T, -1).transpose(1, 2)
        for b in self.blocks:
            h = b(h)
        h = h.transpose(1, 2).reshape(B, K, T, -1).permute(0, 2, 1, 3).reshape(B * T, K, -1)
        kpm = None if mask is None else (~mask).unsqueeze(1).expand(B, T, K).reshape(B * T, K)
        h = self.cross(h, src_key_padding_mask=kpm)
        return self.head(h).reshape(B, T, K, 4).permute(0, 2, 1, 3)
