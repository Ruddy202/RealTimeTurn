import torch
import torch.nn as nn
import torch.nn.functional as Fn


def _encoder(d, heads, ff, dropout, layers):
    layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class PolicyNet(nn.Module):
    """State encoder over the recent history of the FA Predictor outputs, with an optional acoustic or text branch."""

    def __init__(self, cfg):
        super().__init__()
        arch = cfg["architecture"]
        self.branch = cfg.get("branch")
        self.use_qwen = bool(cfg.get("text", {}).get("use_qwen", False))
        dm, nl, nh, ff, drop = arch["d_model"], arch["layers"], arch["heads"], arch["ff"], arch["dropout"]
        hist = cfg["history_ticks"]
        if self.branch is None:
            self.inp = nn.Linear(arch["input_dim"], dm)
            self.pos = nn.Parameter(torch.zeros(1, hist, dm))
            nn.init.normal_(self.pos, std=0.02)
            self.enc = _encoder(dm, nh, ff, drop, nl)
            self.norm = nn.LayerNorm(dm)
        else:
            self.pos = nn.Parameter(torch.zeros(1, hist, dm))
            nn.init.normal_(self.pos, std=0.02)
            self.inp = nn.Linear(arch["input_dim"], dm)
            self.enc = _encoder(dm, nh, ff, drop, nl)
            self.norm = nn.LayerNorm(dm)
            if self.branch == "acoustic":
                ac = cfg["acoustic"]
                da = ac["d_model"]
                self.a_proj = nn.Linear(ac["input_dim"], da)
                self.a_ln0 = nn.LayerNorm(da)
                self.a_pos = nn.Parameter(torch.zeros(1, ac["history_ticks"], da))
                self.a_enc = _encoder(da, ac["heads"], ac["ff"], drop, ac["layers"])
                self.a_norm = nn.LayerNorm(da)
                fuse_in = dm + da
            else:
                tx = cfg["text"]
                dt = tx["d_model"]
                din = tx["bag_dim"] + tx["timing_dim"] + (tx["qwen_dim"] if self.use_qwen else 0)
                self.emb = nn.Embedding(tx["buckets"] + 1, tx["bag_dim"], padding_idx=tx["buckets"])
                nn.init.normal_(self.emb.weight, std=0.1)
                self.emb.weight.data[tx["buckets"]].zero_()
                self.t_proj = nn.Linear(din, dt)
                self.t_ln0 = nn.LayerNorm(dt)
                self.t_pos = nn.Parameter(torch.zeros(1, tx["history_ticks"], dt))
                self.t_enc = _encoder(dt, tx["heads"], tx["ff"], drop, tx["layers"])
                self.t_norm = nn.LayerNorm(dt)
                self.buckets = tx["buckets"]
                fuse_in = dm + dt
            self.f1 = nn.Linear(fuse_in, dm)
            self.f2 = nn.Linear(dm, dm)
            self.fn = nn.LayerNorm(dm)
        self.e = nn.Linear(dm, 1)
        self.l = nn.Linear(dm, 1)
        self.open = nn.Linear(dm, 1)
        self.fa = nn.Linear(dm, 4)

    def forward(self, x, extra=None):
        if self.branch == "acoustic":
            ha = self.a_norm(self.a_enc(self.a_ln0(self.a_proj(extra)) + self.a_pos))[:, -1]
        elif self.branch == "text":
            buckets, timing, qwen = extra
            mask = (buckets != self.buckets).float()
            bag = (self.emb(buckets) * mask[..., None]).sum(2) / mask.sum(2).clamp(min=1)[..., None]
            v = torch.cat([bag, timing] + ([qwen] if self.use_qwen else []), -1)
            ht = self.t_norm(self.t_enc(self.t_ln0(self.t_proj(v)) + self.t_pos))[:, -1]
        hs = self.norm(self.enc(self.inp(x) + self.pos))[:, -1]
        if self.branch is None:
            z = hs
        else:
            side = ha if self.branch == "acoustic" else ht
            z = self.fn(hs + self.f2(Fn.gelu(self.f1(torch.cat([hs, side], 1)))))
        return self.e(z).squeeze(-1), self.l(z).squeeze(-1), self.open(z).squeeze(-1), self.fa(z)
