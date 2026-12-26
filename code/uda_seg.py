"""uda_seg.py - unsupervised domain adaptation for semantic segmentation (MiT-B5), first-pass check (S-train).

    python p4/uda_seg.py --model daformer      # daformer hrda mic
Data: KITTI-STEP 96 x 320 (data/kstep.npz), up-sampled to 192 x 640. Source = the first half of the train frames,
clean, with labels. Target = the second half under one fixed corruption (dark, fog, colour cast, blur, noise),
labels never read. Test = the corrupted val frames, mIoU over 19 classes.
Reference: the same network and number of steps trained on the source only. Pass: loss decreased and mIoU above it.
Compact re-implementations from the papers (not the authors' MMSegmentation code); encoder nvidia/mit-b5 (ImageNet).
"""
import argparse
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from p4common import DATA, finish, gpu_note, guarded, loss_decreased, make_run, seed
from sslkit import miou

NOTES = {
    "daformer": "DAFormer (Hoyer et al. 2022): MiT-B5 + context-aware fusion decoder, EMA teacher (0.999) with quality-"
                "weighted pseudo labels on ClassMix images, rare class sampling, ImageNet feature distance on thing "
                "classes, learning-rate warm-up",
    "hrda": "HRDA (Hoyer et al. 2022): DAFormer + low-resolution context view (1/2 scale) and high-resolution detail "
            "crop (1/2 size) fused with learned scale attention. Workshop: 192 x 640 input (paper: 1024 x 1024 crops)",
    "mic": "MIC (Hoyer et al. 2023): DAFormer + masked image consistency on the target (patch 32, mask ratio 0.7, "
           "EMA teacher on the full image). Workshop: on DAFormer, not on HRDA",
}
NC, H, W = 19, 192, 640
THING = [11, 12, 13, 14, 15, 16, 17, 18]                       # person ... bicycle (Cityscapes train ids)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def corrupt(x, g):
    """fixed target domain, x [n, 3, h, w] in [0, 1]: blur, darkening, fog, colour cast, noise."""
    x = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
    x = x ** 1.6 * 0.55
    ramp = torch.linspace(0.75, 0.15, x.shape[2], device=x.device)[None, None, :, None]          # denser at the top
    x = x * (1 - ramp) + ramp * torch.tensor([0.45, 0.5, 0.62], device=x.device)[None, :, None, None]
    return (x + 0.05 * torch.randn(x.shape, device=x.device, generator=g)).clamp(0, 1)


def norm(x):
    m, s = (torch.tensor(v, device=x.device)[None, :, None, None] for v in (MEAN, STD))
    return (x - m) / s


def conv(i, o, k=1, d=1, g=1):
    return nn.Sequential(nn.Conv2d(i, o, k, 1, d * (k // 2), d, g, bias=False), nn.BatchNorm2d(o), nn.ReLU())


class DAHead(nn.Module):
    """DAFormer decoder: 1x1 embeddings, depthwise separable ASPP (rates 1, 6, 12, 18), 1x1 classifier."""

    def __init__(self, dims, ch=256, out=NC):
        super().__init__()
        self.emb = nn.ModuleList([nn.Conv2d(d, ch, 1) for d in dims])
        k = ch * len(dims)
        self.aspp = nn.ModuleList([conv(k, ch)] + [nn.Sequential(conv(k, k, 3, r, k), conv(k, ch)) for r in (6, 12, 18)])
        self.fuse = conv(4 * ch, ch, 3)
        self.cls = nn.Conv2d(ch, out, 1)

    def forward(self, fs):
        s = fs[0].shape[-2:]
        x = torch.cat([F.interpolate(e(f), size=s, mode="bilinear", align_corners=False) for e, f in zip(self.emb, fs)], 1)
        return self.cls(F.dropout2d(self.fuse(torch.cat([a(x) for a in self.aspp], 1)), 0.1, self.training))


class Net(nn.Module):
    def __init__(self, enc, dims, hr=False):
        super().__init__()
        self.enc, self.head, self.hr = enc, DAHead(dims), hr
        self.att = DAHead(dims, 64) if hr else None

    def feats(self, x):
        return self.enc(x, output_hidden_states=True).hidden_states

    def forward(self, x, box=None):
        """hr: x at full scale; box = (top, left) of the detail crop during training, None = sliding windows."""
        size = x.shape[-2:]
        up = lambda t, s: F.interpolate(t, size=s, mode="bilinear", align_corners=False)      # noqa: E731
        if not self.hr:
            return up(self.head(self.feats(x)), size)
        fl = self.feats(up(x, (size[0] // 2, size[1] // 2)))
        q = (size[0] // 4, size[1] // 4)
        lr, at = up(self.head(fl), q), torch.sigmoid(up(self.att(fl), q))
        ch, cw = size[0] // 2, size[1] // 2
        boxes = [box] if box is not None else [(t, l_) for t in (0, ch) for l_ in (0, cw // 2, cw)]
        hr, cnt = torch.zeros_like(lr), torch.zeros_like(lr[:, :1])
        for t, l_ in boxes:
            o = up(self.head(self.feats(x[:, :, t:t + ch, l_:l_ + cw])), (ch // 4, cw // 4))
            sl = (..., slice(t // 4, (t + ch) // 4), slice(l_ // 4, (l_ + cw) // 4))
            hr[sl] = hr[sl] + o.to(hr.dtype)
            cnt[sl] = cnt[sl] + 1
        inside = (cnt > 0).to(lr.dtype)
        at = at * inside
        return up((1 - at) * lr + at * hr / cnt.clamp_min(1), size)


def mit(pre=True):
    from transformers import SegformerConfig, SegformerModel
    if pre:
        m = SegformerModel.from_pretrained("nvidia/mit-b5")
        return m, m.config.hidden_sizes
    c = SegformerConfig(depths=[1, 1, 1, 1], hidden_sizes=[16, 32, 40, 64], decoder_hidden_size=32)   # code test only
    return SegformerModel(c), c.hidden_sizes


def optim(net, steps):
    head = [p for n, p in net.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": net.enc.parameters(), "lr": 6e-5}, {"params": head, "lr": 6e-4}], weight_decay=0.01)
    warm = max(1, min(500, steps // 10))
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / warm) * (1 - i / steps) ** 0.9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max-min", type=float, default=240)
    ap.add_argument("--tiny", action="store_true", help="tiny random encoder, for testing the code")
    a = ap.parse_args()
    run = make_run(f"uda4_{a.model}", "P4_UDA", "S-train", a.max_min)
    guarded(run, NOTES[a.model], lambda: train(a, run))


def train(a, run):
    m = a.model
    s = seed()
    rng = np.random.default_rng(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    z = np.load(DATA / "kstep.npz")
    x_all, y_all = torch.from_numpy(z["x_train"]).to(dev), torch.from_numpy(z["y_train"].astype(np.uint8)).to(dev)
    xv, yv = torch.from_numpy(z["x_val"]).to(dev), torch.from_numpy(z["y_val"].astype(np.uint8)).to(dev)
    half = len(x_all) // 2
    xs, ys, xt = x_all[:half], y_all[:half], x_all[half:]
    g = torch.Generator(device=dev).manual_seed(777)
    up = lambda t: F.interpolate(t.permute(0, 3, 1, 2).float() / 255, size=(H, W), mode="bilinear", align_corners=False)  # noqa: E731,E501

    def lab(y):
        return F.interpolate(y[:, None].float(), size=(H, W), mode="nearest")[:, 0].long()
    # class frequencies and the frames that contain each class (rare class sampling)
    has = torch.stack([(ys == c).flatten(1).sum(1) for c in range(NC)], 1).float()
    freq = has.sum(0) / has.sum()
    pc = torch.softmax((1 - freq) / 0.01, 0) * (has.max(0).values > 20).float()
    pc = (pc / pc.sum()).cpu().numpy().astype(np.float64)
    pc /= pc.sum()
    pool = [torch.where(has[:, c] > 20)[0].cpu().numpy() for c in range(NC)]

    def src_batch(rcs):
        i = [rng.choice(pool[rng.choice(NC, p=pc)]) if rcs else rng.integers(half) for _ in range(a.bs)]
        i = torch.as_tensor(np.array(i), device=dev)
        x, y = up(xs[i]), lab(ys[i])
        f = torch.rand(len(x), device=dev) < 0.5
        return torch.where(f[:, None, None, None], x.flip(-1), x), torch.where(f[:, None, None], y.flip(-1), y)

    def tgt_batch():
        return corrupt(up(xt[torch.from_numpy(rng.integers(len(xt), size=a.bs)).to(dev)]), g)

    def test(net):
        net.eval()
        ge = torch.Generator(device=dev).manual_seed(1)
        ps = []
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
            for i in range(0, len(xv), 8):
                o = net(norm(corrupt(up(xv[i:i + 8]), ge)))
                ps.append(F.interpolate(o.float(), size=xv.shape[1:3], mode="bilinear", align_corners=False).argmax(1).to(torch.uint8))
        net.train()
        p = torch.cat(ps)
        ok = yv != 255
        return miou(p[ok], yv[ok], NC)

    def crop_box():
        return (int(rng.integers(0, 2)) * H // 2, int(rng.integers(0, 3)) * W // 4) if m == "hrda" else None

    def new():
        torch.manual_seed(s)
        e, d = mit(not a.tiny)
        return Net(e, d, hr=m == "hrda").to(dev).train()
    # ---- reference: source only
    net = new()
    opt, sch = optim(net, a.steps)
    for step in range(a.steps):
        x, y = src_batch(False)
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            loss = F.cross_entropy(net(norm(x), crop_box()).float(), y, ignore_index=255)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if step % 50 == 0:
            run.log(step, loss_ref=loss.item())
        if run.out_of_time():
            return finish(run, "blocked", "time cap reached in the source-only reference", notes=NOTES[m])
    ref = test(net)
    del net, opt
    # ---- adaptation
    net = new()
    tea = copy.deepcopy(net)
    imnet = copy.deepcopy(net.enc).eval()
    for p in list(tea.parameters()) + list(imnet.parameters()):
        p.requires_grad_(False)
    opt, sch = optim(net, a.steps)
    for step in range(a.steps):
        x, y = src_batch(True)
        xt_ = tgt_batch()
        b = crop_box()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
            tea.eval()
            conf, pl = tea(norm(xt_)).float().softmax(1).max(1)
            qual = (conf > 0.968).float().mean((1, 2), keepdim=True)
            mix = torch.zeros_like(y, dtype=torch.bool)
            for i in range(len(y)):                                                            # ClassMix
                cs = torch.unique(y[i])
                cs = cs[cs != 255]
                mix[i] = torch.isin(y[i], cs[torch.randperm(len(cs), device=dev)[: (len(cs) + 1) // 2]])
            jit = 1 + 0.4 * (torch.rand(len(x), 3, 1, 1, device=dev) - 0.5)
            xm = torch.where(mix[:, None], x, xt_).mul(jit).clamp(0, 1)
            ym = torch.where(mix, y, pl)
            wm = torch.where(mix, torch.ones_like(conf), qual.expand_as(conf))
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            loss_s = F.cross_entropy(net(norm(x), b).float(), y, ignore_index=255)
            fs = net.feats(norm(x))[-1].float()                                                # feature distance
            with torch.no_grad():
                fi = imnet(norm(x)).last_hidden_state.float()
                th = F.adaptive_avg_pool2d(torch.isin(y, torch.tensor(THING, device=dev)).float()[:, None], fs.shape[-2:])[:, 0] > 0.75
            fd = ((fs - fi).norm(dim=1) * th).sum() / th.sum().clamp_min(1)
        (loss_s + 0.005 * fd).backward()
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            lm = (F.cross_entropy(net(norm(xm), b).float(), ym, ignore_index=255, reduction="none") * wm).mean()
        lm.backward()
        loss = loss_s.item() + lm.item()
        if m == "mic":
            keep = (torch.rand(len(x), 1, H // 32, W // 32, device=dev) > 0.7).float()
            keep = F.interpolate(keep, size=(H, W), mode="nearest")
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                lk = (F.cross_entropy(net(norm(xt_) * keep).float(), pl, reduction="none") * qual).mean()
            lk.backward()
            loss += lk.item()
        opt.step()
        opt.zero_grad()
        sch.step()
        al = min(1 - 1 / (step + 1), 0.999)
        with torch.no_grad():
            for pt, p in zip(tea.parameters(), net.parameters()):
                pt.mul_(al).add_(p.detach(), alpha=1 - al)
            for bt, bn in zip(tea.buffers(), net.buffers()):
                bt.copy_(bn)
        if step % 25 == 0:
            run.log(step, loss=loss, loss_source=loss_s.item(), quality=qual.mean().item())
        if run.out_of_time():
            run.log(step, stopped="time cap")
            break
    val = test(net)
    conv_ = loss_decreased(run)
    ok = conv_ and val > ref
    finish(run, "pass" if ok else "fail", "converged, above the source-only reference" if ok else
           ("no loss decrease" if not conv_ else "not above the source-only reference"),
           "target val mIoU (19 classes, corrupted KITTI-STEP)", round(val, 4), round(ref, 4),
           f"{NOTES[m]}; {step + 1} steps, batch {a.bs} + {a.bs}{gpu_note()}")


if __name__ == "__main__":
    main()
