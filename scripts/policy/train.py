import argparse
import hashlib
import json
import time

import numpy as np
import torch
import torch.nn.functional as Fn

from rtt.paths import CONFIGS, MODELS, PROC, RESULTS
from rtt.policy.net import PolicyNet
from rtt.policy.tables import PolicyInputs, TextTables, score_rows

POLICIES = ("temporal", "sa", "sa_audio", "sa_text")
DATA = PROC / "policy"


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_tables(cfg, inputs_dir, prefix, text_prefix, step):
    branch = cfg.get("branch")
    if branch == "acoustic":
        ac = {
            "AC": np.load(inputs_dir / f"{prefix}AC.npy"),
            "row": np.load(inputs_dir / f"{prefix}ac_row.npy"),
            "ls": np.load(inputs_dir / f"{prefix}ac_ls.npy"),
        }
        return ac, None
    if branch == "text":
        tx = cfg["text"]
        text = TextTables(
            PROC / "text/tab", step, tx["buckets"], tx["use_qwen"], prefix=text_prefix, history=tx["history_ticks"]
        )
        return None, text
    return None, None


def main():
    parser = argparse.ArgumentParser(description="Train a policy on the pseudo-agent tables.")
    parser.add_argument("--policy", required=True, choices=POLICIES)
    parser.add_argument("--mode", required=True, choices=("select", "final"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    cfg = json.load(open(CONFIGS / "policies" / f"{a.policy}.json"))
    t_cfg = cfg["training"]
    seed, bs, wait_keep, max_epochs, ema_decay = (
        t_cfg["seed"],
        t_cfg["batch_size"],
        t_cfg["wait_keep"],
        t_cfg["max_epochs"],
        t_cfg["ema_decay"],
    )
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out = MODELS / "policy" / (("smoke_" if a.smoke else "") + a.mode) / a.policy
    out.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        stop = 2
    elif a.mode == "final":
        stop = json.load(open(RESULTS / "policy" / f"{a.policy}_epoch.json"))["selected_epoch"]
        assert 1 <= stop <= max_epochs
    else:
        stop = max_epochs

    t0 = time.time()
    X = np.load(DATA / "train_X58.npy", mmap_mode="r")
    y4 = np.load(DATA / cfg["targets"]["labels"])
    conf = np.load(DATA / cfg["targets"]["confidence"])
    aux = np.load(DATA / "train_aux.npy")
    fa = np.load(DATA / "train_fa.npy")
    meta = np.load(DATA / "train_meta.npy")
    meetings = json.load(open(DATA / "train_index.json"))["meetings"]
    split = json.load(open(CONFIGS / "policy_split.json"))
    val_set = set(split["controller_val"])
    assert val_set <= set(meetings) and not (val_set & set(split["controller_train"]))
    val_idx = np.array([i for i, m in enumerate(meetings) if m in val_set])
    is_val = np.isin(meta[:, 2], val_idx)
    n_rows = len(y4)
    train_ok = ~is_val if a.mode == "select" else np.ones(n_rows, bool)
    labelled = np.flatnonzero(np.isin(y4, (0, 1, 2)) & (conf >= 1) & train_ok)
    pos = labelled[np.isin(y4[labelled], (1, 2))]
    wait = labelled[y4[labelled] == 0]
    if a.smoke:
        pos, wait = pos[:20000], wait[:200000]

    step_arr = meta[:, 1].astype(np.int64)
    acoustic, text = load_tables(cfg, DATA, "train_", "", step_arr)
    inputs = PolicyInputs(cfg, X, step_arr, dev, acoustic=acoustic, text=text)
    weights = torch.from_numpy(np.where(conf == 2, 1.0, t_cfg["low_confidence_weight"]).astype(np.float32)).to(dev)
    labels = torch.from_numpy(y4.astype(np.int64)).to(dev)
    aux_t = torch.from_numpy(aux.astype(np.float32)).to(dev)
    fa_t = torch.from_numpy(fa.astype(np.float32)).to(dev)
    pool = np.flatnonzero(train_ok)
    sample = torch.as_tensor(rng.choice(pool, t_cfg["stats_sample"], replace=False), device=dev)
    inputs.fit_state_stats(sample)
    if cfg.get("branch") == "acoustic":
        inputs.fit_acoustic_stats(sample)
    if cfg.get("branch") == "text":
        inputs.set_text_stats(PROC / "text/tab/text_std.npz")
    del sample
    if a.mode == "select":
        val_rows = np.flatnonzero(is_val & (y4 != -1) & ((conf == 2) | (y4 == 3)))
        if a.smoke:
            val_rows = val_rows[:50000]
        np.save(out / "val_rows.npy", val_rows)
    print(
        f"[{a.policy} {a.mode}] rows {n_rows}, positives {len(pos)}, WAIT {len(wait)}, stop after epoch {stop}, load {time.time() - t0:.0f}s",
        flush=True,
    )

    net = PolicyNet(cfg).to(dev)
    ema = PolicyNet(cfg).to(dev)
    ema.load_state_dict(net.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in net.parameters())
    assert n_params == cfg["expected_parameters"], n_params
    opt = torch.optim.AdamW(net.parameters(), t_cfg["lr"], weight_decay=t_cfg["weight_decay"])
    per_epoch = (len(pos) + int(len(wait) * wait_keep)) // bs
    total = per_epoch * max_epochs
    warm = t_cfg["warmup_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s, total) / total))
    )
    log, step, start = [], 0, 0
    if a.resume:
        ckpts = sorted(out.glob("ckpt_ep*.pt"))
        if ckpts:
            state = torch.load(ckpts[-1], map_location=dev, weights_only=False)
            net.load_state_dict(state["raw"])
            ema.load_state_dict(state["ema"])
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
            log, step, start = state["log"], state["step"], state["epoch"]
            rng.bit_generator.state = state["np_rng"]
            torch.set_rng_state(state["torch_rng"].cpu())
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
            print("resumed after epoch", start, flush=True)
    print("parameters", n_params, "steps/epoch", per_epoch, flush=True)

    stat_names = [k for k in ("mu", "sd", "mua", "sda", "tmu", "tsd", "qmu", "qsd") if k in inputs.stats]
    for ep in range(start, stop):
        net.train()
        take = np.r_[pos, rng.choice(wait, int(len(wait) * wait_keep), replace=False)]
        rng.shuffle(take)
        losses = []
        t1 = time.time()
        for i in range(0, len(take) - bs + 1, bs):
            j = take[i : i + bs]
            jt = torch.as_tensor(j, device=dev)
            x, extra = inputs.batch(j)
            y = labels[jt]
            w = weights[jt] * torch.where(y == 0, 1.0 / wait_keep, 1.0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e, l, o, f = net(x, extra)
            e, l, o, f = e.float(), l.float(), o.float(), f.float()
            fm = fa_t[jt]
            fmask = (fm >= 0).float()
            loss = (
                (Fn.binary_cross_entropy_with_logits(e, (y == 2).float(), reduction="none") * w).mean()
                + (Fn.binary_cross_entropy_with_logits(l, (y == 1).float(), reduction="none") * w).mean()
                + t_cfg["fa_loss_weight"]
                * (Fn.binary_cross_entropy_with_logits(f, fm.clamp(min=0), reduction="none") * fmask).sum()
                / fmask.sum().clamp(min=1)
                + t_cfg["aux_loss_weight"] * Fn.binary_cross_entropy_with_logits(o, aux_t[jt])
            )
            assert torch.isfinite(loss), "non-finite loss"
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), t_cfg["grad_clip"])
            opt.step()
            sched.step()
            step += 1
            losses.append(float(loss))
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), net.parameters()):
                    pe.mul_(ema_decay).add_(pn.detach(), alpha=1 - ema_decay)
            if step % 400 == 0:
                print(f"  step {step}/{total} loss {np.mean(losses[-400:]):.4f}", flush=True)
            if a.smoke and len(losses) >= 60:
                break
        rec = dict(epoch=ep + 1, train_loss=float(np.mean(losses)), steps=step, seconds_train=time.time() - t1)
        if a.mode == "select":
            speak, backchannel = score_rows(ema, inputs, val_rows)
            assert np.isfinite(speak).all() and np.isfinite(backchannel).all()
            np.savez_compressed(out / f"val_scores_ep{ep + 1:02d}.npz", Ps=speak, Pb=backchannel)
        log.append(rec)
        print(rec, flush=True)
        torch.save(
            dict(
                raw=net.state_dict(),
                ema=ema.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                np_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
                epoch=ep + 1,
                step=step,
                log=log,
                hist=cfg["history_ticks"],
                **{k: inputs.stats[k].cpu() for k in stat_names},
            ),
            out / f"ckpt_ep{ep + 1:02d}.pt",
        )
        json.dump(
            dict(policy=a.policy, mode=a.mode, seed=seed, stop_after_epoch=stop, params=n_params, log=log),
            open(out / "train_log.json", "w"),
            indent=1,
        )
    if a.mode == "final":
        torch.save(
            dict(
                state=ema.state_dict(),
                hist=cfg["history_ticks"],
                epoch=stop,
                params=n_params,
                name=a.policy,
                **{k: inputs.stats[k].cpu() for k in stat_names},
            ),
            out / "model.pt",
        )
        json.dump({p.name: sha256(p) for p in sorted(out.glob("*.pt"))}, open(out / "SHA256SUMS.json", "w"), indent=1)
        print("final model saved (EMA weights, epoch", stop, ")", flush=True)
    print("done", a.policy, a.mode, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
