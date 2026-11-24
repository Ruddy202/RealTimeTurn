import sys, time
from pathlib import Path
import numpy as np, torch
import nemotron as N

TICK = 1600


@torch.no_grad()
def run_batch(proc, model, loader, lens, language="auto"):
    dev, dt = model.device, model.dtype
    B = len(lens)
    sr = proc.feature_extractor.sampling_rate
    hop = proc.feature_extractor.hop_length
    nfft = proc.feature_extractor.n_fft
    PAD = N.PAD
    n1 = proc.num_samples_first_audio_chunk
    npc = proc.num_samples_per_audio_chunk
    mel1 = proc.num_mel_frames_first_audio_chunk
    melc = proc.num_mel_frames_per_audio_chunk
    tail = int(N.TAIL_S * sr) + npc
    l0 = [int(n) + tail for n in lens]
    L = PAD + max(l0)
    lr = [PAD + n for n in l0]
    import os

    tmp = Path(os.environ.get("P3C_TMP", "/tmp")) / f"p3c_X_{os.getpid()}.npy"
    X = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(B, L))
    for i in range(B):
        x = loader(i).astype(np.float32)
        assert len(x) == lens[i]
        x0 = np.concatenate([x, np.zeros(tail, np.float32)])
        X[i, PAD : PAD + len(x0)] = x0
        X[i, :PAD] = x0[PAD:0:-1]
    starts = []
    j = 1
    while (
        True
    ):  # chunk j>=1 starts at (mel1 + (j-1)*melc)*hop - nfft//2 + PAD in the reflect-padded signal (as run_stream)
        s = (mel1 + (j - 1) * melc) * hop - nfft // 2 + PAD
        if s + npc > L:
            break
        starts.append(s)
        j += 1
    chunk_end = [n1] + [s + npc - PAD for s in starts]
    nch = [1 + sum(1 for s in starts if s + npc <= lr[i]) for i in range(B)]
    first = proc(
        [X[i, PAD : PAD + n1] for i in range(B)],
        sampling_rate=sr,
        is_streaming=True,
        is_first_audio_chunk=True,
        language=language,
        return_tensors="pt",
    )
    pids = first["prompt_ids"].to(dev)
    assert int(first.get("num_lookahead_tokens", N.LOOKAHEAD)) == N.LOOKAHEAD
    blank = model.config.blank_token_id
    maxsym = model.config.max_symbols_per_step
    f0 = first.input_features[:, :mel1, :].to(dev, dtype=dt)
    out = model(
        input_features=f0,
        decoder_input_ids=torch.full((B, 1), blank, dtype=torch.long, device=dev),
        num_lookahead_tokens=N.LOOKAHEAD,
        use_cache=True,
        output_attention_mask=False,
        prompt_ids=pids,
    )
    pkv, pc, pool = out.encoder_past_key_values, out.padding_cache, out.pooler_output
    emb = model.decoder.embedding(torch.full((B, 1), blank, dtype=torch.long, device=dev))
    o, (h, c) = model.decoder.lstm(emb)
    dec = model.decoder.decoder_projector(o)  # cache state after the first (blank) decoder call
    toks = [[] for _ in range(B)]

    def decode_frames(pool, j):
        nonlocal dec, h, c
        for f in range(pool.shape[1]):
            e = pool[:, f : f + 1, :]
            cnt = torch.zeros(B, dtype=torch.long, device=dev)
            active = torch.ones(B, dtype=torch.bool, device=dev)
            while True:
                lg = model.joint(
                    decoder_hidden_states=dec[:, None, :, :], encoder_hidden_states=e[:, :, None, :]
                ).squeeze(2)[:, 0, :]
                tok = lg.argmax(-1)
                nb = (tok != blank) & active
                if not bool(nb.any()):
                    break
                idx = nb.nonzero().flatten().tolist()
                tl = tok[nb].tolist()
                for i, t in zip(idx, tl):
                    toks[i].append((int(t), j))
                o2, (h2, c2) = model.decoder.lstm(model.decoder.embedding(tok[:, None]), (h, c))
                d2 = model.decoder.decoder_projector(o2)
                m3 = nb.view(B, 1, 1)
                mh = nb.view(1, B, 1)
                dec = torch.where(m3, d2, dec)
                h = torch.where(mh, h2, h)
                c = torch.where(mh, c2, c)
                cnt = torch.where(nb, cnt + 1, torch.zeros_like(cnt))
                active = nb & (cnt < maxsym)

    decode_frames(pool, 0)
    for jj, s in enumerate(starts, start=1):
        inp = proc(
            [X[i, s : s + npc] for i in range(B)],
            sampling_rate=sr,
            is_streaming=True,
            is_first_audio_chunk=False,
            language=language,
            return_tensors="pt",
        ).input_features.to(dev, dtype=dt)
        enc = model.get_audio_features(
            input_features=inp,
            past_key_values=pkv,
            padding_cache=pc,
            num_lookahead_tokens=N.LOOKAHEAD,
            use_cache=True,
            output_attention_mask=False,
            prompt_ids=pids,
        )
        decode_frames(enc.pooler_output, jj)
    del X
    try:
        tmp.unlink()
    except OSError:
        pass
    res = []
    for i in range(B):
        tl = [[t, j, int(np.ceil(chunk_end[j] / TICK)) - 1] for t, j in toks[i] if j < nch[i]]
        res.append(dict(tokens=tl, n_chunks=nch[i], n_samples=int(lens[i])))
    return res


def run_list(proc, model, xs, language="auto"):
    return run_batch(proc, model, lambda i: xs[i], [len(x) for x in xs], language)
