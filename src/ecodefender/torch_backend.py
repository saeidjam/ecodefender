from __future__ import annotations

import numpy as np

from .autoencoder import AEConfig, DenseAE


def train_torch(X: np.ndarray, cfg: AEConfig, device: str = "cpu", verbose: bool = False) -> DenseAE:
    import torch
    from torch import nn

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    X = np.asarray(X, np.float32)
    idx = rng.permutation(len(X))
    n_val = max(1, int(cfg.val_fraction * len(X)))
    Xv = torch.from_numpy(X[idx[:n_val]]).to(device)
    Xt = torch.from_numpy(X[idx[n_val:]]).to(device)

    L = list(cfg.layers)
    lin = nn.ModuleList([nn.Linear(L[i], L[i + 1]) for i in range(len(L) - 1)]).to(device)
    for m in lin:
        nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    last_enc, n = cfg.latent_index - 1, len(lin)

    def run(h, start, stop):
        for i in range(start, stop):
            h = lin[i](h)
            if i != last_enc and i != n - 1:
                h = torch.relu(h)
        return h

    opt = torch.optim.Adam(lin.parameters(), lr=cfg.lr, betas=tuple(cfg.betas))
    best, best_state, bad = float("inf"), None, 0
    for ep in range(cfg.epochs):
        lin.train()
        perm = torch.from_numpy(rng.permutation(len(Xt))).to(device)
        for s in range(0, len(Xt), cfg.batch_size):
            xb = Xt[perm[s:s + cfg.batch_size]]
            if len(xb) < 2:
                continue
            z = run(xb, 0, cfg.latent_index)
            xh = run(z, cfg.latent_index, n)
            loss = ((xh - xb) ** 2).mean()
            if cfg.lambda_lat > 0 and len(xb) > cfg.k_neighbours:
                with torch.no_grad():
                    D = torch.cdist(z, z); D.fill_diagonal_(float("inf"))
                    nn_idx = D.topk(cfg.k_neighbours, largest=False).indices
                centre = z[nn_idx].mean(1)            # neighbour indices fixed, values differentiable
                loss = loss + cfg.lambda_lat * ((z - centre) ** 2).sum(1).mean()
            wd = sum((m.weight ** 2).sum() for m in lin)
            loss = loss + cfg.weight_decay * wd
            opt.zero_grad(); loss.backward(); opt.step()
        lin.eval()
        with torch.no_grad():
            val = float(((run(run(Xv, 0, cfg.latent_index), cfg.latent_index, n) - Xv) ** 2).mean())
        if verbose:
            print(f"epoch {ep + 1:3d}  val_rec {val:.5f}")
        if val < best - 1e-7:
            best, bad = val, 0
            best_state = [(m.weight.detach().cpu().numpy().T.copy(), m.bias.detach().cpu().numpy().copy()) for m in lin]
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    ae = DenseAE(cfg=cfg)
    ae.W = [w.astype(np.float32) for w, _ in best_state]
    ae.b = [b.astype(np.float32) for _, b in best_state]
    return ae
