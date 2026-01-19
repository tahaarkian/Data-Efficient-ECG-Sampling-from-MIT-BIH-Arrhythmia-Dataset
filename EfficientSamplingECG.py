#Copyright (c) 2026 Taha Arkian. All rights reserved.

#This repository is provided for academic inspection only.
#No permission is granted to use, copy, modify, or distribute this code.
#To see the results of this code, it is recommended to use google Colab.

import os, math, random
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed=0):
    seed = int(seed) % (2**32 - 1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_wfdb():
    try:
        import wfdb  # noqa
        return
    except Exception:
        import sys, subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "-q", "install", "wfdb"])
        import wfdb  # noqa


def find_mitdb_dir(base_dir: str):
    candidates = []
    for root, _, files in os.walk(base_dir):
        dats = [f for f in files if f.endswith(".dat")]
        heas = [f for f in files if f.endswith(".hea")]
        if not dats or not heas:
            continue
        common = set([f[:-4] for f in dats]).intersection(set([f[:-4] for f in heas]))
        if len(common) >= 5:
            candidates.append((len(common), root))
    if not candidates:
        raise RuntimeError("Could not find mitdb under " + base_dir)
    candidates.sort(reverse=True)
    return candidates[0][1]


def download_mitbih(base_dir="/content/mitbih"):
    ensure_wfdb()
    import wfdb
    os.makedirs(base_dir, exist_ok=True)
    try:
        db_dir = find_mitdb_dir(base_dir)
        print("Found existing mitdb at", db_dir)
        return db_dir
    except Exception:
        pass
    print("Downloading mitdb into", base_dir)
    wfdb.dl_database("mitdb", dl_dir=base_dir)
    db_dir = find_mitdb_dir(base_dir)
    print("Found mitdb at", db_dir)
    return db_dir


AAMI_3 = {
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
    "A": 1, "a": 1, "J": 1, "S": 1,
    "V": 2, "E": 2,
}


def list_records_mitdb(db_dir):
    return sorted(list(set([fn[:-4] for fn in os.listdir(db_dir) if fn.endswith(".dat")])))


def load_record_and_ann(db_dir, rec_name, lead=0):
    ensure_wfdb()
    import wfdb
    rec_path = os.path.join(db_dir, rec_name)
    rec = wfdb.rdrecord(rec_path)
    sig = rec.p_signal[:, lead].astype(np.float32)
    ann = wfdb.rdann(rec_path, "atr")
    return sig, ann.sample, ann.symbol, int(rec.fs)


def extract_beats(sig, r_samples, symbols, win_len=256, pre_frac=0.45):
    T = int(win_len)
    pre = int(round(pre_frac * T))
    post = T - pre
    beats, labels = [], []
    for r, s in zip(r_samples, symbols):
        if s not in AAMI_3:
            continue
        start = int(r) - pre
        end = int(r) + post
        if start < 0 or end > sig.shape[0]:
            continue
        w = sig[start:end].copy()
        if w.shape[0] != T:
            continue
        beats.append(w)
        labels.append(AAMI_3[s])
    if not beats:
        return np.zeros((0, T), np.float32), np.zeros((0,), np.int64), pre
    return np.stack(beats).astype(np.float32), np.array(labels, np.int64), pre


def robust_norm_beat(w, eps=1e-6):
    m = float(np.mean(w))
    s = float(np.std(w))
    if s < eps:
        s = eps
    return (w - m) / s


def build_dataset_from_mitdb(
    db_dir,
    lead=0,
    win_len=256,
    max_beats_per_record=2500,
    train_frac=0.7,
    pre_frac=0.45,
    split_seed=123,
):
    """
    Deterministic record split by split_seed.
    """
    recs = list_records_mitdb(db_dir)
    recs = recs[:]
    rs = np.random.RandomState(int(split_seed) % (2**32 - 1))
    rs.shuffle(recs)

    split = int(round(train_frac * len(recs)))
    recs_tr, recs_te = recs[:split], recs[split:]
    print("train records", len(recs_tr), "test records", len(recs_te))

    r_index = None

    def gather(recs_list):
        nonlocal r_index
        X_all, y_all = [], []
        for rn in recs_list:
            sig, samp, sym, fs = load_record_and_ann(db_dir, rn, lead=lead)
            X, y, pre = extract_beats(sig, samp, sym, win_len=win_len, pre_frac=pre_frac)
            if r_index is None:
                r_index = int(pre)
            if X.shape[0] == 0:
                continue
            if X.shape[0] > max_beats_per_record:
                idx = rs.choice(X.shape[0], size=max_beats_per_record, replace=False)
                X, y = X[idx], y[idx]
            X = np.stack([robust_norm_beat(w) for w in X], axis=0).astype(np.float32)
            X_all.append(X)
            y_all.append(y)
        if not X_all:
            return np.zeros((0, win_len), np.float32), np.zeros((0,), np.int64)
        return np.concatenate(X_all, 0).astype(np.float32), np.concatenate(y_all, 0).astype(np.int64)

    Xtr, ytr = gather(recs_tr)
    Xte, yte = gather(recs_te)

    print("train beats", Xtr.shape, "test beats", Xte.shape)
    u, c = np.unique(ytr, return_counts=True)
    print("train class counts", {int(uu): int(cc) for uu, cc in zip(u, c)})
    u, c = np.unique(yte, return_counts=True)
    print("test class counts", {int(uu): int(cc) for uu, cc in zip(u, c)})

    if r_index is None:
        r_index = int(round(pre_frac * win_len))
    return (Xtr, ytr), (Xte, yte), int(r_index)


class BeatDS(torch.utils.data.Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return int(self.X.shape[0])

    def __getitem__(self, idx):
        return self.X[idx].unsqueeze(0), int(self.y[idx].item())


def build_class_index(dataset, allowed_indices=None):
    class_to = {}
    if allowed_indices is None:
        allowed_indices = range(len(dataset))
    for idx in allowed_indices:
        _, y = dataset[idx]
        class_to.setdefault(int(y), []).append(int(idx))
    return class_to


def _alloc_proportionate(class_to_indices: dict, total: int):
    classes = sorted(class_to_indices.keys())
    counts = np.array([len(class_to_indices[c]) for c in classes], dtype=np.float64)
    probs = counts / max(1.0, float(np.sum(counts)))

    raw = probs * float(total)
    alloc = np.floor(raw).astype(int)

    rem = int(total - int(np.sum(alloc)))
    frac = raw - alloc
    order = np.argsort(-frac)
    for i in range(rem):
        alloc[order[i % len(classes)]] += 1

    alloc_map = {c: int(k) for c, k in zip(classes, alloc.tolist())}
    return alloc_map


def sample_random_proportionate(class_to_indices: dict, total: int, seed: int = 0):
    set_seed(seed)
    alloc = _alloc_proportionate(class_to_indices, total)
    out = []
    for c, k in alloc.items():
        inds = class_to_indices[c][:]
        random.shuffle(inds)
        out.extend(inds[:k])
    random.shuffle(out)
    return out[:total]


def smooth_signal(x: np.ndarray, k=9):
    k = int(k)
    if k < 3:
        return x.copy()
    if k % 2 == 0:
        k += 1
    pad = k // 2
    ker = np.ones((k,), np.float64) / float(k)
    xp = np.pad(x.astype(np.float64), (pad, pad), mode="reflect")
    return np.convolve(xp, ker, mode="valid").astype(np.float64)


def derivative_signal(x: np.ndarray):
    return np.gradient(x.astype(np.float64)).astype(np.float64)


def smooth_abs(u: np.ndarray, eps=1e-12):
    return np.sqrt(u * u + eps)


def learn_family_expression_params(x, y, p0, q0, exp_set=(1, 2), eps_abs=1e-12):
    best = None
    xa, ya = np.abs(x), np.abs(y)
    pa, qa = smooth_abs(p0, eps_abs), smooth_abs(q0, eps_abs)
    t = np.ones((x.shape[0],), dtype=np.float64)
    for m in exp_set:
        for n in exp_set:
            for k in exp_set:
                for r in exp_set:
                    f1 = (xa ** m) * (pa ** n)
                    f2 = (ya ** k) * (qa ** r)
                    A = np.stack([f1, f2], 1)
                    ab = np.linalg.solve(A.T @ A + 1e-9 * np.eye(2), A.T @ t)
                    mse = float(np.mean((A @ ab - t) ** 2))
                    if best is None or mse < best["mse"]:
                        best = {"a": float(ab[0]), "b": float(ab[1]), "m": int(m), "n": int(n), "k": int(k), "r": int(r), "mse": mse}
    return best


def project_pq_iterative(x, y, p0, q0, a, b, m, n, k, r, alpha=0.6, iters=5, eps_abs=1e-12):
    p, q = float(p0), float(q0)
    for _ in range(iters):
        xa = abs(x) ** m
        ya = abs(y) ** k
        pa = math.sqrt(p * p + eps_abs)
        qa = math.sqrt(q * q + eps_abs)
        R = a * xa * (pa ** n) + b * ya * (qa ** r) - 1.0
        dp = a * xa * n * (pa ** (n - 2)) * p
        dq = b * ya * r * (qa ** (r - 2)) * q
        denom = dp * dp + dq * dq + 1e-12
        step = alpha * R / denom
        p -= step * dp
        q -= step * dq
    return p, q


@dataclass
class AugParams:
    eps_g: float = 1e-4
    alpha_project: float = 0.6
    project_iters: int = 5
    copies_for_score: int = 24
    edits_per_copy: int = 32
    span_clip_mult: float = 3.5
    bcap_mult: float = 3.5
    qrs_left: int = 18
    qrs_right: int = 26
    smoothing_k: int = 9


def learn_class_expressions_frozen(ds_train, class_to_indices, r_index, params: AugParams, max_beats_per_class=1200):
    learned = {}
    for c, inds in class_to_indices.items():
        use = inds[:]
        random.shuffle(use)
        use = use[:max_beats_per_class]
        xs, ys, ps, qs = [], [], [], []
        for idx in use:
            w, _ = ds_train[idx]
            s = w.squeeze(0).numpy().astype(np.float64)
            x = smooth_signal(s, k=params.smoothing_k)
            y = derivative_signal(x)
            p = np.diff(x, append=x[-1])
            q = np.diff(y, append=y[-1])
            T = x.shape[0]
            editable = np.ones((T,), dtype=bool)
            lo = max(0, r_index - params.qrs_left)
            hi = min(T, r_index + params.qrs_right)
            editable[lo:hi] = False
            editable[0] = False
            editable[-1] = False
            if np.sum(editable) < 10:
                continue
            xs.append(x[editable])
            ys.append(y[editable])
            ps.append(p[editable])
            qs.append(q[editable])
        if not xs:
            continue
        learned[int(c)] = learn_family_expression_params(
            np.concatenate(xs),
            np.concatenate(ys),
            np.concatenate(ps),
            np.concatenate(qs),
            exp_set=(1, 2),
        )
    return learned


def robust_margin(logits_1d: torch.Tensor, true: int):
    l = logits_1d
    other = torch.max(torch.cat([l[:true], l[true + 1:]])).item() if l.numel() > 1 else 0.0
    return float(l[true].item() - other)


def aggregate_drops_top25_mean(drops: np.ndarray):
    drops = np.asarray(drops, dtype=np.float64)
    if drops.size == 0:
        return float("inf")
    k = max(1, int(math.ceil(0.25 * drops.size)))
    top = np.partition(drops, -k)[-k:]
    return float(np.mean(top))


def margin_drop_score(w0n: np.ndarray, gcls: int, model, device, learned_by_class: dict, params: AugParams, r_index: int):
    if gcls not in learned_by_class:
        return float("inf")

    learned = learned_by_class[gcls]
    a, b = learned["a"], learned["b"]
    m, n_pow, k, r_pow = learned["m"], learned["n"], learned["k"], learned["r"]
    T = int(w0n.shape[0])

    editable = np.ones((T,), dtype=bool)
    lo = max(0, r_index - params.qrs_left)
    hi = min(T, r_index + params.qrs_right)
    editable[lo:hi] = False
    editable[0] = False
    editable[-1] = False

    x0 = smooth_signal(w0n, k=params.smoothing_k)
    y0 = derivative_signal(x0)
    dx0 = np.diff(x0, append=x0[-1])
    dy0 = np.diff(y0, append=y0[-1])

    med_dx = float(np.median(np.abs(dx0))) if dx0.size else 0.0
    med_dy = float(np.median(np.abs(dy0))) if dy0.size else 0.0
    span_cap = params.span_clip_mult * max(med_dx, 1e-6)
    b_cap = params.bcap_mult * max(med_dy, 1e-6)

    A = np.full(T, np.nan, np.float64)
    for i in range(T - 2):
        A[i + 1] = (dy0[i + 1] - dy0[i]) / ((dx0[i] + 1e-12) ** 2)
    g = 1.0 / (np.abs(A) + params.eps_g)

    valid_is = np.where(editable & (~np.isnan(A)))[0]
    valid_is = valid_is[(valid_is >= 2) & (valid_is <= T - 3)]
    if valid_is.size == 0:
        return float("inf")

    model.eval()
    with torch.no_grad():
        x0t = torch.tensor(w0n, device=device).unsqueeze(0).unsqueeze(0)
        logits0, _ = model(x0t)
        margin0 = robust_margin(logits0.squeeze(0), int(gcls))

    drops = []
    for _ in range(params.copies_for_score):
        w_new = w0n.copy()
        for _e in range(params.edits_per_copy):
            i = int(random.choice(valid_is))
            x = smooth_signal(w_new, k=params.smoothing_k)
            y = derivative_signal(x)
            dx = np.diff(x, append=x[-1])
            dy = np.diff(y, append=y[-1])

            x_i = float(x[i])
            y_i = float(y[i])
            p0 = float(dx[i])
            q0 = float(dy[i])

            p1, q1 = project_pq_iterative(
                x_i, y_i, p0, q0,
                a, b, m, n_pow, k, r_pow,
                alpha=params.alpha_project, iters=params.project_iters
            )

            span = float(np.clip(p1, -span_cap, span_cap))
            gi = float(g[i])
            Ai = float(A[i])
            signA = 1.0 if Ai >= 0 else -1.0
            slope = q0 / (p0 + 1e-12)
            bump = (1.0 / gi) * (span * span) / (4.0 * math.sqrt(1.0 + slope * slope))
            bump = float(np.clip(bump, -b_cap, b_cap))
            w_new[i] = w_new[i] + span + signA * bump

        w_new = robust_norm_beat(w_new.astype(np.float32)).astype(np.float32)
        with torch.no_grad():
            xt = torch.tensor(w_new, device=device).unsqueeze(0).unsqueeze(0)
            logits, _ = model(xt)
            margin = robust_margin(logits.squeeze(0), int(gcls))

        drops.append(max(0.0, margin0 - margin))

    return aggregate_drops_top25_mean(np.array(drops, dtype=np.float64))


def perturb_one_beat(w0n: np.ndarray, gcls: int, learned_by_class: dict, params: AugParams, r_index: int, seed: int):
    seed = int(seed) % (2**32 - 1)
    rs = np.random.RandomState(seed)

    if gcls not in learned_by_class:
        return w0n.copy().astype(np.float32)

    learned = learned_by_class[gcls]
    a, b = learned["a"], learned["b"]
    m, n_pow, k, r_pow = learned["m"], learned["n"], learned["k"], learned["r"]
    T = int(w0n.shape[0])

    editable = np.ones((T,), dtype=bool)
    lo = max(0, r_index - params.qrs_left)
    hi = min(T, r_index + params.qrs_right)
    editable[lo:hi] = False
    editable[0] = False
    editable[-1] = False

    x0 = smooth_signal(w0n, k=params.smoothing_k)
    y0 = derivative_signal(x0)
    dx0 = np.diff(x0, append=x0[-1])
    dy0 = np.diff(y0, append=y0[-1])

    med_dx = float(np.median(np.abs(dx0))) if dx0.size else 0.0
    med_dy = float(np.median(np.abs(dy0))) if dy0.size else 0.0
    span_cap = params.span_clip_mult * max(med_dx, 1e-6)
    b_cap = params.bcap_mult * max(med_dy, 1e-6)

    A = np.full(T, np.nan, np.float64)
    for i in range(T - 2):
        A[i + 1] = (dy0[i + 1] - dy0[i]) / ((dx0[i] + 1e-12) ** 2)
    g = 1.0 / (np.abs(A) + params.eps_g)

    valid_is = np.where(editable & (~np.isnan(A)))[0]
    valid_is = valid_is[(valid_is >= 2) & (valid_is <= T - 3)]
    if valid_is.size == 0:
        return w0n.copy().astype(np.float32)

    w_new = w0n.copy()
    for _e in range(params.edits_per_copy):
        i = int(rs.choice(valid_is))
        x = smooth_signal(w_new, k=params.smoothing_k)
        y = derivative_signal(x)
        dx = np.diff(x, append=x[-1])
        dy = np.diff(y, append=y[-1])

        x_i = float(x[i])
        y_i = float(y[i])
        p0 = float(dx[i])
        q0 = float(dy[i])

        p1, q1 = project_pq_iterative(
            x_i, y_i, p0, q0,
            a, b, m, n_pow, k, r_pow,
            alpha=params.alpha_project, iters=params.project_iters
        )

        span = float(np.clip(p1, -span_cap, span_cap))
        gi = float(g[i])
        Ai = float(A[i])
        signA = 1.0 if Ai >= 0 else -1.0
        slope = q0 / (p0 + 1e-12)
        bump = (1.0 / gi) * (span * span) / (4.0 * math.sqrt(1.0 + slope * slope))
        bump = float(np.clip(bump, -b_cap, b_cap))
        w_new[i] = w_new[i] + span + signA * bump

    w_new = robust_norm_beat(w_new.astype(np.float32)).astype(np.float32)
    return w_new


class ResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, k=7, stride=1, drop=0.1):
        super().__init__()
        pad = k // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, k, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, k, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(drop)
        self.proj = None
        if stride != 1 or in_ch != out_ch:
            self.proj = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x):
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        skip = x if self.proj is None else self.proj(x)
        return F.gelu(h + skip)


class ECGEncoder(nn.Module):
    def __init__(self, z_dim=128, drop=0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 64, 11, padding=5, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(ResBlock1D(64, 64, 7, 1, drop), ResBlock1D(64, 64, 7, 1, drop))
        self.stage2 = nn.Sequential(ResBlock1D(64, 128, 5, 2, drop), ResBlock1D(128, 128, 5, 1, drop))
        self.stage3 = nn.Sequential(ResBlock1D(128, 192, 3, 2, drop), ResBlock1D(192, 192, 3, 1, drop))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(nn.Linear(192, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, z_dim))

    def forward(self, x):
        h = self.stage3(self.stage2(self.stage1(self.stem(x))))
        h = self.pool(h).squeeze(-1)
        z = self.fc(h)
        return F.normalize(z, dim=1)


class ECGModel(nn.Module):
    def __init__(self, z_dim=128, num_classes=3, drop=0.1):
        super().__init__()
        self.enc = ECGEncoder(z_dim=z_dim, drop=drop)
        self.cls = nn.Linear(z_dim, num_classes)

    def forward(self, x):
        z = self.enc(x)
        return self.cls(z), z


def beat_feature_vector(w_256: np.ndarray):
    w = w_256.astype(np.float64)
    dw = np.diff(w, prepend=w[0])
    ddw = np.diff(dw, prepend=dw[0])

    down = w[::8]
    ddown = dw[::8]
    stats = np.array([
        np.mean(w), np.std(w), np.min(w), np.max(w),
        np.mean(np.abs(w)), np.std(dw), np.mean(np.abs(dw)),
        np.std(ddw), np.mean(np.abs(ddw)),
        np.percentile(w, 5), np.percentile(w, 25), np.percentile(w, 50), np.percentile(w, 75), np.percentile(w, 95),
        np.sum(w * w) / w.size,
        np.sum(dw * dw) / dw.size,
    ], dtype=np.float64)

    fft = np.fft.rfft(w)
    mag = np.abs(fft)[1:17]
    mag = mag / (np.linalg.norm(mag) + 1e-12)

    feat = np.concatenate([stats, down, ddown, mag], axis=0).astype(np.float64)
    feat = feat / (np.linalg.norm(feat) + 1e-12)
    return feat


def _farthest_point_indices(feats: np.ndarray, K: int, seed: int):
    set_seed(seed)
    N = feats.shape[0]
    if K >= N:
        return np.arange(N, dtype=np.int64)

    first = random.randrange(N)
    chosen = [first]
    diff = feats - feats[first:first + 1]
    dist2 = np.sum(diff * diff, axis=1)

    for _ in range(K - 1):
        nxt = int(np.argmax(dist2))
        chosen.append(nxt)
        diff = feats - feats[nxt:nxt + 1]
        d2 = np.sum(diff * diff, axis=1)
        dist2 = np.minimum(dist2, d2)

    return np.array(chosen, dtype=np.int64)


def sample_diverse_proportionate(
    ds_train: BeatDS,
    class_to_train: dict,
    total: int,
    per_class_candidate_cap: int = 6000,
    seed: int = 0,
):
    """
    Proportionate class sizes, then farthest point inside each class slice.
    """
    set_seed(seed)
    alloc = _alloc_proportionate(class_to_train, total)
    out = []
    for c, k in alloc.items():
        inds = class_to_train[c][:]
        random.shuffle(inds)
        cand = inds[:min(per_class_candidate_cap, len(inds))]
        if len(cand) == 0 or k <= 0:
            continue

        feats = []
        for idx in cand:
            w, _ = ds_train[idx]
            w = w.squeeze(0).numpy().astype(np.float32)
            feats.append(beat_feature_vector(w))
        feats = np.stack(feats, axis=0)

        pick_local = _farthest_point_indices(feats, K=min(k, feats.shape[0]), seed=seed + 123 + 17 * int(c))
        out.extend([cand[i] for i in pick_local.tolist()])

    random.shuffle(out)
    return out[:total]


def select_diverse_stable_proportionate(
    ds_train: BeatDS,
    class_to_train: dict,
    total: int,
    scorer_model,
    device,
    learned_by_class: dict,
    params: AugParams,
    r_index: int,
    beta: float = 2.0,
    per_class_candidate_cap: int = 2500,
    seed: int = 0,
    md_cache: dict = None,
):
    """
    Proportionate class sizes, farthest point with stability penalty inside each class.
    score = dist2 / (1 + beta * md_norm)
    """
    set_seed(seed)
    alloc = _alloc_proportionate(class_to_train, total)
    out = []
    if md_cache is None:
        md_cache = {}

    for c, kpick in alloc.items():
        c = int(c)
        if kpick <= 0:
            continue

        inds = class_to_train[c][:]
        random.shuffle(inds)
        cand = inds[:min(per_class_candidate_cap, len(inds))]
        if len(cand) == 0:
            continue

        feats = []
        mds = np.zeros((len(cand),), dtype=np.float64)

        for j, idx in enumerate(cand):
            w, _ = ds_train[idx]
            w_np = w.squeeze(0).numpy().astype(np.float32)
            feats.append(beat_feature_vector(w_np))

            key = (int(idx), int(c))
            if key in md_cache:
                mds[j] = float(md_cache[key])
            else:
                md = margin_drop_score(w_np, int(c), scorer_model, device, learned_by_class, params, r_index)
                md_cache[key] = float(md)
                mds[j] = float(md)

        feats = np.stack(feats, axis=0).astype(np.float64)

        md_min = float(np.min(mds))
        md_max = float(np.max(mds))
        denom = max(1e-12, md_max - md_min)
        mdn = (mds - md_min) / denom

        N = feats.shape[0]
        K = min(int(kpick), N)
        if K >= N:
            out.extend(cand)
            continue

        first = random.randrange(N)
        chosen = [first]
        diff = feats - feats[first:first + 1]
        dist2 = np.sum(diff * diff, axis=1)

        for _ in range(K - 1):
            score = dist2 / (1.0 + beta * mdn)
            score[chosen] = -1.0
            nxt = int(np.argmax(score))
            chosen.append(nxt)
            diff = feats - feats[nxt:nxt + 1]
            d2 = np.sum(diff * diff, axis=1)
            dist2 = np.minimum(dist2, d2)

        out.extend([cand[i] for i in chosen])

    random.shuffle(out)
    return out[:total], md_cache


def train_supervised(ds_train, subset_indices, model, device, steps=600, batch_size=256, lr=2e-3):
    class_to = build_class_index(ds_train, allowed_indices=subset_indices)
    classes = sorted(class_to.keys())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    model.train()

    for step in range(steps):
        per_class = max(16, batch_size // max(1, len(classes)))
        batch_w, batch_y = [], []
        for c in classes:
            inds = class_to[c]
            chosen = random.choices(inds, k=per_class)
            for idx in chosen:
                w, y = ds_train[idx]
                batch_w.append(w)
                batch_y.append(y)
        batch_w = batch_w[:batch_size]
        batch_y = batch_y[:batch_size]
        X = torch.stack(batch_w).to(device)
        Y = torch.tensor(batch_y, device=device, dtype=torch.long)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits, _ = model(X)
            loss = F.cross_entropy(logits, Y)

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        if (step + 1) % 200 == 0:
            print("train step", step + 1, "loss", float(loss.item()))


def train_supervised_weighted(
    ds_train,
    subset_indices,
    sample_weight_map: dict,
    model,
    device,
    steps=600,
    batch_size=256,
    lr=2e-3,
):
    class_to = build_class_index(ds_train, allowed_indices=subset_indices)
    classes = sorted(class_to.keys())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    model.train()

    for step in range(steps):
        per_class = max(16, batch_size // max(1, len(classes)))
        batch_w, batch_y, batch_wt = [], [], []
        for c in classes:
            inds = class_to[c]
            chosen = random.choices(inds, k=per_class)
            for idx in chosen:
                w, y = ds_train[idx]
                batch_w.append(w)
                batch_y.append(y)
                batch_wt.append(float(sample_weight_map.get(int(idx), 1.0)))

        batch_w = batch_w[:batch_size]
        batch_y = batch_y[:batch_size]
        batch_wt = batch_wt[:batch_size]

        X = torch.stack(batch_w).to(device)
        Y = torch.tensor(batch_y, device=device, dtype=torch.long)
        WT = torch.tensor(batch_wt, device=device, dtype=torch.float32)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits, _ = model(X)
            per = F.cross_entropy(logits, Y, reduction="none")
            loss = (per * WT).mean()

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        if (step + 1) % 200 == 0:
            print("train step", step + 1, "loss", float(loss.item()))


@torch.no_grad()
def eval_head_accuracy(ds_eval, model: ECGModel, device, max_batches=120, batch_size=512):
    model.eval()
    loader = torch.utils.data.DataLoader(ds_eval, batch_size=batch_size, shuffle=True, num_workers=0)
    correct = 0
    total = 0
    for b, (w, y) in enumerate(loader):
        w = w.to(device)
        y = y.to(device)
        logits, _ = model(w)
        pred = torch.argmax(logits, dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())
        if b + 1 >= max_batches:
            break
    return float(correct) / float(max(1, total))


@torch.no_grad()
def eval_head_accuracy_subset(ds_eval, subset_indices, model: ECGModel, device, batch_size=512):
    model.eval()
    correct = 0
    total = 0
    for i in range(0, len(subset_indices), batch_size):
        batch = subset_indices[i:i + batch_size]
        w_list = []
        y_list = []
        for idx in batch:
            w, y = ds_eval[int(idx)]
            w_list.append(w)
            y_list.append(int(y))
        X = torch.stack(w_list).to(device)
        Y = torch.tensor(y_list, device=device, dtype=torch.long)
        logits, _ = model(X)
        pred = torch.argmax(logits, dim=1)
        correct += int((pred == Y).sum().item())
        total += int(Y.numel())
    return float(correct) / float(max(1, total))


@torch.no_grad()
def eval_head_accuracy_perturbed_subset(ds_eval, subset_indices, model: ECGModel, device, learned_by_class, params: AugParams, r_index: int, seed=0, batch_size=256):
    seed = int(seed) % (2**32 - 1)
    model.eval()
    correct = 0
    total = 0
    for bi in range(0, len(subset_indices), batch_size):
        batch = subset_indices[bi:bi + batch_size]
        w2 = []
        y2 = []
        for j, idx in enumerate(batch):
            w, y = ds_eval[int(idx)]
            w_np = w.squeeze(0).numpy().astype(np.float32)
            yv = int(y)
            s2 = (seed + 1000003 * (bi // batch_size) + j) % (2**32 - 1)
            w_p = perturb_one_beat(w_np, yv, learned_by_class, params, r_index, seed=s2)
            w2.append(torch.tensor(w_p, dtype=torch.float32).unsqueeze(0))
            y2.append(yv)

        X = torch.stack(w2, dim=0).to(device)
        Y = torch.tensor(y2, device=device, dtype=torch.long)

        logits, _ = model(X)
        pred = torch.argmax(logits, dim=1)
        correct += int((pred == Y).sum().item())
        total += int(Y.numel())
    return float(correct) / float(max(1, total))


def train_and_eval_once(name, ds_train, ds_eval, subset, device):
    m = ECGModel().to(device)
    train_supervised(ds_train, subset, m, device, steps=600, batch_size=256, lr=2e-3)
    acc = eval_head_accuracy(ds_eval, m, device)
    print(name, "head_acc", acc)
    return acc


def train_and_eval_once_weighted(name, ds_train, ds_eval, subset, weight_map, device):
    m = ECGModel().to(device)
    train_supervised_weighted(ds_train, subset, weight_map, m, device, steps=600, batch_size=256, lr=2e-3)
    acc = eval_head_accuracy(ds_eval, m, device)
    print(name, "head_acc", acc)
    return acc


def run_experiment_once():
    CONFIG = {
        "EXPERIMENT_SEED": 0,
        "SPLIT_SEED": 123,
        "BUDGETS_TOTAL": [900, 1800, 3600],
        "RANDOM_REPEATS": 7,
        "BETA": 2.0,
        "LAMBDA_W": 2.0,
        "EXPR_SUBSET": 9000,
        "SCORER_SUBSET": 9000,
        "EVAL_MODE": "full",
        "STRESS_SUBSET_SIZE": 6000,
    }

    BASE_SEED = int(CONFIG["EXPERIMENT_SEED"])
    set_seed(BASE_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    if device.type == "cuda":
        print("gpu:", torch.cuda.get_device_name(0))

    db_dir = download_mitbih("/content/mitbih")
    print("using db_dir:", db_dir)

    (Xtr, ytr), (Xte, yte), r_index = build_dataset_from_mitdb(db_dir, split_seed=CONFIG["SPLIT_SEED"])
    print("R index in window:", r_index)

    ds_train = BeatDS(Xtr, ytr)
    ds_eval = BeatDS(Xte, yte)
    class_to_train = build_class_index(ds_train)
    params = AugParams()

    print("eval mode:", "full test" if CONFIG["EVAL_MODE"] == "full" else "subset")

    stress_subset = None
    if CONFIG["EVAL_MODE"] != "full":
        class_to_test = build_class_index(ds_eval)
        stress_subset = sample_diverse_proportionate(ds_eval, class_to_test, total=min(CONFIG["STRESS_SUBSET_SIZE"], len(ds_eval)), seed=777)
        print("stress test subset size", len(stress_subset))

    print("\nlearning frozen expressions once")
    set_seed(BASE_SEED + 12345)
    expr_subset = sample_diverse_proportionate(ds_train, class_to_train, total=CONFIG["EXPR_SUBSET"], per_class_candidate_cap=6000, seed=BASE_SEED + 12345)
    learned_by_class = learn_class_expressions_frozen(ds_train, build_class_index(ds_train, expr_subset), r_index, params)
    print("learned expressions:", {int(k): learned_by_class[k] for k in learned_by_class})

    print("\ntraining scorer model")
    set_seed(BASE_SEED + 777)
    scorer_subset = sample_diverse_proportionate(ds_train, class_to_train, total=CONFIG["SCORER_SUBSET"], per_class_candidate_cap=6000, seed=BASE_SEED + 777)
    scorer = ECGModel().to(device)
    train_supervised(ds_train, scorer_subset, scorer, device, steps=450, batch_size=256, lr=2e-3)

    md_cache = {}

    print("\nExperiment budgets with proportionate train subsets plus random baseline")
    for B in CONFIG["BUDGETS_TOTAL"]:
        print("\nBudget total", B)

        accs_random = []
        for rep in range(CONFIG["RANDOM_REPEATS"]):
            subset = sample_random_proportionate(class_to_train, total=B, seed=BASE_SEED + 9000 + 101 * rep + B)
            acc = train_and_eval_once(f"random_rep{rep+1}", ds_train, ds_eval, subset, device)
            accs_random.append(acc)
        random_mean = float(np.mean(accs_random))
        random_std = float(np.std(accs_random))

        diverse_set = sample_diverse_proportionate(ds_train, class_to_train, total=B, per_class_candidate_cap=6000, seed=BASE_SEED + 2000 + B)

        mixed_set, md_cache = select_diverse_stable_proportionate(
            ds_train, class_to_train, total=B,
            scorer_model=scorer, device=device,
            learned_by_class=learned_by_class, params=params, r_index=r_index,
            beta=float(CONFIG["BETA"]),
            per_class_candidate_cap=2500,
            seed=BASE_SEED + 3000 + B,
            md_cache=md_cache,
        )

        print("training diverse only")
        acc_div = train_and_eval_once("diverse", ds_train, ds_eval, diverse_set, device)

        print("training mixed diverse and stable")
        acc_mix = train_and_eval_once("mixed", ds_train, ds_eval, mixed_set, device)

        lam = float(CONFIG["LAMBDA_W"])
        weight_map = {}
        for idx in diverse_set:
            w, y = ds_train[int(idx)]
            y = int(y)
            key = (int(idx), int(y))
            if key not in md_cache:
                md_cache[key] = float(margin_drop_score(w.squeeze(0).numpy().astype(np.float32), y, scorer, device, learned_by_class, params, r_index))
            md = float(md_cache[key])
            wt = float(math.exp(-lam * md))
            if wt < 0.05:
                wt = 0.05
            weight_map[int(idx)] = wt

        print("training diverse with stability weighted loss")
        acc_w = train_and_eval_once_weighted("diverse_weighted", ds_train, ds_eval, diverse_set, weight_map, device)

        print("\nRobustness test on constrained perturbed eval")
        model_tmp = ECGModel().to(device)
        train_supervised(ds_train, diverse_set, model_tmp, device, steps=600, batch_size=256, lr=2e-3)

        if CONFIG["EVAL_MODE"] == "full":
            acc_clean = eval_head_accuracy(ds_eval, model_tmp, device)
            class_to_test = build_class_index(ds_eval)
            stress_subset2 = sample_diverse_proportionate(ds_eval, class_to_test, total=min(CONFIG["STRESS_SUBSET_SIZE"], len(ds_eval)), seed=BASE_SEED + 444 + B)
            acc_pert = eval_head_accuracy_perturbed_subset(ds_eval, stress_subset2, model_tmp, device, learned_by_class, params, r_index, seed=BASE_SEED + 7000 + B)
            print("diverse_clean_full", acc_clean, "diverse_perturbed_stress", acc_pert)
        else:
            acc_clean_stress = eval_head_accuracy_subset(ds_eval, stress_subset, model_tmp, device)
            acc_pert_stress = eval_head_accuracy_perturbed_subset(ds_eval, stress_subset, model_tmp, device, learned_by_class, params, r_index, seed=BASE_SEED + 7000 + B)
            print("diverse_clean_stress", acc_clean_stress, "diverse_perturbed_stress", acc_pert_stress)

        print("\nSummary budget", B)
        print("random_mean", random_mean, "random_std", random_std, "repeats", CONFIG["RANDOM_REPEATS"])
        print("diverse", acc_div)
        print("mixed", acc_mix)
        print("diverse_weighted", acc_w)

    print("\nDone")


if __name__ == "__main__":
    run_experiment_once()

