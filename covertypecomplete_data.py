# FULL-DATA COVERTYPE CHECK: same script, same settings as otherdatasetsandnn_simplified2.py,
# the ONLY change is that Covertype uses all 581,012 samples instead of max 8000 per class.
import csv
import time
import warnings
import numpy as np
import torch
import torch.nn as nn

from model_multi import MNISTCNY19           # MNISTCNY19(n_classes, in_channels=1, input_size=28)
from run_baseline import seed_all, DEVICE
from monitor_rotated import RotatedBox, LayerMonitor, Box, cluster_refinement

warnings.filterwarnings("ignore", category=DeprecationWarning)

# =====================================================================
# SIMPLIFIED FINAL GENERALISATION EXPERIMENT  (v2: two networks on the same datasets)
#
# Question 1: does removing outliers from the fit data help the monitor?      (raw vs clean)
# Question 2: does the rotated box beat the axis-aligned box?                 (box vs rotated)
# -> only 4 variants: box, box_clean, rotated, rotated_clean.
#    (ellipsoids and box/ellipsoid intersections are NOT part of this experiment)
#
# GRID: 2 networks x datasets
#                    MNIST   FashionMNIST   CIFAR-10   Covertype (tabular)
#   MNISTCNY19 (CNN)   x          x             x          -   (a CNN needs images)
#   MLP (dense only)   x          x             x          x
#  -> same data, different network  = effect of the NETWORK
#  -> same network, different data  = effect of the DATA
#
# DESIGN CHOICES (why):
#  * Same training recipe for both networks on images (Adam, lr 1e-3, bs 128, 5 epochs).
#  * MLP sees flattened images; Covertype uses 30 epochs (small tabular data needs more passes).
#  * Same monitored layers everywhere: -1 (softmax, plain Box), -2, -3, -4 (hidden layers).
#  * Known classes = first n classes, all other classes = novel (as in the original MNIST experiment).
#  * NO LEAKAGE: network trains on KNOWN TRAIN data only. Correctly classified train samples are split
#    80/20 into FIT and VALIDATION. Outlier removal, k-means and boxes use FIT only. Epsilon is chosen
#    on VALIDATION only (strictest epsilon with validation false warnings <= 5%). TEST is only reported.
#  * Epsilon selection gives each variant a slightly different false-warning rate, so the FAIR comparison
#    is the MATCHED false-warning table (detection interpolated at test FW = 3 / 5 / 8 %).
#  * 3 seeds (0, 1, 2); we report the mean change and the % of runs where the change is positive.
# =====================================================================
THRESHOLD = 0.07
PRESET = "final"                  # "quick_test" (seed 0, n=3) or "final" (seeds 0-2, full n range)
SEEDS = [0] if PRESET == "quick_test" else [0, 1, 2]

# --- what to run -------------------------------------------------------------------------------
CNN_RUNS = ["mnist_cny19", "fmnist_cny19", "cifar10_cny19"]
MLP_RUNS = ["mnist_mlp", "fmnist_mlp", "cifar10_mlp", "covtype_mlp"]
RUN = ["covtype_mlp_full"]        # ONLY the full-data Covertype experiment
# To run the two halves separately (e.g. the CNN half is already finished):
#   RUN = MLP_RUNS ; OUT_SUFFIX = "_mlp" ; EXTRA_CSVS = ["<csv of the CNN half>"]
OUT_SUFFIX = "_covtype_full"     # separate CSV, the final CSV is not overwritten
EXTRA_CSVS = ["results_simplified_generalisation_final_otherdatasetsandnn.csv"]   # earlier covtype_mlp (8000/class)
SUMMARY_DATASETS = ["covtype_mlp", "covtype_mlp_full"]   # final summary compares only these two
OUT_FILE = f"results_simplified_generalisation_{PRESET}_otherdatasetsandnn{OUT_SUFFIX}.csv"

LR = 1e-3
BATCH = 128
EXPERIMENTS = {
    "mnist_cny19":   dict(kind="image",   data="MNIST",        net="cny19", epochs=5,  n_range=range(2, 10)),
    "fmnist_cny19":  dict(kind="image",   data="FashionMNIST", net="cny19", epochs=5,  n_range=range(2, 10)),
    "cifar10_cny19": dict(kind="image",   data="CIFAR10",      net="cny19", epochs=5,  n_range=range(2, 10)),
    "mnist_mlp":     dict(kind="image",   data="MNIST",        net="mlp",   epochs=5,  n_range=range(2, 10)),
    "fmnist_mlp":    dict(kind="image",   data="FashionMNIST", net="mlp",   epochs=5,  n_range=range(2, 10)),
    "cifar10_mlp":   dict(kind="image",   data="CIFAR10",      net="mlp",   epochs=5,  n_range=range(2, 10)),
    "covtype_mlp":   dict(kind="tabular", data="Covertype",    net="mlp",   epochs=30, n_range=range(2, 5)),
    # NEW: identical to covtype_mlp, but uses ALL Covertype samples (max_per_class=None)
    "covtype_mlp_full": dict(kind="tabular", data="Covertype", net="mlp", epochs=30, n_range=range(2, 5), max_per_class=None),
}
if PRESET == "quick_test":
    for c in EXPERIMENTS.values():
        c["n_range"] = [3]

VAL_FRAC = 0.2
TAB_TRAIN_FRAC = 0.7              # Covertype: train share per class (rest = test)
TAB_MAX_PER_CLASS = 8000          # Covertype: fixed subsample per class, keeps the run fast
TARGET_FW = 0.05
EPSILONS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.5]
MATCH_FW = [3, 5, 8]
MAX_GAP = 5.0                     # matched-FW only if the 2 curve points are <= 5 FW points apart
OUTLIER_FRAC = 0.01               # drop the 1% farthest fit points per class and layer
LAYERS = [-1, -2, -3, -4]

SHAPES = {"box": Box, "rotated": RotatedBox}
V = {}
for s in SHAPES:
    V[s] = dict(shape=s, clean=False)
    V[s + "_clean"] = dict(shape=s, clean=True)

EFFECTS = [   # (label, variant, reference): change in detection at matched FW = 5% (positive = variant better)
    ("outliers: box", "box_clean", "box"),
    ("outliers: rotated", "rotated_clean", "rotated"),
    ("rotated vs box (raw)", "rotated", "box"),
    ("rotated vs box (clean)", "rotated_clean", "box_clean"),
    ("rotated_clean vs box (raw)", "rotated_clean", "box"),
]


# =====================================================================
# NETWORKS
# =====================================================================
class MLP(nn.Module):
    """Dense only: input -> 128 (-4) -> 64 (-3) -> 32 (-2) -> classes. Images are flattened."""
    def __init__(self, in_features, n_classes):
        super().__init__()
        self.fc1, self.fc2, self.fc3 = nn.Linear(in_features, 128), nn.Linear(128, 64), nn.Linear(64, 32)
        self.out = nn.Linear(32, n_classes)

    def forward(self, x, return_layers=False):
        h128 = torch.relu(self.fc1(x.flatten(1)))
        h64 = torch.relu(self.fc2(h128))
        h32 = torch.relu(self.fc3(h64))
        logits = self.out(h32)
        if not return_layers:
            return logits
        return logits, {-1: torch.softmax(logits, 1), -2: h32, -3: h64, -4: h128}


def build_net(cfg, X, n):
    if cfg["net"] == "cny19":
        return MNISTCNY19(n, in_channels=X.shape[1], input_size=X.shape[-1])   # 1x28x28 or 3x32x32
    return MLP(int(np.prod(X.shape[1:])), n)                                   # 784, 3072 or 54 inputs


# =====================================================================
# DATA  (known classes = 0..n-1, every other class >= n is novel)
# =====================================================================
POOLS = {}


def load_pool(cfg):
    key = (cfg["data"], cfg.get("max_per_class", TAB_MAX_PER_CLASS)) if cfg["kind"] == "tabular" else cfg["data"]
    if key in POOLS:
        return POOLS[key]
    if cfg["kind"] == "tabular":
        from sklearn.datasets import fetch_covtype            # downloads ~11 MB once into ./data
        d = fetch_covtype(data_home="data")
        X, y = d.data, d.target.astype(int) - 1               # classes 0..6
        rng = np.random.default_rng(0)                        # fixed subsample
        keep = np.concatenate([rng.permutation(np.where(y == c)[0])[:cfg.get("max_per_class", TAB_MAX_PER_CLASS)] for c in np.unique(y)])
        POOLS[key] = dict(X=X[keep], y=y[keep], n_total=int(y.max()) + 1)
    else:
        from torchvision import datasets
        cls = getattr(datasets, key)
        def prep(ds):
            X = np.asarray(ds.data)
            X = X[:, None] if X.ndim == 3 else X.transpose(0, 3, 1, 2)      # -> N x C x H x W
            return (torch.tensor(X, dtype=torch.float32) / 255 - 0.5) / 0.5, np.array(ds.targets)
        Xtr, ytr = prep(cls("data", train=True, download=True))
        Xte, yte = prep(cls("data", train=False, download=True))
        POOLS[key] = dict(Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, n_total=int(ytr.max()) + 1)
    return POOLS[key]


def get_split(cfg, pool, seed, n):
    """Returns Xtr, ytr, Xte, yte. Images: official train/test split. Covertype: per-seed stratified split."""
    if cfg["kind"] == "image":
        return pool["Xtr"], pool["ytr"], pool["Xte"], pool["yte"]
    X, y = pool["X"], pool["y"]
    rng = np.random.default_rng(seed)
    is_tr = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        is_tr[idx[:int(TAB_TRAIN_FRAC * len(idx))]] = True
    known_tr = is_tr & (y < n)
    mu = X[known_tr].mean(0)                                  # standardise with known TRAIN samples only
    sd = np.maximum(X[known_tr].std(0), 0.1)
    Z = torch.tensor((X - mu) / sd, dtype=torch.float32)
    return Z[torch.as_tensor(is_tr)], y[is_tr], Z[torch.as_tensor(~is_tr)], y[~is_tr]


def subset(X, mask):
    return X[torch.as_tensor(np.asarray(mask))]


# =====================================================================
# TRAIN / EXTRACT
# =====================================================================
def train_net(model, cfg, X, y):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ce = nn.CrossEntropyLoss()
    yt = torch.as_tensor(y, dtype=torch.long)
    model.train()
    for ep in range(cfg["epochs"]):
        correct = tot = 0
        perm = torch.randperm(len(X))
        for i in range(0, len(X), BATCH):
            xb, yb = X[perm[i:i + BATCH]].to(DEVICE), yt[perm[i:i + BATCH]].to(DEVICE)
            out = model(xb)
            loss = ce(out, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            correct += (out.argmax(1) == yb).sum().item(); tot += len(yb)
    print(f"      network train acc (last epoch) = {correct / tot:.3f}")
    model.eval()


@torch.no_grad()
def extract(model, X):
    outs = {l: [] for l in LAYERS}
    for i in range(0, len(X), 1024):
        _, h = model(X[i:i + 1024].to(DEVICE), return_layers=True)
        for l in LAYERS:
            outs[l].append(h[l].cpu().numpy())
    return {l: np.concatenate(v) for l, v in outs.items()}


def take(Vd, mask):
    return {l: v[mask] for l, v in Vd.items()}


def stats(correct, acc, y, n):
    """known & correctly classified: rejected = false warning, accepted = true negative.
    novel: rejected = detected, accepted = undetected."""
    known = y < n
    kc = known & correct
    return dict(nov_det=int((~known & ~acc).sum()), nov_undet=int((~known & acc).sum()),
                fp=int((kc & ~acc).sum()), tn=int((kc & acc).sum()))


# =====================================================================
# OUTLIER REMOVAL (fit part only) + MONITORS
# =====================================================================
def remove_outliers(Vd, y, n):
    keep = np.ones(len(y), dtype=bool)
    for l in LAYERS:
        for c in range(n):
            idx = np.where(y == c)[0]
            if len(idx) < 20:
                continue
            X = Vd[l][idx]
            d = (((X - np.median(X, 0)) / (X.std(0) + 1e-9)) ** 2).mean(1)
            keep[idx[d > np.quantile(d, 1 - OUTLIER_FRAC)]] = False
    return keep


CLUSTERS = {}      # k-means cached per data version -> box and rotated box use the SAME clusters


class CachedLayerMonitor(LayerMonitor):
    def fit(self, Vl, y, n_classes, key):
        rng = np.random.default_rng(0)
        for c in range(n_classes):
            pts = Vl[y == c]
            if len(pts) == 0:
                self.shapes[c] = []
                continue
            if (key, c) not in CLUSTERS:
                CLUSTERS[(key, c)] = cluster_refinement(pts, self.threshold).predict(pts)
            lab = CLUSTERS[(key, c)]
            self.shapes[c] = [self._make_shape(pts[lab == j], rng) for j in np.unique(lab)]
        return self


class ShapeMonitor:
    """One shape per cluster, per layer; every layer must accept. Layer -1 is always a plain Box."""
    def __init__(self, shape_cls, clean):
        self.shape_cls, self.clean = shape_cls, clean

    def fit(self, Vd, y, n):
        self.mons = {}
        for l in LAYERS:
            cls, key = (Box, ("L1", self.clean)) if l == -1 else (self.shape_cls, (self.clean, l))
            self.mons[l] = CachedLayerMonitor(shape_cls=cls, threshold=THRESHOLD).fit(Vd[l], y, n, key)
        return self

    def n_clusters(self):
        return sum(len(s) for m in self.mons.values() for s in m.shapes.values())

    def accepts(self, Vd, preds, eps):
        ok = np.ones(len(preds), dtype=bool)
        for l, m in self.mons.items():
            m.epsilon = eps
            ok &= m.accepts(Vd[l], preds)
        return ok


# =====================================================================
# REPORTING
# =====================================================================
def test_rates(r):
    return (100 * r["nov_det"] / max(r["nov_det"] + r["nov_undet"], 1),
            100 * r["fp"] / max(r["fp"] + r["tn"], 1))


def det_at_fw(g, point):
    """Detection % at a test FW %, interpolated along ONE run's curve (NaN if outside the curve or a cliff)."""
    pts = sorted(test_rates(r)[::-1] for r in g)
    fw, det = [p[0] for p in pts], [p[1] for p in pts]
    if not (fw[0] <= point <= fw[-1]):
        return np.nan
    i = int(np.searchsorted(fw, point))
    lo, hi = max(i - 1, 0), i
    if fw[hi] - fw[lo] > MAX_GAP:
        return np.nan
    return float(np.interp(point, fw, det))


def matched(rs, point):
    groups = {}                                   # key includes the experiment, so pooling never mixes curves
    for r in rs:
        groups.setdefault((r["dataset"], r["method"], r["n_classes"], r["seed"]), []).append(r)
    return {k: det_at_fw(g, point) for k, g in groups.items()}


def effect_diffs(rs, a, b):
    d = matched(rs, 5)
    return [d[(ds, a, n, s)] - d[(ds, b, n, s)] for (ds, m, n, s) in d
            if m == a and (ds, b, n, s) in d and not np.isnan(d[(ds, a, n, s)]) and not np.isnan(d[(ds, b, n, s)])]


def print_table(rs):
    print(f"{'method':16s}{'eps':>7s}{'valFW%':>8s}{'det%':>8s}{'FW%':>8s}{'clusters':>10s}{'reached':>9s}")
    for label in dict.fromkeys(r["method"] for r in rs):
        g = [r for r in rs if r["method"] == label]
        t = np.array([test_rates(r) for r in g])
        print(f"{label:16s}{np.mean([r['param'] for r in g]):7.3f}{np.mean([r['val_fw_pct'] for r in g]):8.1f}"
              f"{t[:, 0].mean():8.1f}{t[:, 1].mean():8.1f}{np.mean([r['n_clusters'] for r in g]):10.1f}"
              f"{sum(r['target_reached'] for r in g):5d}/{len(g):<3d}")


def print_matched(rs):
    maps = {p: matched(rs, p) for p in MATCH_FW}
    print(f"{'method':16s}" + "".join(f"{'det% at FW=' + str(p) + '%':>16s}" for p in MATCH_FW))
    for label in dict.fromkeys(r["method"] for r in rs):
        line = f"{label:16s}"
        for p in MATCH_FW:
            v = [x for (_, m, _, _), x in maps[p].items() if m == label and not np.isnan(x)]
            line += f"{np.mean(v):9.1f} ({len(v):2d})  " if v else f"{'n/a':>16s}"
        print(line)


def print_effects(rs):
    print(f"{'comparison':30s}{'mean change':>13s}{'std':>8s}{'runs':>6s}{'% runs >0':>11s}")
    for label, a, b in EFFECTS:
        d = effect_diffs(rs, a, b)
        if d:
            print(f"{label:30s}{np.mean(d):+10.1f} pt{np.std(d):8.1f}{len(d):6d}{100 * np.mean(np.array(d) > 0):10.0f}%")


def report(rs, title):
    print(f"\n================ {title} ================")
    print("A) epsilon chosen on VALIDATION (strictest with val FW <= 5%). 'reached' = runs that hit the target.")
    print_table([r for r in rs if r["selected"]])
    print("\nB) MATCHED FW: detection at test FW = 3 / 5 / 8 %  ((k) = runs with a valid interpolation)")
    print("   -> fair comparison, because variants end up with slightly different FW in table A")
    print_matched(rs)
    print("\nC) EFFECT at matched FW = 5%  (positive = first variant better; '% runs >0' = consistency over runs)")
    print_effects(rs)


def cell(d, w):
    return (f"{np.mean(d):+.1f} ({len(d)})" if d else "n/a").rjust(w)


def summary(rows):
    W = 15
    names = list(dict.fromkeys(r["dataset"] for r in rows))
    print("\n\n================ SUMMARY 1: every experiment (change in det% at FW=5%, (k) = runs) ================")
    print(f"{'comparison':28s}" + "".join(f"{x:>{W}s}" for x in names))
    for label, a, b in EFFECTS:
        print(f"{label:28s}" + "".join(cell(effect_diffs([r for r in rows if r['dataset'] == ds], a, b), W)
                                       for ds in names))
    nets = list(dict.fromkeys(r["network"] for r in rows))
    print("\n================ SUMMARY 2: pooled by NETWORK (all its datasets together) ================")
    print(f"{'comparison':28s}" + "".join(f"{x:>{W}s}" for x in nets))
    for label, a, b in EFFECTS:
        print(f"{label:28s}" + "".join(cell(effect_diffs([r for r in rows if r['network'] == net], a, b), W)
                                       for net in nets))
    print("\nReading: 'generalises' needs the SAME sign in most experiments AND for both networks.")
    print("Always check '% runs >0' in the per-experiment tables, not only the mean.")


def load_rows(path):
    """Read a CSV written by this script (only used for the final summary)."""
    ints = ["seed", "n_classes", "n_clusters", "n_fit", "n_removed", "nov_det", "nov_undet", "fp", "tn"]
    floats = ["param", "val_fw_pct", "fit_s"]
    bools = ["selected", "target_reached", "clean"]
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for k in ints:
                r[k] = int(r[k])
            for k in floats:
                r[k] = float(r[k])
            for k in bools:
                r[k] = r[k] == "True"
            out.append(r)
    return out


def save():
    with open(OUT_FILE, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)


# =====================================================================
# EXPERIMENT
# =====================================================================
print(f"PRESET={PRESET} | seeds={SEEDS} | experiments={RUN} | variants={list(V)}")
rows = []

for exp in RUN:
    cfg = EXPERIMENTS[exp]
    pool = load_pool(cfg)
    exp_rows = []
    print(f"\n######## {exp}: data={cfg['data']} net={cfg['net']} ########")

    for n in cfg["n_range"]:
        if n >= pool["n_total"]:
            continue
        for seed in SEEDS:
            seed_all(seed)
            Xtr, ytr, Xte, yte = get_split(cfg, pool, seed, n)

            # ---- 1) train the network on KNOWN TRAIN data only
            kn = ytr < n
            model = build_net(cfg, Xtr, n).to(DEVICE)
            train_net(model, cfg, subset(Xtr, kn), ytr[kn])

            # ---- 2) monitor data = correctly classified known train samples, split into FIT / VALIDATION
            V_tr = extract(model, subset(Xtr, kn))
            gt = ytr[kn]
            ok = V_tr[-1].argmax(1) == gt
            V_ok, y_ok = take(V_tr, ok), gt[ok]
            is_val = np.zeros(len(y_ok), dtype=bool)
            is_val[np.random.default_rng(seed).permutation(len(y_ok))[:int(VAL_FRAC * len(y_ok))]] = True
            V_fit, y_fit = take(V_ok, ~is_val), y_ok[~is_val]
            V_val, y_val = take(V_ok, is_val), y_ok[is_val]

            # ---- 3) outlier removal on FIT only
            keep = remove_outliers(V_fit, y_fit, n)
            V_cln, y_cln = take(V_fit, keep), y_fit[keep]
            n_removed = int((~keep).sum())

            # ---- 4) TEST (known + novel): reporting only
            V_run = extract(model, Xte)
            pred = V_run[-1].argmax(1)
            correct = pred == yte
            print(f"   n={n} seed={seed}: test acc on known = {correct[yte < n].mean():.4f} | "
                  f"fit {len(y_fit)} val {len(y_val)} | outliers removed {n_removed}")
            CLUSTERS.clear()

            for name, v in V.items():
                Vf, yf = (V_cln, y_cln) if v["clean"] else (V_fit, y_fit)
                seed_all(seed)
                mon = ShapeMonitor(SHAPES[v["shape"]], v["clean"])
                t0 = time.perf_counter()
                mon.fit(Vf, yf, n)
                fit_s = time.perf_counter() - t0
                base = dict(dataset=exp, network=cfg["net"], seed=seed, n_classes=n, method=name,
                            shape=v["shape"], clean=v["clean"], n_clusters=mon.n_clusters(), n_fit=len(yf),
                            n_removed=n_removed if v["clean"] else 0, fit_s=round(fit_s, 2), param_type="epsilon")

                mine, chosen = [], None
                for eps in EPSILONS:
                    val_fw = 1 - mon.accepts(V_val, y_val, eps).mean()
                    if chosen is None and val_fw <= TARGET_FW:
                        chosen = eps                                # selection uses validation only
                    acc = mon.accepts(V_run, pred, eps)
                    row = dict(base, param=eps, val_fw_pct=round(100 * val_fw, 2))
                    row.update(stats(correct, acc, yte, n))
                    mine.append(row)
                reached = chosen is not None
                if not reached:
                    chosen = EPSILONS[-1]                           # loosest value
                for r in mine:
                    r["selected"] = (r["param"] == chosen)
                    r["target_reached"] = reached
                exp_rows.extend(mine)

                s = next(r for r in mine if r["selected"])
                det, fw = test_rates(s)
                print(f"      {name:14s} eps={chosen:<5} valFW={s['val_fw_pct']:4.1f}% | test det {det:5.1f}% "
                      f"FW {fw:4.1f}% | fit {fit_s:.0f}s" + ("" if reached else "  (target not reached)"))

    rows.extend(exp_rows)
    report(exp_rows, f"{exp} (all n, all seeds)")
    save()

all_rows = rows + [r for f in EXTRA_CSVS for r in load_rows(f)]
summary([r for r in all_rows if r["dataset"] in SUMMARY_DATASETS])
print("saved", OUT_FILE)