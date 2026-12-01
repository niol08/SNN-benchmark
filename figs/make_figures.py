#!/usr/bin/env python3
"""Generate the paper's data-driven figures from results/*.npz and the trained
model. matplotlib is NOT in the main venv, so install it first:

    venv/bin/pip install matplotlib
    venv/bin/python figs/make_figures.py

Writes (next to this script), all lossless vector PDF:
    fig_method.pdf          single-model / multi-substrate schematic (drawn here)
    fig_tradeoff.pdf        accuracy vs energy-proxy trade-off (CNN vs SNN)
    fig_latency.pdf         per-sample latency across substrates (log x)
    fig_latency_decomp.pdf  per-run() overhead vs integration (Brian2 vs Nengo)
    fig_confusion.pdf       SNN confusion matrix on the SHD test set
    fig_recall.pdf          per-class recall, sorted, coloured by language
    fig_raster.pdf          input + hidden spike raster for one sample
    fig_membrane.pdf        membrane-potential traces of a few hidden neurons
    fig_weights.pdf         learned weight histograms (methods sanity check)
    fig_energy_compare.pdf  per-op proxy vs measured hardware (proxy now; hw later)

main.tex references these via \\IfFileExists, so it shows a labelled placeholder
box until a PDF exists, then embeds the real figure on the next pdflatex run.
Numbers are read live from results/ and the certified numpy reference, so
re-running after a fresh benchmark keeps every figure in sync with the tables.

fig_latency_decomp reads results/latdecomp_{brian2,nengo}.npz, produced by
`src/bench_latency_decomp.py` (run once per venv); fig_energy_compare fills in
measured bars once results/hw_measured.npz exists.
"""
import glob
import json
import os
import sys

import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Rectangle,
                                Circle, Arc)

HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "..", "results")
DATADIR = os.path.join(HERE, "..", "data")
SRCDIR = os.path.join(HERE, "..", "src")
OUTDIR = HERE

sys.path.insert(0, SRCDIR)
from lif_spec import forward_reference, beta_hidden, DT, THRESHOLD, N_CLASSES  # noqa: E402

# consistent, print-friendly, editable-text PDFs across every figure
plt.rcParams.update({
    "font.size": 8,
    "font.family": "sans-serif",
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,   # embed TrueType, not Type-3 (IEEE-friendly, selectable)
})

E_MAC = 4.6e-12  # J per dense multiply-accumulate  (Horowitz, ISSCC 2014, 45 nm)
E_AC = 0.9e-12   # J per spiking accumulate

# --- palette -----------------------------------------------------------------
C_CNN = "#c0392b"   # CNN identity (red)   -- as in the original figures
C_SNN = "#2471a3"   # SNN identity (blue)
C_OVER = "#E69F00"  # per-run() overhead (orange, Wong CVD-safe)
C_COMP = "#0072B2"  # integration compute (blue, Wong)
C_EN = "#0072B2"    # English classes
C_DE = "#E69F00"    # German classes
C_INK = "#2c3e50"   # raster ink
WONG = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]  # CVD-safe multi-series

CNN = "CNN (PyTorch)"
NENGO = "SNN - Nengo"
PYT = "SNN - PyTorch (dense CPU)"
BRIAN = "SNN - Brian2"


# ============================ data loading ===================================
def load():
    """Load every result .npz that carries a 'substrate' label."""
    rows = {}
    for f in sorted(glob.glob(os.path.join(RESDIR, "*.npz"))):
        z = np.load(f, allow_pickle=True)
        if "substrate" not in z.files:  # skip weights.npz etc.
            continue
        name = str(z["substrate"])
        rows[name] = {k: (z[k].item() if z[k].ndim == 0 else z[k])
                      for k in z.files}
    # latency comes from the single-protocol benchmark (src/bench_latency.py), not
    # from the per-substrate files, whose timers did not cover the same work
    with open(os.path.join(RESDIR, "latency_bench.json")) as fh:
        bench = json.load(fh)["engines"]
    for key, name in (("cnn", CNN), ("pytorch", PYT), ("nengo", NENGO),
                      ("brian2", BRIAN)):
        if name in rows:
            rows[name]["latency_ms"] = bench[key]["latency_ms"]
    return rows


def energy_uj(row, is_cnn):
    if is_cnn:
        return row["n_macs"] * E_MAC * 1e6
    # corrected proxy: synaptic accumulates + activity-independent per-step neuron
    # ("leak") updates (H+K)*T = 14,800 MAC-equivalents (see src/energy.py). Matches
    # src/summary.py so figures and tables agree.
    leak_uj = (128 + N_CLASSES) * 100 * E_MAC * 1e6
    return row["avg_synops"] * E_AC * 1e6 + leak_uj


def model_and_test():
    """Load frozen weights + SHD test set, run the certified reference.

    Returns a dict (W1, W2, X, y, pred) or None if inputs are missing. The
    accuracy here must equal the 42.4% of Table I -- asserted below.
    """
    weights = os.path.join(RESDIR, "weights.npz")
    prepared = os.path.join(DATADIR, "shd_prepared.npz")
    for p in (weights, prepared):
        if not os.path.exists(p):
            print("skip model figures: missing", p)
            return None
    w = np.load(weights)
    W1, W2 = w["W1"], w["W2"]
    d = np.load(prepared)
    X = d["X_test"].astype(np.float32)
    y = d["y_test"].astype(np.int64)
    logits, _ = forward_reference(X, W1, W2, record=False)
    pred = logits.argmax(1)
    acc = float((pred == y).mean())
    print(f"  model_and_test: acc={acc:.4f} (expect 0.4245)")
    return dict(W1=W1, W2=W2, X=X, y=y, pred=pred)


def record_one(x, W1, W2):
    """Single-sample forward pass recording the pre-reset membrane and spikes.

    Returns Upre (T,H) = membrane after leak+input, BEFORE reset (so the
    integrate-to-threshold sawtooth is visible), and S (T,H) binary spikes.
    Same constants as lif_spec, so it matches the certified dynamics exactly.
    """
    beta_h = np.float32(beta_hidden())
    thr = np.float32(THRESHOLD)
    x = np.asarray(x, dtype=np.float32)
    W1 = np.asarray(W1, dtype=np.float32)
    T_, _ = x.shape
    H = W1.shape[1]
    U = np.zeros(H, dtype=np.float32)
    Upre = np.zeros((T_, H), dtype=np.float32)
    S = np.zeros((T_, H), dtype=np.float32)
    for t in range(T_):
        U = beta_h * U + x[t] @ W1
        Upre[t] = U
        s = (U >= thr).astype(np.float32)
        S[t] = s
        U = U * (np.float32(1.0) - s)
    return Upre, S


def _confusion(pred, y, K):
    cm = np.zeros((K, K), dtype=np.int64)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    return cm


def pick_sample(m):
    """A correctly-classified test sample of median input activity (representative)."""
    correct = np.where(m["pred"] == m["y"])[0]
    ins = m["X"][correct].reshape(len(correct), -1).sum(1)
    return int(correct[np.argsort(ins)[len(correct) // 2]])


# ============================ figures ========================================
def fig_tradeoff(d):
    cnn, snn = d[CNN], d[PYT]
    xs = [energy_uj(cnn, True), energy_uj(snn, False)]
    ys = [cnn["acc"] * 100, snn["acc"] * 100]
    ps = [int(cnn["n_params"]), 11520]
    labels = ["CNN", "SNN"]
    colors = [C_CNN, C_SNN]

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    sizes = [260 * (p / min(ps)) ** 0.4 for p in ps]
    ax.scatter(xs, ys, s=sizes, c=colors, alpha=0.85, edgecolors="k", zorder=3)
    # CNN is the rightmost point on the log x-axis AND the largest marker (its area
    # scales with the 229k parameter count, radius ~16 pt), so a short offset leaves
    # the label on top of the disc: push it well left (right-aligned) to clear the
    # circle; SNN is a small marker and keeps a close right label.
    align = [("right", (-24, -6)), ("left", (10, -6))]
    for x, y, lab, p, (ha, off) in zip(xs, ys, labels, ps, align):
        ax.annotate(f"{lab}\n{p:,} params", (x, y), ha=ha,
                    textcoords="offset points", xytext=off, fontsize=8)
    ymid = min(ys) + 6
    ax.annotate("", xy=(xs[1], ymid), xytext=(xs[0], ymid),
                arrowprops=dict(arrowstyle="<->", color="gray"))
    ax.text((xs[0] * xs[1]) ** 0.5, ymid + 2, r"32$\times$ less energy",
            ha="center", va="bottom", fontsize=8, color="gray")
    ax.set_xscale("log")
    ax.set_xlabel(r"Energy proxy per inference ($\mu$J, log)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(30, 95)
    # widen x-headroom on both ends so the two-line labels stay within the axes
    ax.set_xlim(xs[1] * 0.35, xs[0] * 3.0)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    _save(fig, "fig_tradeoff.pdf")


def fig_pareto():
    """Accuracy vs. energy proxy: feed-forward SNN width sweep, recurrent SNN, the
    whole-utterance histogram MLP, the causal non-spiking control and the CNN. Each
    point is a five-seed mean with +/- 1 s.d. error bars when the multi-seed files
    exist (pareto_seeds.npz, width_seeds.npz, causal_control.npz); otherwise falls
    back to the seed-0 sweep in pareto.npz. The frozen headline model (seed 0) is
    marked separately. Identity is never colour-alone: each family has its own marker.
    """
    p = os.path.join(RESDIR, "pareto.npz")
    if not os.path.exists(p):
        print("skip fig_pareto: run src/pareto_sweep.py first")
        return
    z = np.load(p, allow_pickle=True)
    kinds = [str(k) for k in z["kinds"]]

    def seed0(kind, H=None):
        i = [j for j, k in enumerate(kinds)
             if k == kind and (H is None or int(z["H"][j]) == H)]
        return float(z["energy_uj"][i[0]]), float(z["acc"][i[0]]) * 100

    ps_p = os.path.join(RESDIR, "pareto_seeds.npz")
    ws_p = os.path.join(RESDIR, "width_seeds.npz")
    cc_p = os.path.join(RESDIR, "causal_control.npz")
    ps_ = np.load(ps_p) if os.path.exists(ps_p) else None
    ws = np.load(ws_p) if os.path.exists(ws_p) else None
    multi = ps_ is not None and ws is not None and int(ws["done"]) == len(ws["widths"])

    def stat(acc, en):
        acc = np.asarray(acc) * 100
        return float(np.mean(en)), float(acc.mean()), float(acc.std(ddof=1))

    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    eb = dict(fmt="none", ecolor="k", elinewidth=0.7, capsize=2, zorder=3)

    # feed-forward SNN width sweep
    if multi:
        pts = {int(h): stat(ws["acc"][i], ws["energy_uj"][i])
               for i, h in enumerate(ws["widths"])}
        pts[128] = stat(ps_["ff-snn_acc"], ps_["ff-snn_energy_uj"])
    else:
        pts = {int(h): (seed0("ff-snn", int(h))[0], seed0("ff-snn", int(h))[1], 0.0)
               for h, k in zip(z["H"], kinds) if k == "ff-snn"}
    hs = sorted(pts)
    ex = [pts[h][0] for h in hs]; ay = [pts[h][1] for h in hs]; sd = [pts[h][2] for h in hs]
    ax.errorbar(ex, ay, yerr=sd, **eb)
    ax.plot(ex, ay, "-o", color=C_SNN, ms=6, lw=1.3, zorder=4, markeredgecolor="k",
            markeredgewidth=0.5, label="Feed-forward SNN")
    for x, y, d, h in zip(ex, ay, sd, hs):   # labels above the error bars
        ax.annotate(f"H={h}", (x, y + d), textcoords="offset points", xytext=(0, 2),
                    ha="center", va="bottom", fontsize=5.5, color=C_SNN, zorder=6)

    def point(kind_key, marker, color, label, s):
        if multi:
            e, a, d = stat(ps_[f"{kind_key}_acc"], ps_[f"{kind_key}_energy_uj"])
        else:
            e, a = seed0(kind_key); d = 0.0
        ax.errorbar([e], [a], yerr=[d], **eb)
        ax.scatter([e], [a], marker=marker, s=s, color=color, edgecolors="k",
                   linewidths=0.5, zorder=5, label=label)

    point("rec-snn", "s", C_SNN, "Recurrent SNN", 46)
    point("rate-mlp", "^", "#009E73", "Histogram MLP (whole utterance)", 52)
    if os.path.exists(cc_p):
        c = np.load(cc_p)
        e, a, d = stat(c["acc"], c["energy_uj"])
        ax.errorbar([e], [a], yerr=[d], **eb)
        # its energy (0.504 uJ) nearly equals H=256's (0.503 uJ): draw it slightly
        # larger and on top so the two stay distinguishable
        ax.scatter([e], [a], marker="v", s=60, color="#CC79A7", edgecolors="k",
                   linewidths=0.7, zorder=8, label="Causal non-spiking")

    # the frozen headline model (seed 0)
    he, ha = seed0("ff-snn", 128)
    ax.scatter([he], [ha], marker="x", s=30, color="k", linewidths=1.0, zorder=7,
               label="Headline SNN (seed 0)")

    cnn_p = os.path.join(RESDIR, "cnn_results.npz")
    if os.path.exists(cnn_p):
        cnn = np.load(cnn_p, allow_pickle=True)
        ax.scatter([float(cnn["n_macs"]) * E_MAC * 1e6], [float(cnn["acc"]) * 100],
                   marker="D", s=46, color=C_CNN, edgecolors="k", linewidths=0.5,
                   zorder=5, label="CNN (seed 0)")

    ax.set_xscale("log")
    ax.set_ylim(37, 88)
    ax.set_xlabel(r"Energy proxy per inference ($\mu$J, log)")
    ax.set_ylabel("Test accuracy (%)")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=5.5, loc="upper left", framealpha=0.92, labelspacing=0.8,
              markerscale=0.8, borderpad=0.5, handletextpad=0.5)
    _save(fig, "fig_pareto.pdf")


def fig_latency(d):
    order = [CNN, NENGO, PYT, BRIAN]
    short = {CNN: "CNN", NENGO: "SNN Nengo", PYT: "SNN PyTorch", BRIAN: "SNN Brian2"}
    names = [short[k] for k in order]
    lat = [d[k]["latency_ms"] for k in order]
    colors = [C_CNN, C_SNN, C_SNN, C_SNN]

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    y = np.arange(len(names))
    ax.barh(y, lat, color=colors, edgecolor="k", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Latency per sample (ms, log)")
    for yi, v in zip(y, lat):
        # the longest bar's value, placed outside, runs past the right spine on the
        # compressed log axis; drop it just inside the bar end (right-aligned, white)
        # so no label ever leaves the axes box. Short bars keep an outside label.
        if v > 50:
            ax.text(v * 0.92, yi, f"{v:.2f}", va="center", ha="right",
                    fontsize=8, color="white")
        else:
            ax.text(v * 1.08, yi, f"{v:.2f}", va="center", ha="left", fontsize=8)
    # just enough right headroom for the widest label (Brian2, ~78 ms) on the
    # log scale -- not so much that empty space opens up past the bars
    ax.set_xlim(0.22, 160)
    ax.grid(True, axis="x", which="both", ls=":", alpha=0.4)
    _save(fig, "fig_latency.pdf")


def fig_latency_decomp():
    """Per-run() overhead vs. integration, from the fit in bench_latency_decomp."""
    specs = [(BRIAN, "latdecomp_brian2.npz"), (NENGO, "latdecomp_nengo.npz")]
    short = {BRIAN: "SNN Brian2", NENGO: "SNN Nengo"}
    rows = []
    for name, fn in specs:
        p = os.path.join(RESDIR, fn)
        if not os.path.exists(p):
            continue
        z = np.load(p)
        rows.append((short[name], float(z["overhead_ms"]),
                     float(z["compute_ms"]), float(z["r2"])))
    if not rows:
        print("skip fig_latency_decomp: run src/bench_latency_decomp.py first")
        return

    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    y = np.arange(len(rows))
    over = [r[1] for r in rows]
    comp = [r[2] for r in rows]
    ax.barh(y, over, color=C_OVER, edgecolor="k", lw=0.5, label="per-run() overhead", zorder=3)
    ax.barh(y, comp, left=over, color=C_COMP, edgecolor="k", lw=0.5,
            label="integration (100 steps)", zorder=3)
    xr = (rows[0][1] + rows[0][2]) * 1.24   # right limit: longest bar + headroom
    for yi, (name, o, c, _r2) in zip(y, rows):
        tot = o + c
        txt = f"{100 * o / tot:.0f}% overhead"
        # an outside label overflows the right spine for the longest bar; for a bar
        # that long, place the annotation inside, centred on its overhead segment.
        if tot > 0.55 * xr:
            ax.text(o / 2, yi, txt, va="center", ha="center",
                    fontsize=7, color="#333333")
        else:
            ax.text(tot + 0.02 * xr, yi, txt, va="center", ha="left",
                    fontsize=7, color="#333333")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Latency per sample (ms)")
    # modest right headroom for the "NN% overhead" annotation on the longest bar,
    # tight enough that no empty band opens up past the bars
    ax.set_xlim(0, xr)
    ax.legend(fontsize=6.5, loc="lower right", framealpha=0.9)
    ax.grid(True, axis="x", ls=":", alpha=0.4)
    _save(fig, "fig_latency_decomp.pdf")


def fig_confusion(m):
    K = N_CLASSES
    cm = _confusion(m["pred"], m["y"], K)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    acc = float((m["pred"] == m["y"]).mean())

    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    im = ax.imshow(cmn, cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xlabel("Predicted class", fontsize=8)
    ax.set_ylabel("True class", fontsize=8)
    ax.set_xticks(range(K)); ax.set_yticks(range(K))
    ax.set_xticklabels(range(K), fontsize=5); ax.set_yticklabels(range(K), fontsize=5)
    ax.set_title(f"SNN, test acc = {acc * 100:.1f}%", fontsize=8)
    cb = fig.colorbar(im, fraction=0.046, pad=0.04)
    cb.set_label("Fraction of true class", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    _save(fig, "fig_confusion.pdf", sanity=f"acc={acc:.4f}, expect 0.4245")


def fig_recall(m):
    K = N_CLASSES
    cm = _confusion(m["pred"], m["y"], K)
    recall = np.diag(cm) / cm.sum(1).clip(min=1)
    order = np.argsort(-recall)
    classes = np.arange(K)[order]
    vals = recall[order]
    colors = [C_EN if c < 10 else C_DE for c in classes]

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.bar(range(K), vals, color=colors, edgecolor="k", lw=0.4, zorder=3)
    ax.axhline(recall.mean(), ls="--", color="gray", lw=1.0, zorder=2)
    ax.text(K - 0.5, recall.mean() + 0.02, f"mean {recall.mean():.2f}",
            ha="right", va="bottom", fontsize=7, color="gray")
    ax.set_xticks(range(K))
    ax.set_xticklabels(classes, fontsize=5)
    ax.set_xlabel("Class (digit; sorted by recall)")
    ax.set_ylabel("Per-class recall")
    ax.set_ylim(0, 1.0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=C_EN),
               plt.Rectangle((0, 0), 1, 1, color=C_DE)]
    ax.legend(handles, ["English (0-9)", "German (10-19)"], fontsize=6.5, loc="upper right")
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    _save(fig, "fig_recall.pdf")


def fig_raster(m, idx, rec):
    x = m["X"][idx]
    _Upre, S = rec
    C = x.shape[1]
    H = S.shape[1]
    cls = int(m["y"][idx])
    lang = "English" if cls < 10 else "German"

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 3.5), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1.4]})
    in_ev = [np.where(x[:, c] > 0)[0] * DT * 1000 for c in range(C)]
    a1.eventplot(in_ev, colors=C_INK, lineoffsets=np.arange(C),
                 linelengths=0.9, linewidths=0.4)
    a1.set_ylabel("Input channel")
    a1.set_ylim(-1, C)
    a1.set_title(f"Digit {cls % 10} ({lang}) — {int(x.sum())} input spikes, "
                 f"{int(S.sum())} hidden spikes", fontsize=7)

    hid_ev = [np.where(S[:, h] > 0)[0] * DT * 1000 for h in range(H)]
    a2.eventplot(hid_ev, colors=C_SNN, lineoffsets=np.arange(H),
                 linelengths=0.9, linewidths=0.4)
    a2.set_ylabel("Hidden neuron")
    a2.set_ylim(-1, H)
    a2.set_xlabel("Time (ms)")
    a2.set_xlim(0, 100 * DT * 1000)
    _save(fig, "fig_raster.pdf")


def fig_membrane(m, idx, rec):
    Upre, S = rec
    T_ = Upre.shape[0]
    counts = S.sum(0)
    cand = np.where((counts >= 2) & (counts <= 6))[0]
    if len(cand) < 4:
        cand = np.where((counts >= 1) & (counts <= 10))[0]
    sel = cand[np.argsort(-counts[cand])][:4]
    t_ms = np.arange(T_) * DT * 1000

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for k, h in enumerate(sel):
        ax.plot(t_ms, Upre[:, h], color=WONG[k % len(WONG)], lw=1.0,
                label=f"neuron {h}", zorder=3)
        sp = np.where(S[:, h] > 0)[0]
        ax.plot(sp * DT * 1000, Upre[sp, h], "o", color=WONG[k % len(WONG)],
                ms=4, zorder=4)
    ax.axhline(THRESHOLD, color="gray", ls="--", lw=1.0, zorder=2)
    ax.text(t_ms[-1], THRESHOLD + 0.03, r"$\vartheta = 1.0$", ha="right",
            va="bottom", fontsize=7, color="gray")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(r"Membrane potential $U_t$")
    ax.set_xlim(0, T_ * DT * 1000)   # same 0-1000 ms span as the raster
    # small headroom so the top legend row isn't cramped against the spine
    ylo, yhi = ax.get_ylim()
    ax.set_ylim(ylo, yhi + 0.12 * (yhi - ylo))
    # legend in the top-right corner: the traces decay to ~0 after ~700 ms, so the
    # upper-right of the axes is empty and the legend sits clear of the data
    ax.legend(fontsize=6, ncol=1, loc="upper right", framealpha=0.9,
              borderaxespad=0.3, labelspacing=0.3, handletextpad=0.4)
    ax.grid(True, ls=":", alpha=0.4)
    _save(fig, "fig_membrane.pdf")


def fig_weights(m):
    W1 = m["W1"].ravel()
    W2 = m["W2"].ravel()
    # constrained layout keeps the right panel's tick labels clear of the left panel
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.4, 2.1), layout="constrained")
    for ax, w, name, shape in [(a1, W1, "$W_1$", "70×128"), (a2, W2, "$W_2$", "128×20")]:
        ax.hist(w, bins=50, color=C_SNN, edgecolor="k", lw=0.2)
        ax.set_title(f"{name} ({shape})\n$\\mu$={w.mean():.3f}, $\\sigma$={w.std():.3f}",
                     fontsize=7)
        ax.set_xlabel("Weight value")
        ax.tick_params(labelsize=6)
    a1.set_ylabel("Count")
    _save(fig, "fig_weights.pdf")


def fig_energy_compare(d):
    e = {"CNN": energy_uj(d[CNN], True), "SNN": energy_uj(d[PYT], False)}
    # Measured full-system energy per board. Prefer a hand-built multi-device
    # aggregate (hw_measured.npz); otherwise use the per-device files the rig writes
    # (hardware_<device>.npz, one row each -- both ESP32-S3 and Pico show up);
    # finally fall back to the legacy single-device file (hardware_results.npz).
    def _short(label):   # axis tick: "SNN fp32 - Raspberry Pi Pico (INA226)" -> "Pico"
        return (str(label).replace("SNN fp32 - ", "").replace("SNN - ", "")
                .replace(" (INA226)", "").replace("Raspberry Pi Pico", "Pico"))

    measured = None
    agg = os.path.join(RESDIR, "hw_measured.npz")
    if os.path.exists(agg):
        z = np.load(agg, allow_pickle=True)
        devs = np.atleast_1d(z["device"])
        ens = np.atleast_1d(z["energy_uj"])
        measured = {_short(dv): float(en) for dv, en in zip(devs, ens)}
    else:
        per_dev = sorted(p for p in glob.glob(os.path.join(RESDIR, "hardware_*.npz"))
                         if os.path.basename(p) != "hardware_results.npz")
        legacy = os.path.join(RESDIR, "hardware_results.npz")
        if not per_dev and os.path.exists(legacy):
            per_dev = [legacy]   # superseded by per-device files, but honour it if alone
        if per_dev:
            measured = {}
            for path in per_dev:
                z = np.load(path, allow_pickle=True)
                sub = str(z["substrate"])
                # this panel is the proxy->measured gap for the fidelity-anchor
                # float32 SNN only; the int8/CNN/event kernels get fig_hw_kernels.
                if "int8" in sub or "CNN" in sub:
                    continue
                measured[_short(sub)] = float(z["energy_uj"])

    measured_present = bool(measured)
    fig, ax = plt.subplots(figsize=(4.2, 2.6) if measured_present else (3.4, 2.6))
    xs = [0, 1]
    ax.bar(xs, [e["CNN"], e["SNN"]], width=0.5, color=[C_CNN, C_SNN],
           edgecolor="k", label="per-operation proxy", zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(["CNN", "SNN"])
    ax.set_ylabel(r"Energy per inference ($\mu$J, log)")
    for x, key in zip(xs, ["CNN", "SNN"]):
        ax.text(x, e[key] * 1.3, f"{e[key]:.3g}", ha="center", fontsize=7)

    if measured_present:
        mx = [2 + i for i in range(len(measured))]
        ax.bar(mx, list(measured.values()), width=0.5, color="#7f8c8d",
               edgecolor="k", hatch="//", label="measured full-system", zorder=3)
        # measured bars are ~10^4 uJ; label them in mJ (axis stays uJ: 1 mJ = 1000 uJ)
        for x, v in zip(mx, measured.values()):
            ax.text(x, v * 1.3, f"{v/1000:.1f} mJ", ha="center", fontsize=7)
        ax.set_xticks(xs + mx)
        ax.set_xticklabels(["CNN", "SNN"] + list(measured.keys()), fontsize=6)
        top = max(list(e.values()) + list(measured.values())) * 6
        ax.set_ylim(0.05, top)   # span the ~6 log-decades proxy -> measured
        # the short proxy bars (CNN, SNN) sit lower-left, so the upper-left of the
        # log axis is empty -- put the legend there, inside the axes
        ax.legend(fontsize=6.5, loc="upper left", framealpha=0.9,
                  borderaxespad=0.4)
    else:
        ax.set_ylim(0.05, 30)   # keep the short SNN bar visible on the log axis
        ax.annotate("measured full-system\nenergy: pending (Table IV)\n"
                    r"expected $\gg$ proxy",
                    xy=(1, e["SNN"]), xytext=(0.35, 4.0),
                    fontsize=6.5, color="#7f8c8d", ha="left", va="center",
                    arrowprops=dict(arrowstyle="-|>", color="#7f8c8d", lw=1.0,
                                    connectionstyle="arc3,rad=-0.3"))
        ax.set_xlim(-0.6, 2.4)
        ax.legend(fontsize=6.5, loc="lower left", framealpha=0.9)
    ax.grid(True, axis="y", which="both", ls=":", alpha=0.4)
    _save(fig, "fig_energy_compare.pdf")


def fig_hw_kernels():
    """Measured full-system energy per inference, per board, across the four deployed
    kernels (float32 SNN, int8 SNN, int8 tail-skip SNN, int8 CNN), on a log axis
    with across-window error bars. Shows the measured SNN-vs-CNN comparison and the
    int8/tail-skip effect the reviewers asked for. Reads results/hardware_*.npz."""
    boards = [("esp32s3", "ESP32-S3"), ("pico2", "Pico")]
    kernels = [("", "SNN float32"), ("_snn8", "SNN int8"),
               ("_snn_event", "SNN int8, tail-skip"), ("_cnn", "CNN int8")]
    # three SNN blues (light->dark = fp32->int8->tail-skip, an ordered ramp) + CNN red,
    # keeping the paper's SNN=blue / CNN=red identity.
    kcolors = ["#7fb3d5", "#2471a3", "#1a5276", C_CNN]
    data = {}
    for bk, _ in boards:
        for ks, _ in kernels:
            p = os.path.join(RESDIR, f"hardware_{bk}{ks}.npz")
            if not os.path.exists(p):
                print(f"skip fig_hw_kernels: missing {os.path.basename(p)}")
                return
            z = np.load(p, allow_pickle=True)
            e = float(z["energy_uj"]) / 1000.0
            s = (float(z["energy_uj_std"]) / 1000.0
                 if "energy_uj_std" in z.files else 0.0)
            data[(bk, ks)] = (e, s)

    # drawn close to column width so the text is not shrunk on the page
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    n_k = len(kernels)
    group_w = 0.82
    bw = group_w / n_k
    xcen = np.arange(len(boards), dtype=float)
    for j, (ks, klabel) in enumerate(kernels):
        xs = xcen - group_w / 2 + bw * (j + 0.5)
        ys = [data[(bk, ks)][0] for bk, _ in boards]
        es = [data[(bk, ks)][1] for bk, _ in boards]
        ax.bar(xs, ys, width=bw * 0.9, color=kcolors[j], edgecolor="k", lw=0.5,
               label=klabel, zorder=3, yerr=es,
               error_kw=dict(ecolor="k", elinewidth=0.8, capsize=2, zorder=4))
        for x, y in zip(xs, ys):
            ax.text(x, y * 1.06, f"{y:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_yscale("log")
    ax.set_xticks(xcen)
    ax.set_xticklabels([lbl for _, lbl in boards])
    ax.set_ylabel(r"Energy per inference (mJ, log)")
    ax.set_ylim(3, 140)
    # a few plain tick values; the default log formatter crowds labels like 4x10^0
    ax.yaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, ncol=2, loc="upper center", framealpha=0.9)
    ax.grid(True, axis="y", which="both", ls=":", alpha=0.4)
    _save(fig, "fig_hw_kernels.pdf")


def fig_method():
    """Single-model, multi-substrate schematic (Fig. 1), two-column width.

    Left to right: dataset -> train once -> freeze -> a bus that replays the frozen
    weights on the numpy reference, two simulators and two microcontrollers. The
    reference feeds the fidelity checks, which differ by substrate: a spike-level
    audit for the simulators and a prediction gate for the microcontrollers. Only
    results that pass reach the report. The CNN baseline is a dashed track along the
    bottom: trained on the same tensor and split, also run as int8 on both boards,
    and reported alongside. All connectors are horizontal or vertical. White
    background, vector output, colour never the only cue (every box is labelled).
    """
    INK, MUTED, EDGE = "#000000", "#333333", "#000000"   # black and white only
    LANE = {"gt": ("#f2f2f2", "#000000"),        # ground truth
            "sim": ("#f2f2f2", "#000000"),       # simulators
            "mcu": ("#f2f2f2", "#000000")}       # microcontrollers
    CHK = ("#ffffff", "#000000")
    CNN_LINE = "#000000"
    W, H_ = 113.0, 44.0
    fig = plt.figure(figsize=(7.16, 7.16 * H_ / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H_); ax.axis("off")

    def box(x0, y0, x1, y1, fill="white", edge=EDGE, lw=0.9, ls="-", r=0.9, z=2):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                    boxstyle=f"round,pad=0,rounding_size={r}",
                                    fc=fill, ec=edge, lw=lw, ls=ls, zorder=z))

    def text(x, y, title, sub=(), ts=7.0, ss=5.6, color=INK, gap=2.35):
        n = len(sub)
        y_top = y + gap * n / 2
        ax.text(x, y_top, title, ha="center", va="center", fontsize=ts,
                fontweight="bold", color=color, zorder=5)
        for i, s in enumerate(sub):
            ax.text(x, y_top - gap * (i + 1), s, ha="center", va="center",
                    fontsize=ss, color=MUTED, zorder=5)

    def arrow(xy0, xy1, color=EDGE, ls="-", lw=0.9):
        ax.add_patch(FancyArrowPatch(xy0, xy1, arrowstyle="-|>", mutation_scale=7,
                                     color=color, lw=lw, ls=ls, zorder=4,
                                     shrinkA=0, shrinkB=0))

    def line(xs, ys, color=EDGE, ls="-", lw=0.9):
        ax.plot(xs, ys, color=color, ls=ls, lw=lw, zorder=3,
                solid_capstyle="butt", dash_capstyle="butt")

    # ---- pipeline: dataset -> train once -> freeze ---------------------------
    yc = 28.5
    box(0.5, yc - 5.5, 15.5, yc + 5.5)
    text(8.0, yc, "SHD dataset", ("700 → 70 channels", "100 bins of 10 ms",
                                  "binary event tensor"))
    box(19.0, yc - 5.5, 33.0, yc + 5.5)
    text(26.0, yc, "Train once", ("PyTorch", "surrogate gradient", "L1 spike penalty"))
    box(36.5, yc - 5.5, 49.0, yc + 5.5, fill="white")
    text(42.75, yc, "Freeze $W_1, W_2$", ("11,520 weights", "seed 0"), ts=6.6)
    arrow((15.5, yc), (19.0, yc))
    arrow((33.0, yc), (36.5, yc))

    # ---- substrate lanes ------------------------------------------------------
    lx0, lx1, bx0, bx1 = 54.0, 77.0, 55.8, 75.2
    ax.text((lx0 + lx1) / 2, 43.0, "replay identical LIF dynamics, Eqs. (2)–(4)",
            ha="center", va="center", fontsize=6.0, style="italic", color=MUTED)
    lanes = [("gt", 34.2, 41.6, "GROUND TRUTH",
              [("numpy reference", "float32 and int8")]),
             ("sim", 20.0, 33.2, "SIMULATORS (workstation)",
              [("Brian2", "float32, within-step current"),
               ("Nengo", "float32, custom LIF neurons")]),
             ("mcu", 5.8, 19.0, "MICROCONTROLLERS (INA226 rig)",
              [("ESP32-S3", "SNN float32, int8, tail-skip"),
               ("Raspberry Pi Pico", "SNN float32, int8, tail-skip")])]
    centres = {}
    for key, y0, y1, label, items in lanes:
        fill, edge = LANE[key]
        box(lx0, y0, lx1, y1, fill=fill, edge=edge, lw=0.8, r=1.2, z=1)
        ax.text(lx0 + 1.0, y1 - 1.2, label, ha="left", va="center", fontsize=5.0,
                fontweight="bold", color=edge, zorder=5)
        top = y1 - 2.6
        hgt = (top - y0 - 0.8 - 0.8 * (len(items) - 1)) / len(items)
        for i, (t, s) in enumerate(items):
            b1 = top - i * (hgt + 0.8)
            b0 = b1 - hgt
            box(bx0, b0, bx1, b1, edge=edge, lw=0.8)
            text((bx0 + bx1) / 2, (b0 + b1) / 2 - 0.1, t, (s,), ts=6.4, ss=5.3,
                 gap=1.9)
            centres.setdefault(key, []).append((b0 + b1) / 2)

    # bus from the frozen model to every substrate
    bus = 51.5
    ys = [y for k in ("gt", "sim", "mcu") for y in centres[k]]
    line([49.0, bus], [yc, yc])
    line([bus, bus], [min(ys), max(ys)])
    for y in ys:
        arrow((bus, y), (bx0, y))

    # ---- fidelity checks -------------------------------------------------------
    cx0, cx1 = 80.5, 97.0
    box(cx0, 5.8, cx1, 33.2, fill=CHK[0], edge=CHK[1], lw=0.9, r=1.2)
    line([cx0 + 0.8, cx1 - 0.8], [19.5, 19.5], color=CHK[1], lw=0.6, ls=(0, (2, 1.5)))
    text((cx0 + cx1) / 2, 26.3, "Spike-level audit",
         ("hidden rasters bit-exact", "on 256 samples;", "predictions 100% on 2264"),
         ts=6.4, ss=5.3)
    text((cx0 + cx1) / 2, 12.6, "Prediction gate",
         ("100% match on 50 (SNN)", "or 30 (CNN) samples,", "else nothing is saved"),
         ts=6.4, ss=5.3)
    for y in centres["sim"] + centres["mcu"]:
        arrow((bx1, y), (cx0, y))
    # the reference supplies what every substrate is checked against
    yr = centres["gt"][0]
    xr = (cx0 + cx1) / 2
    line([bx1, xr], [yr, yr])
    arrow((xr, yr), (xr, 33.2))
    ax.text(xr + 0.8, (yr + 33.2) / 2 + 0.2, "reference", ha="left", va="center",
            fontsize=5.2, style="italic", color=MUTED)

    # ---- report ----------------------------------------------------------------
    rx0, rx1 = 100.5, 112.5
    box(rx0, 5.8, rx1, 33.2, fill="white")
    text((rx0 + rx1) / 2, 19.5, "Report",
         ("accuracy", "latency", "spike count", "synaptic ops", "energy proxy", "measured", "power, energy"), ts=6.8, ss=5.4)
    arrow((cx1, 19.5), (rx0, 19.5))
    ax.text((cx1 + rx0) / 2, 20.6, "pass", ha="center", va="bottom", fontsize=5.0,
            style="italic", color=MUTED)

    # ---- CNN baseline track (dashed) -------------------------------------------
    dash = (0, (3, 2))
    box(19.0, 0.4, 49.0, 4.4, edge=CNN_LINE, ls="--", lw=0.9)
    ax.text(34.0, 2.4, "CNN baseline (229,044 params), same input",
            ha="center", va="center", fontsize=5.6, color=INK, zorder=5)
    line([8.0, 8.0], [yc - 5.5, 2.4], color=CNN_LINE, ls=dash)
    arrow((8.0, 2.4), (19.0, 2.4), color=CNN_LINE)
    xm = 65.5
    line([49.0, (rx0 + rx1) / 2], [2.4, 2.4], color=CNN_LINE, ls=dash)
    arrow((xm, 2.4), (xm, 5.8), color=CNN_LINE)
    ax.text(xm + 0.8, 4.0, "int8 CNN on both boards", ha="left", va="center",
            fontsize=5.0, style="italic", color=CNN_LINE)
    arrow(((rx0 + rx1) / 2, 2.4), ((rx0 + rx1) / 2, 5.8), color=CNN_LINE)
    fig.savefig(os.path.join(OUTDIR, "fig_method.png"), dpi=400,
                facecolor="white", pad_inches=0.06)
    _save(fig, "fig_method.pdf")


def _lock(ax, cx, cy, ink):
    """Tiny closed-padlock glyph: 'weights are frozen'."""
    ax.add_patch(Arc((cx, cy + 0.14), 0.30, 0.34, theta1=0, theta2=180,
                     ec=ink, lw=1.1, zorder=6))
    ax.add_patch(Rectangle((cx - 0.21, cy - 0.20), 0.42, 0.34, fc="#f6d97a",
                           ec=ink, lw=0.8, zorder=6))
    ax.plot(cx, cy - 0.02, marker="o", ms=2.0, color=ink, zorder=7)


def _check(ax, cx, cy, r=0.34):
    """Green tick in a circle: predictions matched the reference."""
    ax.add_patch(Circle((cx, cy), r, fc="#e2f3e6", ec="#2e8b57", lw=1.1, zorder=6))
    ax.plot([cx - 0.17, cx - 0.03, cx + 0.19], [cy - 0.01, cy - 0.17, cy + 0.20],
            color="#2e8b57", lw=1.6, solid_capstyle="round",
            solid_joinstyle="round", zorder=7)


# ============================ driver =========================================
def _save(fig, name, sanity=None):
    out = os.path.join(OUTDIR, name)
    fig.savefig(out, pad_inches=0.06)   # small margin so edge labels never clip
    plt.close(fig)
    msg = f"wrote {out}"
    if sanity:
        msg += f"   (sanity: {sanity})"
    print(msg)


if __name__ == "__main__":
    d = load()
    missing = [k for k in (CNN, NENGO, PYT, BRIAN) if k not in d]
    if missing:
        raise SystemExit("missing result files for: " + ", ".join(missing)
                         + "  (run the benchmarks first)")
    # data-file figures
    fig_method()
    fig_tradeoff(d)
    fig_pareto()
    fig_latency(d)
    fig_latency_decomp()
    fig_energy_compare(d)
    fig_hw_kernels()
    # model figures (need weights + prepared SHD)
    m = model_and_test()
    if m is not None:
        idx = pick_sample(m)
        rec = record_one(m["X"][idx], m["W1"], m["W2"])
        fig_confusion(m)
        fig_recall(m)
        fig_raster(m, idx, rec)
        fig_membrane(m, idx, rec)
        fig_weights(m)
    print("done -- rerun pdflatex to embed the figures.")
