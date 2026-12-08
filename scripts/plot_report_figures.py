"""Report (paper) figures from the fine-tuning grid. Works on partial grids.

Fig 1  learning curves: (a) force MAE, (b) composition-centered energy MAE.
       Seen (id_test) vs held-out compositions (ood_test) on one shared log axis;
       full vs frozen5 by line style; zero-shot as dotted reference per split.
Fig 2  held-out force MAE by composition group (full and frozen5), with zero-shot.
Fig 3  downstream: (a) decomposition-reaction MAE, (b) Na3OCl AIMD (~460 K) force MAE, (c) held-out reaction
       error by family at the largest budget. Tables: tables/results.tex, tables/downstream.tex.
Bands = min-max over available seeds; lines = mean.
Held-out metrics use the matched frame selection (matched_ood): same last-20%-of-run rule as id_test,
so seen and held-out errors are measured on comparable near-equilibrium frames. The all-frames values
are kept as a stress test in results/figures/report/ood_allframes_vs_matched.csv.
Fig 4  energy parity (relative energies within each composition), zero-shot vs full fine-tune at the
       largest budget, seed 0; seen and matched held-out frames.
Usage: python scripts/plot_report_figures.py -> results/figures/report/fig{1,2,3,4}_*.{pdf,png}
"""
import csv
import json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

PLAIN = FuncFormatter(lambda v, _: f"{v:g}")


def plain_log(ax):
    ax.set_xscale("log"); ax.set_yscale("log")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(PLAIN)
    ax.yaxis.set_minor_locator(LogLocator(subs=(2, 3, 5)))
    ax.yaxis.set_minor_formatter(PLAIN)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures/report"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.dpi": 300})
SPLIT = {"id_test": ("Seen compositions", "#0072B2"), "ood_test": ("Held-out compositions", "#D55E00")}
STRAT = {"full": ("Full fine-tune", "-", "o"), "frozen5": ("Frozen (5 layers)", "--", "s")}
# held-out composition groups with force data (others are symmetric 5-atom cells: zero forces)
GROUPS = {"K$_2$OHX (X = Cl, Br, I)": ["K2OHCl", "K2OHBr", "K2OHI"],
          "Na$_2$OH(SCN)": ["Na2OSHCN"], "Na$_3$O(SCN)": ["Na3OSCN"], "Na$_3$S(SCN)": ["Na3S2CN"]}
GCOL = ["#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
GZX = {"Na$_2$OH(SCN)": 13, "Na$_3$O(SCN)": 17.5}  # zero-shot diamonds: side by side where values coincide
GNUDGE = {"K$_2$OHX (X = Cl, Br, I)": -5}  # points; keeps the label off its zero-shot line

FMIN = 1e-3  # eV/A, same force-frame rule as scripts/evaluate.py


def summarize_frames(rows):
    """evaluate.py's summarize(), recomputed from frames.csv rows (force MAE eV/A, centered E MAE meV/atom)."""
    by = defaultdict(list)
    for r in rows:
        by[r["comp"]].append(r)
    def one(rs):
        fr = [r for r in rs if r["Fmax_dft"] > FMIN]
        cen = []
        if len(rs) >= 2:
            mu = np.mean([r["dE"] for r in rs]); cen = [r["dE"] - mu for r in rs]
        out = {"n_frames": len(rs), "n_force_frames": len(fr), "_cen": cen}
        if fr:
            out["force_mae"] = sum(r["F_mae"] * r["natoms"] for r in fr) / sum(r["natoms"] for r in fr)
        return out
    per = {c: one(rs) for c, rs in by.items()}
    cen = [x for p in per.values() for x in p.pop("_cen")]
    tot = one(rows); tot.pop("_cen")
    tot["energy_mae_centered"] = float(np.abs(cen).mean()); tot["per_comp"] = per
    return tot


def matched_ood(frames_csv):
    """Held-out frames selected by the same time rule as id_test in make_splits.py: statics kept,
    runs of >=5 frames keep steps from round(0.8 n) on, runs of 2-4 frames dropped (they went to the
    train pool for seen compositions). Removes far-from-equilibrium starting geometries."""
    by_run = defaultdict(list)
    with open(frames_csv, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["split"] == "ood_test":
                by_run[r["run"]].append({"comp": r["comp"], "step": int(r["step"]), "natoms": int(r["natoms"]),
                                         "dE": float(r["dE_meV_atom"]), "F_mae": float(r["F_mae"]),
                                         "Fmax_dft": float(r["Fmax_dft"])})
    keep = []
    for rs in by_run.values():
        rs.sort(key=lambda r: r["step"]); n = len(rs)
        if n == 1 or n >= 5:
            keep += rs[int(round(0.8 * n)):] if n >= 5 else rs
    return summarize_frames(keep)


def load(metrics_json):
    m = json.load(open(metrics_json))
    m["ood_all"] = m["ood_test"]                       # every held-out frame (stress test)
    m["ood_test"] = matched_ood(metrics_json.with_name("frames.csv"))
    return m


runs = []
for f in sorted((ROOT / "results/finetune").glob("*/n*/seed*/eval/metrics.json")):
    if f.parts[-5] not in STRAT:  # main 3-seed grid only; Exp 6 replay (seed 0) is reported separately
        continue
    runs.append((f.parts[-5], int(f.parts[-4][1:]), int(f.parts[-3][4:]), load(f)))
zs = load(ROOT / "results/zeroshot_mp0b3_medium/metrics.json")
seeds = sorted({r[2] for r in runs})
note = f"{len(runs)} runs, seeds {seeds}"


def group_force(split_metrics, comps):
    """Force MAE over a composition group, weighted by force-frame count (meV/Å)."""
    pc = split_metrics["per_comp"]
    w = [pc[c]["n_force_frames"] for c in comps]
    return 1000 * sum(pc[c]["force_mae"] * n for c, n in zip(comps, w)) / sum(w)


def curve(strategy, value):
    by_b = defaultdict(list)
    for s, b, _, m in runs:
        if s == strategy:
            by_b[b].append(value(m))
    b = np.array(sorted(by_b))
    v = [np.array(by_b[x]) for x in b]
    return b, np.array([x.mean() for x in v]), np.array([x.min() for x in v]), np.array([x.max() for x in v])


def draw(ax, value, zs_value, color, label_strat):
    for strat, (sl, ls, mk) in STRAT.items():
        b, mean, lo, hi = curve(strat, value)
        if len(b) == 0:
            continue
        ax.plot(b, mean, ls=ls, marker=mk, ms=3.5, lw=1.3, color=color, mfc="white" if strat == "frozen5" else color,
                label=sl if label_strat else None)
        if len(seeds) > 1:
            ax.fill_between(b, lo, hi, color=color, alpha=0.15, lw=0)
    ax.axhline(zs_value, color=color, ls=":", lw=1)


# ---- Fig 1
fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.5), constrained_layout=True)
panels = [("force_mae", 1000, "Force MAE (meV/Å)"), ("energy_mae_centered", 1, "Centered energy MAE (meV/atom)")]
for ax, (key, sc, ylab), letter in zip(axes, panels, "ab"):
    for split, (lab, col) in SPLIT.items():
        draw(ax, lambda m, k=key, s=split, c=sc: m[s][k] * c, zs[split][key] * sc, col, split == "id_test")
    plain_log(ax)
    ax.set_xlabel("Fine-tuning frames"); ax.set_ylabel(ylab)
    ax.text(-0.18, 1.02, f"({letter})", transform=ax.transAxes, fontweight="bold", fontsize=9)
    for split, (lab, col) in SPLIT.items():  # direct split labels at right end
        y = zs[split][key] * sc
        ood = split == "ood_test"
        ax.annotate(lab, (0.03 if ood else 0.97, y), xycoords=("axes fraction", "data"),
                    xytext=(0, 4 if ood else -4), textcoords="offset points",
                    color=col, fontsize=7, ha="left" if ood else "right", va="bottom" if ood else "top")
axes[0].plot([], [], ls=":", color="0.3", label="Zero-shot")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="outside upper center", ncol=3, handlelength=2.4)
fig.savefig(OUT / "fig1_learning_curves.pdf"); fig.savefig(OUT / "fig1_learning_curves.png")
plt.close(fig)

# ---- Fig 2
fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4), sharey=True, gridspec_kw={"wspace": 0.75})
fig.subplots_adjust(left=0.1, right=0.8, bottom=0.18, top=0.84)
for ax, (strat, (sl, ls, mk)), letter in zip(axes, STRAT.items(), "ab"):
    for (gname, comps), col in zip(GROUPS.items(), GCOL):
        b, mean, lo, hi = curve(strat, lambda m, c=comps: group_force(m["ood_test"], c))
        ax.plot(b, mean, ls=ls, marker=mk, ms=3.5, lw=1.3, color=col, mfc="white" if strat == "frozen5" else col)
        if len(seeds) > 1:
            ax.fill_between(b, lo, hi, color=col, alpha=0.15, lw=0)
        z = group_force(zs["ood_test"], comps)
        ax.axhline(z, color=col, ls=":", lw=1)
        ax.plot(GZX.get(gname, 15), z, marker="D", ms=3.5, color=col, clip_on=False, zorder=5)
        ax.annotate(gname, (b[-1], mean[-1]), xytext=(4, GNUDGE.get(gname, 0)), textcoords="offset points",
                    color=col, fontsize=7, va="center", annotation_clip=False)
    plain_log(ax); ax.set_xlim(12, None)
    ax.set_xlabel("Fine-tuning frames"); ax.set_title(sl, fontsize=8)
    ax.text(-0.12, 1.02, f"({letter})", transform=ax.transAxes, fontweight="bold", fontsize=9)
axes[0].set_ylabel("Held-out force MAE (meV/Å)")
axes[1].plot([], [], ls=":", marker="D", ms=3.5, color="0.3", label="Zero-shot")
fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=1)
fig.savefig(OUT / "fig2_heldout_by_composition.pdf"); fig.savefig(OUT / "fig2_heldout_by_composition.png")
plt.close(fig)
print(note, "->", OUT)

# ---- Table 1 (LaTeX): mean over seeds; force MAE meV/Å and centered energy MAE meV/atom
TAB = ROOT / "report/paper/tables"
TAB.mkdir(parents=True, exist_ok=True)
budgets = sorted({b for _, b, _, _ in runs})
lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r" & & \multicolumn{2}{c}{Seen compositions} & \multicolumn{2}{c}{Held-out compositions} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
         r"Strategy & Frames & $F$ MAE & $E$ MAE & $F$ MAE & $E$ MAE \\", r"\midrule",
         rf"Zero-shot & 0 & {zs['id_test']['force_mae']*1000:.1f} & {zs['id_test']['energy_mae_centered']:.1f}"
         rf" & {zs['ood_test']['force_mae']*1000:.1f} & {zs['ood_test']['energy_mae_centered']:.1f} \\"]
for strat, (sl, _, _) in STRAT.items():
    lines.append(r"\midrule")
    for b in budgets:
        ms = [m for s, bb, _, m in runs if s == strat and bb == b]
        if not ms:
            continue
        f = lambda sp, k, c: np.mean([m[sp][k] * c for m in ms])
        lines.append(rf"{sl} & {b} & {f('id_test','force_mae',1000):.1f} & {f('id_test','energy_mae_centered',1):.1f}"
                     rf" & {f('ood_test','force_mae',1000):.1f} & {f('ood_test','energy_mae_centered',1):.1f} \\")
lines += [r"\bottomrule", r"\end{tabular}", f"% generated by scripts/plot_report_figures.py ({note})",
          "% held-out columns: matched frames (last 20% of each run, as id_test); all-frames in ood_allframes_vs_matched.csv"]
(TAB / "results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---- stress test: all held-out frames vs matched selection (mean over seeds)
with open(OUT / "ood_allframes_vs_matched.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["strategy", "frames", "n_ood_all", "n_ood_matched", "F_mae_all_meV_A", "F_mae_matched_meV_A",
                "Ecen_all_meV_atom", "Ecen_matched_meV_atom"])
    w.writerow(["zeroshot", 0, zs["ood_all"]["n_frames"], zs["ood_test"]["n_frames"],
                f"{zs['ood_all']['force_mae']*1000:.1f}", f"{zs['ood_test']['force_mae']*1000:.1f}",
                f"{zs['ood_all']['energy_mae_centered']:.1f}", f"{zs['ood_test']['energy_mae_centered']:.1f}"])
    for strat in STRAT:
        for b in budgets:
            ms = [m for s, bb, _, m in runs if s == strat and bb == b]
            if ms:
                g = lambda sp, k, c: f"{np.mean([m[sp][k] * c for m in ms]):.1f}"
                w.writerow([strat, b, ms[0]["ood_all"]["n_frames"], ms[0]["ood_test"]["n_frames"],
                            g("ood_all", "force_mae", 1000), g("ood_test", "force_mae", 1000),
                            g("ood_all", "energy_mae_centered", 1), g("ood_test", "energy_mae_centered", 1)])

# ---- Fig 3 + Table 2: downstream tests (no frame selection needed: reaction structures are statics,
# AIMD is a seen composition). Source files: results/reactions/<tag>/reactions.csv (from eval_reactions.py)
# and results/aimd/summary.csv (from eval_aimd.py).
sys_path_scripts = str(ROOT / "scripts")
import sys
sys.path.insert(0, sys_path_scripts)
from eval_reactions import ALIAS  # noqa: E402
from make_splits import HELDOUT_FORMULAS  # noqa: E402

RXN_GROUPS = {"Li$_3$OX": ["Li3OCl", "Li3OBr", "Li3OI"], "Na$_3$SeX": ["Na3SeCl", "Na3SeBr", "Na3SeI"],
              "Na$_3$TeX": ["Na3TeCl", "Na3TeBr", "Na3TeI"], "SCN": ["Na3O(SCN)", "Na3S(SCN)", "Na2OH(SCN)"]}


def rxn(tag):
    rows = list(csv.DictReader(open(ROOT / f"results/reactions/{tag}/reactions.csv")))
    held = lambda r: ALIAS.get(r["formula"], r["formula"]) in HELDOUT_FORMULAS
    err = {r["formula"]: float(r["error_meV_per_atom"]) for r in rows}
    out = {}
    for g, sel in (("seen", [r for r in rows if not held(r)]), ("heldout", [r for r in rows if held(r)])):
        out[g] = np.mean([abs(float(r["error_meV_per_atom"])) for r in sel])
        out[g + "_sign"] = np.mean([r["same_reaction_sign"] == "True" for r in sel])
        out[g + "_n"] = len(sel)
    for g, fs in RXN_GROUPS.items():
        out[g] = np.mean([abs(err[f]) for f in fs])
    out["flips"] = sorted(r["formula"] for r in rows if r["same_reaction_sign"] != "True")
    return out


aimd = {(r["strategy"], int(r["budget"]), int(r["seed"])): r
        for r in csv.DictReader(open(ROOT / "results/aimd/summary.csv"))}
dn = []  # (strategy, budget, seed, reactions dict, aimd row)
for s, b, sd, _ in runs:
    dn.append((s, b, sd, rxn(f"{s}_n{b}_s{sd}"), aimd[(s, b, sd)]))
zr, za = rxn("zeroshot"), aimd[("zeroshot", 0, -1)]


def dcurve(strategy, value):
    by_b = defaultdict(list)
    for s, b, _, r, a in dn:
        if s == strategy:
            by_b[b].append(value(r, a))
    b = np.array(sorted(by_b)); v = [np.array(by_b[x]) for x in b]
    return b, np.array([x.mean() for x in v]), np.array([x.min() for x in v]), np.array([x.max() for x in v])


def ddraw(ax, value, zval, color, label):
    for strat, (sl, ls, mk) in STRAT.items():
        b, mean, lo, hi = dcurve(strat, value)
        ax.plot(b, mean, ls=ls, marker=mk, ms=3.5, lw=1.3, color=color,
                mfc="white" if strat == "frozen5" else color, label=sl if label else None)
        ax.fill_between(b, lo, hi, color=color, alpha=0.15, lw=0)
    ax.axhline(zval, color=color, ls=":", lw=1)


fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), constrained_layout=True,
                         gridspec_kw={"width_ratios": [1, 1, 1.05]})
ax = axes[0]
for g, split in (("seen", "id_test"), ("heldout", "ood_test")):
    lab, col = SPLIT[split]
    ddraw(ax, lambda r, a, g=g: r[g], zr[g], col, g == "seen")
    ax.annotate(f"{lab} ({zr[g + '_n']})", (0.97 if g == "seen" else 0.03, zr[g]),
                xycoords=("axes fraction", "data"), xytext=(0, -4 if g == "seen" else 4), textcoords="offset points",
                color=col, fontsize=7, ha="right" if g == "seen" else "left", va="top" if g == "seen" else "bottom")
plain_log(ax); ax.set_xlabel("Fine-tuning frames"); ax.set_ylabel("Reaction-energy MAE (meV/atom)"); ax.set_title("Decomposition reactions", fontsize=8)
ax = axes[1]
ddraw(ax, lambda r, a: float(a["force_mae_meV_A"]), float(za["force_mae_meV_A"]), "#0072B2", False)
ax.set_xscale("log"); ax.xaxis.set_major_formatter(PLAIN)
ax.set_xlabel("Fine-tuning frames"); ax.set_ylabel("Force MAE (meV/Å)")
ax.set_title("Na$_3$OCl AIMD, ~460 K (seen comp.)", fontsize=8)
ax = axes[2]  # held-out reaction error by family: zero-shot vs largest budget
bmax = max(budgets); xs = np.arange(len(RXN_GROUPS)); wdt = 0.27
bars = [("Zero-shot", "0.65", [zr[g] for g in RXN_GROUPS], None)]
for strat, (sl, _, _) in STRAT.items():
    vals = [[r[g] for s, b, _, r, _ in dn if s == strat and b == bmax] for g in RXN_GROUPS]
    bars.append((f"{sl.split(' (')[0].replace(' fine-tune', '')}, {bmax}", "#D55E00" if strat == "full" else "white", [np.mean(v) for v in vals],
                 [(np.mean(v) - min(v), max(v) - np.mean(v)) for v in vals]))
for i, (lab, fc, vals, er) in enumerate(bars):
    ax.bar(xs + (i - 1) * wdt, vals, wdt, color=fc, edgecolor="#D55E00" if i else "0.4", lw=0.8, label=lab,
           yerr=None if er is None else np.array(er).T, error_kw={"lw": 0.6, "capsize": 1.5})
ax.set_xticks(xs); ax.set_xticklabels(list(RXN_GROUPS))
ax.set_ylabel("Mean |error| (meV/atom)"); ax.set_title("Held-out reaction energies", fontsize=8)
ax.set_ylim(0, 110); ax.legend(frameon=False, loc="upper left", fontsize=6)
for a_, letter in zip(axes, "abc"):
    a_.text(-0.22, 1.06, f"({letter})", transform=a_.transAxes, fontweight="bold", fontsize=9)
axes[0].plot([], [], ls=":", color="0.3", label="Zero-shot")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="outside upper center", ncol=3, handlelength=2.4)
fig.savefig(OUT / "fig3_downstream.pdf"); fig.savefig(OUT / "fig3_downstream.png")
plt.close(fig)

lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         rf" & & \multicolumn{{3}}{{c}}{{Reaction energies ({zr['seen_n']} seen / {zr['heldout_n']} held-out)}}"
         r" & \multicolumn{2}{c}{AIMD ($\approx$460\,K)} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
         r"Strategy & Frames & Seen MAE & Held-out MAE & Sign flips & $F$ MAE & $E$ MAE \\", r"\midrule",
         rf"Zero-shot & 0 & {zr['seen']:.1f} & {zr['heldout']:.1f} & {len(zr['flips'])} & "
         rf"{float(za['force_mae_meV_A']):.1f} & {float(za['energy_mae_centered_meV_atom']):.2f} \\"]
for strat, (sl, _, _) in STRAT.items():
    lines.append(r"\midrule")
    for b in budgets:
        sel = [(r, a) for s, bb, _, r, a in dn if s == strat and bb == b]
        m = lambda f: np.mean([f(r, a) for r, a in sel])
        lines.append(rf"{sl} & {b} & {m(lambda r, a: r['seen']):.1f} & {m(lambda r, a: r['heldout']):.1f} & "
                     rf"{m(lambda r, a: len(r['flips'])):.1f} & {m(lambda r, a: float(a['force_mae_meV_A'])):.1f} & "
                     rf"{m(lambda r, a: float(a['energy_mae_centered_meV_atom'])):.2f} \\")
lines += [r"\bottomrule", r"\end{tabular}", f"% generated by scripts/plot_report_figures.py ({note}); mean over seeds",
          "% reaction MAE meV/atom (all 42 reactions); sign flips = reactions whose predicted sign differs from DFT",
          "% AIMD: 1050 frames (stride 10), PREC=Normal Gamma-only labels; F meV/A, centered E meV/atom"]
(TAB / "downstream.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

with open(OUT / "reaction_sign_flips.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["strategy", "frames", "seed", "flipped_reactions"])
    w.writerow(["zeroshot", 0, -1, ";".join(zr["flips"])])
    for s, b, sd, r, _ in sorted(dn, key=lambda x: (x[0], x[1], x[2])):
        w.writerow([s, b, sd, ";".join(r["flips"])])
print("fig3 + downstream.tex written")


# ---- Fig 4: energy parity on relative energies. Within each composition, energies are referenced to the
# composition mean (DFT and model separately), so y - x is exactly the centered residual used in the
# energy metric. Compositions with one frame carry no relative information and are dropped.
def rel_energies(frames_csv, split):
    rows = []
    with open(frames_csv, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["split"] == split:
                rows.append(r)
    if split == "ood_test":  # same matched selection as the held-out metrics
        by_run = defaultdict(list)
        for r in rows:
            by_run[r["run"]].append(r)
        rows = []
        for rs in by_run.values():
            rs.sort(key=lambda r: int(r["step"])); n = len(rs)
            if n == 1 or n >= 5:
                rows += rs[int(round(0.8 * n)):] if n >= 5 else rs
    by_c = defaultdict(list)
    for r in rows:
        n = int(r["natoms"])
        by_c[r["comp"]].append((float(r["E_dft"]) / n, float(r["E_pred"]) / n))
    x, y = [], []
    for v in by_c.values():
        if len(v) < 2:
            continue
        d, p = np.array(v).T
        x += list(1000 * (d - d.mean())); y += list(1000 * (p - p.mean()))
    return np.array(x), np.array(y)


tuned = ROOT / f"results/finetune/full/n{bmax}/seed0/eval/frames.csv"
fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6), constrained_layout=True)
for ax, split, letter in zip(axes, SPLIT, "ab"):
    lab, col = SPLIT[split]
    pts = [("Zero-shot", "0.6", rel_energies(ROOT / "results/zeroshot_mp0b3_medium/frames.csv", split)),
           (f"Full fine-tune, {bmax}", col, rel_energies(tuned, split))]
    lim = np.abs(np.concatenate([a for _, _, xy in pts for a in xy])).max() * 1.08
    ax.plot([-lim, lim], [-lim, lim], color="0.3", lw=0.7, zorder=0)
    for name, c, (x, y) in pts:
        mae = np.abs(y - x).mean()
        ax.scatter(x, y, s=5, color=c, alpha=0.6, lw=0, label=f"{name} (MAE {mae:.1f})")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel("DFT relative energy (meV/atom)"); ax.set_ylabel("MACE relative energy (meV/atom)")
    ax.set_title(f"{lab} ({len(pts[0][2][0])} frames)", fontsize=8, color=col)
    ax.legend(frameon=False, loc="upper left", fontsize=6, markerscale=2, handletextpad=0.2)
    ax.text(-0.25, 1.04, f"({letter})", transform=ax.transAxes, fontweight="bold", fontsize=9)
fig.savefig(OUT / "fig4_energy_parity.pdf"); fig.savefig(OUT / "fig4_energy_parity.png")
plt.close(fig)
print("fig4 written")

# ---- seed spread (min-max over seeds) for every Table 1 / Table 2 quantity
with open(OUT / "seed_spread.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["strategy", "frames", "quantity", "mean", "min", "max"])
    q1 = {"seen_F_meV_A": lambda m: m["id_test"]["force_mae"] * 1000,
          "seen_Ecen_meV_atom": lambda m: m["id_test"]["energy_mae_centered"],
          "heldout_F_meV_A": lambda m: m["ood_test"]["force_mae"] * 1000,
          "heldout_Ecen_meV_atom": lambda m: m["ood_test"]["energy_mae_centered"]}
    q2 = {"rxn_seen_meV_atom": lambda r, a: r["seen"], "rxn_heldout_meV_atom": lambda r, a: r["heldout"],
          "sign_flips": lambda r, a: len(r["flips"]),
          "aimd_F_meV_A": lambda r, a: float(a["force_mae_meV_A"])}
    for strat in STRAT:
        for b in budgets:
            ms = [m for s, bb, _, m in runs if s == strat and bb == b]
            ds = [(r, a) for s, bb, _, r, a in dn if s == strat and bb == b]
            vals = {k: [f(m) for m in ms] for k, f in q1.items()}
            vals.update({k: [f(r, a) for r, a in ds] for k, f in q2.items()})
            for k, v in vals.items():
                w.writerow([strat, b, k, f"{np.mean(v):.2f}", f"{min(v):.2f}", f"{max(v):.2f}"])
