"""Figures 2-7 and Table I of "Optimal local basis truncation of lattice quantum
many-body systems", generated from the canonical datasets in data/.

Fig. 1 and the Supplementary Figs. S1-S3 are schematics and are not generated
here. The row frames and titles of Fig. 5 and the super-site lattice sketch of
Fig. 6(a) were added afterwards with a vector-graphics editor: Fig. 6 is saved
with a fixed page size and a blank panel (a) for that purpose.

Usage:  python make_all_figures.py   (writes figures/*.pdf and figures/table1.txt)
"""

from __future__ import annotations

import matplotlib.cm as cm
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from plotting_common import (
    COLUMNWIDTH_PT,
    FIGURES_DIR,
    FONTSIZE,
    TEXTWIDTH_PT,
    configure_matplotlib,
    discrete_cmap_from,
    fake_log,
    line_with_light_marker,
    load_npz_dataset,
    panel_label,
    plt,
    save_figure,
    set_size,
    truncated_cmap,
)

BASES = ("fock", "exact", "optimal")
BASIS_COLORS = ("blue", "green", "red")
BASIS_LABELS = ("Fock", "exact", "optimal")
DELTA_LABELS = [r"$\Delta{=}10^{-2}$", r"$\Delta{=}10^{-4}$", r"$\Delta{=}10^{-6}$", r"$\Delta{=}10^{-8}$"]
DELTA_YLABEL = r"$\Delta=|E_{d}-E_{d}^{\max}|$"
DELTA_TILDE_YLABEL = r"$\Delta=|E_{\tilde{d}} - E_{\tilde{d}}^{\max}|$"


def ratio_cmap():
    """Discrete reds for the target accuracies Delta = 1e-2, 1e-4, 1e-6, 1e-8."""
    return discrete_cmap_from("Reds", 4, vmin=0.3, vmax=1)[0]


def figure_2_sine_gordon() -> None:
    """Fig. 2: sine-Gordon model, vertex operator (a), convergence (b,c), ratio R (d)."""
    res = load_npz_dataset("fig2_sine_gordon")
    fig, axs = plt.subplots(
        1, 4, figsize=set_size(TEXTWIDTH_PT, subplots=(1, 4), height_factor=2.2), constrained_layout=True
    )
    # (a) vertex operator vs bare mass, one curve per beta^2
    axs[0].set(
        ylabel=r"$\langle e^{i\beta\varphi}\rangle$",
        xlabel=r"$m_{0}^{2}$",
        xticks=np.arange(0, 0.9, 0.2),
        yticks=np.arange(0.7, 1.0, 0.1),
    )
    beta2 = res["a_beta2"]
    sg_cmap, sg_norm = discrete_cmap_from("Purples", len(beta2), vmin=0.3, vmax=1)
    for ii in range(len(beta2)):
        axs[0].plot(res["a_m02"], res["a_vertex"][ii], "o-", **line_with_light_marker(sg_cmap(ii), ms=4))
    sg_sm = cm.ScalarMappable(cmap=sg_cmap, norm=sg_norm)
    sg_sm.set_array([])
    sg_cb = fig.colorbar(
        sg_sm,
        ax=axs[0],
        orientation="horizontal",
        location="top",
        pad=0.001,
        fraction=0.15,
        aspect=30,
        label=r"$\beta^{2}$",
    )
    sg_cb.set_ticks(np.arange(1, len(beta2) + 1))
    sg_cb.set_ticklabels([f"{b:g}" for b in beta2])
    sg_cb.minorticks_off()
    sg_cb.ax.tick_params(labelsize=FONTSIZE)
    sg_cb.ax.spines["outline"].set_edgecolor("black")
    sg_cb.ax.spines["outline"].set_linewidth(0.8)

    # (b,c) ground-state energy error vs local dimension in the three bases
    msvals = (5, 5, 3.5)
    axs[2].set(xlabel=r"$d$", yscale="log", xticks=np.arange(0, 21, 5))
    axs[2].tick_params(labelleft=False)
    for basis, color, label, ms in zip(BASES, BASIS_COLORS, BASIS_LABELS, msvals):
        axs[2].plot(
            res[f"c_{basis}_d"], res[f"c_{basis}_delta"], "o-", **line_with_light_marker(color, ms=ms), label=label
        )
    axs[1].sharey(axs[2])
    axs[1].sharex(axs[2])
    axs[1].set(
        xlabel=r"$d$", yscale="log", xticks=np.arange(3, 21, 3), yticks=np.logspace(-8, -2, 7), ylabel=DELTA_YLABEL
    )
    for basis, color, ms in zip(BASES, BASIS_COLORS, msvals):
        axs[1].plot(res[f"b_{basis}_d"], res[f"b_{basis}_delta"], "o-", **line_with_light_marker(color, ms=ms))
    fig.legend(
        *axs[2].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.51, 0.67),
        ncol=1,
        frameon=True,
        framealpha=1.0,
        facecolor="white",
        handlelength=1.3,
        handletextpad=0.3,
        borderpad=0.3,
        labelspacing=0.1,
    )

    # (d) ratio R = d_opt / d_Fock at fixed target accuracy
    axs[3].set(
        ylabel=r"$\mathcal{R}\!=\!d_{\rm{opt.}}/d_{\rm{Fock}}$",
        xlabel=r"$m_{0}^{2}$",
        xticks=np.arange(0, 0.9, 0.2),
        ylim=[0.1, 1],
    )
    r_cmap = ratio_cmap()
    for kk in range(len(res["d_delta_targets"])):
        axs[3].plot(
            res["d_m02"], res["d_ratio"][kk], "o-", label=DELTA_LABELS[kk], **line_with_light_marker(r_cmap(kk), ms=5)
        )
    axs[3].legend(
        loc="center right",
        bbox_to_anchor=(1.1, 0.78),
        ncol=1,
        frameon=True,
        handlelength=1.3,
        handletextpad=0.2,
        borderpad=0.2,
        labelspacing=0.1,
    )

    for ax_i, letter, xy in zip(axs, "abcd", [(1.03, 0.97), (1.03, 0.99), (1.03, 0.99), (0.3, 0.99)]):
        panel_label(ax_i, f"({letter})", xy=xy)
    for ax_i, panel, xy_beta, xy_mass, offset in (
        (axs[1], "b", (0.48, 0.28), (0.48, 0.18), (-2, -2)),
        (axs[2], "c", (0.97, 0.72), (0.98, 0.62), (0, 0)),
    ):
        panel_label(ax_i, rf"$\beta^{{2}}\!=\!{res[f'{panel}_beta2']:g}$", xy=xy_beta, offset=offset, c="black")
        panel_label(ax_i, rf"$m_{{0}}^{{2}}\!=\!{res[f'{panel}_m02']:g}$", xy=xy_mass, offset=offset, c="black")
    save_figure("fig2_sinegordon", fig=fig)


def figure_3_phi4() -> None:
    """Fig. 3: phi^4 theory in (1+1)D (a-d) and (2+1)D (e-h), lambda = 0.6."""
    res = load_npz_dataset("fig3_phi4")
    fig, axs = plt.subplots(
        2,
        4,
        figsize=set_size(TEXTWIDTH_PT, subplots=(2, 4), height_factor=1.7),
        constrained_layout=True,
        sharex=False,
        sharey=False,
    )
    msvals = (5, 5, 5)
    r_cmap = ratio_cmap()
    axs[0, 2].sharey(axs[0, 1])
    axs[0, 2].tick_params(left=False, labelleft=False)
    axs[1, 2].sharey(axs[1, 1])
    axs[1, 2].tick_params(left=False, labelleft=False)

    # (a) order parameter, (1+1)D
    axs[0, 0].plot(
        res["a_mu02"], res["a_phi_fock"], "-", markersize=3, markeredgewidth=0.2, linewidth=1.1, c="blue", label="Fock"
    )
    axs[0, 0].plot(
        res["a_mu02"], res["a_phi_optimal"], "o--", **line_with_light_marker("red", ms=5), label="optimal"
    )
    axs[0, 0].set(xlabel=r"$\mu^{2}_{0}$", xticks=np.arange(-1.0, -0.1, 0.3), ylabel=r"$|\langle \varphi \rangle|$")
    axs[0, 0].legend(
        loc="center left",
        bbox_to_anchor=(-0.05, 0.26),
        ncol=1,
        frameon=True,
        handlelength=2,
        handletextpad=0.2,
        borderpad=0.25,
        labelspacing=0.1,
    )
    # (e) order parameter, (2+1)D
    axs[1, 0].plot(
        res["e_mu02_fock"], res["e_phi_fock"], "-", markersize=3, markeredgewidth=0.2, linewidth=1.1, c="blue"
    )
    axs[1, 0].plot(res["e_mu02_optimal"], res["e_phi_optimal"], "o--", **line_with_light_marker("red", ms=5))
    axs[1, 0].set(
        xticks=np.arange(1, 10, 2),
        yticks=np.arange(0, 5, 1),
        xlabel=r"$\mu^{2}_{0}$",
        ylabel=r"$|\langle \varphi \rangle|$",
    )
    # (d) ratio R, (1+1)D
    axs[0, 3].set(
        xlabel=r"$\mu^{2}_{0}$",
        xticks=np.arange(-1.0, -0.1, 0.2),
        ylabel=r"$\mathcal{R}\!=\!d_{\rm{opt.}}/d_{\rm{Fock}}$",
        yticks=np.arange(0.1, 0.6, 0.1),
    )
    for kk in range(len(res["d_delta_targets"])):
        axs[0, 3].plot(
            res["d_mu02"], res["d_ratio"][kk], "o-", **line_with_light_marker(r_cmap(kk), ms=5), label=DELTA_LABELS[kk]
        )
    axs[0, 3].legend(
        loc="center left",
        bbox_to_anchor=(-0.07, 0.76),
        ncol=1,
        frameon=True,
        handlelength=1,
        handletextpad=0.2,
        borderpad=0.25,
        labelspacing=0.1,
    )
    # (h) ratio R, (2+1)D
    axs[1, 3].set(
        xlabel=r"$\mu^{2}_{0}$",
        ylabel=r"$\mathcal{R}\!=\!d_{\rm{opt.}}/d_{\rm{Fock}}$",
        xticks=np.arange(1, 10, 1),
        yticks=np.arange(0.0, 0.30, 0.05),
    )
    for kk in range(len(res["h_delta_targets"])):
        axs[1, 3].plot(
            res["h_mu02"],
            res["h_ratio"][kk],
            "o-",
            **line_with_light_marker(r_cmap(kk), ms=5),
            label=DELTA_LABELS[kk],
        )

    # (b,c,f,g) ground-state energy error vs local dimension in the three bases
    axs[0, 1].set(
        yscale="log", xlabel=r"$d$", xticks=np.arange(4, 21, 4), ylabel=DELTA_YLABEL, yticks=np.logspace(-8, 0, 9)
    )
    axs[0, 2].set(xlabel=r"$d$", yscale="log", xticks=np.arange(4, 21, 4), yticks=np.logspace(-8, 0, 9))
    axs[1, 1].set(
        xlabel=r"$d$", yscale="log", xticks=np.arange(0, 40, 5), ylabel=DELTA_YLABEL, yticks=np.logspace(-8, 0, 9)
    )
    axs[1, 2].set(xlabel=r"$d$", yscale="log", xticks=np.arange(0, 26, 5), yticks=np.logspace(-8, 0, 9))
    for basis, color, label, ms in zip(BASES, BASIS_COLORS, BASIS_LABELS, msvals):
        for ax_i, panel in ((axs[0, 1], "b"), (axs[0, 2], "c")):
            ax_i.plot(
                res[f"{panel}_{basis}_d"],
                res[f"{panel}_{basis}_delta"],
                "o-",
                **line_with_light_marker(color, ms=ms),
                label=label,
            )
    for basis, color, label, ms in zip(BASES, BASIS_COLORS, BASIS_LABELS, msvals):
        for ax_i, panel in ((axs[1, 1], "f"), (axs[1, 2], "g")):
            ax_i.plot(
                res[f"{panel}_{basis}_d"],
                res[f"{panel}_{basis}_delta"],
                "o-",
                **line_with_light_marker(color, ms=ms),
                label=label,
            )
    for ax_i, panel, xy in (
        (axs[0, 1], "b", (0.91, 0.18)),
        (axs[0, 2], "c", (0.9, 0.18)),
        (axs[1, 1], "f", (0.7, 0.18)),
        (axs[1, 2], "g", (0.7, 0.18)),
    ):
        panel_label(ax_i, rf"$\mu^{{2}}_{{0}}\!=\!{res[f'{panel}_mu02']:g}$", xy=xy, c="black")
    fig.legend(
        *axs[1, 2].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.66, 0.54),
        ncol=1,
        frameon=True,
        framealpha=1.0,
        facecolor="white",
        handlelength=1.4,
        handletextpad=0.2,
        borderpad=0.3,
        labelspacing=0.1,
    )
    for ii, ax_i in enumerate(axs.flat):
        xy = (0.85, 0.96) if ii == 3 else (0.3, 0.97) if ii == 6 else (1.03, 0.97)
        panel_label(ax_i, f"({chr(97 + ii)})", xy=xy)
    save_figure("fig3_phi4", fig=fig)


def figure_4_augmentation() -> None:
    """Fig. 4: basis augmentation for the (1+1)D phi^4 model at mu0^2 = -0.6."""
    res = load_npz_dataset("fig4_augmentation")
    fig, ax = plt.subplots(
        1, 1, figsize=set_size(COLUMNWIDTH_PT, subplots=(1, 1), height_factor=1.2), constrained_layout=True
    )
    ax.set(
        xlabel=r"$d$",
        ylabel=DELTA_YLABEL,
        yscale="log",
        xticks=np.arange(2, 21, 2),
        yticks=np.logspace(-8, -1, 8),
    )
    for basis, color, label in (
        ("fock", "darkblue", "Fock"),
        ("exact", "darkgreen", "exact"),
        ("optimal", "darkred", "optimal"),
        ("augmented", "orange", "augmented optimal"),
    ):
        ax.plot(res[f"{basis}_d"], res[f"{basis}_delta"], "o-", label=label, **line_with_light_marker(color, ms=5))
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.03, 1.1),
        ncol=1,
        frameon=True,
        framealpha=1.0,
        facecolor="white",
        handlelength=1,
        handletextpad=0.3,
        borderpad=0.3,
        labelspacing=0.1,
    )
    save_figure("fig4_augmentation", fig=fig)


def figure_5_lgt() -> None:
    """Fig. 5: (1+1)D SU(2) Yang-Mills LGT (a-d) and (2+1)D pure QED LGT (e-h), ED."""
    res = load_npz_dataset("fig5_lgt")
    fig, axs = plt.subplots(
        2,
        4,
        figsize=set_size(TEXTWIDTH_PT, subplots=(2, 4), height_factor=1.7),
        constrained_layout=True,
        sharex=False,
        sharey=False,
    )
    axs[0, 2].sharey(axs[0, 1])
    axs[0, 2].tick_params(left=False, labelleft=False)
    axs[1, 2].sharey(axs[1, 1])
    axs[1, 2].tick_params(left=False, labelleft=False)

    # (a) SU(2) phase diagram of the Casimir; axes in log10 units (imshow on the log grid)
    log_extent = [np.log10(res["a_g2"][0]), np.log10(res["a_g2"][-1]), np.log10(res["a_m"][0]), np.log10(res["a_m"][-1])]
    img = axs[0, 0].imshow(res["a_casimir"], cmap="magma", origin="lower", extent=log_extent)
    axs[0, 0].set(ylabel=r"$m$", xlabel=r"$g^{2}$", xticks=[-2, -1, 0, +1], yticks=[-2, -1, 0, +1])
    axs[0, 0].xaxis.set_major_formatter(fake_log)
    axs[0, 0].yaxis.set_major_formatter(fake_log)
    cax = inset_axes(
        axs[0, 0],
        width="100%",
        height="7%",
        loc="lower left",
        bbox_to_anchor=(0.0, 1.04, 1.0, 0.42),
        bbox_transform=axs[0, 0].transAxes,
        borderpad=0,
    )
    cb = fig.colorbar(img, cax=cax, orientation="horizontal")
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.xaxis.set_label_position("top")
    cb.set_label(r"$\langle\hat{E}^{2}\rangle$", labelpad=3)
    cb.set_ticks(np.arange(0.0, 0.6, 0.25))
    cb.ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    cb.ax.tick_params(axis="x", pad=1, labelsize=FONTSIZE)
    vline = axs[0, 0].axvline(np.log10(res["a_g2_cut"]), color="white", linestyle="--", linewidth=1.2, zorder=15)
    vline.set_path_effects([pe.Stroke(linewidth=2.0, foreground="black"), pe.Normal()])

    irrep_style = {"linewidth": 1, "markersize": 5, "markerfacecolor": "black", "markeredgewidth": 2}
    optimal_style = {"linewidth": 1, "markersize": 3.5, "markerfacecolor": "white", "markeredgewidth": 0.5}
    # (b,c) SU(2) convergence at g^2 = 0.1
    for ax_i, panel in ((axs[0, 1], "b"), (axs[0, 2], "c")):
        ax_i.set(yscale="log", xticks=np.arange(5, 40, 10), xlabel=r"$d$", yticks=[1e-2, 1e-6, 1e-10, 1e-14])
        ax_i.plot(res[f"{panel}_irrep_d"], res[f"{panel}_irrep_delta"], "o-", label="irrep", **irrep_style)
        ax_i.plot(res[f"{panel}_optimal_d"], res[f"{panel}_optimal_delta"], "o-", label="optimal", **optimal_style)
        panel_label(ax_i, rf"$m={round(res[f'{panel}_m'], 2)}$", xy=(0.99, 0.8), c="black")
    axs[0, 1].set_ylabel(DELTA_YLABEL)
    axs[0, 2].legend(
        loc="upper right",
        bbox_to_anchor=(1.08, 0.7),
        ncol=1,
        frameon=True,
        handlelength=1,
        handletextpad=0.2,
        borderpad=0.4,
        labelspacing=0.2,
    )
    for ii, ax_i in enumerate(axs.flat):
        panel_label(ax_i, f"({chr(97 + ii)})", xy=(0.99, 1.0), c="white" if ii == 0 else "black")

    lgt_labels = [r"$\Delta{=}10^{-4}$", r"$\Delta{=}10^{-6}$", r"$\Delta{=}10^{-8}$"]
    lgt_cmap = discrete_cmap_from("Reds", 3, vmin=0.2, vmax=0.7)[0]
    # (d) SU(2) ratio R = d_opt / d_max
    axs[0, 3].set(
        xscale="log",
        xlabel=r"$m$",
        xticks=[1e-2, 1e-1, 1, 10],
        yticks=np.arange(0.0, 0.41, 0.1),
        ylabel=r"$\mathcal{R}\!=\!d_{\rm{opt.}}/d_{\max}$",
    )
    for kk in range(len(res["d_delta_targets"])):
        axs[0, 3].plot(
            res["d_m"], res["d_ratio"][kk], "o-", linewidth=1, markersize=2, c=lgt_cmap(kk), label=lgt_labels[kk]
        )

    # (f,g) QED convergence
    for ax_i, panel in ((axs[1, 1], "f"), (axs[1, 2], "g")):
        ax_i.set(
            yscale="log", xscale="log", xticks=[10, 100, 1000, 5000], xlabel=r"$d$", yticks=[1e-2, 1e-6, 1e-10, 1e-14]
        )
        ax_i.plot(res[f"{panel}_irrep_d"], res[f"{panel}_irrep_delta"], "o-", label="irrep basis", **irrep_style)
        ax_i.plot(res[f"{panel}_optimal_d"], res[f"{panel}_optimal_delta"], "o-", label="eff. basis", **optimal_style)
        panel_label(ax_i, rf"$g^{{2}}={round(res[f'{panel}_g2'], 2)}$", xy=(0.6, 0.3), c="black")
    axs[1, 1].set_ylabel(DELTA_YLABEL)

    # (e) QED Casimir vs g^2 for increasing spin truncation j
    axs[1, 0].set(
        xscale="log",
        xlabel=r"$g^{2}$",
        xticks=[1e-2, 1e-1, 1, 10],
        yticks=np.arange(0, 11, 2),
        ylabel=r"$\langle\hat{E}^{2}\rangle$",
    )
    jmax = res["e_jmax"]
    qed_sm = cm.ScalarMappable(norm=Normalize(vmin=jmax.min(), vmax=jmax.max()), cmap="magma")
    palette = qed_sm.to_rgba(jmax)
    for kk in range(len(jmax)):
        axs[1, 0].plot(
            res["e_g2"],
            res["e_casimir"][kk],
            "o-",
            c=palette[kk],
            markeredgecolor=palette[kk],
            linewidth=1,
            markersize=1.2,
            markerfacecolor="black",
            markeredgewidth=0.5,
        )
    qed_cb = fig.colorbar(qed_sm, ax=axs[1, 0], aspect=40, location="top", orientation="horizontal", pad=0.0001)
    qed_cb.set_ticks(jmax)
    qed_cb.set_ticklabels([str(j) for j in jmax])
    qed_cb.set_label(label="irrep", rotation=0, labelpad=-20, x=-0.15, y=-0.03)

    # (h) QED ratio R = d_opt / d_max
    axs[1, 3].set(
        xscale="log",
        xlabel=r"$g^{2}$",
        xticks=[1e-2, 1e-1, 1, 10],
        ylabel=r"$\mathcal{R}\!=\!d_{\rm{opt.}}/d_{\max}$",
        yscale="log",
    )
    for kk in range(len(res["h_delta_targets"])):
        axs[1, 3].plot(
            res["h_g2"], res["h_ratio"][kk], "o-", linewidth=1, markersize=2, c=lgt_cmap(kk), label=lgt_labels[kk]
        )
    axs[1, 3].legend(
        loc="lower left",
        bbox_to_anchor=(-0.1, -0.1),
        ncol=1,
        frameon=True,
        handlelength=1,
        handletextpad=0.2,
        borderpad=0.2,
        labelspacing=0.1,
    )
    save_figure("fig5_LGT", fig=fig)


def minimal_dimension(delta: np.ndarray, dims: np.ndarray, targets) -> np.ndarray:
    """Smallest super-site dimension with error below each target, per coupling (NaN if never reached)."""
    out = np.full((len(targets), delta.shape[0]), np.nan)
    for ti, target in enumerate(targets):
        for gi in range(delta.shape[0]):
            hit = delta[gi] < target
            if hit.any():
                out[ti, gi] = dims[gi][hit].min()
    return out


def figure_6_qed_plaquette() -> None:
    """Fig. 6(b-e): optimal plaquette (super-site) basis for (2+1)D pure QED, 4x4 OBC, j_max = 3."""
    res = load_npz_dataset("fig6_qed_plaquette")
    g2, d_max = res["g2"], res["d_max"]
    dtilde, delta = res["c_dtilde"], res["c_delta"]  # (n_g, n_epsilon)
    irrep_dtilde, irrep_delta = res["e_irrep_dtilde"], res["e_irrep_delta"]  # (2,), (2, n_g)
    g_cmap = truncated_cmap("magma", vmax=0.85)
    g_norm = LogNorm(vmin=g2.min(), vmax=g2.max())
    colors = g_cmap(g_norm(g2))
    irrep_markers = ["P", "X"]  # j_max = 1, 2

    fig = plt.figure(figsize=(TEXTWIDTH_PT / 72.27, 4.5))
    grid = fig.add_gridspec(
        2, 6, height_ratios=[1.0, 1.0], wspace=1.3, hspace=0.3, left=0.09, right=0.99, bottom=0.095, top=0.885
    )
    ax_a = fig.add_subplot(grid[0, 0:3])
    ax_b = fig.add_subplot(grid[0, 3:6])
    ax_c = fig.add_subplot(grid[1, 0:2])
    ax_d = fig.add_subplot(grid[1, 2:4])
    ax_e = fig.add_subplot(grid[1, 4:6])
    ax_a.set_axis_off()  # (a) super-site lattice sketch, added with a vector-graphics editor

    # (b) eigenvalues of the 2x2-block RDM, one curve per coupling
    eig = res["b_eigenvalues"]
    for gi in range(len(g2)):
        ax_b.plot(
            np.arange(1, eig.shape[1] + 1),
            eig[gi],
            "o-",
            color=colors[gi],
            markersize=1,
            markeredgecolor=colors[gi],
            markerfacecolor="black",
            markeredgewidth=0.3,
            linewidth=1,
        )
    ax_b.set(
        xscale="log",
        yscale="log",
        xlabel=r"index $k$",
        ylabel=r"eigenvalue $\lambda_{k}$",
        ylim=(1e-12, 3),
        xticks=[1e0, 1e1, 1e2, 1e3],
    )
    ax_b.grid(True, which="both", alpha=0.3)
    g_cax = inset_axes(
        ax_b,
        width="100%",
        height="10%",
        loc="lower left",
        bbox_to_anchor=(0.0, 1.05, 1.0, 0.42),
        bbox_transform=ax_b.transAxes,
        borderpad=0,
    )
    g_sm = cm.ScalarMappable(cmap=g_cmap, norm=g_norm)
    g_sm.set_array([])
    g_cb = fig.colorbar(g_sm, cax=g_cax, orientation="horizontal")
    g_cb.ax.xaxis.set_ticks_position("top")
    g_cb.set_ticks([1e-1, 1e0, 1e1])
    g_cb.ax.get_xticklabels()[-1].set_horizontalalignment("right")
    g_cb.ax.set_ylabel(r"$g^{2}$", rotation=0, ha="right", va="center", labelpad=4)

    # (c) energy error vs super-site dimension, one curve per coupling (points: RDM thresholds)
    for gi in range(len(g2)):
        ax_c.plot(
            dtilde[gi],
            delta[gi],
            "o-",
            color=colors[gi],
            markersize=2,
            markeredgecolor=colors[gi],
            markerfacecolor="black",
            markeredgewidth=0.3,
            linewidth=1,
        )
    ax_c.set(
        xscale="log",
        yscale="log",
        xlabel=r"$\tilde{d}$",
        ylabel=DELTA_TILDE_YLABEL,
        ylim=(1e-8, 3e1),
        xticks=[1e0, 1e1, 1e2, 1e3],
    )
    ax_c.grid(True, which="both", alpha=0.3)

    # (d) fraction R of the block basis needed to keep the error below a target
    targets = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
    dmin = minimal_dimension(delta, dtilde, targets)
    t_cmap = discrete_cmap_from("plasma", len(targets), vmin=0.05, vmax=0.75)[0]
    for ti, (target, marker) in enumerate(zip(targets, ["o", "s", "^", "D", "v"])):
        ax_d.plot(
            g2,
            dmin[ti] / d_max,
            marker=marker,
            label=rf"$\Delta\!<\!10^{{{int(np.log10(target))}}}$",
            **line_with_light_marker(t_cmap(ti), ms=3.5, lw=1.1),
        )
    ax_d.set(
        xscale="log",
        yscale="log",
        xlabel=r"$g^2$",
        ylabel=r"$\mathcal{R}\!=\!\tilde{d}_{\rm{opt.}}/\tilde{d}_{\max}$",
        ylim=(5e-4, 1.4),
    )
    ax_d.grid(True, which="both", alpha=0.3)
    ax_d.legend(
        fontsize=FONTSIZE - 3,
        loc="lower left",
        handlelength=1.3,
        handletextpad=0.35,
        borderpad=0.25,
        labelspacing=0.2,
        borderaxespad=0.25,
        framealpha=0.9,
    )

    # (e) comparison with the electric cutoffs j_max = 1, 2 at two couplings
    def optimal_dimension_at(gi: int, level: float) -> float:
        """Super-site dimension where the curve of coupling gi reaches `level` (log-log interpolation)."""
        return float(np.exp(np.interp(np.log(level), np.log(delta[gi]), np.log(dtilde[gi]))))

    for si in range(len(irrep_dtilde)):
        ax_e.axvline(irrep_dtilde[si], color="0.75", linestyle=":", linewidth=1.0, zorder=0)
    for gi in res["e_g2_index"]:
        ax_e.plot(
            dtilde[gi],
            delta[gi],
            "o-",
            color=colors[gi],
            markersize=2.5,
            markeredgecolor=colors[gi],
            markerfacecolor="black",
            markeredgewidth=0.3,
            linewidth=1.2,
        )
        for si in range(len(irrep_dtilde)):
            level = irrep_delta[si, gi]
            if delta[gi].min() <= level <= delta[gi].max():  # equal-accuracy guide
                d_opt = optimal_dimension_at(gi, level)
                ax_e.plot(
                    [d_opt, irrep_dtilde[si]],
                    [level, level],
                    linestyle="--",
                    color=colors[gi],
                    linewidth=0.9,
                    dashes=(3, 2),
                    zorder=1,
                )
                ax_e.plot(
                    d_opt,
                    level,
                    linestyle="none",
                    marker="o",
                    markersize=4,
                    markerfacecolor="white",
                    markeredgecolor=colors[gi],
                    markeredgewidth=1.0,
                    zorder=6,
                )
            ax_e.plot(
                irrep_dtilde[si],
                level,
                linestyle="none",
                marker=irrep_markers[si],
                markersize=7,
                markerfacecolor="white",
                markeredgecolor=colors[gi],
                markeredgewidth=1.2,
                zorder=5,
            )
    ax_e.set(
        xscale="log",
        yscale="log",
        xlabel=r"$\tilde{d}$",
        ylabel=DELTA_TILDE_YLABEL,
        xlim=(5, 5e2),
        ylim=(1e-7, 1e3),
        xticks=[1e1, 1e2],
    )
    ax_e.grid(True, which="both", alpha=0.3)
    irrep_handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=irrep_markers[si],
            markersize=6,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=1.0,
        )
        for si in range(len(irrep_dtilde))
    ]
    jmax_legend = ax_e.legend(
        irrep_handles,
        [rf"$j_{{\max}}\!=\!{int(j)}$" for j in res["e_jmax"]],
        fontsize=FONTSIZE - 3,
        loc="upper left",
        handlelength=1.0,
        handletextpad=0.35,
        borderpad=0.25,
        labelspacing=0.2,
        borderaxespad=0.25,
        framealpha=0.9,
    )
    ax_e.add_artist(jmax_legend)
    g_legend = ax_e.legend(
        [Line2D([], [], linestyle="none")] * len(res["e_g2_index"]),
        [rf"$g^{{2}}\!=\!{g2[gi]:.2g}$" for gi in res["e_g2_index"]],
        fontsize=FONTSIZE - 3,
        loc="lower left",
        handlelength=0,
        handletextpad=0,
        borderpad=0.3,
        labelspacing=0.25,
        borderaxespad=0.4,
        framealpha=0.9,
    )
    for text, gi in zip(g_legend.get_texts(), res["e_g2_index"]):
        text.set_color(colors[gi])

    for ax_i, letter in zip([ax_a, ax_b, ax_c, ax_d, ax_e], "abcde"):
        panel_label(ax_i, f"({letter})", xy=(0.985, 0.985), fontsize=FONTSIZE, offset=(0, 0))
    save_figure("fig6_QED_plaquette", fig=fig, tight=False)


def figure_7_qubits() -> None:
    """Fig. 7: qubits per site for the (2+1)D phi^4 theory on 8x8, lambda = 0.6."""
    res = load_npz_dataset("fig7_qubits")
    fig, ax = plt.subplots(
        1, 1, figsize=set_size(COLUMNWIDTH_PT, subplots=(1, 1), height_factor=1.3), constrained_layout=True
    )
    ax.set(xlabel=r"$\mu^{2}_{0}$", ylabel=r"$n_{q}$", xticks=np.arange(1, 10, 1))
    ax.plot(res["mu02"], res["nq_fock"], "o-", **line_with_light_marker("darkblue", ms=5), label=r"Fock $\Delta{=}10^{-8}$")
    r_cmap = ratio_cmap()
    for kk in range(len(res["delta_targets"])):
        ax.plot(
            res["mu02"],
            res["nq_optimal"][kk],
            "o-",
            label=f"opt. {DELTA_LABELS[kk]}",
            **line_with_light_marker(r_cmap(kk), ms=5),
        )
    ax.legend(
        loc="center right",
        bbox_to_anchor=(1.02, 0.57),
        ncol=1,
        frameon=True,
        handlelength=1,
        handletextpad=0.2,
        borderpad=0.4,
        labelspacing=0.1,
    )
    save_figure("fig7_qubit", fig=fig)


def table_1_operator_cost() -> str:
    """Table I: local dimension and nonzero entries of {phi, pi^2, phi^2, phi^4}, (2+1)D phi^4 at mu0^2 = 1.

    The dimensions are read from the Fig. 3(f) data: each row takes the optimal-basis
    error at d_opt = 4, 6, 8, 10 as target accuracy and the smallest Fock dimension
    reaching it. In the truncated Fock basis phi is tridiagonal with zero diagonal,
    phi^2 and pi^2 have the bands 0, +-2 and phi^4 the bands 0, +-2, +-4, so
    N_Fock = 2(d-1) + 2(3d-4) + (5d-12) = 13d - 22; the projected operators are
    counted as fully dense, N_opt = 4 d_opt^2 (worst case).
    """
    res = load_npz_dataset("fig3_phi4")
    fock_d, fock_delta = res["f_fock_d"], res["f_fock_delta"]
    lines = [
        f"Table I: (2+1)D phi^4, lambda={res['lam']:g}, mu0^2={res['f_mu02']:g}, 8x8 lattice",
        f"{'Delta':>8} {'d_Fock':>7} {'d_opt':>6} {'N_Fock':>7} {'N_opt':>6} {'(d_opt/d_Fock)^2':>17}",
    ]
    for d_opt, target in zip(res["f_optimal_d"], res["f_optimal_delta"]):
        if d_opt < 4:
            continue
        d_fock = int(fock_d[np.flatnonzero(fock_delta <= target)[0]])
        lines.append(
            f"{target:8.0e} {d_fock:7d} {d_opt:6d} {13 * d_fock - 22:7d} {4 * d_opt**2:6d} {(d_opt / d_fock) ** 2:17.2f}"
        )
    table = "\n".join(lines)
    (FIGURES_DIR / "table1.txt").write_text(table + "\n", encoding="utf-8")
    return table


def main() -> None:
    configure_matplotlib()
    figure_2_sine_gordon()
    figure_3_phi4()
    figure_4_augmentation()
    figure_5_lgt()
    figure_6_qed_plaquette()
    figure_7_qubits()
    print(table_1_operator_cost())


if __name__ == "__main__":
    main()
