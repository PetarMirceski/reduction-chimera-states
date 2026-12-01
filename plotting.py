import matplotlib.pyplot as plt
import numpy as np

from oa_model import wrap_angle

PI_TICKS = [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi]
PI_TICK_LABELS = [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]


def plot_macro_micro_capture(
    oa,
    micro,
    target,
    gamma,
    zeros_abs,
    control,
    micro_label,
    control_label=r"$\varepsilon u(x)$",
):
    """oa is (x, t, |z|, core), micro is (x, t, theta, core), zeros_abs are
    (x0, stable) pairs and control is (x, profile)."""
    x_oa, t_oa, z_abs, core_oa = oa
    x_mi, t_mi, theta, core_mi = micro

    # move the locked cluster to 2 * pi so that it plots nicely
    theta = (theta + np.pi - np.angle(np.exp(1j * theta).mean(axis=0))) % (2 * np.pi)

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(
        4,
        1,
        figsize=(18, 24),
        sharex=True,
        height_ratios=[1.5, 1.5, 1, 1],
        layout="constrained",
    )

    def raster(ax, x, t, c, label, cmap, **kw):
        extent = (x[0], x[-1] + (x[1] - x[0]), t[-1], t[0])
        im = ax.imshow(c, aspect="auto", extent=extent, cmap=cmap, **kw)
        # inset colorbar keeps the rasters aligned with the panels below
        fig.colorbar(im, cax=ax.inset_axes([1.01, 0, 0.02, 1]), label=label)
        ax.set_ylabel(r"$t$")
        return im

    raster(ax1, x_oa, t_oa, z_abs, r"$|z|$", "viridis")
    ax1.plot(wrap_angle(core_oa), t_oa, "r--", label=r"NF $X(t)$")

    im = raster(ax2, x_mi, t_mi, theta, r"$\theta$", "hsv", vmin=0, vmax=2 * np.pi)
    im.colorbar.set_ticks([0, np.pi, 2 * np.pi], labels=["0", r"$\pi$", r"$2\pi$"])
    ax2.plot(wrap_angle(core_oa), t_oa, "r-", label=r"NF $X(t)$")
    ax2.plot(wrap_angle(core_mi), t_mi, "k--", label=r"Micro $X(t)$")

    ax3.plot(x_oa, gamma)
    for x0, stable in zeros_abs:
        ax3.plot(
            x0,
            0,
            marker="o" if stable else "s",
            ms=16,
            mfc="green" if stable else "orange",
            mec="k",
            zorder=3,
        )
    ax3.set_ylabel(r"$\Gamma(X)$")

    ax4.plot(*control)
    ax4.set_ylabel(control_label)
    ax4.set_xlabel(r"$x$")
    ax4.set_xticks(PI_TICKS, PI_TICK_LABELS)
    ax4.set_xlim(-np.pi, np.pi)

    for ax in (ax3, ax4):
        ax.axhline(0, color="k", lw=1)
    for ax in (ax1, ax2):
        ax.axvline(target, color="white", ls="-.", label=r"Target $X^\ast$")
    for ax in (ax3, ax4):
        ax.axvline(target, color="black", ls="-.", label=r"Target $X^\ast$")
    for ax, name in ((ax1, "Nonlocal-field equation"), (ax2, micro_label)):
        ax.legend(loc="upper right", frameon=True)
        # ax.text(0.02, 0.05, name, transform=ax.transAxes, bbox={"fc": "w", "alpha": 0.8})

    for ax, lbl in zip((ax1, ax2, ax3, ax4), "abcd"):
        ax.set_title(f"({lbl})", loc="left")

    return fig
