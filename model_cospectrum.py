"""
Analytical model cospectrum, Eqs. 10 and 11 of the paper.

An earlier draft of the paper used a model spectrum stitched together by hand, ensuring continuity in a quite awkward way. One of the reviewers encouraged me to find an analytical expression instead of the discrete handmade version, which I did, and then modelled the call signatures of this file on the old ones using Claude to translate the latex to code, verifying that numbers did not (significantly) change plot by plot.

This also creates Figs. 1-3 of the paper (run as a script: `python spectrum_analytical.py`).

Dependencies (tested with): Python 3.14.6, numpy 2.4.6, scipy 1.18.0, matplotlib 3.11.0.
"""

from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import integrate, special

_intgr_kwarg = dict(epsabs=0.0, epsrel=1e-10, limit=200)


def _lnS(u, Reb, Fr, a, b, c, beta, sphi, Sc, d):
    """ln S(q) at u = ln q. u: scalar or array of any shape; returns the same shape."""
    phi = sphi or 0.0
    lnRe = np.log(Reb / Fr**2)
    lnRes = min(np.log(Reb), lnRe)

    def lnM(lnx):  # ln M_phi(x)
        if phi > 0:
            return -phi * np.logaddexp(0.0, -lnx / phi)
        return np.minimum(0.0, lnx)

    lnq = np.minimum(u, 0.0)
    return (
        (7 + 3 * c) / 4 * lnRes
        + c * lnq
        + (b - c) * lnM(lnq + 0.75 * lnRes)
        + (a - b) * lnM(lnq + 0.75 * lnRe)
        + (c - d) * np.minimum(0.0, 0.5 * np.log(Sc) - lnq)
        - beta / 2 * np.maximum(np.exp(u) - 1.0, 0.0)
    )


def _int_S(Q1, Q2, m, p):
    """
    int_Q1^Q2 S(q) q^-m dq for 0 <= Q1 <= Q2 <= 1, or Q1 <= 1 and Q2 = inf.
    p = (Reb, Fr, a, b, c, beta, sphi, Sc, d).
    """
    Reb, Fr, a, b, c, beta, sphi, Sc, d = p
    tail = 0.0
    if Q2 > 1.0:
        # int_1^inf S(1) exp(-beta (q-1)/2) q^-m dq = S(1) e^(beta/2) E_m(beta/2)
        tail = np.exp(_lnS(0.0, *p) + beta / 2) * special.expn(m, beta / 2)
        Q2 = 1.0
    lo = np.log(Q1) if Q1 > 0 else -np.inf
    hi = np.log(Q2)
    bends = {-0.75 * np.log(Reb / Fr**2), -0.75 * min(np.log(Reb), np.log(Reb / Fr**2))}
    bends.add(0.5 * np.log(Sc))
    nodes = [lo, *sorted(x for x in bends if lo < x < hi), hi]

    def f(u):
        return np.exp(_lnS(u, *p) + (1.0 - m) * u)

    body = sum(integrate.quad(f, x0, x1, **_intgr_kwarg)[0] for x0, x1 in zip(nodes[:-1], nodes[1:]))
    return float(tail + body)


def Cutheta_WG07(Re):
    """
    Determine Re-dependent Cutheta from Watanabe/Gotoh 2007 scaling
    """
    if Re <= 15e6:  # Re_lambda <= O(1e3)
        # measured by DNS in WG07:
        Re0 = 585**2 * 15
        Cutheta0 = 1.5
        return Cutheta0 * (Re / Re0) ** ((1 - 0.78) / 2)
    else:
        return 1.5


def get_Cwtheta(norm, Cutheta, Reb, Fr, c):
    """C_wtheta for the chosen normalization."""
    if norm is None:
        return 1.0
    if norm == "lagrange":
        # spectrum of slope c integrated gives -Cutheta/(c+1); match 0.7
        return -0.7 / (c + 1)
    if norm == "Cutheta":
        return Cutheta
    if norm == "WG07":
        # careful! WG07 is not for stratified turbulence
        Rebstar = min(Reb, Reb / Fr**2)
        return float(Cutheta_WG07(Rebstar))
    raise ValueError("Unknown value for `norm`")


def make_spectrum(
    # physical params
    Reb: float,
    Fr: float,
    a: float,  # large scales (2..4)
    b: float,  # stratified (-5/3 ?? .. 1/3)
    c: float,  # inertial-convective (-7/3.. -5/3)
    beta: float = 6.7,  # viscous-convective
    # empirical
    norm: Literal["lagrange", "Cutheta", "WG07"] = "WG07",
    sphi: float | None = None,  # bend width phi (None: sharp)
    Cutheta: float = 1.5,
    molvisc: float = 1.6e-6,
    Sc: float = 7,
    d: float = -11 / 3,  # O'Gorman and Pullin 2005. only needed when Sc<1
):
    """
    Return the model spectrum E/(G eta) = C nu S(k eta) and k eta.
    Integral over k eta gives K_theta.

    Returns
    -------
    E_eta: shape (1000,), spectrum / (G eta)
    keta: shape (1000,), k*eta, log-spaced from Re^(-3/4)/100 to 100 (Re = Reb/Fr^2)
    """
    keta = np.logspace(np.log10((Reb / Fr**2) ** (-3 / 4) / 100), 2, 1000)
    S = np.exp(_lnS(np.log(keta), Reb, Fr, a, b, c, beta, sphi, Sc, d))
    return molvisc * get_Cwtheta(norm, Cutheta, Reb, Fr, c) * S, keta


def spectrum_1d_transv_from_3d(E_eta, keta):
    """
    Converts from normalized 3d shell-summed spectrum to 1d transverse one,
    Eq. (eutheta-1t) in mixeff.tex:

    E_T(q) = 3/4 * int_q^inf (1 + q^2/k^2) E(k)/k dk

    The integrals are evaluated exactly for the power-law (log-log linear) interpolant of the
    samples (trapezoid where E <= 0). The 1d wavenumbers are keta[:-1]; the contribution beyond
    keta[-1] is neglected.

    Parameters
    ----------
    E_eta: shape (n,), 3d spectrum / kolmlen
    keta: shape (n,), increasing k*kolmlen

    Returns
    -------
    E1T_eta: shape (n-1,), transverse spectrum / kolmlen
    qeta: shape (n-1,), q*kolmlen (= keta[:-1])
    """
    E, k = np.asarray(E_eta, float), np.asarray(keta, float)
    k0, k1, E0, E1 = k[:-1], k[1:], E[:-1], E[1:]
    L = np.log(k1 / k0)
    pos = (E0 > 0) & (E1 > 0)

    def upper(n):  # int_{k_i}^{k_end} E(k) k^(-1-n) dk
        with np.errstate(divide="ignore", invalid="ignore"):
            seg = E0 * k0 ** (-n) * L * special.exprel((np.log(E1 / E0) / L - n) * L)
        seg_tr = 0.5 * (E0 * k0 ** (-1 - n) + E1 * k1 ** (-1 - n)) * (k1 - k0)
        return np.cumsum(np.where(pos, seg, seg_tr)[::-1])[::-1]

    return 0.75 * (upper(0) + k0**2 * upper(2)), k0


def make_spectrum_phys1d(
    kolmlen: float,
    Reb: float,
    Fr: float,
    a: float,
    b: float,
    c: float,
    beta: float = 6.7,
    norm: Literal["lagrange", "Cutheta", "WG07"] = "WG07",
    sphi: float | None = None,
    Cutheta: float = 1.5,
    molvisc: float = 1.6e-6,
    Sc: float = 7,
    d: float = -11 / 3,
):
    """
    Return the one-sided transverse cospectrum per cpm and q in cpm.
    Eq. (eutheta-1t): E_T(q) = 3/4 C nu [I_1(q) + q^2 I_3(q)], I_m(q) = int_q^inf S k^-m dk.

    Returns
    -------
    E1T: shape (m,), transverse cospectrum per cpm, m = number of the 1000 log-spaced
        k*eta (as in make_spectrum) below 1
    q: shape (m,), wavenumber in cpm
    """
    p = (Reb, Fr, a, b, c, beta, sphi, Sc, d)
    keta = np.logspace(np.log10((Reb / Fr**2) ** (-3 / 4) / 100), 2, 1000)
    qeta = keta[keta < 1.0]
    edges = np.r_[qeta, 1.0]

    def I(m):
        seg = np.array([_int_S(lo, hi, m, p) for lo, hi in zip(edges[:-1], edges[1:])])
        return np.cumsum(seg[::-1])[::-1] + _int_S(1.0, np.inf, m, p)

    transverse = molvisc * get_Cwtheta(norm, Cutheta, Reb, Fr, c) * 0.75 * (I(1) + qeta**2 * I(3))
    scale_phys = 2.0 * np.pi * kolmlen
    return transverse * scale_phys, qeta / scale_phys


def get_gamma(  # physical params
    Reb: float,
    Fr: float,
    a: float,  # large scales (2..4)
    b: float,  # stratified (-5/3 ?? .. 1/3)
    c: float,  # inertial-convective (-7/3.. -5/3)
    beta: float = 6.7,  # viscous-convective
    # empirical
    norm: Literal["WG07"] | None = "WG07",
    sphi: float | None = None,  # bend width phi (None: sharp)
    Cutheta: float = 1.5,
    molvisc: float = 1.6e-6,  # cancels; kept for the interface of spectrum_discrete.py
    Sc: float = 7.0,
    d: float = -11 / 3,
):
    """
    K~_theta = N^2 (K_theta + kappa) / eps = (C int_0^inf S dq + 1/Sc) / Reb,
    with K_theta = C nu int_0^inf S dq.
    """
    if Reb / Fr**2 > 0.1 and Reb > 0.1:
        J = _int_S(0.0, np.inf, 0, (Reb, Fr, a, b, c, beta, sphi, Sc, d))
        kturb = get_Cwtheta(norm, Cutheta, Reb, Fr, c) * J
    else:
        kturb = 0.0
    return (kturb + 1 / Sc) / Reb


def get_gamma_vec(
    # physical params
    Reb: np.ndarray | float,
    Fr: np.ndarray | float,
    a: np.ndarray | float,  # large scales (2..4)
    b: np.ndarray | float,  # stratified (-5/3 ?? .. 1/3)
    c: np.ndarray | float = -7 / 3,  # inertial-convective (-7/3.. -5/3)
    beta: np.ndarray | float = 6.7,  # viscous-convective
    # empirical
    norm="WG07",
    sphi: np.ndarray | float | None = None,  # bend width phi (None: sharp)
    Cutheta: np.ndarray | float = 1.5,
    molvisc: np.ndarray | float = 1.6e-6,
    Sc: float = 7.0,
):
    """
    (Poorly!) vectorized version of get_gamma.

    All arguments are scalars or arrays (also pandas Series) that broadcast together, e.g.
    Reb of shape (n, 1) and Fr of shape (m,) give gamma of shape (n, m).

    Returns
    -------
    gamma: float array with the broadcast shape of all arguments (at least 1d)
    """
    args = np.broadcast_arrays(
        np.atleast_1d(Reb), Fr, a, b, c, beta, norm, sphi, Cutheta, molvisc, Sc
    )
    gamma = np.full(args[0].shape, np.nan)
    for ind, _ in np.ndenumerate(args[0]):
        gamma[ind] = get_gamma(*[arg[ind] for arg in args])
    return gamma


# --- figures ---


def plot_model_spectra(sphi=0.4):
    """Fig. 1: model spectra for varied Reb and Fr_h, with smoothing parameter phi=sphi."""

    def arrow_plus_minus(ax, label, x0, y0, x1, y1, **kwarg):
        color = kwarg.pop("color", kwarg.pop("c", None))
        arrowprops = dict(arrowstyle="<->")
        if color is not None:
            arrowprops["color"] = color
        ax.annotate(
            "",
            xy=(x0, y0),
            xytext=(x1, y1),
            arrowprops=arrowprops,
        )
        text_kw = dict(kwarg)
        if color is not None:
            text_kw["color"] = color
        ax.annotate(label + r"$/10$", (x0, y0), **text_kw)
        ax.annotate(label + r"$\cdot10$", (x1, y1), **text_kw)

    def annotate_xranges(ax, xrefs):
        for xref in xrefs:
            ax.axvline(xref, c="k", ls=":", lw=1)

        y_arrow_ax = 1.03

        x_data = [ax.get_xlim()[0], *xrefs, ax.get_xlim()[1]]

        def xdata_to_axes(x):
            return ax.transAxes.inverted().transform(ax.transData.transform((x, 0)))[0]

        x0, x1, x2, x3, x4 = [xdata_to_axes(x) for x in x_data]

        ax.annotate(
            "",
            xy=(x0, y_arrow_ax),
            xytext=(x1, y_arrow_ax),
            xycoords=("axes fraction", "axes fraction"),
            textcoords=("axes fraction", "axes fraction"),
            annotation_clip=False,
            arrowprops=dict(arrowstyle="<-", color="k", lw=1.2),
        )
        ax.annotate(
            "",
            xy=(x1, y_arrow_ax),
            xytext=(x2, y_arrow_ax),
            xycoords=("axes fraction", "axes fraction"),
            textcoords=("axes fraction", "axes fraction"),
            annotation_clip=False,
            arrowprops=dict(arrowstyle="<->", color="k", lw=1.2),
        )
        ax.annotate(
            "",
            xy=(x2, y_arrow_ax),
            xytext=(x3, y_arrow_ax),
            xycoords=("axes fraction", "axes fraction"),
            textcoords=("axes fraction", "axes fraction"),
            annotation_clip=False,
            arrowprops=dict(arrowstyle="<->", color="k", lw=1.2),
        )
        ax.annotate(
            "",
            xy=(x3, y_arrow_ax),
            xytext=(x4, y_arrow_ax),
            xycoords=("axes fraction", "axes fraction"),
            textcoords=("axes fraction", "axes fraction"),
            annotation_clip=False,
            arrowprops=dict(arrowstyle="->", color="k", lw=1.2),
        )

        range_kwarg = dict(
            ha="center",
            xycoords=("axes fraction", "axes fraction"),
            textcoords=("axes fraction", "axes fraction"),
        )
        ax.annotate(
            "Large scales\n" r"$\sim k^{s_a}$",
            ((x0 + x1) / 2, y_arrow_ax * 1.01),
            va="bottom",
            **range_kwarg,
        )
        ax.annotate(
            "Stratified\n" r"$\sim k^{s_b}$",
            ((x1 + x2) / 2, y_arrow_ax * 1.01),
            va="bottom",
            **range_kwarg,
        )
        ax.annotate(
            "Inertial-\nconv.\n" r"$\sim k^{s_c}$",
            ((x2 + x3) / 2, y_arrow_ax * 1.01),
            va="bottom",
            **range_kwarg,
        )
        ax.annotate(
            "Visc.\n" r"$\sim e^{-\beta k\eta/2}$",
            ((x3 + x4) / 2 + 0.025, y_arrow_ax * 1.01),
            va="bottom",
            **range_kwarg,
        )
        ax.annotate(
            r"$\text{Re}_b^{3/4}$",
            ((x2 + x3) / 2, y_arrow_ax * 0.95),
            va="top",
            **range_kwarg,
        )
        ax.annotate(
            r"$\text{Fr}_h^{-3/2}$",
            ((x1 + x2) / 2, y_arrow_ax * 0.95),
            va="top",
            **range_kwarg,
        )

    Scrit = 1e-10
    # Strong strat
    Reb = 1e2
    Fr = 1e-2

    def _plot(ax, Rebs, Frs, spec_kwarg, **kwarg):
        for Reb in Rebs:
            for Fr in Frs:
                print(f"Plot curve for Reb: {Reb}, Fr: {Fr}")
                Sf, ketaf = make_spectrum(Reb, Fr, **spec_kwarg)
                ax.loglog(ketaf, Sf, **kwarg)

    fig, ax = plt.subplots(nrows=1, figsize=(7, 5))

    # vary Reb
    _plot(
        ax,
        [Reb / 10, Reb * 10],
        [Fr],
        c="steelblue",
        lw=2,
        spec_kwarg=dict(b=1 / 3, c=-7 / 3, a=4, sphi=sphi),
    )

    # vary Fr
    _plot(
        ax,
        [Reb],
        [Fr / 10, Fr * 10],
        c="tomato",
        lw=2,
        spec_kwarg=dict(b=1 / 3, c=-7 / 3, a=4, sphi=sphi),
    )

    # unsmoothed ref
    _plot(
        ax,
        [Reb],
        [Fr],
        c="k",
        lw=2,
        ls="--",
        label="Unsmoothed",
        spec_kwarg=dict(b=1 / 3, c=-7 / 3, a=4, sphi=None),
    )

    # smoothed ref
    _plot(
        ax,
        [Reb],
        [Fr],
        c="k",
        lw=2,
        ls="-",
        label=rf"Re$_b=10^{np.log10(Reb):.0f}$, Fr$_h$=$10^{{{np.log10(Fr):.0f}}}$",
        spec_kwarg=dict(b=1 / 3, c=-7 / 3, a=4, sphi=sphi),
    )

    ax.set_xlim(1e-10, 1e1)
    ax.set_ylim(1e-18, 1e6)

    annotate_xranges(ax, (3e-5, 3e-2, 1))

    ax.grid()
    ax.set_xlabel(r"$k\eta$ (-)")
    ax.set_ylabel(r"$E_{w\theta}(k)\,\eta^{-1}G^{-1}$ (m$^2$ s$^{-1}$)")

    ax.legend()

    arrow_plus_minus(ax, r"Re$_b$", 5e-3, 1e-9, 5e-4, 1e1, c="steelblue")
    arrow_plus_minus(
        ax,
        r"Fr$_h$",
        1e-9,
        1e-10,
        1e-4,
        1e-10,
        c="tomato",
        va="top",
        ha="center",
        xytext=(0, -5),
        textcoords="offset points",
    )
    fig.subplots_adjust(top=0.9)

    fig.savefig("fig1_model-spectrum.png", dpi=300, bbox_inches="tight")
    return fig


def plot_model_spectra_1d():
    """Fig. 3: 1D transverse vs 3D shell-summed model spectra for s_b = 1/3 and -4/3."""

    def _plot(ax, Reb, Fr, sb, c):
        sphi = 0.1
        S, keta = make_spectrum(Reb, Fr, b=sb, c=-7 / 3, a=4, sphi=sphi)
        transverse, qeta = spectrum_1d_transv_from_3d(S, keta)

        ax.loglog(keta, S, color=c, lw=2, ls="--")
        ax.loglog(qeta, transverse, color=c, lw=2)

    fig, ax = plt.subplots(nrows=1, sharex=True, figsize=(5, 4))
    cm = ["#0c71ff", "#ca2800"]  # = glasbey.create_palette(2, colorblind_safe=True)

    _plot(ax, 1e2, 1e-1, 1 / 3, cm[0])
    _plot(ax, 1e2, 1e-1, -4 / 3, cm[1])

    ax.grid()
    ax.set_xlim(1e-4, 2)
    ax.set_ylim(1e-10, 1)
    ax.set_xlabel(r"$k\eta$")
    ax.set_ylabel(r"$E_{w\theta}(k)\,\eta^{-1}G^{-1}$ (m s$^{-1}$ cpm$^{-1}$)")
    ax.legend(
        [
            Line2D([0], [0], color="k", ls="-", lw=2),
            Line2D([0], [0], color="k", ls="--", lw=2),
            Line2D([0], [0], color=cm[0], lw=2),
            Line2D([0], [0], color=cm[1], lw=2),
        ],
        [
            "1D transverse spectra",
            "3D shell-summed spectra",
            r"$s_b=1/3$",
            r"$s_b=-4/3$",
        ],
    )

    fig.savefig("fig3_model-spectrum_1d.png", dpi=300, bbox_inches="tight")
    return fig


def setup_plot_gamma_vs_Fr(ax):
    ax.set_xlabel(r"Fr$_h$")
    ax.set_ylabel(r"$\tilde{K_\theta}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-2, 1e2)
    ax.set_ylim(1e-3, 5)
    ax.grid(which="major", ls="-", alpha=0.5, color="k")
    ax.grid(which="minor", ls=":", alpha=0.5)


def plot_gamma_vs_Fr_var_model():
    """Fig. 2: model K~_theta vs Fr_h for varied s_b (a), Re and Reb (b), and phi (c)."""
    fig, axes = plt.subplots(
        3, 1, figsize=(6, 10), constrained_layout=True, sharex=True
    )
    Fr = 10 ** np.linspace(-2, 2)
    text_box = dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5)

    # Panel A: vary b
    ax = axes[0]
    setup_plot_gamma_vs_Fr(ax)
    ax.set_xlabel("")
    ax.set_ylim(1e-3, 15)
    Reb = 1e6
    kwarg = dict(a=4, c=-7 / 3, norm="WG07")
    curves_a = [
        (1 / 3, r"$s_b=1/3$", "b--"),
        (-1 / 3, r"$s_b=-1/3$", "b:"),
        (-5 / 3, r"$s_b=-5/3$", "b-."),
    ]
    for b, label, style in curves_a:
        ax.plot(
            Fr,
            get_gamma_vec(Reb, Fr, b=b, sphi=None, **kwarg),
            style,
            label=label,
        )
    ax.legend(title=r"Varied: $s_b$")
    ax.text(
        0.65,
        0.90,
        r"fixed: Re$_b$=10$^6$,"
        "\n"
        r"$s_a$=4, $s_c$=-7/3,"
        "\n"
        r"$C_{w\theta}$: WG07,"
        "\n"
        r"$\varphi$: no smoothing",
        transform=ax.transAxes,
        va="top",
        ha="left",
        bbox=text_box,
    )
    ax.text(
        0.97,
        0.97,
        "(a)",
        transform=ax.transAxes,
        va="top",
        ha="right",
        bbox=text_box,
        fontweight="bold",
    )

    # Panel B: vary Reb
    ax = axes[1]
    setup_plot_gamma_vs_Fr(ax)
    ax.set_xlabel("")

    a = 4
    b = -1 / 3
    curves_b = [
        (get_gamma_vec(1, Fr, b=b, **kwarg), r"$Re_b=10^0$", "b--"),
        (get_gamma_vec(1e1, Fr, b=b, **kwarg), r"$Re_b=10^1$", "b:"),
        (get_gamma_vec(1e6, Fr, b=b, **kwarg), r"$Re_b=10^6$", "b-."),
        (get_gamma_vec(1e3 * Fr**2, Fr, b=b, **kwarg), r"$Re=10^3$", "r--"),
        (get_gamma_vec(1e4 * Fr**2, Fr, b=b, **kwarg), r"$Re=10^4$", "r:"),
        (get_gamma_vec(1e8 * Fr**2, Fr, b=b, **kwarg), r"$Re=10^8$", "r-."),
    ]
    for gamma, label, style in curves_b:
        ax.plot(Fr, gamma, style, label=label)
    ax.legend(title=r"Varied: Re, Re$_b$", fontsize=8)
    ax.text(
        0.65,
        0.90,
        r"fixed: $s_a$=4, $s_b$=-1/3,"
        "\n"
        r"$s_c$=-7/3, $C_{w\theta}$: WG07"
        "\n"
        r"$\varphi$: no smoothing",
        transform=ax.transAxes,
        va="top",
        ha="left",
        bbox=text_box,
    )
    ax.text(
        0.97,
        0.97,
        "(b)",
        transform=ax.transAxes,
        va="top",
        ha="right",
        bbox=text_box,
        fontweight="bold",
    )

    # Panel C: vary smoothing parameter phi
    ax = axes[2]
    setup_plot_gamma_vs_Fr(ax)
    Reb = 1e6
    b = 1 / 3
    curves_c = [
        (None, "b--", r"$\varphi$: no smoothing"),
        (0.2, "b:", r"$\varphi$=0.2"),
        (0.5, "b-.", r"$\varphi$=0.5"),
    ]
    for sphi, style, label in curves_c:
        ax.plot(Fr, get_gamma_vec(Reb, Fr, b=b, sphi=sphi, **kwarg), style, label=label)
    ax.legend(title=r"Varied: $\varphi$")
    ax.text(
        0.65,
        0.90,
        r"fixed: Re$_b$=10$^6$,"
        "\n"
        r"$s_a$=4, $s_b$=1/3, $s_c$=-7/3,"
        "\n"
        r"$C_{w\theta}$: WG07",
        transform=ax.transAxes,
        va="top",
        ha="left",
        bbox=text_box,
    )
    ax.text(
        0.97,
        0.97,
        "(c)",
        transform=ax.transAxes,
        va="top",
        ha="right",
        bbox=text_box,
        fontweight="bold",
    )

    ax.set_xlim(1e-2, 50)

    fig.savefig("fig2_Gamma_vs_Fr_var_model.png", dpi=300, bbox_inches="tight")
    return fig, axes


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 12})
    sphi = 0.4

    plot_model_spectra(sphi=sphi)
    plot_gamma_vs_Fr_var_model()
    plot_model_spectra_1d()

    Rebs = [1e1, 1e2, 1e4, 1e6]
    Frs = [1e-2, 1e-1, 1e0, 1e1]
    for b, sb in [(1 / 3, "1/3"), (-4 / 3, "-4/3")]:
        print(f"\nK~_theta for s_a=4, s_b={sb}, s_c=-7/3, Watanabe/Gotoh 2007 normalization for C_uθ, phi={sphi}, Sc=7")
        print("Reb \\ Frh " + "".join(f"{Fr:>10.0e}" for Fr in Frs))
        for Reb in Rebs:
            gammas = [get_gamma(Reb, Fr, a=4, b=b, c=-7 / 3, sphi=sphi) for Fr in Frs]
            print(f"{Reb:>9.0e} " + "".join(f"{g:>10.3g}" for g in gammas))
