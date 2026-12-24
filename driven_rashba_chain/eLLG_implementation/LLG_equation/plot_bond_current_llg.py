#!/usr/bin/env python3
"""
plot_bond_current_llg.py -- figura de la corriente de enlace F1 -> F2: LLG-Floquet
(bond_rho_llg.csv de bond_current_llg.jl) frente a TDNEGF (bond_rho_t.csv), en el estado
estacionario (ultimos --last periodos de cada simulacion, la LLG corrida un numero entero de
periodos como en spins_t_cmp).

Las dos corrientes se calculan con la MISMA funcion (bond_currents de inbedding_leads_plot) y el
mismo bond_H.csv de TDNEGF:
    I_{i->j}(t)       = -i Tr_s[ H_ij rho^ij - rho^ji H_ji ]
    I^{S_a}_{i->j}(t) = -i Tr_s[ sigma^a (H_ij rho^ij - rho^ji H_ji) ]
Ademas imprime los controles: <sigma> en los sitios de los F y las componentes de rho^ij
(Tr[rho], Tr[sigma^a rho]) contra TDNEGF.

Figuras en ../y_precession/output/DFF/F<a>-<b>/<tag>/figures/:
    current_bond_<a>-<b>_cmp      1x2 (5,4) por panel: carga | espin (TDNEGF circulos, LLG continua)
    M<a>_current_bond_<a>-<b>_cmp 2x2 (5,4) por panel: (a) M_a^alpha(t), (b) M_b^alpha(t),
                                  (c) I^{S_alpha}_{0->a}(t), (d) I^{S_alpha}_{a->b}(t)
                                  (TDNEGF+LLG en circulos, eLLG en linea continua)

Uso (desde LLG_equation):
    python plot_bond_current_llg.py --tag gso0p1_jsd0p2_th10deg_Om0p005 --sites 1,2
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plot_llg_two_moments import (leer_params, td_plot, td_handle, _etiqueta, _save,   # noqa: E402
                                  COMP, TLAB, LS_LLG, _fmt_axes, _sci_yaxis, SPIN_COLORS,
                                  titulos, N_MARK_T)
from inbedding_leads_plot import bond_currents, _bloques, _PAULI                     # noqa: E402

N_MARK = 70


def figura(xD, ID, ISD, xL, IL, ISL, a, b, outdir, formats):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    td_plot(ax, xD, ID, 'black', N_MARK)
    ax.plot(xL, IL, color='black', zorder=4, **LS_LLG)
    ax.set_ylabel(r'$\text{I}_{\text{i}\rightarrow \text{j}}(\text{t})$')
    allI = np.concatenate([IL, ID])
    lo, hi = allI.min(), allI.max()
    pad = 0.5 * (hi - lo) if hi > lo else max(abs(hi), 1e-300)
    ax.set_ylim(lo - pad, hi + pad)
    ax = axes[1]
    for c, (_, col) in enumerate(COMP):
        td_plot(ax, xD, ISD[:, c], col, N_MARK)
        ax.plot(xL, ISL[:, c], color=col, zorder=4, **LS_LLG)
    ax.set_ylabel(r'$\text{I}_{\text{i}\rightarrow \text{j}}^{\text{S}_{\alpha}}(\text{t})$')
    for ax in axes:
        ax.axhline(0.0, color='0.5', ls=':', lw=1.0, zorder=1)
        ax.set_xlabel(TLAB); ax.set_xlim(0.0, xL.max()); _fmt_axes(ax)
    _etiqueta(axes[0], rf'$\text{{i}}={a}\,(\text{{F}})\rightarrow\text{{j}}={b}\,(\text{{F}})$')
    lab = [r'$\alpha=$', r'x,', r'y,', r'z']
    colr = ['black', SPIN_COLORS['sx'], SPIN_COLORS['sy'], SPIN_COLORS['sz']]
    axes[1].legend([Line2D([], [], ls='none') for _ in lab], lab, loc='upper center', ncol=len(lab),
                   frameon=False, fontsize=20, handlelength=0.0, handletextpad=0.0, columnspacing=0.45,
                   labelcolor=colr, borderaxespad=0.2)
    A = np.abs(np.concatenate([ISL, ISD])).max()
    axes[1].set_ylim(-1.6 * A, 1.6 * A)
    h = [td_handle(), Line2D([], [], color='k', **LS_LLG, label='LLG-Floquet')]
    axes[1].add_artist(axes[1].get_legend())
    axes[1].legend(handles=h, loc='lower center', ncol=2, fontsize=14, frameon=False)
    for ax in axes:
        _sci_yaxis(ax)
    _save(fig, outdir, f'current_bond_{a}-{b}_cmp', formats)


# tamaños de la figura final, mas grandes que en las demas para que se lean al reducirla a una
# columna de articulo
FF = dict(label=26, tick=26, legend=18, alpha=24, site=26, offset=26, lw=2.4, ms=7, mew=1.5,
          tick_len=7, tick_w=1.5, spine=1.5)


def _td_circulos(ax, x, y, col, n_mark):
    x = np.asarray(x); y = np.asarray(y); st = max(1, len(x) // n_mark)
    ax.plot(x[::st], y[::st], ls='none', marker='o', mfc='none', mec=col, ms=FF['ms'], mew=FF['mew'], zorder=3)


def _panel(ax, xD, yD, xL, yL, n_mark, ls):
    for k, (_, col) in enumerate(COMP):
        _td_circulos(ax, xD, yD[:, k], col, n_mark)
        ax.plot(xL, yL[:, k], color=col, zorder=4, **ls)


def figura_final(llgdir, p, td, T, t_ini, tD, shift, cur01, cur12, a, b, last, outdir, formats):
    """2x2: (a) M_a^alpha(t), (b) M_b^alpha(t), (c) I^{S_alpha}_{0->a}(t), (d) I^{S_alpha}_{a->b}(t).
    TDNEGF+LLG en circulos, eLLG en linea continua. cur01, cur12 = (xD, ISD, xL, ISL) (cur01 puede
    no tener eLLG: xL = None). Letras grandes para que se lean al reducir la figura."""
    L = pd.read_csv(os.path.join(llgdir, 'spins_t_llg.csv'))
    D = pd.read_csv(os.path.join(td, 'spins_t.csv'))
    ms, _ = titulos(p, td)                                      # ms[1], ms[2]: columnas de F1, F2 en TDNEGF
    Dw = D[D['t'] >= t_ini]
    Lw = L[(L['t'] >= t_ini + shift - 1e-6) & (L['t'] <= tD + shift + 1e-6)]
    xDs, xLs = ((Dw['t'] - t_ini) / T).to_numpy(), ((Lw['t'] - shift - t_ini) / T).to_numpy()
    ls = dict(ls='-', lw=FF['lw'])
    n_mark = 45
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    (pa, pb), (pc, pd_) = axes
    for ax, mD, mL in ((pa, ms[1], 2), (pb, ms[2], 3)):
        _panel(ax, xDs, Dw[[f'M{mD}_{c}' for c, _ in COMP]].to_numpy(),
               xLs, Lw[[f'M{mL}_{c}' for c, _ in COMP]].to_numpy(), n_mark, ls)
    for ax, (xD, ISD, xL, ISL) in ((pc, cur01), (pd_, cur12)):
        for k, (_, col) in enumerate(COMP):
            _td_circulos(ax, xD, ISD[:, k], col, n_mark)
            if xL is not None:
                ax.plot(xL, ISL[:, k], color=col, zorder=4, **ls)
        A = np.abs(ISD).max() if xL is None else np.abs(np.concatenate([ISL, ISD])).max()
        ax.set_ylim(-1.3 * A, 1.3 * A)
    pa.set_ylabel(rf'$\mathrm{{M}}_{{{a}}}^{{\alpha}}$', fontsize=FF['tick'])
    pb.set_ylabel(rf'$\mathrm{{M}}_{{{b}}}^{{\alpha}}$', fontsize=FF['tick'])
    pc.set_ylabel(rf'$\mathrm{{I}}_{{0\to{a}}}^{{\mathrm{{S}}_{{\alpha}}}}\,(\mathrm{{e}}\gamma/\hbar)$', fontsize=FF['tick'])
    pd_.set_ylabel(rf'$\mathrm{{I}}_{{{a}\to{b}}}^{{\mathrm{{S}}_{{\alpha}}}}\,(\mathrm{{e}}\gamma/\hbar)$', fontsize=FF['tick'])
    for ax, lab in zip((pa, pb, pc, pd_), ('(a)', '(b)', '(c)', '(d)')):
        ax.text(1.0, 1.015, lab, transform=ax.transAxes, ha='right', va='bottom', fontsize=FF['tick'])
        ax.set_xlim(0.0, last); ax.set_xticks(np.arange(0, int(last) + 1))
        _fmt_axes(ax)
        ax.tick_params(axis='both', labelsize=FF['tick'], size=FF['tick_len'], width=FF['tick_w'], pad=2)
        ax.yaxis.labelpad = 1                                              # ylabel pegada a los numeros
        for sp in ax.spines.values():
            sp.set_linewidth(FF['spine'])
        _sci_yaxis(ax, fontsize=FF['tick'])
    # M_a, M_b: solo los ticks enteros (0 y -1, 0 y 1), sin decimales
    for ax, tk in ((pa, [-1, 0]), (pb, [0, 1])):
        lo, hi = ax.get_ylim()                       # margen para que -1 no choque con el 0 del eje x
        ax.set_ylim(min(lo, tk[0] - 0.1 * (hi - lo)), max(hi, tk[1] + 0.03 * (hi - lo)))
        ax.set_yticks(tk)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: rf'${v:g}$'))
    # exponente x10^-3 de las corrientes apenas mas arriba del marco (defecto: 5 pt)
    for ax in (pc, pd_):
        ax.yaxis.OFFSETTEXTPAD = 7
    # leyendas de (a) centradas entre el minimo de las curvas x, z y la linea de y
    yxz = np.concatenate([Dw[f'M{ms[1]}_{c}'].to_numpy() for c in 'xz'] + [Lw[f'M2_{c}'].to_numpy() for c in 'xz'])
    yy = np.concatenate([Dw[f'M{ms[1]}_y'].to_numpy(), Lw['M2_y'].to_numpy()])
    lo, hi = pa.get_ylim()
    ylo, yhi = sorted((yy.mean(), yxz.min() if yy.mean() < yxz.min() else yxz.max()))
    yc = (0.5 * (ylo + yhi) - lo) / (hi - lo)                                    # centro en fraccion del eje
    lab = [r'$\alpha=$', r'x,', r'y,', r'z']
    colr = ['black', SPIN_COLORS['sx'], SPIN_COLORS['sy'], SPIN_COLORS['sz']]
    pa.add_artist(pa.legend([Line2D([], [], ls='none') for _ in lab], lab, loc='center',
                            bbox_to_anchor=(0.5, yc + 0.075), ncol=len(lab), frameon=False, fontsize=FF['alpha'],
                            handlelength=0.0, handletextpad=0.0, columnspacing=0.45, labelcolor=colr))
    pa.legend(handles=[Line2D([], [], ls='none', marker='o', mfc='none', mec='k', ms=FF['ms'], mew=FF['mew'],
                              label='TDNEGF+LLG'),
                       Line2D([], [], color='k', **ls, label='eLLG')],
              loc='center', bbox_to_anchor=(0.5, yc - 0.075), ncol=2, fontsize=FF['legend'], frameon=False,
              handlelength=1.0, columnspacing=0.5, handletextpad=0.3)
    # una sola etiqueta de tiempo, centrada bajo los dos paneles de abajo
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=0.0, w_pad=0.15)         # paneles mas juntos (0.15 x 20 pt = 3 pt)
    fig.text(0.5 * (pc.get_position().x0 + pd_.get_position().x1), 0.0, TLAB, ha='center', va='bottom',
             fontsize=FF['tick'])
    os.makedirs(outdir, exist_ok=True)
    for ext in formats:
        path = os.path.join(outdir, f'M{a}_current_bond_{a}-{b}_cmp.{ext}')
        fig.savefig(path, bbox_inches='tight', dpi=300)
        print(f'  -> {path}')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='Corriente de enlace F1 -> F2: LLG-Floquet frente a TDNEGF.')
    ap.add_argument('--tag', default='gso0p1_jsd0p2_th10deg_Om0p005')
    ap.add_argument('--sites', default='1,2')
    ap.add_argument('--last', type=float, default=5.0)
    ap.add_argument('--formats', default='jpg,svg,pdf')
    args = ap.parse_args()
    formats = [f.strip() for f in args.formats.split(',') if f.strip()]
    a, b = (int(s) for s in args.sites.split(','))
    llgdir = os.path.join(HERE, '..', 'y_precession', 'output', 'DFF', f'F{a}-{b}', args.tag)
    p = leer_params(llgdir)
    td = p['tdnegf']
    T = 2 * np.pi / p['Omega']

    geo = pd.read_csv(os.path.join(td, 'geometry.csv'))
    sD = int(geo.loc[geo.role == 'D', 'site'].iloc[0])
    si, sj = sD + a, sD + b
    dfh = pd.read_csv(os.path.join(td, 'bond_H.csv'))
    dfL = pd.read_csv(os.path.join(llgdir, 'bond_rho_llg.csv'))
    dfD = pd.read_csv(os.path.join(td, 'bond_rho_t.csv'))

    tL, IL, ISL, imL = bond_currents(dfL, dfh, 'C', si, sj)
    tb, ID, ISD, _ = bond_currents(dfD, dfh, 'C', si, sj)
    # ventana: ultimos --last periodos de TDNEGF; la de la LLG es la misma corrida un numero
    # entero de periodos (misma fase del driver), dentro de lo que escribio bond_current_llg.jl
    tD = tb.max()
    shift = np.floor((tL.max() - tD) / T + 1e-9) * T
    t_ini = tD - args.last * T
    if t_ini + shift < tL.min() - 1e-6:
        raise SystemExit('bond_rho_llg.csv no cubre la ventana: corre bond_current_llg.jl con el mismo --last')
    wL = (tL >= t_ini + shift - 1e-6) & (tL <= tD + shift + 1e-6)
    tL, IL, ISL = tL[wL], IL[wL], ISL[wL]
    w = tb >= t_ini
    xD, ID, ISD = (tb[w] - t_ini) / T, ID[w], ISD[w]
    xL = (tL - shift - t_ini) / T
    dfL = dfL[(dfL['t'] >= t_ini + shift - 1e-6) & (dfL['t'] <= tD + shift + 1e-6)]
    print(f'y_precession/output/DFF/F{a}-{b}/{args.tag}: enlace {si} -> {sj} de TDNEGF; LLG corrida {round(shift / T)}T; '
          f'max |Im I| / max |I| (LLG) = {imL:.1e}')

    # ---- controles contra TDNEGF en los tiempos de la LLG
    f = lambda y: np.interp(xL, xD, y)
    for c, nm in enumerate('xyz'):
        print(f'  I^S{nm}: max|LLG - TDNEGF| = {np.abs(ISL[:, c] - f(ISD[:, c])).max():.2e}   '
              f'max|TDNEGF| = {np.abs(ISD[:, c]).max():.2e}   max|LLG| = {np.abs(ISL[:, c]).max():.2e}')

    def rho_blk(df, n, m):
        d = df[(df['lead'] == 'C') & (df['n'] == n) & (df['m'] == m)].sort_values('t')
        return d['t'].to_numpy(), _bloques(d, 'rho', 'mn')            # rho^{ij} = <c_i^dag c_j>
    tr = lambda s, X: np.einsum('ab,tba->t', s, X)
    _, rL = rho_blk(dfL, si, sj); tr_, rD = rho_blk(dfD, si, sj)
    xr = (tr_ - t_ini) / T
    for nm, s in zip(('1', 'x', 'y', 'z'), (np.eye(2),) + _PAULI):
        yL = tr(s, rL); yD = np.interp(xL, xr, tr(s, rD).real) + 1j * np.interp(xL, xr, tr(s, rD).imag)
        print(f'  Tr[{nm} rho^ij]: max|LLG - TDNEGF| = {np.abs(yL - yD).max():.2e}   max|TDNEGF| = {np.abs(yD).max():.2e}')
    sr = pd.read_csv(os.path.join(td, 'sites_rho_t.csv'))
    for m, sm in ((a, si), (b, sj)):
        _, r = rho_blk(dfL, sm, sm)
        d = sr[sr['site'] == sm].sort_values('t')
        xs = (d['t'].to_numpy() - t_ini) / T
        err = max(np.abs(tr(s, r).real - np.interp(xL, xs, d[f's{c}'].to_numpy())).max()
                  for s, c in zip(_PAULI, 'xyz'))
        print(f'  <sigma_{m}>: max|LLG - TDNEGF| = {err:.2e}   '
              f'max|TDNEGF| = {np.abs(d.loc[d["t"] >= t_ini, ["sx", "sy", "sz"]].to_numpy()).max():.2e}')

    figura(xD, ID, ISD, xL, IL, ISL, a, b, os.path.join(llgdir, 'figures'), formats)

    # ---- enlace driver -> F1 (0 -> a): TDNEGF siempre; eLLG si bond_rho_llg.csv lo tiene (a = 1)
    tb0, _, ISD0, _ = bond_currents(dfD, dfh, 'C', sD, si)
    w0 = tb0 >= t_ini
    xD0, ISD0 = (tb0[w0] - t_ini) / T, ISD0[w0]
    xL0 = ISL0 = None
    if ((dfL['n'] == sD) & (dfL['m'] == si)).any():
        tL0, _, ISL0, _ = bond_currents(dfL, dfh, 'C', sD, si)
        xL0 = (tL0 - shift - t_ini) / T
        for c, nm in enumerate('xyz'):
            print(f'  I^S{nm}_(0->{a}): max|LLG - TDNEGF| = {np.abs(ISL0[:, c] - np.interp(xL0, xD0, ISD0[:, c])).max():.2e}   '
                  f'max|TDNEGF| = {np.abs(ISD0[:, c]).max():.2e}   max|LLG| = {np.abs(ISL0[:, c]).max():.2e}')
    else:
        print(f'  bond_rho_llg.csv no tiene el enlace {sD} -> {si}: el panel (c) va solo con TDNEGF')
    figura_final(llgdir, p, td, T, t_ini, tD, shift, (xD0, ISD0, xL0, ISL0), (xD, ISD, xL, ISL), a, b,
                 args.last, os.path.join(llgdir, 'figures'), formats)


if __name__ == '__main__':
    main()
