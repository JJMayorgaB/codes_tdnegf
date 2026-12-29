#!/usr/bin/env python3
"""
psd_setup.py -- espectros de potencia (PSD = |FT|^2) de una corrida de los setups
de dos osciladores (TDNEGF con LMMs), en una ventana de tiempo ya estacionaria.

Figures (only jpg, log scale) in <corrida>/figures/. Sites relative to the driver: i = 0 is D.
    psd_spin_density_<a>-<b>T_log   1x3: PSD de <sigma^alpha>_i en los sitios de los 3 LMMs
                                    (de izquierda a derecha: D F F en DFF, F D F en FDF)
    psd_lead_currents_<a>-<b>T_log  1x2: PSD de las corrientes de espin en el lead L y en el R
    psd_bond_<i>-<j>_<a>-<b>T_log   1x1: PSD de la corriente de espin del enlace i -> j (m1 = -1), for each
                                    pair of LMMs that are nearest neighbours (DFF/F1-2, FDF/Fm1-1)
In the runs with anisotropy the names do not have "_log" (limit of 259 characters of the paths in Windows).
The PSD of the moments M_i is in the TDNEGF+LLG vs eLLG figures (plot_llg_two_moments.py).
Cada panel mide (5, 4). Lineas punteadas verticales en los armonicos n Omega.

PSD:  P(omega) = | sum_n w_n x_n e^{i omega t_n} |^2 / (sum_n w_n)^2
con ventana de Hann w_n (o rectangular con --window rect). Con esta normalizacion
una senal A cos(omega0 t) da un pico de altura (A/2)^2 en omega0 y una constante
c da c^2 en omega = 0. La ventana de tiempo [a, b) en periodos del driver, contados
desde t = 0 (por defecto los ultimos 30 periodos de la corrida), tiene un numero entero de periodos, asi que los armonicos
n Omega caen sobre la malla de frecuencias; resolucion Omega / (b - a). El
relleno con ceros (--pad) solo suaviza el dibujo de los picos.

Uso:
    python psd_setup.py y_precession/output/DFF/F1-2/gso0p1_jsd0p2_th10deg_Om0p005_buf4_adyn0p0
    python psd_setup.py <corrida> --t-start 10 --t-end 20 --wmax 3 --window hann
"""

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'analytical_computations'))
# importarlo fija los rcParams comunes a todas las figuras
import inbedding_leads_plot as P                                          # noqa: E402
from inbedding_leads_plot import (_fmt_axes, _sci_yaxis, _alpha_legend,  # noqa: E402
                                  SPIN_COLORS, bond_currents)

COMP = (('x', SPIN_COLORS['sx']), ('y', SPIN_COLORS['sy']), ('z', SPIN_COLORS['sz']))
WLAB = r'$\omega/\Omega$'
ESCALAS = ('log',)


def _save(fig, outdir, name):
    fig.tight_layout()
    path = os.path.join(outdir, f'{name}.jpg')
    fig.savefig(path, bbox_inches='tight', dpi=300)
    print(f'  -> {path}')
    plt.close(fig)


def leer_corrida(run):
    geo = pd.read_csv(os.path.join(run, 'geometry.csv'))
    txt = open(os.path.join(run, 'params.txt'), encoding='utf-8').read()
    Omega = float(re.search(r'Ω = ([0-9.eE+-]+)', txt).group(1))
    return geo, Omega


def psd(t, x, Omega, window, pad, wmax):
    """PSD normalizada de x(t) (malla uniforme) en omega/Omega <= wmax."""
    dt = t[1] - t[0]
    w = np.hanning(len(x)) if window == 'hann' else np.ones(len(x))
    nfft = pad * len(x)
    F = np.fft.rfft(w * x, n=nfft)
    Pw = np.abs(F) ** 2 / w.sum() ** 2
    om = 2 * np.pi * np.fft.rfftfreq(nfft, dt) / Omega
    sel = om <= wmax
    return om[sel], Pw[sel]


def ventana(df, T, a, b):
    """Filas con a T <= t < b T (intervalo semiabierto: numero entero de periodos)."""
    d = df[(df['t'] >= a * T) & (df['t'] < b * T)].sort_values('t')
    if d.empty:
        raise SystemExit(f'no hay datos en [{a}T, {b}T)')
    return d


def _ylim(ax, pmax, escala):
    if escala == 'log':
        ax.set_yscale('log')
        if pmax > 0:
            ax.set_ylim(pmax * 1e-14, pmax * 10)
    else:
        ax.set_ylim(0.0, 1.08 * pmax if pmax > 0 else 1.0)


def panel_psd(ax, curvas, escala, wmax, twin=False):
    """
    curvas: lista de (omega, P, color). Punteadas en n Omega.
    Con twin=True y escala lineal, la componente y (verde) va en un segundo eje
    a la derecha, en verde; x y z quedan en el eje izquierdo. Devuelve ese eje
    derecho (o None).
    """
    cy = SPIN_COLORS['sy']
    usar_twin = twin and escala == 'lin'
    izq = [c for c in curvas if not (usar_twin and c[2] == cy)]
    der = [c for c in curvas if usar_twin and c[2] == cy]

    for om, Pw, col in izq:
        ax.plot(om, Pw, '-', color=col, lw=1.5, zorder=3)
    for n in range(1, int(wmax) + 1):
        ax.axvline(n, color='0.5', ls=':', lw=1.2, zorder=1)
    _ylim(ax, max(Pw.max() for _, Pw, _ in izq), escala)
    ax.set_xlim(0.0, wmax)
    _fmt_axes(ax)
    if escala == 'lin':
        _sci_yaxis(ax)
    if not der:
        return None

    ax.tick_params(axis='y', right=False)          # el lado derecho es del eje verde
    ax2 = ax.twinx()
    for om, Pw, col in der:
        ax2.plot(om, Pw, '-', color=col, lw=1.5, zorder=3)
    _ylim(ax2, max(Pw.max() for _, Pw, _ in der), escala)
    ax2.tick_params(axis='y', direction='in', right=True, left=False, size=5.0, width=1.0,
                    colors=cy)
    ax2.spines['right'].set_color(cy)
    _sci_yaxis(ax2)
    ax2.yaxis.get_offset_text().set_color(cy)
    return ax2


def _unificar_y(axs, mostrar, lado):
    """Mismos limites en y para todos los ejes; numeros y multiplicador solo en axs[mostrar]."""
    lims = [a.get_ylim() for a in axs]
    lo, hi = min(l[0] for l in lims), max(l[1] for l in lims)
    for k, a in enumerate(axs):
        a.set_ylim(lo, hi)
        if k != mostrar:
            a.tick_params(axis='y', **{f'label{lado}': False})
            a.yaxis.get_offset_text().set_visible(False)


def figura_paneles(paneles, titulos, ylabels, escala, wmax, figdir, nombre,
                   fila=False, twin=False, ylabel_der=None):
    """
    Paneles de (5, 4) cada uno: en fila (1 x n) o en columna (n x 1), con la
    leyenda alpha en el primero. Con twin=True (solo en la escala lineal) la
    componente y usa el eje derecho, en verde, con etiqueta ylabel_der en el
    ultimo panel.
    """
    n = len(paneles)
    if fila:
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)
    else:
        fig, axes = plt.subplots(n, 1, figsize=(5, 4 * n), sharex=True, squeeze=False)
    axes = axes.ravel()
    ders = []
    for ax, curvas, tit, yl in zip(axes, paneles, titulos, ylabels):
        ders.append(panel_psd(ax, curvas, escala, wmax, twin=twin))
        ax.set_title(tit, fontsize=18 if n > 1 else 16)
        if not fila or ax is axes[0]:
            ax.set_ylabel(yl)
    for ax in (axes if fila else axes[-1:]):
        ax.set_xlabel(WLAB)
    if fila and n > 1:
        # misma escala en toda la fila: numeros del eje izquierdo solo en el primer
        # panel y los del eje derecho (verde) solo en el ultimo
        _unificar_y(list(axes), mostrar=0, lado='left')
        tw = [d for d in ders if d is not None]
        if len(tw) > 1:
            _unificar_y(tw, mostrar=len(tw) - 1, lado='right')
    if ders[-1] is not None and ylabel_der is not None:
        ders[-1].set_ylabel(ylabel_der, color=SPIN_COLORS['sy'])
    _alpha_legend(axes[0])
    # runs with anisotropy: without "_log", because K_<K> makes the path longer (Windows accepts at most 259 characters)
    _save(fig, figdir, nombre if 'anisotropy_output' in figdir else f'{nombre}_{escala}')


def main():
    ap = argparse.ArgumentParser(description='PSD (|FT|^2) de una corrida de los setups.')
    ap.add_argument('run')
    ap.add_argument('--t-start', type=float, default=None,
                    help='inicio de la ventana (periodos; defecto: t_final/T - 30)')
    ap.add_argument('--t-end', type=float, default=None, help='fin de la ventana (periodos; defecto: t_final/T)')
    ap.add_argument('--wmax', type=float, default=5.0, help='omega/Omega maximo')
    ap.add_argument('--window', choices=['hann', 'rect'], default='hann')
    ap.add_argument('--pad', type=int, default=8, help='factor de relleno con ceros (solo dibujo)')
    args = ap.parse_args()

    run = os.path.abspath(args.run)
    geo, Omega = leer_corrida(run)
    T = 2 * np.pi / Omega
    txt = open(os.path.join(run, 'params.txt'), encoding='utf-8').read()
    nT = round(float(re.search(r't_final = ([0-9.eE+-]+)', txt).group(1)) / T)   # periodos totales
    b = args.t_end if args.t_end is not None else float(nT)
    a = args.t_start if args.t_start is not None else b - 30.0
    t_on = float(re.search(r't_on = t_relax = ([0-9.eE+-]+)', txt).group(1))
    if args.t_start is None and a * T < t_on - 1e-6:
        raise SystemExit(f'{run}: less than 30 driver periods; give the window with --t-start')
    figdir = os.path.join(run, 'figures')
    os.makedirs(figdir, exist_ok=True)
    tag = f'{a:g}-{b:g}T'
    kw = dict(Omega=Omega, window=args.window, pad=args.pad, wmax=args.wmax)
    roles, sites = list(geo['role']), [int(s) for s in geo['site']]
    sD = sites[roles.index('D')]                                      # sites relative to the driver: s - sD
    tit_sitio = [rf'$\text{{i}}={s - sD}\ (\text{{{r}}})$' for s, r in zip(sites, roles)]
    print(f'{run}\n  ventana [{a:g}T, {b:g}T), {args.window}, resolucion {1 / (b - a):.3f} Omega')

    # 1. densidades de espin en los sitios de los LMMs
    ds = pd.read_csv(os.path.join(run, 'sites_rho_t.csv'))
    pan1 = []
    for s in sites:
        d = ventana(ds[ds['site'] == s], T, a, b)
        t = d['t'].to_numpy()
        pan1.append([(*psd(t, d[f's{c}'].to_numpy(), **kw), col) for c, col in COMP])

    # 2. corrientes de espin en los leads
    dl = ventana(pd.read_csv(os.path.join(run, 'lead_currents_t.csv')), T, a, b)
    t = dl['t'].to_numpy()
    pan2 = [[(*psd(t, dl[f'Is{c}_{lead}'].to_numpy(), **kw), col) for c, col in COMP]
            for lead in ('L', 'R')]

    # 3. spin current of each bond between LMMs that are nearest neighbours
    enl = [(i, j) for i, j in zip(sites[:-1], sites[1:]) if j - i == 1]
    pan3 = {}
    if enl:
        dfb = pd.read_csv(os.path.join(run, 'bond_rho_t.csv'))
        dfh = pd.read_csv(os.path.join(run, 'bond_H.csv'))
        for i, j in enl:
            tb, _, IS, im = bond_currents(dfb[(dfb['n'] == i) & (dfb['m'] == j)], dfh, 'C', i, j)
            sel = (tb >= a * T) & (tb < b * T)
            print(f'  enlace {i - sD} -> {j - sD}: max|Im|/max|Re| = {im:.1e}')
            pan3[(i, j)] = [[(*psd(tb[sel], IS[sel, c], **kw), col) for c, (_, col) in enumerate(COMP)]]
    else:
        print('  no LMMs at nearest-neighbour sites: psd_bond is skipped')

    for esc in ESCALAS:
        figura_paneles(pan1, tit_sitio, [r'PSD $\langle\hat{\sigma}^{\alpha}_{\text{i}}\rangle$'] * 3,
                       esc, args.wmax, figdir, f'psd_spin_density_{tag}', fila=True, twin=True,
                       ylabel_der=r'PSD $\langle\hat{\sigma}^{y}_{\text{i}}\rangle$')
        figura_paneles(pan2, [r'$\text{lead}\ L$', r'$\text{lead}\ R$'],
                       [r'PSD $\text{I}^{\text{S}_{\alpha}}$'] * 2,
                       esc, args.wmax, figdir, f'psd_lead_currents_{tag}', fila=True)
        for (i, j), pan in pan3.items():
            ri, rj = roles[sites.index(i)], roles[sites.index(j)]
            nom = '-'.join(str(s - sD).replace('-', 'm') for s in (i, j))
            figura_paneles(pan, [rf'$\text{{i}}={i - sD}\ (\text{{{ri}}})\rightarrow \text{{j}}={j - sD}\ (\text{{{rj}}})$'],
                           [r'PSD $\text{I}^{\text{S}_{\alpha}}_{\text{i}\rightarrow\text{j}}$'],
                           esc, args.wmax, figdir, f'psd_bond_{nom}_{tag}')


if __name__ == '__main__':
    main()
