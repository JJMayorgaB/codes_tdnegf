#!/usr/bin/env python3
"""
plot_setup.py -- figuras de una o varias corridas de los setups de dos osciladores
(common.jl). Lee de cada carpeta de corrida:
    geometry.csv  params.txt  spins_t.csv  sites_rho_t.csv  bond_rho_t.csv
    bond_H.csv    lead_currents_t.csv
and writes only jpg. Sites relative to the driver: i = 0 is D (i = -1, 1 in FDF/Fm1-1).
<corrida>/figures/          whole evolution from t_on, the start of the driver (time in periods from t_on)
    spins_t          M^alpha_i of the 3 LMMs                           (1x3)
    spin_density_t   <sigma^alpha_i> at the 3 sites with LMM           (1x3)
<corrida>/figures_last5T/   last 5 periods (time from 0 to 5)
    spins_t, spin_density_t
    lead_currents_t  spin currents of the leads L and R                (1x2)
    current_bond_i-j spin current of the bond i -> j (m1 = -1), only for LMMs that are nearest
                     neighbours, e.g. DFF/F1-2 and FDF/Fm1-1
Mismo estilo que analytical_computations/inbedding_leads_plot.py (de donde se
importan rcParams, formato de ejes, colores de espin y bond_currents).

Uso:
    python plot_setup.py y_precession/output/DFF/F3-6/<tag>  [otra_corrida ...]
    python plot_setup.py <corrida> --last-periods 3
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
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'analytical_computations'))

# importarlo fija los rcParams comunes a todas las figuras
import inbedding_leads_plot as P                     # noqa: E402
from inbedding_leads_plot import (_fmt_axes, _sci_yaxis, _alpha_legend,  # noqa: E402
                                  SPIN_COLORS, bond_currents)

COMP = (('x', SPIN_COLORS['sx']), ('y', SPIN_COLORS['sy']), ('z', SPIN_COLORS['sz']))
TLAB = r'$\text{Time}\, (2\pi/\Omega)$'


def _save(fig, outdir, name):
    fig.tight_layout()
    path = os.path.join(outdir, f'{name}.jpg')
    fig.savefig(path, bbox_inches='tight', dpi=300)
    print(f'  -> {path}')
    plt.close(fig)


def leer_corrida(run):
    geo = pd.read_csv(os.path.join(run, 'geometry.csv'))
    geo['i'] = geo['site'] - int(geo.loc[geo['role'] == 'D', 'site'].iloc[0])      # site relative to the driver
    txt = open(os.path.join(run, 'params.txt'), encoding='utf-8').read()
    Omega = float(re.search(r'Ω = ([0-9.eE+-]+)', txt).group(1))
    t_on = float(re.search(r't_on = t_relax = ([0-9.eE+-]+)', txt).group(1))
    setup = re.search(r'setup = (\S+)', txt).group(1)
    axis = re.search(r'eje de precesion = (\S+)', txt).group(1)
    return geo, Omega, t_on, setup, axis


def _recorte(df, t_min):
    return df[df['t'] >= t_min]


def _tit(ax, texto):
    ax.set_title(texto, fontsize=18)


def plot_spins(run, geo, T, t_min, figdir):
    d = _recorte(pd.read_csv(os.path.join(run, 'spins_t.csv')), t_min)
    x = (d['t'].to_numpy() - t_min) / T
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
    for ax, (_, g) in zip(axes, geo.iterrows()):
        m = int(g['m'])
        for a, col in COMP:
            ax.plot(x, d[f'M{m}_{a}'].to_numpy(), '-', color=col, lw=1.5, zorder=3)
        ax.axhline(0.0, color='0.5', ls='--', lw=1.0, zorder=1)
        _tit(ax, rf'$\text{{i}}={int(g["i"])}\ (\text{{{g["role"]}}})$')
        ax.set_xlabel(TLAB); ax.set_xlim(0.0, x.max())
        _fmt_axes(ax); _sci_yaxis(ax)
    axes[0].set_ylabel(r'$M^{\alpha}_{\text{i}}$')
    _alpha_legend(axes[0])
    _save(fig, figdir, 'spins_t')


def plot_spin_density(run, geo, T, t_min, figdir):
    d = _recorte(pd.read_csv(os.path.join(run, 'sites_rho_t.csv')), t_min)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
    for ax, (_, g) in zip(axes, geo.iterrows()):
        s = d[d['site'] == int(g['site'])].sort_values('t')
        x = (s['t'].to_numpy() - t_min) / T
        for a, col in COMP:
            ax.plot(x, s[f's{a}'].to_numpy(), '-', color=col, lw=1.5, zorder=3)
        ax.axhline(0.0, color='0.5', ls='--', lw=1.0, zorder=1)
        _tit(ax, rf'$\text{{i}}={int(g["i"])}\ (\text{{{g["role"]}}})$')
        ax.set_xlabel(TLAB); ax.set_xlim(0.0, x.max())
        _fmt_axes(ax); _sci_yaxis(ax)
    axes[0].set_ylabel(r'$\langle\hat{\sigma}^{\alpha}_{\text{i}}\rangle$')
    _alpha_legend(axes[0])
    _save(fig, figdir, 'spin_density_t')


def _enlaces_espin(geo):
    """Enlaces entre LMMs consecutivos, solo si son primeros vecinos (d = 1)."""
    s = sorted(int(v) for v in geo['site'])
    enl = [(a, b) for a, b in zip(s[:-1], s[1:]) if b - a == 1]
    if len(enl) < len(s) - 1:
        print('  AVISO: hay LMMs consecutivos que no son primeros vecinos; '
              f'enlaces entre espines graficados: {enl if enl else "ninguno"}')
    return enl


def _panel_espin(ax, x, IS, ylab):
    """Spin current, alpha = x, y, z."""
    for c, (_, col) in enumerate(COMP):
        ax.plot(x, IS[:, c], '-', color=col, lw=1.5, zorder=3)
    ax.axhline(0.0, color='0.5', ls='--', lw=1.0, zorder=1)
    ax.set_ylabel(ylab); ax.set_xlabel(TLAB); ax.set_xlim(0.0, x.max())
    # room at the top for the legend
    A = np.abs(IS).max()
    if A > 0:
        ax.set_ylim(-1.15 * A, 1.6 * A)
    _fmt_axes(ax); _sci_yaxis(ax)


def _leyenda_alpha(ax):
    lab = [r'$\alpha=$', r'x,', r'y,', r'z']
    colr = ['black', SPIN_COLORS['sx'], SPIN_COLORS['sy'], SPIN_COLORS['sz']]
    ax.legend([Line2D([], [], ls='none') for _ in lab], lab, loc='upper center', ncol=len(lab), frameon=False,
              fontsize=20, handlelength=0.0, handletextpad=0.0, columnspacing=0.45, labelcolor=colr,
              borderaxespad=0.2)


def plot_bond_currents(run, geo, T, t_min, figdir):
    enl = _enlaces_espin(geo)
    if not enl:
        return
    dfb = _recorte(pd.read_csv(os.path.join(run, 'bond_rho_t.csv')), t_min)
    dfh = pd.read_csv(os.path.join(run, 'bond_H.csv'))
    rel = {int(g['site']): (int(g['i']), g['role']) for _, g in geo.iterrows()}
    for n, m in enl:
        t, _, IS, im = bond_currents(dfb, dfh, 'C', n, m)
        (i, ri), (j, rj) = rel[n], rel[m]
        print(f'  enlace {i} -> {j}: max|Im|/max|Re| = {im:.1e}')
        fig, ax = plt.subplots(figsize=(5, 4))
        _panel_espin(ax, (t - t_min) / T, IS, r'$\text{I}_{\text{i}\rightarrow \text{j}}^{\text{S}_{\alpha}}$')
        ax.set_title(rf'$\text{{i}}={i}\,(\text{{{ri}}})\rightarrow\text{{j}}={j}\,(\text{{{rj}}})$', fontsize=16, loc='right')     # the left corner is for the exponent of the axis
        _leyenda_alpha(ax)
        _save(fig, figdir, 'current_bond_' + '-'.join(str(k).replace('-', 'm') for k in (i, j)))


def plot_lead_currents(run, T, t_min, figdir):
    """Panel 1x2: spin currents of the leads L and R."""
    d = _recorte(pd.read_csv(os.path.join(run, 'lead_currents_t.csv')), t_min)
    x = (d['t'].to_numpy() - t_min) / T
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, lead in zip(axes, ('L', 'R')):
        _panel_espin(ax, x, d[[f'Is{a}_{lead}' for a, _ in COMP]].to_numpy(),
                     rf'$\text{{I}}^{{\text{{S}}_{{\alpha}}}}_{{\text{{{lead}}}}}$')
    _leyenda_alpha(axes[0])
    _save(fig, figdir, 'lead_currents_t')


def main():
    ap = argparse.ArgumentParser(description='Figuras de los setups de dos osciladores.')
    ap.add_argument('runs', nargs='+', help='carpetas de corrida (<precesion>/output/<DFF|FDF>/<F..>/<tag>)')
    corte = ap.add_mutually_exclusive_group()
    corte.add_argument('--t-min', type=float, default=None,
                       help='all the figures only for t >= t_min (instead of the evolution from t_on + last 5T)')
    corte.add_argument('--last-periods', type=float, default=None, metavar='N',
                       help='all the figures only for the last N periods (instead of the evolution from t_on + last 5T)')
    args = ap.parse_args()

    for run in args.runs:
        run = os.path.abspath(run)
        geo, Omega, t_on, setup, axis = leer_corrida(run)
        T = 2 * np.pi / Omega
        t_max = pd.read_csv(os.path.join(run, 'spins_t.csv'), usecols=['t'])['t'].max()
        # default: evolution from t_on (figures/, only moments and spin density) and last 5 periods (figures_last5T/)
        if args.t_min is not None:
            ventanas = [(args.t_min, f'figures_tmin{args.t_min:g}', True)]
        elif args.last_periods is not None:
            ventanas = [(t_max - args.last_periods * T, f'figures_last{args.last_periods:g}T', True)]
        else:
            ventanas = [(t_on, 'figures', False), (t_max - 5 * T, 'figures_last5T', True)]
        print(f'== {setup}, precesion en {axis}: {run}\n   roles {list(geo["role"])} en los sitios '
              f'{list(geo["site"])}   T = {T:.1f}   t_on = {t_on:.1f}')
        for t_min, sub, corrientes in ventanas:
            figdir = os.path.join(run, sub)
            os.makedirs(figdir, exist_ok=True)
            plot_spins(run, geo, T, t_min, figdir)
            plot_spin_density(run, geo, T, t_min, figdir)
            if corrientes:
                plot_lead_currents(run, T, t_min, figdir)
                plot_bond_currents(run, geo, T, t_min, figdir)


if __name__ == '__main__':
    main()
