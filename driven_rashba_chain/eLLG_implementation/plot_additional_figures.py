#!/usr/bin/env python3
"""
plot_additional_figures.py -- figura adicional con los elementos de la LLG efectiva
(marco rotante) para i = 1 frente a |i - j|:

    (1) α^S_{i,j} (negro)   (2) α^A_{i,j} (rojo)
    (3) t^{y,A}_{i,j} (negro)

con X^S_{i,j} = (X_{i,j} + X_{j,i})/2,  X^A_{i,j} = (X_{i,j} - X_{j,i})/2.

SOLO figuras (no llama a Julia). Lee kernels/<tag>/data/llg_elements_sites1-N.csv y
escribe en kernels/<tag>/figures/additional/llg_alpha_ty_i1.{jpg,...}

With signed sites (--sites=-10,10, the "=" is needed) the axis is j - i, because |i - j| mixes the two leads.

Uso:
    python plot_additional_figures.py
    python plot_additional_figures.py --tag gso0p1_jsd0p2_th10deg_Om0p005 --sites 10 --formats jpg,svg,pdf
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_kernel_elements as K                       # noqa: E402  (rcParams, FORMATS)
from plot_kernel_elements import P, _fmt_axes          # noqa: E402
from plot_llg_elements import driver_line, load, one_decimal, parse_sites, _save   # noqa: E402

TAG = 'gso0p1_jsd0p2_th10deg_Om0p005'


def parts(M, i, lo):
    """X^S_{i,j}, X^A_{i,j} para j = lo..hi."""
    row, col = M[i - lo, :], M[:, i - lo]
    return (row + col) / 2, (row - col) / 2


def main():
    ap = argparse.ArgumentParser(description='α^{S,A}_{i,j} y t^{y,A}_{i,j} frente a |i-j|, i = 1.')
    ap.add_argument('--tag', default=TAG, help='carpeta kernels/<tag>')
    ap.add_argument('--sites', default='10', help='N (sites 1..N) or =M1,M2 (signed sites, e.g. --sites=-10,10)')
    ap.add_argument('--formats', default='jpg', help='formatos de las figuras, p. ej. jpg,svg,pdf')
    args = ap.parse_args()

    K.FORMATS[:] = [f.strip() for f in args.formats.split(',') if f.strip()]
    (lo, hi, label), i = parse_sites(args.sites), 1
    fl = os.path.join(HERE, 'kernels', args.tag, 'data', f'llg_elements_{label}.csv')
    K.need(os.path.isfile(fl), fl, 'julia llg_elements.jl (ver run_cluster.sh)')
    X = load(fl, lo, hi)

    j = np.arange(lo, hi + 1)
    x = np.abs(i - j) if lo >= 1 else j - i
    aS, aA = parts(X['α'], i, lo)
    _, tA = parts(X['ty'], i, lo)

    fig, axes = plt.subplots(1, 3, figsize=(5.0 * 3, 4.0))
    for ax, y, c, lab in zip(axes, (aS, aA, tA), ('black', 'red', 'black'),
                             (r'$\alpha^{S}_{i,j}$', r'$\alpha^{A}_{i,j}$', r'$t^{y,A}_{i,j}$')):
        ax.plot(x, y, 'o-', color=c, ms=5, lw=1.3)
        ax.set_ylabel(lab)
    for ax in axes:
        ax.axhline(0.0, color='0.6', lw=0.8, zorder=1)
        ax.set_xlabel(r'$|i - j|$' if lo >= 1 else r'$j - i$')
        ax.set_xticks(x if lo >= 1 else [d for d in x if d % 3 == 0])
        driver_line(ax, lo, -i)
        ax.text(1.0, 1.015, rf'$i={i}$', transform=ax.transAxes, ha='right', va='bottom', fontsize=15)
        _fmt_axes(ax)
        P._sci_yaxis(ax)
        one_decimal(ax, lo)
    _save(fig, os.path.join(HERE, 'kernels', args.tag, 'figures', 'additional'), f'llg_alpha_ty_i{i}')


if __name__ == '__main__':
    main()
