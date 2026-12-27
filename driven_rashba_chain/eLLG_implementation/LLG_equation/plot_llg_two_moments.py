#!/usr/bin/env python3
"""
plot_llg_two_moments.py -- figuras de la LLG efectiva de dos momentos (llg_two_moments.jl)
comparada con TDNEGF. Se compara el ESTADO FINAL de cada simulacion (cada una al final de su
propia evolucion), no ventanas de tiempo iguales.

Figuras en ../y_precession/output/DFF/F<a>-<b>/<tag>/figures/ (o en --llgdir/figures), only jpg by default.
--axis z: runs of the z driver, z_precession instead of y_precession (same figures).
FDF (--sites=-1,1): folder FDF/Fm1-1, and the panels go from left to right, F, D, F:
    spins_t_cmp         1x3 (D, F1, F2): M^alpha_m(t) en el laboratorio, ultimos --last periodos
                        de cada simulacion. TDNEGF en circulos abiertos (--td-style dashed: linea
                        discontinua) y LLG-Floquet en linea continua (mismo color por componente). La ventana de la LLG se corre un
                        numero entero de periodos para que caiga sobre la de TDNEGF: la fase del
                        driver coincide y el panel del D sirve de control.
    psd_cmp_{log,lin}   1x3 (D, F1, F2): PSD de M^alpha_m en los ultimos --psd-periods periodos de
                        cada simulacion (TDNEGF: one circle on each peak, LLG continua). Misma definicion que
                        psd_setup.py: P(w) = |Σ w_n x_n e^{iwt_n}|^2/(Σ w_n)^2 con ventana de Hann,
                        A cos(w0 t) -> pico (A/2)^2; en la escala lineal la componente y va en un
                        eje derecho propio (verde); with --axis z it is the z component (red).
    spins_rot_llg       1x3 (D, F1, F2): Mbar^alpha_m(t) en el marco rotante, toda la evolucion guardada
                        en spins_rot_llg.csv (with --save-last N, the last N periods). No se compara con TDNEGF.

Uso (desde LLG_equation):
    python plot_llg_two_moments.py --tag gso0p1_jsd0p2_th10deg_Om0p005 --sites 3,6
    python plot_llg_two_moments.py --tag <tag> --sites 3,6 --last 3 --psd-periods 20 --tdnegf none
    python plot_llg_two_moments.py --tag <tag> --sites=-1,1          # FDF
    python plot_llg_two_moments.py --tag <tag> --sites=-1,1 --axis z # z driver
    python plot_llg_two_moments.py --llgdir ../y_precession/output/DFF/F3-6/<tag>_icpy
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
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'analytical_computations'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'TDNEGF_LLG_implementation'))
# importarlo fija los rcParams comunes a todas las figuras
import inbedding_leads_plot as P                                     # noqa: E402,F401
from inbedding_leads_plot import _fmt_axes, _sci_yaxis, _alpha_legend, SPIN_COLORS   # noqa: E402
from psd_setup import psd, _ylim, _unificar_y                         # noqa: E402

COMP = (('x', SPIN_COLORS['sx']), ('y', SPIN_COLORS['sy']), ('z', SPIN_COLORS['sz']))
TLAB = r'$\text{Time}\, (2\pi/\Omega)$'
WLAB = r'$\omega/\Omega$'
TDROOT = os.path.join(HERE, '..', '..', 'TDNEGF_LLG_implementation')
LS_TD = dict(ls='--', lw=1.3)          # TDNEGF con --td-style dashed
TD_STYLE = 'circles'                   # TDNEGF: circulos abiertos (defecto) o linea discontinua
N_MARK_T = 70                          # circulos por curva en spins_t_cmp
LS_LLG = dict(ls='-', lw=1.6)          # LLG-Floquet
YMIN_LOG = 1e-12                       # limite inferior de la PSD en escala log


def _save(fig, outdir, name, formats):
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    for ext in formats:
        path = os.path.join(outdir, f'{name}.{ext}')
        fig.savefig(path, bbox_inches='tight', dpi=300)
        print(f'  -> {path}')
    plt.close(fig)


def carpeta(a, b):
    """<layout>/<separation> as in common.jl: (1, 2) -> DFF/F1-2, (-1, 1) -> FDF/Fm1-1."""
    return os.path.join('FDF' if a < 0 else 'DFF', 'F' + '-'.join(str(x).replace('-', 'm') for x in (a, b)))


def leer_params(llgdir):
    txt = open(os.path.join(llgdir, 'params_llg.txt'), encoding='utf-8').read()
    num = lambda k: float(re.search(k + r'\s*=\s*([-+0-9.eE]+)', txt).group(1))
    td = re.search(r'tdnegf = (.*)', txt).group(1).strip()
    sit = re.search(r'F1 = (-?\d+), F2 = (-?\d+)', txt)
    tag = re.search(r'tag = (\S+)', txt).group(1)
    a, b = int(sit.group(1)), int(sit.group(2))
    eje = re.search(r'precession axis = (\w)', txt)       # the runs before December 27, 2026 do not write it: y driver
    eje = eje.group(1) if eje else 'y'
    if td != 'none' and not os.path.isdir(td):
        # la ruta guardada es la de la maquina donde se corrio (p. ej. el cluster): misma regla local
        rest = re.sub(r'^setup\d+_', '', tag)             # params_llg.txt viejos: tag = setup2_<tag>
        td = os.path.join(TDROOT, f'{eje}_precession', 'output', carpeta(a, b), rest + '_buf4_adyn0p0')
    return dict(Omega=num('Omega'), t_on=num('t_on'), tdnegf=td, a=a, b=b, eje=eje)


def titulos(p, td):
    """Columna m de TDNEGF de cada panel (D, F1, F2) y etiqueta del sitio relativa al driver:
    i = 0 (D), i = a y i = b (F) para la configuracion Fa-b. The order is that of the columns of
    spins_t_llg.csv: D, F1, F2 in DFF and F1, D, F2 in FDF."""
    fdf = p['a'] < 0
    ms = [1, 2, 3]
    if td != 'none' and os.path.isfile(os.path.join(td, 'geometry.csv')):
        geo = pd.read_csv(os.path.join(td, 'geometry.csv'))
        sD = int(geo.loc[geo.role == 'D', 'site'].iloc[0])
        mD = int(geo.loc[geo.role == 'D', 'm'].iloc[0])
        mF = [int(geo.loc[geo.site == sD + d, 'm'].iloc[0]) for d in (p['a'], p['b'])]
        ms = [mF[0], mD, mF[1]] if fdf else [mD] + mF
    sitios = [p['a'], 0, p['b']] if fdf else [0, p['a'], p['b']]
    return ms, [rf'$\text{{i}}={s}$' for s in sitios]


def _etiqueta(ax, texto):
    """Etiqueta pequena del sitio, justo encima del borde superior derecho del panel
    (fuera del area de datos, para no tapar ninguna curva)."""
    ax.text(1.0, 1.015, texto, transform=ax.transAxes, ha='right', va='bottom', fontsize=15)


def td_plot(ax, x, y, col, n_mark):
    """Curva de TDNEGF: circulos abiertos submuestreados (o linea discontinua)."""
    x = np.asarray(x); y = np.asarray(y)
    if TD_STYLE == 'circles':
        st = max(1, len(x) // n_mark)
        ax.plot(x[::st], y[::st], ls='none', marker='o', mfc='none', mec=col, ms=5, mew=1.0, zorder=3)
    else:
        ax.plot(x, y, color=col, zorder=3, **LS_TD)


def td_handle():
    if TD_STYLE == 'circles':
        return Line2D([], [], ls='none', marker='o', mfc='none', mec='k', ms=6, label='TDNEGF+LLG')
    return Line2D([], [], color='k', **LS_TD, label='TDNEGF+LLG')


def hueco_curvas(ys, lo, hi):
    """Center and height (fractions of the axis lo..hi) of the largest blank band between the curves:
    the space between the y component and the x, z components."""
    f = np.sort((np.concatenate([np.ravel(y) for y in ys]) - lo) / (hi - lo))
    d = np.diff(f)
    k = int(np.argmax(d))
    return 0.5 * (f[k] + f[k + 1]), d[k]


def leyenda_dos_filas(ax, con_td, xc=0.5, yc=None, alto=0.24, fs=14):
    """Legend of the TDNEGF+LLG vs eLLG figures, always in two rows:
           alpha = x, y, z
           TDNEGF+LLG  eLLG
    centered in the blank band between the curves of the panel (or at (xc, yc) if yc is given). If the
    band is too narrow, the axis is extended at the top and the legend goes there."""
    if yc is None:
        ys = [ln.get_ydata() for ln in ax.get_lines() if len(ln.get_ydata()) > 2]
        lo, hi = ax.get_ylim()
        yc, h = hueco_curvas(ys, lo, hi)
        if h < alto:
            top = hi + 0.45 * (hi - lo)
            ax.set_ylim(lo, top)
            yc = (0.5 * (hi + top) - lo) / (top - lo)
    lab = [r'$\alpha=$', r'x,', r'y,', r'z']
    colr = ['black', SPIN_COLORS['sx'], SPIN_COLORS['sy'], SPIN_COLORS['sz']]
    ax.add_artist(ax.legend([Line2D([], [], ls='none') for _ in lab], lab, loc='center',
                            bbox_to_anchor=(xc, yc + 0.06), ncol=len(lab), frameon=False, fontsize=20,
                            handlelength=0.0, handletextpad=0.0, columnspacing=0.45, labelcolor=colr))
    h = [Line2D([], [], color='k', **LS_LLG, label='eLLG')]
    if con_td:
        h.insert(0, td_handle())
    ax.legend(handles=h, loc='center', bbox_to_anchor=(xc, yc - 0.06), ncol=len(h), fontsize=fs,
              frameon=False, handlelength=1.4, columnspacing=0.9, handletextpad=0.4)


# ---------------------------------------------------------------- trayectorias
def fig_cmp(llgdir, p, td, D, last, formats):
    T = 2 * np.pi / p['Omega']
    L = pd.read_csv(os.path.join(llgdir, 'spins_t_llg.csv'))
    ms, tit = titulos(p, td)
    tL = L['t'].max()
    if D is not None:
        tD = D['t'].max()
        shift = np.floor((tL - tD) / T + 0.01) * T       # whole number of periods (same phase of the driver), rounded down: the window never goes past the end of the eLLG
        t_ini = tD - last * T                            # el eje de tiempo empieza en 0 en la ventana
        Dw = D[D['t'] >= t_ini]
        Lw = L[(L['t'] >= t_ini + shift) & (L['t'] <= tD + shift)]
        xL = (Lw['t'] - shift - t_ini) / T
        xD = (Dw['t'] - t_ini) / T
        nota = f'LLG: ultimos {last:g}T de su evolucion, corrida {round(shift / T)}T'
    else:
        t_ini = tL - last * T
        Lw = L[L['t'] >= t_ini]
        xL = (Lw['t'] - t_ini) / T
        nota = None
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
    for k, ax in enumerate(axes):
        for a, col in COMP:
            if D is not None:
                td_plot(ax, xD, Dw[f'M{ms[k]}_{a}'], col, N_MARK_T)
            ax.plot(xL, Lw[f'M{k + 1}_{a}'], color=col, zorder=4, **LS_LLG)
        ax.axhline(0.0, color='0.5', ls=':', lw=1.0, zorder=1)
        _etiqueta(ax, tit[k])
        ax.set_xlabel(TLAB); ax.set_xlim(0.0, xL.max())
        _fmt_axes(ax); _sci_yaxis(ax)
    axes[0].set_ylabel(r'$M^{\alpha}_{\text{i}}$')
    axD = axes[1 if p['a'] < 0 else 0]                   # legend in the panel of the driver
    leyenda_dos_filas(axD, D is not None)
    if nota:
        print('  ' + nota)
    _save(fig, os.path.join(llgdir, 'figures'), 'spins_t_cmp', formats)


def fig_rot(llgdir, p, td, formats):
    T = 2 * np.pi / p['Omega']
    R = pd.read_csv(os.path.join(llgdir, 'spins_rot_llg.csv'))
    _, tit = titulos(p, td)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
    for k, ax in enumerate(axes):
        for a, col in COMP:
            ax.plot((R['t'] - R['t'].min()) / T, R[f'M{k + 1}_{a}'], '-', color=col, lw=1.2, zorder=3)
        ax.axhline(0.0, color='0.5', ls=':', lw=1.0, zorder=1)
        _etiqueta(ax, tit[k])
        ax.set_xlabel(TLAB); ax.set_xlim(0.0, (R['t'].max() - R['t'].min()) / T)
        _fmt_axes(ax); _sci_yaxis(ax)
    axes[0].set_ylabel(r'$\bar{M}^{\alpha}_{\text{i}}$')
    _alpha_legend(axes[0])
    _save(fig, os.path.join(llgdir, 'figures'), 'spins_rot_llg', formats)


# ---------------------------------------------------------------- PSD
def _psd_final(df, cols, T, nper, Omega, wmax, pad):
    """PSD de las columnas en los ultimos nper periodos (numero entero) de df."""
    t_end = df['t'].max()
    d = df[df['t'] > t_end - nper * T].sort_values('t')
    t = d['t'].to_numpy()
    return {c: psd(t, d[c].to_numpy(), Omega, 'hann', pad, wmax) for c in cols}


def _picos(w, P, piso, ancho=0.2, dc=False):
    """Indices de los picos de P (maximo en ±ancho Omega y por encima de piso), para que los circulos
    de TDNEGF caigan justo en el maximo y no se salten el pico al submuestrear. With dc=True the
    maximum at omega = 0 (mean value) is also included."""
    h = max(1, int(round(ancho / (w[1] - w[0]))))
    out = []
    for i in range(0 if dc else 1, len(P) - 1):
        if P[i] > piso and P[i] == P[max(0, i - h):i + h + 1].max():
            out.append(i)
    return np.array(out, dtype=int)


def td_picos(ax, om, Pw, col, piso):
    """Spectrum of TDNEGF: one open circle exactly on each peak (or a dashed line)."""
    if TD_STYLE == 'circles':
        ip = _picos(om, Pw, piso, dc=True)
        ax.plot(om[ip], Pw[ip], ls='none', marker='o', mfc='none', mec=col, ms=5, mew=1.0, zorder=5, clip_on=False)
    else:
        ax.plot(om, Pw, color=col, zorder=3, **LS_TD)


def _panel(ax, curvas, escala, wmax, eje='y'):
    """curvas: (omega, P, color, estilo). En la escala lineal la componente y va al eje derecho
    (eje: the component along the precession axis of the driver, y or z)."""
    cy = SPIN_COLORS['s' + eje]
    izq = [c for c in curvas if not (escala == 'lin' and c[2] == cy)]
    der = [c for c in curvas if escala == 'lin' and c[2] == cy]
    # smallest peak with a circle: the lower limit of the axis (log) or 0.5 % of its maximum (linear)
    piso = lambda cs: YMIN_LOG if escala == 'log' else 5e-3 * max(Pw.max() for _, Pw, _, _ in cs)
    for om, Pw, col, st in izq:
        td_picos(ax, om, Pw, col, piso(izq)) if st == 'TD' else ax.plot(om, Pw, color=col, zorder=3, **st)
    for n in range(1, int(wmax) + 1):
        ax.axvline(n, color='0.5', ls=':', lw=1.2, zorder=1)
    _ylim(ax, max(Pw.max() for _, Pw, _, _ in izq), escala)
    if escala == 'log':
        ax.set_ylim(bottom=YMIN_LOG)
    ax.set_xlim(0.0, wmax)
    _fmt_axes(ax)
    if escala == 'lin':
        _sci_yaxis(ax)
    if not der:
        return None
    ax.tick_params(axis='y', right=False)
    ax2 = ax.twinx()
    for om, Pw, col, st in der:
        td_picos(ax2, om, Pw, col, piso(der)) if st == 'TD' else ax2.plot(om, Pw, color=col, zorder=3, **st)
    _ylim(ax2, max(Pw.max() for _, Pw, _, _ in der), escala)
    ax2.tick_params(axis='y', direction='in', right=True, left=False, size=5.0, width=1.0, colors=cy)
    ax2.spines['right'].set_color(cy)
    _sci_yaxis(ax2)
    ax2.yaxis.get_offset_text().set_color(cy)
    return ax2


def fig_psd(llgdir, p, td, D, nper, wmax, pad, formats):
    T = 2 * np.pi / p['Omega']
    L = pd.read_csv(os.path.join(llgdir, 'spins_t_llg.csv'))
    ms, tit = titulos(p, td)
    PL = _psd_final(L, [f'M{k}_{a}' for k in (1, 2, 3) for a, _ in COMP], T, nper, p['Omega'], wmax, pad)
    PD = None
    if D is not None:
        PD = _psd_final(D, [f'M{m}_{a}' for m in ms for a, _ in COMP], T, nper, p['Omega'], wmax, pad)
    for esc in ('log', 'lin'):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        ders = []
        for k, ax in enumerate(axes):
            cur = []
            for a, col in COMP:
                if PD is not None:
                    cur.append((*PD[f'M{ms[k]}_{a}'], col, 'TD'))
                cur.append((*PL[f'M{k + 1}_{a}'], col, LS_LLG))
            ders.append(_panel(ax, cur, esc, wmax, p['eje']))
            _etiqueta(ax, tit[k])
            ax.set_xlabel(WLAB)
        axes[0].set_ylabel(r'PSD $M^{\alpha}_{\text{i}}$')
        _unificar_y(list(axes), mostrar=0, lado='left')
        tw = [d for d in ders if d is not None]
        if len(tw) > 1:
            _unificar_y(tw, mostrar=len(tw) - 1, lado='right')
        if ders[-1] is not None:
            ders[-1].set_ylabel(rf'PSD $M^{{{p["eje"]}}}_{{\text{{i}}}}$', color=SPIN_COLORS['s' + p['eje']])
        if esc == 'log':                                     # room above the peaks for the legend
            for ax in axes:
                ax.set_ylim(top=ax.get_ylim()[1] * 1e3)
        leyenda_dos_filas(axes[0], PD is not None, xc=0.62, yc=0.87, fs=12)
        _save(fig, os.path.join(llgdir, 'figures'), f'psd_cmp_{esc}', formats)
    print(f'  PSD: ultimos {nper:g} periodos de cada simulacion (resolucion {1 / nper:.3f} Omega)')


def main():
    ap = argparse.ArgumentParser(description='Figuras de llg_two_moments.jl (estado final frente a TDNEGF, PSD, marco rotante).')
    ap.add_argument('--tag', default='')
    ap.add_argument('--sites', default='', help='a,b (sitios del analitico de F1 y F2)')
    ap.add_argument('--axis', choices=['y', 'z'], default='y', help='precession axis of the driver')
    ap.add_argument('--llgdir', default='', help='carpeta de la corrida (defecto ../<axis>_precession/output/<DFF|FDF>/<sep>/<tag>)')
    ap.add_argument('--tdnegf', default='', help='carpeta de TDNEGF o none (defecto: la de params_llg.txt)')
    ap.add_argument('--last', type=float, default=5.0, help='periodos finales en spins_t_cmp')
    ap.add_argument('--psd-periods', type=float, default=30.0, help='periodos finales para la PSD')
    ap.add_argument('--wmax', type=float, default=5.0, help='omega/Omega maximo de la PSD')
    ap.add_argument('--pad', type=int, default=8, help='relleno con ceros de la PSD (solo dibujo)')
    ap.add_argument('--formats', default='jpg')
    ap.add_argument('--td-style', choices=['circles', 'dashed'], default='circles',
                    help='TDNEGF en circulos abiertos (defecto) o en linea discontinua')
    args = ap.parse_args()
    global TD_STYLE
    TD_STYLE = args.td_style
    if args.llgdir:
        llgdir = args.llgdir
    else:
        if not (args.tag and args.sites):
            ap.error('usa --tag y --sites, o --llgdir')
        a, b = (int(s) for s in args.sites.split(','))
        llgdir = os.path.join(HERE, '..', f'{args.axis}_precession', 'output', carpeta(a, b), args.tag)
    p = leer_params(llgdir)
    td = args.tdnegf or p['tdnegf']
    if td != 'none' and not os.path.isdir(td):
        print(f'  aviso: no encuentro la corrida de TDNEGF {td}; solo se dibuja la LLG')
        td = 'none'
    D = pd.read_csv(os.path.join(td, 'spins_t.csv')) if td != 'none' else None
    formats = [f.strip() for f in args.formats.split(',') if f.strip()]
    print(llgdir)
    fig_cmp(llgdir, p, td, D, args.last, formats)
    fig_psd(llgdir, p, td, D, args.psd_periods, args.wmax, args.pad, formats)
    fig_rot(llgdir, p, td, formats)


if __name__ == '__main__':
    main()
