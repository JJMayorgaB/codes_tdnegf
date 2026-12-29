#!/usr/bin/env python3
"""
plot_aniso_cmp.py -- TDNEGF+LLG con anisotropia H_K = -K Σ (M^z)^2 frente a la eLLG, en el estado
estacionario.

    TDNEGF+LLG: TDNEGF_LLG_implementation/y_precession/<Kaxis>_anisotropy_output/DFF/F<a>-<b>/<param_tag>/K_<K>/
                (run_aniso.jl, K activa desde t = 0)
    eLLG:       ../y_precession/<Kaxis>_anisotropy_output/DFF/F<a>-<b>/<tag>/K_<K>/  (llg_two_moments.jl --K ... --tdnegf <esa corrida>,
                estado inicial = el de TDNEGF en t_on + t_rise)

Figura 2x2 (mismo estilo que M1_current_bond_1-2_cmp de plot_bond_current_llg.py), columna
izquierda en el tiempo y derecha en frecuencia:
    (a) M_a^alpha(t), (c) M_b^alpha(t): ultimos --last periodos de TDNEGF; la ventana de la eLLG es
        la misma corrida un numero entero de periodos (misma fase del driver)
    (b), (d) FFT power de M_a^alpha y M_b^alpha en el laboratorio, ultimos --psd-periods periodos de las
        dos simulaciones (misma definicion que psd_setup.py, ventana de Hann), escala log desde --ymin,
        ticks en 10^{-2n}
TDNEGF+LLG en circulos abiertos, eLLG en linea continua. K solo va en el nombre del archivo:
    ../y_precession/<Kaxis>_anisotropy_output/DFF/F<a>-<b>/<tag>/K_<K>/figures/M_psd_<a>-<b>_cmp_K_<K>.jpg

Without --K: the runs without anisotropy, y_precession/output/ in both implementations (run_steady.jl or
run_config.jl, and llg_two_moments.jl), figure ../y_precession/output/<layout>/<sep>/<tag>/figures/M_psd_<a>-<b>_cmp.jpg.
--axis z: runs of the z driver, z_precession instead of y_precession in all the paths.
FDF (--sites=-1,1): folder FDF/Fm1-1 and file M_psd_m1-1_cmp...  Only jpg by default (--formats jpg,svg,pdf).
--twin [local|exchange]: the eLLG is drawn as its twin attractor by symmetry (operacion_twin, gemelo); the file name
ends with _twin (local) or _twinex (exchange).

Uso (desde LLG_equation):
    python plot_aniso_cmp.py --tag gso0p1_jsd0p2_th10deg_Om0p005 --sites 1,2 --K 5e-3 [--Kaxis y]
    python plot_aniso_cmp.py --tag gso0p1_jsd0p2_th10deg_Om0p005 --sites=-1,1        # K = 0, FDF
    python plot_aniso_cmp.py --tag gso0p1_jsd0p2_th10deg_Om0p005 --sites=-1,1 --axis z   # z driver
"""

import argparse
import math
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plot_llg_two_moments import COMP, TLAB, WLAB, SPIN_COLORS, _fmt_axes, _sci_yaxis, psd, carpeta, hueco_curvas, _picos   # noqa: E402
from plot_bond_current_llg import FF                                             # noqa: E402

TD_ROOT = os.path.join(HERE, '..', '..', 'TDNEGF_LLG_implementation')
N_MARK_T = 30          # circulos por curva en los paneles de tiempo


def klabel(K):
    """Igual que klabel de llg_two_moments.jl: 5e-3 -> +5e-3, -0.01 -> -1e-2, 0 -> 0."""
    if K == 0:
        return '0'
    e = math.floor(math.log10(abs(K)) + 1e-9)
    m = abs(K) / 10 ** e
    ms = str(round(m)) if abs(m - round(m)) < 1e-9 else '%g' % m
    return ('+' if K > 0 else '-') + ms + 'e' + str(e)


def leer_llg(llgdir, tag, a, b, lab, kaxis, con_td=True, axis='y'):
    txt = open(os.path.join(llgdir, 'params_llg.txt'), encoding='utf-8').read()
    num = lambda k: float(re.search(r'(?<![\w])' + k + r'\s*=\s*([-+0-9.eE]+)', txt).group(1))
    td = re.search(r'tdnegf = (.*)', txt).group(1).strip()
    if con_td and lab is not None and 'anisotropy_output' not in td:
        raise SystemExit(f'{llgdir}: la eLLG partio de {td}, que no es la corrida de TDNEGF con anisotropia; '
                         'relanzala con run_llg_aniso.sh (TD_ANISO=1)')
    if not os.path.isdir(td):
        # ruta del cluster: la misma carpeta en esta maquina
        rel = os.path.join(carpeta(a, b), tag + '_buf4_adyn0p0')
        td = (os.path.join(TD_ROOT, f'{axis}_precession', 'output', rel) if lab is None else
              os.path.join(TD_ROOT, f'{axis}_precession', f'{kaxis}_anisotropy_output', rel, f'K_{lab}'))
    # the K = 0 runs before December 2026 do not write K
    K = 0.0 if lab is None and not re.search(r'(?<![\w])K\s*=', txt) else num('K')
    return dict(Omega=num('Omega'), K=K, gso=num('gammaSO'), tdnegf=os.path.normpath(td))


def leer_td_K(td):
    txt = open(os.path.join(td, 'params.txt'), encoding='utf-8').read()
    m = re.search(r'^K = ([-+0-9.eE]+)', txt, re.M)
    est = open(os.path.join(td, 'estado.txt'), encoding='utf-8').read().strip() \
        if os.path.isfile(os.path.join(td, 'estado.txt')) else 'sin estado.txt'
    return (float(m.group(1)) if m else None), est


def _circulos(ax, x, y, col, n_mark, extra=None):
    x = np.asarray(x); y = np.asarray(y)
    idx = np.arange(0, len(x), max(1, len(x) // n_mark))
    if extra is not None:
        idx = np.union1d(idx, extra)
    ax.plot(x[idx], y[idx], ls='none', marker='o', mfc='none', mec=col, ms=FF['ms'], mew=FF['mew'], zorder=3)


def _banda_libre(ys, lo, hi, alto=0.22, margen=0.04):
    """Centro (fraccion del eje) de la franja horizontal de altura `alto` con menos puntos de las curvas,
    y la fraccion de puntos que caen en ella."""
    f = (np.concatenate(ys) - lo) / (hi - lo)
    cand = np.linspace(margen + alto / 2, 1 - margen - alto / 2, 60)
    cnt = np.array([np.mean(np.abs(f - c) < alto / 2) for c in cand])
    k = int(np.argmin(cnt))
    return cand[k], cnt[k]


def operacion_twin(pedida, axis, kaxis, a, b, gso, K):
    """Symmetry used for --twin: 'local' or 'exchange' (see gemelo). It stops if the case does not have it.
    local: y driver, always; z driver, with anisotropy along y (the SOC is a pure gauge) or, with
    anisotropy along z, only if the SOC leaves the axis of the two F along z or x (sin 4mθ_SO = 0; without SOC, always).
    exchange: z driver in FDF, for both anisotropy axes."""
    th = math.asin(gso)
    local = axis == 'y' or kaxis == 'y' or K == 0.0 or all(abs(math.sin(4 * m * th)) < 1e-9 for m in (a, b))
    exchange = axis == 'z' and a == -b
    if pedida == 'auto':
        pedida = 'local' if local else 'exchange'
    if not (local if pedida == 'local' else exchange):
        raise SystemExit(f'--twin: ({axis},{kaxis}) with sites {a},{b} and gammaSO = {gso:g} does not have the '
                         f'{pedida} symmetry' + ('' if local or exchange else ': no twin attractor by symmetry'))
    return pedida


def gemelo(L, T, a, b, op, axis, gso):
    """Twin by symmetry of the trajectory L of the eLLG (laboratory), half a period later:
    local:     M_m(t) -> R_n(pi) M_m(t - T/2), n_m = local precession axis: y for the y driver and
               (sin 2mθ_SO, 0, cos 2mθ_SO) for the z driver
    exchange:  M_m(t) -> R_z(pi) M_{-m}(t - T/2)  (z driver, FDF)
    m = 0 is the driver, which does not change: R_n(pi) M_D(t - T/2) = M_D(t)."""
    sitios = (a, 0, b) if a < 0 else (0, a, b)             # columns M1, M2, M3, from left to right
    th = math.asin(gso)
    G = L.copy()
    for k, m in enumerate(sitios):
        q = 2 - k if op == 'exchange' else k
        v = L[[f'M{q + 1}_{c}' for c, _ in COMP]].to_numpy()
        n = np.array([0.0, 1.0, 0.0]) if axis == 'y' else \
            np.array([0.0, 0.0, 1.0]) if op == 'exchange' else np.array([math.sin(2 * m * th), 0.0, math.cos(2 * m * th)])
        G[[f'M{k + 1}_{c}' for c, _ in COMP]] = 2 * (v @ n)[:, None] * n - v        # R_n(pi) v
    G['t'] = L['t'] + 0.5 * T
    return G


def main():
    ap = argparse.ArgumentParser(description='TDNEGF+LLG con anisotropia frente a la eLLG: M_i(t) y su PSD.')
    ap.add_argument('--tag', default='gso0p1_jsd0p2_th10deg_Om0p005')
    ap.add_argument('--sites', default='1,2')
    ap.add_argument('--K', type=float, default=None, help='anisotropy K; without it, the runs of y_precession/output (K = 0)')
    ap.add_argument('--Kaxis', choices=['z', 'y'], default='z', help='anisotropy axis')
    ap.add_argument('--axis', choices=['y', 'z'], default='y', help='precession axis of the driver')
    ap.add_argument('--last', type=float, default=5.0, help='periodos de los paneles de tiempo')
    ap.add_argument('--psd-periods', type=float, default=30.0, help='periodos finales para la PSD')
    ap.add_argument('--wmax', type=float, default=5.0, help='omega/Omega maximo de la FFT power (armonicos 1..4 visibles)')
    ap.add_argument('--ymin', type=float, default=1e-9, help='limite inferior del eje de la FFT power')
    ap.add_argument('--pad', type=int, default=1,
                    help='relleno con ceros de la PSD (1: sin relleno; la ventana es un numero entero de periodos y los\n'
                         'armonicos caen en los bins, sin lobulos laterales que ensucien la escala log)')
    ap.add_argument('--keep-dc', action='store_true', help='no restar la media antes de la PSD')
    ap.add_argument('--twin', nargs='?', const='auto', choices=['auto', 'local', 'exchange'],
                    help='draw the twin of the eLLG, the equivalent attractor by symmetry, half a period later: local, '
                         'R_n(pi) M_m(t - T/2) (n: local precession axis; y driver: x -> -x, z -> -z), or exchange, '
                         'R_z(pi) M_{-m}(t - T/2) (only z driver in FDF). Without a value: local if the case has it, else exchange')
    ap.add_argument('--no-td', action='store_true',
                    help='solo la eLLG (prueba de la figura sin la corrida de TDNEGF con anisotropia)')
    ap.add_argument('--formats', default='jpg')
    args = ap.parse_args()
    formats = [f.strip() for f in args.formats.split(',') if f.strip()]
    a, b = (int(s) for s in args.sites.split(','))
    if args.K is None:                     # runs without anisotropy
        args.K, lab = 0.0, None
        llgdir = os.path.join(HERE, '..', f'{args.axis}_precession', 'output', carpeta(a, b), args.tag)
    else:
        lab = klabel(args.K)
        llgdir = os.path.join(HERE, '..', f'{args.axis}_precession', f'{args.Kaxis}_anisotropy_output', carpeta(a, b), args.tag, f'K_{lab}')
    mL = (1, 3) if a < 0 else (2, 3)       # columns of F1, F2 in spins_t_llg.csv (F, D, F in FDF)
    con_td = not args.no_td
    p = leer_llg(llgdir, args.tag, a, b, lab, args.Kaxis, con_td, args.axis)
    td = p['tdnegf']
    if not math.isclose(p['K'], args.K, rel_tol=1e-9):
        raise SystemExit(f'{llgdir}: K de la eLLG = {p["K"]}, se pidio {args.K}')
    Om = p['Omega']; T = 2 * np.pi / Om
    L = pd.read_csv(os.path.join(llgdir, 'spins_t_llg.csv')).sort_values('t')
    tL = L['t'].max()
    if args.twin:
        # se recorta al mismo t final para conservar la ventana
        args.twin = operacion_twin(args.twin, args.axis, args.Kaxis, a, b, p['gso'], args.K)
        L = gemelo(L, T, a, b, args.twin, args.axis, p['gso'])
        L = L[L['t'] <= tL + 1e-6]
        print('  --twin: eLLG drawn as ' + ('R_z(pi) M_{-m}(t - T/2)' if args.twin == 'exchange' else
                                            'R_y(pi) M(t - T/2)' if args.axis == 'y' else 'R_n(pi) M_m(t - T/2)'))
    if con_td:
        Ktd, estado = leer_td_K(td)
        if lab is None and Ktd is None:
            Ktd = 0.0                      # runs without anisotropy do not write K in params.txt
        if Ktd is None or not math.isclose(Ktd, args.K, rel_tol=1e-9):
            raise SystemExit(f'{td}: K de TDNEGF = {Ktd}, se pidio {args.K}')
        geo = pd.read_csv(os.path.join(td, 'geometry.csv'))
        sD = int(geo.loc[geo.role == 'D', 'site'].iloc[0])
        mF = [int(geo.loc[geo.site == sD + d, 'm'].iloc[0]) for d in (a, b)]     # columnas de F1, F2 en TDNEGF
        D = pd.read_csv(os.path.join(td, 'spins_t.csv')).sort_values('t')
        tD = D['t'].max()
        shift = np.floor((tL - tD) / T + 0.01) * T       # whole number of periods (same phase of the driver), rounded down: the window never goes past the end of the eLLG
    else:
        # sin TDNEGF: la ventana es el final de la eLLG
        print('  --no-td: solo la eLLG (figura de prueba)')
        D, mF, tD, shift, estado = None, None, tL, 0.0, '-'
    t_ini = tD - args.last * T
    t_psd = tD - args.psd_periods * T
    if t_psd + shift < L['t'].min() - 1e-6:
        raise SystemExit(f'spins_t_llg.csv no cubre los ultimos {args.psd_periods:g} periodos '
                         '(corre la eLLG con --save-last mayor)')
    if con_td:
        print(f'{os.path.relpath(llgdir, HERE)}: TDNEGF hasta el periodo {(tD - D["t"].min()) / T:.1f} '
              f'(estado: {estado}); eLLG corrida {round(shift / T)}T')

    Lw = L[(L['t'] >= t_ini + shift - 1e-6) & (L['t'] <= tD + shift + 1e-6)]
    xL = ((Lw['t'] - shift - t_ini) / T).to_numpy()
    ML = [Lw[[f'M{m}_{c}' for c, _ in COMP]].to_numpy() for m in mL]
    MD = [None, None]
    if con_td:
        Dw = D[D['t'] >= t_ini - 1e-6]
        xD = ((Dw['t'] - t_ini) / T).to_numpy()
        MD = [Dw[[f'M{m}_{c}' for c, _ in COMP]].to_numpy() for m in mF]
        for k, s in enumerate((a, b)):
            err = max(np.abs(np.interp(xD, xL, ML[k][:, c]) - MD[k][:, c]).max() for c in range(3))
            print(f'  M_{s}: max|eLLG - TDNEGF| en la ventana = {err:.2e}')

    # PSD en la misma ventana final de las dos
    Lp = L[(L['t'] > t_psd + shift + 1e-6) & (L['t'] <= tD + shift + 1e-6)]
    # sin la media (salvo --keep-dc): el pico en omega = 0 solo repite el valor medio, que ya se ve en
    # (a) y (b), y su fuga tapa las lineas de baja frecuencia
    sig = (lambda x: x) if args.keep_dc else (lambda x: x - x.mean())
    PD = [None, None]
    if con_td:
        Dp = D[D['t'] > t_psd + 1e-6]
        PD = [[psd(Dp['t'].to_numpy(), sig(Dp[f'M{m}_{c}'].to_numpy()), Om, 'hann', args.pad, args.wmax)
               for c, _ in COMP] for m in mF]
    PL = [[psd(Lp['t'].to_numpy(), sig(Lp[f'M{m}_{c}'].to_numpy()), Om, 'hann', args.pad, args.wmax)
           for c, _ in COMP] for m in mL]
    for k, s in enumerate((a, b)):
        for c, (nm, _) in enumerate(COMP):
            wl, Pl = PL[k][c]
            if con_td:
                wd, Pd = PD[k][c]
                vals = '   '.join(f'{n}Ω: {np.interp(n, wd, Pd):.2e} / {np.interp(n, wl, Pl):.2e}'
                                  for n in range(1, int(args.wmax)))
                print(f'  PSD M_{s}^{nm} (TDNEGF / eLLG)  {vals}')
            else:
                vals = '   '.join(f'{n}Ω: {np.interp(n, wl, Pl):.2e}' for n in range(1, int(args.wmax)))
                print(f'  PSD M_{s}^{nm} (eLLG)  {vals}')
    print(f'  PSD: ultimos {args.psd_periods:g} periodos (resolucion {1 / args.psd_periods:.3f} Ω)')

    # ---------------------------------------------------------------- figura
    ls = dict(ls='-', lw=FF['lw'])
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    (pa, pb), (pc, pd_) = axes
    for ax, Md, Ml in ((pa, MD[0], ML[0]), (pc, MD[1], ML[1])):
        for c, (_, col) in enumerate(COMP):
            if Md is not None:
                _circulos(ax, xD, Md[:, c], col, N_MARK_T)
            ax.plot(xL, Ml[:, c], color=col, zorder=4, **ls)
        ax.set_xlim(0.0, args.last); ax.set_xticks(np.arange(0, int(args.last) + 1))
        # rango de los datos (como en spins_t_cmp), con un margen del 10 %
        y = np.concatenate([m.ravel() for m in (Md, Ml) if m is not None])
        r = max(y.max() - y.min(), 1e-3)
        ax.set_ylim(y.min() - 0.1 * r, y.max() + 0.1 * r)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    pmax = max(P.max() for blk in (PD, PL) for comp in blk if comp is not None for _, P in comp)
    for ax, Pd, Pl in ((pb, PD[0], PL[0]), (pd_, PD[1], PL[1])):
        for c, (_, col) in enumerate(COMP):
            if Pd is not None:
                wd, P1 = Pd[c]
                # un circulo por pico (el espectro es de lineas: los bins vecinos solo repiten el pico)
                ip = _picos(wd, P1, args.ymin)
                ax.plot(wd[ip], P1[ip], ls='none', marker='o', mfc='none', mec=col, ms=FF['ms'], mew=FF['mew'], zorder=3)
            wl, P2 = Pl[c]
            ax.plot(wl, P2, color=col, zorder=4, **ls)
        for n in range(1, int(args.wmax) + 1):
            ax.axvline(n, color='0.5', ls=':', lw=1.2, zorder=1)
        ax.set_yscale('log')
        ax.set_ylim(args.ymin, pmax * 10)
        # ticks en 10^{-2n}: 10^0, 10^-2, 10^-4, ...
        ax.yaxis.set_major_locator(FixedLocator([10.0 ** (-2 * n) for n in range(0, 15)]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlim(0.0, args.wmax); ax.set_xticks(np.arange(0, int(args.wmax) + 1))

    pa.set_ylabel(rf'$\mathrm{{M}}_{{{a}}}^{{\alpha}}$', fontsize=FF['tick'])
    pc.set_ylabel(rf'$\mathrm{{M}}_{{{b}}}^{{\alpha}}$', fontsize=FF['tick'])
    for ax in (pb, pd_):
        ax.set_ylabel(r'$\mathrm{FFT\ Power\ (a.u.)}$', fontsize=FF['tick'])
    for ax, letra in zip((pa, pb, pc, pd_), ('(a)', '(b)', '(c)', '(d)')):
        ax.text(1.0, 1.015, letra, transform=ax.transAxes, ha='right', va='bottom', fontsize=FF['tick'])
        _fmt_axes(ax)
        ax.tick_params(axis='both', labelsize=FF['tick'], size=FF['tick_len'], width=FF['tick_w'], pad=2)
        ax.yaxis.labelpad = 1 if ax in (pa, pc) else 5          # las potencias de 10 son mas anchas
        for sp in ax.spines.values():
            sp.set_linewidth(FF['spine'])

    # leyendas en (a): centered in the blank band between the y curve and the x, z curves; if it is too
    # narrow, en la franja horizontal con menos puntos de las curvas; si no hay hueco, se abre espacio arriba
    lo, hi = pa.get_ylim()
    curvas_a = [m.ravel() for m in (MD[0], ML[0]) if m is not None]
    yc, hueco = hueco_curvas(curvas_a, lo, hi)
    ocup = 0.0
    if hueco < 0.24:
        yc, ocup = _banda_libre(curvas_a, lo, hi)
    if ocup > 0.02:
        top = hi + 0.6 * (hi - lo)
        # ticks solo en el rango de los datos (la franja de arriba es solo para las leyendas)
        pa.set_yticks([v for v in pa.get_yticks() if lo <= v <= hi])
        pa.set_ylim(lo, top)
        yc = (0.5 * (hi + top) - lo) / (top - lo)
    for ax in (pa, pc):
        _sci_yaxis(ax, fontsize=FF['tick'])
        ax.yaxis.OFFSETTEXTPAD = 7
    colr = ['black', SPIN_COLORS['sx'], SPIN_COLORS['sy'], SPIN_COLORS['sz']]
    labs = [r'$\alpha=$', r'x,', r'y,', r'z']
    pa.add_artist(pa.legend([Line2D([], [], ls='none') for _ in labs], labs, loc='center',
                            bbox_to_anchor=(0.5, yc + 0.06), ncol=len(labs), frameon=False, fontsize=FF['alpha'],
                            handlelength=0.0, handletextpad=0.0, columnspacing=0.45, labelcolor=colr))
    hm = [Line2D([], [], color='k', **ls, label='eLLG')]
    if con_td:
        hm.insert(0, Line2D([], [], ls='none', marker='o', mfc='none', mec='k', ms=FF['ms'], mew=FF['mew'],
                            label='TDNEGF+LLG'))
    pa.legend(handles=hm,
              loc='center', bbox_to_anchor=(0.5, yc - 0.06), ncol=2, fontsize=FF['legend'] - 1, frameon=False,
              handlelength=0.8, columnspacing=0.3, handletextpad=0.25, borderaxespad=0.0)

    # una etiqueta de x por columna, solo abajo: tiempo (a, c) y frecuencia (b, d)
    pc.set_xlabel(TLAB, fontsize=FF['tick'])
    pd_.set_xlabel(WLAB, fontsize=FF['tick'])
    fig.tight_layout(h_pad=0.0, w_pad=0.15)
    # una sola etiqueta "FFT Power (a.u.)", centrada entre (b) y (d)
    fig.canvas.draw()
    qb, qd = pb.get_position(), pd_.get_position()
    bb = pb.yaxis.label.get_window_extent()
    # el ancla de la ylabel (va='bottom', girada 90°) es su borde derecho
    x_ax = pb.transAxes.inverted().transform((bb.x1, 0.0))[0]
    pd_.set_ylabel('')
    pb.yaxis.set_label_coords(x_ax, (0.5 * (qd.y0 + qb.y1) - qb.y0) / qb.height)

    outdir = os.path.join(llgdir, 'figures')
    os.makedirs(outdir, exist_ok=True)
    for ext in formats:
        path = os.path.join(outdir, f'M_psd_{os.path.basename(carpeta(a, b))[1:]}_cmp' + (f'_K_{lab}' if lab is not None else '') + {None: '', 'local': '_twin', 'exchange': '_twinex'}[args.twin] + f'.{ext}')
        fig.savefig(path, bbox_inches='tight', dpi=300)
        print(f'  -> {path}')
    plt.close(fig)


if __name__ == '__main__':
    main()
