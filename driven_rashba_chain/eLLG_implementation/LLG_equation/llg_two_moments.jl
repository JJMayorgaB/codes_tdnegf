#!/usr/bin/env julia
#=
llg_two_moments.jl -- LLG efectiva (Floquet, marco rotante) de dos momentos libres
F1, F2 en los sitios a < b del lead derecho, con el driver D en el sitio 0:

    ∂_t M̄_i = +J_sd M̄_i × [ s̄_i + (Ω/J_sd) ŷ + Σ_{j=1,2} ( 𝒜̄_ij M̄_j + 𝒟̄_ij D_t M̄_j ) ],
    D_t M̄_j = ∂_t M̄_j + Ω ŷ × M̄_j,
    𝒜̄_ij v = J_ij v + Γ_ij v + v × t_ij,    𝒟̄_ij v = α_ij v + Λ_ij v + v × r_ij,

y la trayectoria fisica M_i(t) = R_y(Ω (t - t_on)) M̄_i(t)  (t_on: fase cero del driver,
la de common.jl). El driver en el marco rotante es fijo, M̄_D = (0, cos θ, sin θ).

Precession axis (--axis, default y). For the z driver the same equation holds, with the
same 𝒜̄, 𝒟̄, s̄ of the y driver, in a frame that depends on the site m (signed; m = 0 is D):
    M_m(t) = O_m R_y(Ω (t - t_on)) M̄_m(t),   φ = 2 m θ_SO,
    O_m = [sin φ cos φ, sin φ, cos²φ;  cos φ, 0, -sin φ;  -sin²φ, cos φ, -sin φ cos φ].
Only the initial state (O_m^T M_m), the anisotropy axis (O_m^T û), the output and the comparison
with TDNEGF use O_m.

Signo: el de TDNEGF (Sunny) y el de Heisenberg para Ĥ_sd = -J_sd σ̂·M, es decir
∂_t M = +J_sd M × ⟨σ̂⟩ en el laboratorio; al pasar al marco rotante el termino
cinematico da +(Ω/J_sd) ŷ dentro del corchete.

Como ∂_t M̄ aparece a los dos lados (D_t), en cada evaluacion se resuelve el sistema
lineal 6x6
    ∂_t M̄_i - J_sd M̄_i × Σ_j 𝒟̄_ij ∂_t M̄_j = J_sd M̄_i × B_i,
    B_i = s̄_i + (Ω/J_sd) ŷ + Σ_j ( 𝒜̄_ij M̄_j + Ω 𝒟̄_ij (ŷ × M̄_j) ) + (2K/J_sd)(ē(t)·M̄_i) ē(t).

Anisotropia uniaxial en z de los F (opcional, --K), H_K = -K Σ_{j∈F} (M_j^z)^2 en el laboratorio
(K > 0: eje facil z; K < 0: plano facil xy). Campo efectivo 2K M_j^z ẑ; en el marco rotante
(M_j = R_y(Ωt) M̄_j, t = t_lab - t_on) es 2K (ē·M̄_j) ē con ē(t) = R_y(-Ωt) ẑ = (-sin Ωt, 0, cos Ωt):
la LLG deja de ser autonoma. Como ẑ ⊥ ŷ (eje del Rashba), con K ≠ 0 el SOC deja de ser gauge.
With --Kaxis y the axis is ŷ: H_K = -K Σ (M_j^y)^2 and ē(t) = R_y(-Ωt) ŷ = ŷ.
With the z driver the axis depends on the site, ē_m(t) = R_y(-Ωt) O_m^T û (φ = 2 m θ_SO):
    û = ẑ:  ē_m = (sin φ sin(Ωt - φ), cos φ, -sin φ cos(Ωt - φ)),
    û = ŷ:  ē_m = (cos(Ωt - φ), 0, sin(Ωt - φ));  here the SOC is still a pure gauge, because the
            rotation R_y(φ) that removes it from the kernel also removes φ from ē_m.
La anisotropia es clasica: no cambia el kernel (𝒜̄, 𝒟̄, s̄).

Layouts, from the signs of --sites a,b (signed distances to the driver, a < b):
    1 ≤ a < b   DFF, both F in the right lead (folder DFF/F1-2); kernel files *_sites1-10.csv
    a < 0 < b   FDF, one F in each lead (folder FDF/Fm1-1);      kernel files *_sites-10-10.csv
The equation is the same; index 1 is always a and index 2 is b. The moments of the output CSV go
from left to right, as in TDNEGF: D, F, F in DFF and F, D, F in FDF.

Duracion: por defecto 100 periodos desde t0 (--periods N o --tfinal T), independiente
de la duracion de TDNEGF. Convergencia al atractor (punto fijo o ciclo limite): al final
se comparan ventanas consecutivas de --diag-window periodos (defecto 4): promedio de M̄_i
y amplitud RMS de su oscilacion alrededor del promedio. Si dejan de cambiar, llego.
Steady-state test (--steady): mean, minimum and maximum of each component of M̄_i in the last
100 periods and in the 100 periods that end 2000 periods before. If none of them changes by
--steady-tol (1e-4) or more, the run stops (state = steady); if not, it continues 1000 periods and
the test is repeated, up to --max-periods (state = tope). --periods is then the minimum length.
Integrador: RK4 de paso fijo; |M̄_i| se renormaliza tras cada paso (la deriva antes
de renormalizar se guarda como diagnostico del paso).

Entradas (sitios a, b del analitico; el indice 1 de la LLG es a y el 2 es b):
    ../kernels/<tag>/data/llg_elements_sites1-10.csv   J, Γ, t, α, Λ, r de (a,a) (a,b) (b,a) (b,b)
    ../kernels/<tag>/data/sbar_sites1-10.csv           s̄_a, s̄_b (y J_sd, Ω, θ del encabezado)
    TDNEGF (opcional): ../../TDNEGF_LLG_implementation/y_precession/output/DFF/F<a>-<b>/<tag>_buf4_adyn0p0
        params.txt  -> t_on, t_rise, Δt_out (y control de J_sd, Ω, θ, γ_SO)
        spins_t.csv -> condicion inicial en t0 = primera muestra con t ≥ t_on + t_rise

With --axis z, z_precession instead of y_precession in all the paths; the kernels are the same.

Salidas en ../y_precession/output/DFF/F<a>-<b>/<tag>[_ic<etiqueta>]/; con --K ≠ 0 o --aniso-out en
../y_precession/<Kaxis>_anisotropy_output/DFF/F<a>-<b>/<tag>/K_<±me±n>[_ic<etiqueta>]/ (p. ej. K_-1e-3, K_+5e-2, K_0):
    spins_t_llg.csv    t, M1_x..M3_z: M1 = D (analitico), M2 = F1, M3 = F2 en el laboratorio
                       (mismo formato que spins_t.csv de TDNEGF); in FDF, M1 = F1, M2 = D, M3 = F2
    spins_rot_llg.csv  lo mismo en el marco rotante (M̄)
    params_llg.txt     todo lo usado: parametros, elementos, s̄, condicion inicial, diagnosticos;
                       with TDNEGF, max|ΔM| at equal times in the last 5 common periods; with a = -b,
                       residual of the mirror relation M_{-m} = R_y(-4 m θ_SO) M_m (exact for K = 0
                       and a mirror-symmetric initial state). With --axis z: the same relation for M̄,
                       only in the last --diag-window periods, because the initial state of the z runs
                       (all the moments along ẑ) does not have this symmetry when there is SOC
In FDF the folders are FDF/Fm1-1 instead of DFF/F<a>-<b>.

Uso:
    julia llg_two_moments.jl --tag gso0p1_jsd0p2_th10deg_Om0p005 --sites 3,6
        [--axis y|z]                         # precession axis of the driver (default y)
        [--tdnegf RUTA|none]                 # por defecto se deduce del tag y los sitios
        [--ic tdnegf|+y|-y|"x,y,z;x,y,z"]    # condicion inicial (defecto: tdnegf, o +y sin TDNEGF)
        [--t0 T] [--ton T]                   # sin TDNEGF: t0 = 0, t_on = 0
        [--periods 100 | --tfinal T]         # duracion desde t0 (defecto 100 periodos)
        [--steady] [--max-periods 20000] [--steady-tol 1e-4]   # steady-state test, e.g. --periods 5000 --steady
        [--dt 1.0] [--dtout 2.0] [--diag-window 4] [--outdir RUTA] [--overwrite]
        [--K 0.0]                            # anisotropia -K Σ (M^z)^2 de los F; con K ≠ 0 (o con --aniso-out)
                                             # la salida va a ../y_precession/<Kaxis>_anisotropy_output/DFF/F<a>-<b>/<tag>/K_<±me±n>/
                                             # (p. ej. K_-1e-3, K_+5e-2, K_0)
        [--Kaxis z|y]                        # anisotropy axis (default z)
        [--save-last N]                      # escribe solo los ultimos N periodos en los CSV
        [--cutoff-coef] [--cutoff-value 1e-4]  # o CUTOFF_COEF=true: anula los coeficientes de
                                             # intercambio, damping y s̄ con |valor| < cutoff
                                             # (pares por partes S y A); la salida va a la misma carpeta
    Para todos los conjuntos y configuraciones DFF: bash run_llg_all.sh
    FDF: --sites -1,1; all the sets and FDF configurations: LAYOUT=FDF bash run_llg_all.sh
    z driver: --axis z; all the sets: AXIS=z LAYOUT=FDF bash run_llg_all.sh
    --ic +y, -y and "x,y,z;x,y,z" are given in the rotating frame, for both axes
=#

using LinearAlgebra
using Printf
using DelimitedFiles

const HERE   = @__DIR__
const ANA    = joinpath(HERE, "..", "kernels")
outroot(axis) = joinpath(HERE, "..", axis * "_precession")    # resultados de la eLLG, misma estructura que TDNEGF
tdroot(axis)  = joinpath(HERE, "..", "..", "TDNEGF_LLG_implementation", axis * "_precession", "output")
const YHAT   = [0.0, 1.0, 0.0]

const NAMES_A = ("J", "Γxx", "Γyy", "Γzz", "Γxz", "Γxy", "Γyz", "tx", "ty", "tz")
const NAMES_D = ("α", "Λxx", "Λyy", "Λzz", "Λxz", "Λxy", "Λyz", "rx", "ry", "rz")

# ---------------------------------------------------------------- lectura
"Encabezado '# clave=valor ...' de un CSV."
function read_meta(path::AbstractString)
    head = first(eachline(path))
    startswith(head, "#") || error("$path: sin encabezado de parametros")
    return Dict(String(a) => String(b) for (a, b) in
                (split(kv, '=') for kv in split(lstrip(head, '#')) if occursin('=', kv)))
end

"Dict (i, j, elemento) => valor de llg_elements_sites1-10.csv."
function read_elements(path::AbstractString)
    d = Dict{Tuple{Int,Int,String},Float64}()
    for (k, line) in enumerate(eachline(path))
        k == 1 && continue                                   # i,j,tipo,elemento,valor,escala
        f = split(strip(line), ',')
        length(f) ≥ 5 || continue
        d[(parse(Int, f[1]), parse(Int, f[2]), String(f[4]))] = parse(Float64, f[5])
    end
    return d
end

"Matriz 3x3 de X v = c v + Γ v + v × t (mismo orden que tensor() de llg_elements.jl)."
function tensor3(el, i::Int, j::Int, names)
    g(n) = haskey(el, (i, j, n)) ? el[(i, j, n)] : error("falta el elemento $n del par ($i,$j)")
    c, xx, yy, zz, xz, xy, yz, tx, ty, tz = map(g, names)
    return [c+xx  xy+tz  xz-ty;
            xy-tz c+yy   yz+tx;
            xz+ty yz-tx  c+zz]
end

"""
Cutoff de coeficientes (CUTOFF_COEF): anula en el Dict de elementos todos los coeficientes
con |valor| < cut de los sitios (a, b), los mismos que entran en la LLG:
  on-site (a,a) y (b,b): cada elemento por separado;
  par (a,b)/(b,a): partes simetrica S = (X_ab + X_ba)/2 y antisimetrica A = (X_ab - X_ba)/2
  por separado, y se reconstruye X_ab = S + A, X_ba = S - A.
Devuelve la lista de los coeficientes anulados (nombre y valor).
"""
function cutoff_elements!(el, a::Int, b::Int, cut::Real)
    quitados = Tuple{String,Float64}[]
    for n in (NAMES_A..., NAMES_D...)
        for i in (a, b)
            v = el[(i, i, n)]
            if abs(v) < cut
                el[(i, i, n)] = 0.0
                push!(quitados, ("$(n)_$(i)$(i)", v))
            end
        end
        S = (el[(a, b, n)] + el[(b, a, n)]) / 2
        A = (el[(a, b, n)] - el[(b, a, n)]) / 2
        abs(S) < cut && (push!(quitados, ("$(n)^S_$(a)$(b)", S)); S = 0.0)
        abs(A) < cut && (push!(quitados, ("$(n)^A_$(a)$(b)", A)); A = 0.0)
        el[(a, b, n)] = S + A
        el[(b, a, n)] = S - A
    end
    return quitados
end

"s̄_m de sbar_sites1-N.csv (columnas m, sx, sy, sz, n)."
function read_sbar(path::AbstractString, m::Int)
    for (k, line) in enumerate(eachline(path))
        (k == 1 || startswith(line, "#") || startswith(line, "m,")) && continue
        f = split(strip(line), ',')
        parse(Int, f[1]) == m && return [parse(Float64, f[2]), parse(Float64, f[3]), parse(Float64, f[4])]
    end
    error("$path: no esta el sitio $m")
end

"Pares 'clave = numero' de params.txt de TDNEGF."
function read_tdnegf_params(path::AbstractString, axis::AbstractString)
    txt = read(path, String)
    d = Dict{String,Float64}()
    for m in eachmatch(r"(\S+)\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", txt)
        d[lstrip(m.captures[1], '(')] = parse(Float64, m.captures[2])
    end
    ax = match(r"eje de precesion\s*=\s*(\w)", txt)
    axt = ax === nothing ? "y" : ax.captures[1]
    axt == axis || error("$path: precession axis $axt in TDNEGF and $axis in the eLLG (--axis)")
    get(d, "PREC_SIGN", 1.0) == 1.0 || error("$path: PREC_SIGN distinto de 1 no soportado")
    return d
end

# ---------------------------------------------------------------- geometria
Ry(φ) = [cos(φ) 0.0 sin(φ); 0.0 1.0 0.0; -sin(φ) 0.0 cos(φ)]
cx(v) = [0.0 -v[3] v[2]; v[3] 0.0 -v[1]; -v[2] v[1] 0.0]       # cx(v) w = v × w
"O_m of the z driver, M_m = O_m R_y(Ωt) M̄_m, with φ = 2 m θ_SO (signed m)."
function Omat(m::Int, θso::Float64)
    sφ, cφ = sincos(2m * θso)
    return [sφ*cφ sφ cφ^2; cφ 0.0 -sφ; -sφ^2 cφ -sφ*cφ]
end

# ---------------------------------------------------------------- modelo
struct Model
    Jsd::Float64; Ω::Float64; θ::Float64
    A::Matrix{Matrix{Float64}}          # A[i,j] = 𝒜̄_ij (3x3)
    D::Matrix{Matrix{Float64}}          # D[i,j] = 𝒟̄_ij (3x3)
    s::Vector{Vector{Float64}}          # s̄_i
    K::Float64                          # anisotropia -K Σ (M^z)^2 (laboratorio)
    u::Vector{Vector{Float64}}          # anisotropy axis of each F: û (y driver), O_m^T û (z driver)
    t_on::Float64                       # fase cero del driver: t de Floquet = t - t_on
end

"∂_t M̄ (vector de 6: M̄_1, M̄_2) en el tiempo t (laboratorio) resolviendo el sistema lineal 6x6."
function rhs(m::Model, M::Vector{Float64}, t::Float64)
    Mv = (M[1:3], M[4:6])
    L = Matrix{Float64}(I, 6, 6)
    r = zeros(6)
    φ = m.Ω * (t - m.t_on)
    for i in 1:2
        Bi = m.s[i] + (m.Ω / m.Jsd) * YHAT
        if m.K != 0.0
            ē = Ry(-φ) * m.u[i]                                    # anisotropy axis in the rotating frame
            Bi += (2m.K / m.Jsd) * dot(ē, Mv[i]) * ē               # anisotropia -K (û·M)^2
        end
        for j in 1:2
            Bi += m.A[i, j] * Mv[j] + m.Ω * (m.D[i, j] * cross(YHAT, Mv[j]))
            L[3i-2:3i, 3j-2:3j] .-= m.Jsd .* (cx(Mv[i]) * m.D[i, j])
        end
        r[3i-2:3i] = m.Jsd * cross(Mv[i], Bi)
    end
    return L \ r
end

function rk4_step(m::Model, M::Vector{Float64}, t::Float64, h::Float64)
    k1 = rhs(m, M, t)
    k2 = rhs(m, M .+ (h / 2) .* k1, t + h / 2)
    k3 = rhs(m, M .+ (h / 2) .* k2, t + h / 2)
    k4 = rhs(m, M .+ h .* k3, t + h)
    return M .+ (h / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
end

# ---------------------------------------------------------------- steady-state test
const STEADY_BLOCK = 100       # periods of each block
const STEADY_GAP   = 2000      # periods between the two blocks
const STEADY_STEP  = 1000      # periods added when the test is not passed

"Largest change of the mean, minimum and maximum of each column 2:7 of traj between the block that ends at row k and the one STEADY_GAP periods before."
function steady_change(traj::Matrix{Float64}, k::Int, T::Float64, dtout::Float64)
    nb = round(Int, STEADY_BLOCK * T / dtout); ng = round(Int, STEADY_GAP * T / dtout)
    d = 0.0
    for c in 2:7
        B = @view traj[k-nb+1:k, c]; A = @view traj[k-ng-nb+1:k-ng, c]
        d = max(d, abs(sum(B) - sum(A)) / nb, abs(minimum(B) - minimum(A)), abs(maximum(B) - maximum(A)))
    end
    return d
end

# ---------------------------------------------------------------- CLI
function parse_vec(s::AbstractString)
    v = parse.(Float64, split(strip(s), ','))
    length(v) == 3 || error("vector mal formado: '$s'")
    return v ./ norm(v)
end

"Folder of the two F, as in common.jl: (1, 2) -> F1-2, (-1, 1) -> Fm1-1."
seplabel(a::Int, b::Int) = "F" * join((replace(string(x), "-" => "m") for x in (a, b)), "-")

"Etiqueta de K para la carpeta: 1e-3 -> +1e-3, -0.05 -> -5e-2."
function klabel(K::Float64)
    K == 0.0 && return "0"
    e = floor(Int, log10(abs(K)) + 1e-9)
    m = abs(K) / 10.0^e
    ms = isapprox(m, round(m); atol = 1e-9) ? string(round(Int, m)) : @sprintf("%g", m)
    return (K > 0 ? "+" : "-") * ms * "e" * string(e)
end

function ic_label(ic::AbstractString)
    ic == "tdnegf" && return ""
    ic == "+y" && return "_icpy"
    ic == "-y" && return "_icmy"
    return "_iccustom"
end

function main(args = ARGS)
    opt = Dict("--tag" => "", "--sites" => "", "--tdnegf" => "", "--ic" => "", "--t0" => "",
               "--tfinal" => "", "--periods" => "100", "--ton" => "", "--dt" => "1.0", "--dtout" => "2.0",
               "--diag-window" => "4", "--outdir" => "", "--cutoff-value" => "1e-4", "--K" => "0.0", "--Kaxis" => "z",
               "--save-last" => "", "--axis" => "y", "--max-periods" => "20000", "--steady-tol" => "1e-4")
    overwrite = false
    steady = false
    aniso_out = false
    cutoff_coef = lowercase(get(ENV, "CUTOFF_COEF", "false")) in ("true", "1", "yes")
    i = 1
    while i ≤ length(args)
        a = args[i]
        if a == "--overwrite"
            overwrite = true; i += 1
        elseif a == "--cutoff-coef"
            cutoff_coef = true; i += 1
        elseif a == "--aniso-out"
            aniso_out = true; i += 1
        elseif a == "--steady"
            steady = true; i += 1
        elseif haskey(opt, a) && i < length(args)
            opt[a] = args[i+1]; i += 2
        else
            error("argumento no reconocido: $a")
        end
    end
    if steady
        isempty(opt["--tfinal"]) || error("--steady: use --periods (minimum) and --max-periods, not --tfinal")
        STEADY_BLOCK + STEADY_GAP < parse(Float64, opt["--periods"]) ≤ parse(Float64, opt["--max-periods"]) ||
            error("--steady: --periods must be larger than $(STEADY_BLOCK + STEADY_GAP) and not larger than --max-periods")
    end
    tag = opt["--tag"]; isempty(tag) && error("falta --tag")
    isempty(opt["--sites"]) && error("falta --sites a,b")
    a, b = parse.(Int, split(opt["--sites"], ','))
    (1 ≤ a < b || a < 0 < b) || error("--sites: use 1 ≤ a < b (DFF) or a < 0 < b (FDF)")
    layout = a ≥ 1 ? "DFF" : "FDF"
    sep = seplabel(a, b)
    axis = opt["--axis"]
    axis in ("y", "z") || error("--axis: use y or z")
    slab = layout == "DFF" ? "sites1-10" : "sites-10-10"        # label of the kernel files

    # ---- analitico
    ddir = joinpath(ANA, tag, "data")
    fel = joinpath(ddir, "llg_elements_$slab.csv")
    fsb = joinpath(ddir, "sbar_$slab.csv")
    isfile(fel) || error("no encuentro $fel")
    isfile(fsb) || error("no encuentro $fsb (corre antes kernel_elements.jl --sbar / run_sbar.sh)")
    # los llg_elements no tienen encabezado: el signo del kernel se lee de su origen (kernel_chi0)
    fk0 = joinpath(ddir, "kernel_chi0_$slab.csv")
    get(read_meta(fk0), "chi_sign", "0") == "1" ||
        error("$fk0 no tiene chi_sign=1: kernel con el signo viejo (-i J_sd). " *
              "Corrige antes con  python fix_kernel_sign.py --tag $tag  (desde eLLG_implementation)")
    meta = read_meta(fsb)
    Jsd = parse(Float64, meta["J_sd"]); Ω = parse(Float64, meta["Omega"]); θ = parse(Float64, meta["theta"])
    γso = parse(Float64, meta["gammaSO"])
    el = read_elements(fel)
    s = [read_sbar(fsb, a), read_sbar(fsb, b)]
    cutv = parse(Float64, opt["--cutoff-value"])
    quitados = Tuple{String,Float64}[]
    if cutoff_coef
        quitados = cutoff_elements!(el, a, b, cutv)
        for (p, m) in ((1, a), (2, b)), c in 1:3
            if abs(s[p][c]) < cutv
                push!(quitados, ("sbar$("xyz"[c])_$(m)", s[p][c])); s[p][c] = 0.0
            end
        end
        @printf("CUTOFF_COEF: se anulan %d coeficientes con |valor| < %.1e\n", length(quitados), cutv)
    end
    sites = (a, b)
    A = [tensor3(el, sites[p], sites[q], NAMES_A) for p in 1:2, q in 1:2]
    D = [tensor3(el, sites[p], sites[q], NAMES_D) for p in 1:2, q in 1:2]
    K = parse(Float64, opt["--K"])
    Kaxis = opt["--Kaxis"]
    Kaxis in ("z", "y") || error("--Kaxis: use z or y")
    u = Kaxis == "y" ? YHAT : [0.0, 0.0, 1.0]
    # R_y(Ωt) M̄ -> laboratory: O_m for the z driver, nothing for the y driver
    O(m) = Omat(m, atan(γso, parse(Float64, meta["gamma"])))
    tolab(m, R) = axis == "z" ? O(m) * R : R
    uF = [axis == "z" ? O(m)' * u : u for m in sites]          # anisotropy axis of each F without R_y(-Ωt)
    T = 2π / Ω

    # ---- TDNEGF
    tdir = opt["--tdnegf"]
    if isempty(tdir)
        tdir = joinpath(tdroot(axis), layout, sep, tag * "_buf4_adyn0p0")
        isdir(tdir) || (tdir = "none")
    end
    has_td = tdir != "none"
    ic = isempty(opt["--ic"]) ? (has_td ? "tdnegf" : "+y") : opt["--ic"]
    (ic == "tdnegf" && !has_td) && error("--ic tdnegf necesita la corrida de TDNEGF (--tdnegf RUTA)")

    dtout = parse(Float64, opt["--dtout"])
    if has_td
        tp = read_tdnegf_params(joinpath(tdir, "params.txt"), axis)
        for (k, v, w) in (("j_sd", tp["j_sd"], Jsd), ("Ω", tp["Ω"], Ω), ("θ_max", deg2rad(tp["θ_max"]), θ), ("γso", tp["γso"], γso))
            abs(v - w) ≤ 1e-9 * max(1.0, abs(w)) || error("parametro $k distinto en TDNEGF ($v) y en el analitico ($w)")
        end
        # corridas de TDNEGF con anisotropia (run_aniso.jl): su K tiene que ser el de la eLLG
        # (las de output/ no tienen K: son las de K = 0 que se usan como estado inicial del barrido)
        haskey(tp, "K") && (abs(tp["K"] - K) ≤ 1e-12 * max(1.0, abs(K)) ||
                            error("K distinto en TDNEGF ($(tp["K"])) y en la eLLG ($K)"))
        # same anisotropy axis in both simulations (the axis is written in params.txt as (M^z)^2 or (M^y)^2)
        axm = match(r"H_K = -K Σ \(M\^(\w)\)\^2", read(joinpath(tdir, "params.txt"), String))
        (axm === nothing || axm.captures[1] == Kaxis) ||
            error("anisotropy axis differs: $(axm.captures[1]) in TDNEGF and $Kaxis in the eLLG")
        t_on = tp["t_relax"]                                   # t_on = t_relax en params.txt
        dtout = get(tp, "Δt_out", dtout)
        geo = readdlm(joinpath(tdir, "geometry.csv"), ',', String; skipstart = 1)
        sD = parse(Int, geo[findfirst(==("D"), geo[:, 3]), 2])
        col(site) = (r = findfirst(==(string(site)), geo[:, 2]); r === nothing && error("TDNEGF: no hay LMM en el sitio $site");
                     geo[r, 3] == "F" || error("TDNEGF: el sitio $site no es un F"); parse(Int, geo[r, 1]))
        mF = (col(sD + a), col(sD + b))
        sD_m = parse(Int, geo[findfirst(==("D"), geo[:, 3]), 1])   # column of the driver
        dat = readdlm(joinpath(tdir, "spins_t.csv"), ',', Float64; skipstart = 1)
        target = isempty(opt["--t0"]) ? t_on + tp["t_rise"] : parse(Float64, opt["--t0"])
        r0 = findfirst(≥(target - 1e-9), dat[:, 1]); r0 === nothing && error("TDNEGF no llega a t0 = $target")
        t0 = dat[r0, 1]
        M0_td = [dat[r0, 3mF[k]-1:3mF[k]+1] for k in 1:2]       # columnas M<m>_x,y,z
    else
        t_on = isempty(opt["--ton"]) ? 0.0 : parse(Float64, opt["--ton"])
        t0 = isempty(opt["--t0"]) ? 0.0 : parse(Float64, opt["--t0"])
        M0_td = nothing
    end
    tf = isempty(opt["--tfinal"]) ? t0 + parse(Float64, opt["--periods"]) * T : parse(Float64, opt["--tfinal"])

    # ---- condicion inicial en el marco rotante
    Mb0 = if ic == "tdnegf"
        [Ry(-Ω * (t0 - t_on)) * (axis == "z" ? O(sites[k])' * normalize(M0_td[k]) : normalize(M0_td[k])) for k in 1:2]
    elseif ic == "+y"
        [copy(YHAT), copy(YHAT)]
    elseif ic == "-y"
        [-YHAT, -YHAT]
    else
        v = split(ic, ';'); length(v) == 2 || error("--ic: formato 'x,y,z;x,y,z'")
        [parse_vec(v[1]), parse_vec(v[2])]
    end

    model = Model(Jsd, Ω, θ, A, D, s, K, uF, t_on)
    outdir = if !isempty(opt["--outdir"])
        opt["--outdir"]
    elseif K == 0.0 && !aniso_out
        joinpath(outroot(axis), "output", layout, sep, tag * ic_label(ic))
    else                                                          # <Kaxis>_anisotropy_output/<layout>/<sep>/<tag>/K_±me±n
        joinpath(outroot(axis), Kaxis * "_anisotropy_output", layout, sep, tag, "K_" * klabel(K) * ic_label(ic))
    end
    f_lab = joinpath(outdir, "spins_t_llg.csv"); f_rot = joinpath(outdir, "spins_rot_llg.csv")
    if isfile(f_lab) && !overwrite
        println("ya existe $f_lab (usa --overwrite para recalcular)")
        return nothing
    end
    mkpath(outdir)

    # ---- integracion
    dt = parse(Float64, opt["--dt"])
    nsub = max(1, round(Int, dtout / dt)); h = dtout / nsub
    nout = floor(Int, (tf - t0) / dtout + 1e-9)
    nmax = steady ? floor(Int, parse(Float64, opt["--max-periods"]) * T / dtout + 1e-9) : nout
    tol = parse(Float64, opt["--steady-tol"]); state = ""; change = NaN
    @printf("LLG %s %s  %s\n  J_sd=%.3g Ω=%.4g θ=%.1f°  K=%g  t0=%.2f  t_final=%.2f (%.2f T)  h=%.3g  ic=%s\n",
            layout, sep, tag * (axis == "z" ? "   precession axis z" : ""), Jsd, Ω, rad2deg(θ), K, t0, t0 + nout * dtout, nout * dtout / T, h, ic)
    MbD = [0.0, cos(θ), sin(θ)]
    M = vcat(Mb0[1], Mb0[2])
    buf = Matrix{Float64}(undef, nmax + 1, 7); buf[1, 1] = t0; buf[1, 2:7] = M
    drift = 0.0; t1 = time()
    k = 0
    while k < nout
        k += 1
        for q in 1:nsub
            M = rk4_step(model, M, t0 + (k - 1) * dtout + (q - 1) * h, h)
            for p in 0:1
                nr = norm(M[3p+1:3p+3]); drift = max(drift, abs(nr - 1))
                M[3p+1:3p+3] ./= nr
            end
        end
        buf[k+1, 1] = t0 + k * dtout; buf[k+1, 2:7] = M
        if steady && k == nout                                      # end of the run: is it steady?
            change = steady_change(buf, k + 1, T, dtout)
            state = change < tol ? "steady" : "tope"
            @printf("  steady-state test at %.0f periods: change = %.2e\n", nout * dtout / T, change); flush(stdout)
            state == "tope" && (nout = min(nmax, nout + round(Int, STEADY_STEP * T / dtout)))
        end
    end
    traj = @view buf[1:nout+1, :]
    @printf("  %.1f s   deriva de |M̄| por paso (antes de renormalizar): %.1e\n", time() - t1, drift)

    # ---- convergencia al atractor: ventanas consecutivas de W periodos al final
    W = parse(Float64, opt["--diag-window"])
    kW = round(Int, W * T / dtout)
    nwin = min(3, nout ÷ max(kW, 1))
    diaglines = String[]
    steady && push!(diaglines, @sprintf("steady-state test: blocks of %d periods, %d periods apart, tolerance %g, from %s to %s periods\nstate = %s   change = %.3e   length = %.2f periods",
                                        STEADY_BLOCK, STEADY_GAP, tol, opt["--periods"], opt["--max-periods"], state, change, nout * dtout / T))
    if nwin ≥ 2
        push!(diaglines, @sprintf("convergencia: ventanas de %g periodos al final (la ultima es [t_f - %gT, t_f])", W, W))
        for p in 1:2
            cols = 3p-1:3p+1
            st = Tuple{Vector{Float64},Float64}[]
            for w in nwin:-1:1                                          # de la mas vieja a la ultima
                seg = traj[end-w*kW+1:end-(w-1)*kW, cols]
                μw = vec(sum(seg; dims = 1)) ./ size(seg, 1)
                amp = sqrt(sum(abs2, seg .- μw') / size(seg, 1))       # RMS de la oscilacion de M̄
                push!(st, (μw, amp))
            end
            # (no reusar A ni D: son los tensores que se escriben en params_llg.txt)
            for (w, (μw, amp)) in zip(nwin:-1:1, st)
                push!(diaglines, @sprintf("  F%d  ventana -%d: media M̄ = (%+.5f, %+.5f, %+.5f)   amplitud RMS = %.5f",
                                     p, w, μw..., amp))
            end
            dμ = norm(st[end][1] - st[end-1][1]); dA = abs(st[end][2] - st[end-1][2])
            push!(diaglines, @sprintf("  F%d  ultimas dos ventanas: |Δ media| = %.2e   |Δ amplitud| = %.2e", p, dμ, dA))
        end
    else
        push!(diaglines, "convergencia: corrida demasiado corta para comparar ventanas de $W periodos")
    end
    # ---- comparison with TDNEGF at equal times, last 5 common periods (D: control of phase and columns)
    if has_td
        t_end = min(dat[end, 1], traj[end, 1]); t_ini = max(t_end - 5T, t0)
        dmax = zeros(3); ncmp = 0
        for r in axes(dat, 1)
            t = dat[r, 1]
            t_ini - 1e-3 ≤ t ≤ t_end + 1e-3 || continue
            k = round(Int, (t - t0) / dtout) + 1
            (1 ≤ k ≤ size(traj, 1) && abs(traj[k, 1] - t) ≤ 1e-3) || continue
            R = Ry(Ω * (t - t_on))
            for (q, m, x, v) in ((1, sD_m, 0, MbD), (2, mF[1], a, traj[k, 2:4]), (3, mF[2], b, traj[k, 5:7]))
                dmax[q] = max(dmax[q], maximum(abs.(tolab(x, R) * v .- dat[r, 3m-1:3m+1])))
            end
            ncmp += 1
        end
        push!(diaglines, ncmp == 0 ? "comparison with TDNEGF: no common output times" :
              @sprintf("comparison with TDNEGF, equal times, %.2f periods up to t = %.1f (%d samples): max|ΔM_D| = %.2e   max|ΔM_1| = %.2e   max|ΔM_2| = %.2e",
                       (t_end - t_ini) / T, t_end, ncmp, dmax...))
    end
    # ---- mirror relation between the sites -m and m: M̄_{-m} = R_y(-4 m θ_SO) M̄_m
    if a == -b
        Rm = Ry(-4b * asin(γso))
        ks = axis == "z" ? (max(1, size(traj, 1) - kW):size(traj, 1)) : axes(traj, 1)
        res = maximum(maximum(abs.(traj[k, 2:4] .- Rm * traj[k, 5:7])) for k in ks)
        push!(diaglines, axis == "z" ?
              @sprintf("mirror relation M̄_{-m} = R_y(-4 m θ_SO) M̄_m (rotating frame, last %g periods): max residual = %.2e", W, res) :
              @sprintf("mirror relation M_{-m} = R_y(-4 m θ_SO) M_m: max residual = %.2e", res))
    end
    foreach(l -> println("  ", l), diaglines)

    # ---- salida (con --save-last N solo los ultimos N periodos)
    hdr = "t,M1_x,M1_y,M1_z,M2_x,M2_y,M2_z,M3_x,M3_y,M3_z"
    lr(vD, v1, v2) = layout == "FDF" ? vcat(v1, vD, v2) : vcat(vD, v1, v2)   # moments from left to right
    keep = isempty(opt["--save-last"]) ? collect(axes(traj, 1)) :
           findall(≥(traj[end, 1] - parse(Float64, opt["--save-last"]) * T - 1e-9), traj[:, 1])
    open(f_lab, "w") do io
        println(io, hdr)
        for k in keep
            t = traj[k, 1]; R = Ry(Ω * (t - t_on))
            v = lr(tolab(0, R) * MbD, tolab(a, R) * traj[k, 2:4], tolab(b, R) * traj[k, 5:7])
            println(io, join([@sprintf("%.10g", t); [@sprintf("%.15e", x) for x in v]], ','))
        end
    end
    open(f_rot, "w") do io
        println(io, hdr)
        for k in keep
            v = lr(MbD, traj[k, 2:4], traj[k, 5:7])
            println(io, join([@sprintf("%.10g", traj[k, 1]); [@sprintf("%.15e", x) for x in v]], ','))
        end
    end
    open(joinpath(outdir, "params_llg.txt"), "w") do io
        println(io, "LLG efectiva de dos momentos (Floquet, marco rotante), RK4")
        println(io, "tag = ", tag, "   sitios del analitico: F1 = ", a, ", F2 = ", b)
        println(io, "layout = ", layout, "   columns M1, M2, M3 = ", layout == "FDF" ? "F1, D, F2" : "D, F1, F2")
        println(io, "precession axis = ", axis, axis == "z" ? "   (M_m = O_m R_y(Ωt) M̄_m; kernel of the y driver)" : "")
        @printf(io, "J_sd = %.15g   Omega = %.15g   theta = %.15g rad (%.6g deg)   gammaSO = %.15g\n",
                Jsd, Ω, θ, rad2deg(θ), γso)
        println(io, "tdnegf = ", tdir)
        @printf(io, "t_on = %.15g   t0 = %.15g   t_final = %.15g   T = %.15g\n", t_on, t0, t0 + nout * dtout, T)
        @printf(io, "dt = %.15g   dtout = %.15g   ic = %s\n", h, dtout, ic)
        println(io, "CSV: ", isempty(opt["--save-last"]) ? "toda la evolucion" :
                "solo los ultimos " * opt["--save-last"] * " periodos (la integracion y los diagnosticos usan toda la evolucion)")
        @printf(io, "K = %.15g   (anisotropia H_K = -K Σ (M^%s)^2 de los F en el laboratorio; K > 0 eje facil %s, K < 0 plano facil perpendicular)\n", K, Kaxis, Kaxis)
        @printf(io, "Mbar1(t0) = %s\nMbar2(t0) = %s\n", string(Mb0[1]), string(Mb0[2]))
        @printf(io, "sbar1 = %s\nsbar2 = %s\n", string(s[1]), string(s[2]))
        for p in 1:2, q in 1:2
            println(io, "A_", p, q, " = ", string(A[p, q]))
            println(io, "D_", p, q, " = ", string(D[p, q]))
        end
        println(io, "signo: dM/dt = +J_sd M x <sigma> (convencion de TDNEGF/Sunny)")
        if cutoff_coef
            @printf(io, "CUTOFF_COEF = true: anulados %d coeficientes con |valor| < %.1e:\n", length(quitados), cutv)
            for (n, v) in quitados
                @printf(io, "  %s = %+.4e\n", n, v)
            end
        else
            println(io, "CUTOFF_COEF = false (todos los coeficientes)")
        end
        @printf(io, "deriva max de |Mbar| por paso = %.3e\n", drift)
        foreach(l -> println(io, l), diaglines)
    end
    println("  -> ", f_lab, "\n  -> ", f_rot)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
