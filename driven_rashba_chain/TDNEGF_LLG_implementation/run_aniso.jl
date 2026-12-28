#!/usr/bin/env julia
#=
run_aniso.jl -- TDNEGF+LLG con anisotropia H_K = -K Σ (M^z)^2 de los LMMs, activa desde t = 0
(protocolo fisico: la relajacion con damping ya prepara el estado con K), corrida por tramos.

El integrador de los electrones no aguanta corridas largas (se detiene hacia los ~40 periodos),
asi que la evolucion va por tramos de SEG_PER periodos de driver: cada tramo reinicia el
integrador desde el estado final del anterior (u, dipolos, campos y H_ab). Si el integrador
se detiene dentro de un tramo, se guarda todo hasta el ultimo paso bueno y el tramo siguiente
arranca de ahi.

Convergencia: estrobo M_i(t_on + n T) de los F; se considera estacionario cuando
max_i |M_i(t_n) - M_i(t_{n-1})| < TOL_CONV en los ultimos N_CONV periodos. Al cumplirse se
corre un tramo mas (ventana estacionaria larga para la PSD) y se para; tope MAX_PER periodos.

Salida:  <eje>_precession/<KAXIS>_anisotropy_output/<disposicion>/<separacion>/<param_tag>/K_<K>/
    seg01/, seg02/, ...  fields.jld2 (en la malla de salida, Δt_out) y checkpoint.jld2 por tramo
    spins_t.csv, sites_rho_t.csv, lead_currents_t.csv, bond_rho_t.csv, bond_H.csv  (todos los tramos)
    params.txt, geometry.csv, strobe.csv, estado.txt
Si la carpeta ya tiene tramos, la corrida se retoma desde el ultimo checkpoint; si estado.txt
dice convergido o tope, no se hace nada. FRESH=1 borra la carpeta y empieza de cero.

T0_ONLY=1: only the initial state of the eLLG. The run stops at the first output sample with
t >= t_on + t_rise (t0 of llg_two_moments.jl) and writes "t0" in estado.txt; of the CSVs, only
spins_t.csv and strobe.csv. Launched again without T0_ONLY, it continues from that checkpoint to
the steady state and writes all the files.

Uso (desde TDNEGF_LLG_implementation):
    KANIS=5e-3 GSO=0.1 JSD=0.2 THETA=10 OMEGA=0.005 OPENBLAS_NUM_THREADS=8 julia run_aniso.jl y 1,2
Variables: KANIS, KAXIS (z; anisotropy axis, z or y), GSO, JSD, THETA, OMEGA, SEG_PER (30), MAX_PER (150), TOL_CONV (1e-3),
           N_CONV (5), FRESH (0), T0_ONLY (0).
=#
include(joinpath(@__DIR__, "common.jl"))

const SEG_PER  = parse(Int,     get(ENV, "SEG_PER", "30"))
const MAX_PER  = parse(Int,     get(ENV, "MAX_PER", "150"))
const TOL_CONV = parse(Float64, get(ENV, "TOL_CONV", "1e-3"))
const N_CONV   = parse(Int,     get(ENV, "N_CONV", "5"))
const MIN_ADV  = 1000            # tramo con menos pasos = sin avance; dos seguidos -> se aborta
const T0_ONLY  = get(ENV, "T0_ONLY", "0") == "1"

"Etiqueta de K igual a la de llg_two_moments.jl: 0, +5e-3, -1e-2, ..."
function klabel(K::Float64)
    K == 0.0 && return "0"
    e = floor(Int, log10(abs(K)) + 1e-9)
    m = abs(K) / 10.0^e
    ms = isapprox(m, round(m); atol = 1e-9) ? string(round(Int, m)) : @sprintf("%g", m)
    return (K > 0 ? "+" : "-") * ms * "e" * string(e)
end

stepidx(t::Float64) = round(Int, t / Δt)
"Step of the first output sample ((i - 1) % OUT_STRIDE == 0) with t >= t_on + t_rise."
step_t0() = OUT_STRIDE * ceil(Int, ((t_on + t_rise) / Δt - 1) / OUT_STRIDE - 1e-9) + 1
jl_read(path, k) = jldopen(f -> f[k], path, "r")
jl_dict(path) = jldopen(f -> Dict(k => f[k] for k in keys(f)), path, "r")

mutable struct AnisoRun
    c::Cfg
    p_model::Any
    p_blocks::Any
    blocks::Any
    ξ_L0::Any
    ξ_R0::Any
    H0::Any
    sys::Any
    site_ranges::Any
    u::Vector{ComplexF64}            # estado de los electrones en el paso i
    i::Int                           # ultimo paso global hecho (t = i Δt)
    M_last::Matrix{Float64}          # 3 x NS, dipolos en el paso i
    sigma_last::Matrix{Float64}      # Nx x 3, ⟨σ_i⟩ en el paso i (campo de los F)
    strobe_n::Vector{Int}
    strobe_t::Vector{Float64}
    strobe_M::Vector{Matrix{Float64}} # 3 x NF por estrobo
    seg::Int                         # numero del proximo tramo
    i_stop::Int                      # -1 hasta converger; luego paso global donde parar
end

segdirs(outdir) = sort(filter(d -> occursin(r"^seg\d+$", d) && isdir(joinpath(outdir, d)), readdir(outdir)))

"d_n = max_i |M_i(t_n) - M_i(t_{n-1})| (F libres), n = 1, 2, ..."
strobe_diffs(r::AnisoRun) = [maximum(norm(r.strobe_M[k][:, j] - r.strobe_M[k-1][:, j]) for j in 1:size(r.strobe_M[k], 2))
                             for k in 2:length(r.strobe_M)]

function is_converged(r::AnisoRun)
    d = strobe_diffs(r)
    return length(d) ≥ N_CONV && all(d[end-N_CONV+1:end] .< TOL_CONV)
end

"Un tramo: pasos globales r.i+1 .. i1. Devuelve (pasos hechos, se detuvo?, mensaje)."
function run_segment!(r::AnisoRun, i1::Int)
    c = r.c; NS = nspins(c); F = free_spins(c)
    i0 = r.i; N = i1 - i0
    llg_relax = Langevin(Δt; damping = damping_relax, kT = kT)
    llg_dyn = c.damping_dyn > 0 ? Langevin(Δt; damping = c.damping_dyn, kT = kT) : Sunny.ImplicitMidpoint(Δt)

    prob = ODEProblem(eom_tdnegf_blocks!, copy(r.u), (i0 * Δt, i1 * Δt), r.p_blocks)
    intg = init(prob, Vern7(); dt = Δt, save_everystep = false, adaptive = true, dense = false,
                maxiters = typemax(Int))

    obs = ObservablesTDNEGF(r.p_model; N_tmax = N, N_leads = 2)
    S_hist = Array{Float64}(undef, 3, NS, N)
    # salidas en la malla global de run_config: pasos i_g con (i_g - 1) % OUT_STRIDE == 0
    l_out = [l for l in 1:N if (i0 + l - 1) % OUT_STRIDE == 0]
    Ns = r.p_blocks.dims_ρ_ab[1]
    rho_t = Array{ComplexF64}(undef, Ns, Ns, length(l_out))
    t_b = Vector{Float64}(undef, length(l_out))
    u_prev = copy(r.u)
    M_prev = copy(r.M_last)
    next_n = isempty(r.strobe_n) ? 0 : r.strobe_n[end] + 1
    n_ok = 0; io = 0; stalled = false; msg = ""
    started = time()

    for l in 1:N
        ig = i0 + l
        obs.idx = l
        llg = intg.t < t_relax ? llg_relax : llg_dyn
        ok = try
            DifferentialEquations.step!(intg, Δt, true)
            abs(intg.t - ig * Δt) ≤ 1e-6 * max(1.0, ig * Δt)
        catch e
            msg = sprint(showerror, e)
            false
        end
        if !ok
            stalled = true
            isempty(msg) && (msg = @sprintf("t = %.4f (se esperaba %.4f), retcode = %s",
                                            intg.t, ig * Δt, string(intg.sol.retcode)))
            break
        end
        set_lead_coupling!(r.blocks, r.ξ_L0, r.ξ_R0, lead_switch(intg.t))
        Sunny.step!(r.sys, llg)
        force_driven!(r.sys, c, intg.t)

        dv = pointer_blocks(intg.u, r.p_blocks.dims_ρ_ab, r.p_blocks.aux_layout)
        obs.t[l] = intg.t
        obs_n_i!(dv, r.p_model, obs)
        obs_σ_i!(dv, r.p_model, obs)
        obs_Ixα!(dv, r.p_blocks, obs)
        if (ig - 1) % OUT_STRIDE == 0
            io += 1
            t_b[io] = intg.t
            rho_t[:, :, io] .= dv.ρ_ab
        end
        for m in 1:NS, a in 1:3
            S_hist[a, m, l] = r.sys.dipoles[m, 1, 1, 1][a]
        end

        # estrobo en t_n = t_on + n T (interpolacion lineal entre pasos)
        t_prev, t_now = (ig - 1) * Δt, ig * Δt
        while t_on + next_n * T_drive ≤ t_now
            tn = t_on + next_n * T_drive
            if tn > t_prev
                w = (tn - t_prev) / Δt
                push!(r.strobe_n, next_n); push!(r.strobe_t, tn)
                push!(r.strobe_M, (1 - w) .* M_prev[:, F] .+ w .* S_hist[:, F, l])
            end
            next_n += 1
        end
        M_prev .= @view S_hist[:, :, l]

        update_H_s_free!(r.sys, c, obs.σx_i[:, :, l])
        update_H_e!(r.p_model, r.site_ranges, full_dipoles(r.sys, c), j_sd)
        copyto!(u_prev, intg.u)
        n_ok = l

        if ig % 1000 == 0
            etapa = intg.t < t_leads ? "encendiendo leads" :
                    (intg.t < t_on ? "relajacion" :
                     (intg.t < t_on + t_rise ? "rampa del cono" : "driver estacionario"))
            M = [r.sys.dipoles[m, 1, 1, 1] for m in F]
            @printf("  t=%9.1f (periodo %6.2f)  [%s]  M_F=%s  I_L=% .3e  elapsed=%.0fs\n", intg.t,
                    (intg.t - t_on) / T_drive, etapa,
                    join([@sprintf("(% .3f,% .3f,% .3f)", v[1], v[2], v[3]) for v in M], " "),
                    0.5 * obs.Iα[1, l], time() - started)
            flush(stdout)
        end
    end

    n = n_ok
    n == 0 && return 0, stalled, msg

    # estado al final del tramo (ultimo paso bueno): sys y H_ab ya estan en ese paso
    r.u = copy(u_prev)
    r.i = i0 + n
    r.M_last = S_hist[:, :, n]
    r.sigma_last = obs.σx_i[:, :, n]

    idx = l_out[1:io]
    segdir = joinpath(c.outdir, @sprintf("seg%02d", r.seg))
    rm(segdir; force = true, recursive = true); mkpath(segdir)
    eh = io > 0 ? maximum(maximum(abs.(rho_t[:, :, k] - adjoint(rho_t[:, :, k]))) for k in 1:io) : 0.0
    @printf("tramo %d: pasos %d..%d  (t = %.1f .. %.1f, periodos %.2f .. %.2f)  %.0f s   max|ρ - ρ†| = %.2e\n",
            r.seg, i0 + 1, r.i, (i0 + 1) * Δt, r.i * Δt, ((i0 + 1) * Δt - t_on) / T_drive,
            (r.i * Δt - t_on) / T_drive, time() - started, eh)
    jldsave(joinpath(segdir, "fields.jld2");
            t = obs.t[idx], spins = S_hist[:, :, idx], sigma_i = obs.σx_i[:, :, idx],
            n_i = obs.n_i[:, idx], I_alpha = obs.Iα[:, idx], I_alpha_x = obs.Iαx[:, :, idx],
            t_rho = t_b[1:io], rho = rho_t[:, :, 1:io], H0 = Matrix(r.H0),
            i_first = i0 + 1, i_last = r.i, geometry = geometry(c),
            params = merge(prep_params(c), (t_final = r.i * Δt, K = K_an, K_sunny_fac = K_SUNNY_FAC)))
    return n, stalled, msg
end

function write_checkpoint(r::AnisoRun)
    segdir = joinpath(r.c.outdir, @sprintf("seg%02d", r.seg))
    jldsave(joinpath(segdir, "checkpoint.jld2");
            u = r.u, i = r.i, t = r.i * Δt, dipoles = r.M_last, sigma_last = r.sigma_last,
            strobe_n = r.strobe_n, strobe_t = r.strobe_t,
            strobe_M = isempty(r.strobe_M) ? zeros(3, 0, 0) : cat(r.strobe_M...; dims = 3),
            seg = r.seg, i_stop = r.i_stop, K = K_an)
end

"Retoma desde el ultimo checkpoint (tramos sin checkpoint = incompletos, se borran)."
function resume!(r::AnisoRun)
    c = r.c
    for d in reverse(segdirs(c.outdir))
        isfile(joinpath(c.outdir, d, "checkpoint.jld2")) && break
        println("tramo incompleto sin checkpoint: se borra ", d)
        rm(joinpath(c.outdir, d); recursive = true)
    end
    ds = segdirs(c.outdir)
    isempty(ds) && return false
    ck = jl_dict(joinpath(c.outdir, ds[end], "checkpoint.jld2"))
    ck["K"] == K_an || error("el checkpoint es de K = $(ck["K"]), no de K = $K_an")
    r.u = ck["u"]; r.i = ck["i"]; r.M_last = ck["dipoles"]; r.sigma_last = ck["sigma_last"]
    r.strobe_n = ck["strobe_n"]; r.strobe_t = ck["strobe_t"]
    SM = ck["strobe_M"]
    r.strobe_M = [SM[:, :, k] for k in 1:size(SM, 3)]
    r.seg = ck["seg"] + 1; r.i_stop = ck["i_stop"]
    for m in 1:nspins(c)
        r.sys.dipoles[m, 1, 1, 1] = Sunny.SVector(r.M_last[1, m], r.M_last[2, m], r.M_last[3, m])
    end
    update_H_s_free!(r.sys, c, r.sigma_last)
    update_H_e!(r.p_model, r.site_ranges, full_dipoles(r.sys, c), j_sd)
    set_lead_coupling!(r.blocks, r.ξ_L0, r.ξ_R0, lead_switch(r.i * Δt))
    @printf("retomando desde %s: paso %d (t = %.1f, periodo %.2f)\n", ds[end], r.i, r.i * Δt,
            (r.i * Δt - t_on) / T_drive)
    return true
end

function write_strobe_csv(r::AnisoRun)
    F = free_spins(r.c)
    open(joinpath(r.c.outdir, "strobe.csv"), "w") do io
        println(io, "n,t," * join(["M$(m)_$(a)" for m in F for a in ("x", "y", "z")], ",") * ",dmax")
        for k in eachindex(r.strobe_n)
            d = k == 1 ? NaN : maximum(norm(r.strobe_M[k][:, j] - r.strobe_M[k-1][:, j]) for j in 1:length(F))
            println(io, r.strobe_n[k], ",", r.strobe_t[k], ",", join(vec(r.strobe_M[k]), ","), ",", d)
        end
    end
end

"Junta los tramos (malla de salida) y escribe los CSV de la corrida completa."
function merge_segments(r::AnisoRun; only_spins::Bool = false)
    c = r.c
    fs = [joinpath(c.outdir, d, "fields.jld2") for d in segdirs(c.outdir) if isfile(joinpath(c.outdir, d, "fields.jld2"))]
    isempty(fs) && return
    cat_seg(k, d) = cat([jl_read(f, k) for f in fs]...; dims = d)
    t = cat_seg("t", 1); spins = cat_seg("spins", 3)
    if only_spins
        write_spins_csv(c, t, spins, 1:length(t))
        return
    end
    obs = (t = t, σx_i = cat_seg("sigma_i", 3), n_i = cat_seg("n_i", 2), Iα = cat_seg("I_alpha", 2),
           Iαx = cat_seg("I_alpha_x", 3))
    write_csvs(c, obs, spins, cat_seg("t_rho", 1), cat_seg("rho", 3), r.H0; idx = 1:length(t))
end

function params_extra(r::AnisoRun, estado::AbstractString)
    d = strobe_diffs(r)
    dl = isempty(d) ? "-" : join([@sprintf("%.2e", x) for x in d[max(1, end-N_CONV+1):end]], " ")
    return ["",
            "K = $(K_an)   (anisotropia H_K = -K Σ (M^$(K_AXIS))^2 de los LMMs, activa desde t = 0; a Sunny se le pasa $(K_SUNNY_FAC) K)",
            "corrida por tramos: SEG_PER = $(SEG_PER) periodos   MAX_PER = $(MAX_PER)   tramos hechos: $(length(segdirs(r.c.outdir)))",
            "convergencia: estrobo M_i(t_on + n T); estacionario si max_i |ΔM| < TOL_CONV = $(TOL_CONV) en los ultimos N_CONV = $(N_CONV) periodos",
            "estado: $estado   ultimos |ΔM| del estrobo: $dl"]
end

function run_aniso(fpos::AbstractVector{<:Integer}, axis::Symbol; outroot::AbstractString,
                   N_BUF::Int = 4, damping_dyn::Float64 = 0.0)
    axis in (:z, :y) || error("eje de precesion desconocido: $axis")
    c0 = make_cfg(fpos, axis, N_BUF, damping_dyn)
    outdir = joinpath(outroot, c0.layout, c0.sep, param_tag(c0), "K_" * klabel(K_an))
    get(ENV, "FRESH", "0") == "1" && rm(outdir; force = true, recursive = true)
    fe = joinpath(outdir, "estado.txt")
    if isfile(fe) && strip(read(fe, String)) in (T0_ONLY ? ("convergido", "tope", "t0") : ("convergido", "tope"))
        println("ya terminada (", strip(read(fe, String)), "): ", outdir)
        return outdir
    end
    mkpath(outdir)
    c = make_cfg(fpos, axis, N_BUF, damping_dyn, outdir)
    BLAS.set_num_threads(N_BLAS)

    println("="^72)
    @printf("TDNEGF+LLG CON ANISOTROPIA   %s %s   precesion alrededor de %s\n", c.layout, c.sep, axis)
    @printf("Nx=%d  N_BUF=%d  LMMs en los sitios %s  roles %s\n", c.Nx, N_BUF, string(c.sites), string(c.roles))
    @printf("γ=%.6f γso=%.3f j_sd=%.3f θ=%.1f° Ω=%.4f (T=%.1f)  K=%.3e  damping relax/dyn = %.2f/%.2f\n",
            γ, γso, j_sd, rad2deg(θ_max), Ω, T_drive, K_an, damping_relax, damping_dyn)
    @printf("tramos de %d periodos, tope %d periodos, convergencia %.0e en %d periodos\n",
            SEG_PER, MAX_PER, TOL_CONV, N_CONV)
    T0_ONLY && @printf("T0_ONLY: the run stops at t0 = %.1f\n", step_t0() * Δt)
    println("salidas en ", outdir)
    println("="^72); flush(stdout)
    write_geometry_csv(c)

    p_model, p_blocks, blocks, ξ_L0, ξ_R0, H0, u0 = build_electrons(c)
    sys = init_spins(c)
    site_ranges = [get_sub(i, p_model.N_loc) for i in 1:p_model.N_sites]
    M0 = [sys.dipoles[m, 1, 1, 1][a] for a in 1:3, m in 1:nspins(c)]
    r = AnisoRun(c, p_model, p_blocks, blocks, ξ_L0, ξ_R0, H0, sys, site_ranges, u0, 0, M0,
                 zeros(c.Nx, 3), Int[], Float64[], Matrix{Float64}[], 1, -1)
    resume!(r)

    i_max = T0_ONLY ? step_t0() : stepidx(t_on + MAX_PER * T_drive)
    len1, len = stepidx(t_on + SEG_PER * T_drive), stepidx(SEG_PER * T_drive)
    n_short = 0
    estado = "en curso"
    while true
        if r.i_stop > 0 && r.i ≥ r.i_stop
            estado = "convergido"; break
        elseif r.i ≥ i_max
            estado = T0_ONLY ? "t0" : "tope"; break
        end
        target = r.i == 0 ? len1 : r.i + len
        r.i_stop > 0 && (target = min(target, r.i_stop))
        target = min(target, i_max)
        adv, stalled, msg = run_segment!(r, target)
        if stalled
            println("AVISO: el integrador se detuvo tras ", adv, " pasos: ", msg)
            println("       se reinicia desde el ultimo paso bueno (t = ", r.i * Δt, ")")
        end
        n_short = adv < MIN_ADV ? n_short + 1 : 0
        if n_short ≥ 2
            estado = "abortado"
            println("ERROR: dos tramos seguidos sin avanzar; se aborta en t = ", r.i * Δt)
            adv > 0 && (write_checkpoint(r); r.seg += 1)
            break
        end
        adv == 0 && continue
        if r.i_stop < 0 && is_converged(r)
            r.i_stop = min(r.i + len, i_max)
            @printf("convergido en el periodo %.2f: se corre un tramo mas, hasta el periodo %.2f\n",
                    (r.i * Δt - t_on) / T_drive, (r.i_stop * Δt - t_on) / T_drive)
        end
        write_checkpoint(r)
        write_strobe_csv(r)
        merge_segments(r; only_spins = true)
        d = strobe_diffs(r)
        isempty(d) || @printf("estrobo: ultimos |ΔM| = %s\n",
                              join([@sprintf("%.2e", x) for x in d[max(1, end-N_CONV+1):end]], " "))
        flush(stdout)
        r.seg += 1
    end

    println("estado final: ", estado, "   t = ", r.i * Δt, "   (", round((r.i * Δt - t_on) / T_drive, digits = 2),
            " periodos de driver)")
    write_strobe_csv(r)
    merge_segments(r; only_spins = T0_ONLY)
    write_params_txt(c; t_fin = r.i * Δt, extra = params_extra(r, estado))
    write(fe, estado * "\n")
    return outdir
end

length(ARGS) == 2 || error("uso: KANIS=<K> julia run_aniso.jl <eje: y|z> <FPOS, p. ej. 1,2>")
const AXIS = Symbol(ARGS[1])
run_aniso(parse_fpos(ARGS[2]), AXIS; outroot = joinpath(@__DIR__, "$(AXIS)_precession", "$(K_AXIS)_anisotropy_output"))
