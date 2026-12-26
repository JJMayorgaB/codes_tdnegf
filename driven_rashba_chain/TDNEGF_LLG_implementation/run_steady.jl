#!/usr/bin/env julia
#=
run_steady.jl -- TDNEGF+LLG without anisotropy (K = 0), run by segments until the steady state.

Same physics, protocol and output files as run_config.jl (common.jl), and same procedure as
run_aniso.jl: the integrator of the electrons stops at around 40 periods in a single long run, so
the evolution goes by segments of SEG_PER driver periods, and each segment restarts the integrator
from the final state of the previous one (u, dipoles, fields and H_ab). If the integrator stops
inside a segment, everything up to the last good step is saved and the next segment starts there.

Convergence: strobe M_i(t_on + n T) of the F; the run is steady when
max_i |M_i(t_n) - M_i(t_{n-1})| < TOL_CONV in the last N_CONV periods. Then one more segment is run
(long steady window) and it stops; limit of MAX_PER periods.

Output:  <axis>_precession/output/<layout>/<separation>/<param_tag>/
    seg01/, seg02/, ...  fields.jld2 (output grid, Δt_out) and checkpoint.jld2 of each segment
    spins_t.csv, sites_rho_t.csv, lead_currents_t.csv, bond_rho_t.csv, bond_H.csv  (all the segments)
    params.txt, geometry.csv, strobe.csv, estado.txt (convergido, tope or abortado, as in run_aniso.jl)
A folder with segments is resumed from its last checkpoint. A run that ended as "tope" continues if
it is launched again with a larger MAX_PER.
A folder with an old run without segments (run_config.jl) is not touched: the script stops, unless
REPLACE_OLD=1, which deletes that old run. REPLACE_OLD=1 never deletes segments; FRESH=1 deletes the
folder in any case.

Usage (from TDNEGF_LLG_implementation; see run_steady.sh for all the cases):
    GSO=0.1 JSD=0.2 THETA=10 OMEGA=0.005 OPENBLAS_NUM_THREADS=8 julia run_steady.jl y -1,1
Variables: GSO, JSD, THETA, OMEGA, SEG_PER (30), MAX_PER (150), TOL_CONV (1e-3), N_CONV (5),
           REPLACE_OLD (0), FRESH (0).
=#
include(joinpath(@__DIR__, "common.jl"))

const SEG_PER  = parse(Int,     get(ENV, "SEG_PER", "30"))
const MAX_PER  = parse(Int,     get(ENV, "MAX_PER", "150"))
const TOL_CONV = parse(Float64, get(ENV, "TOL_CONV", "1e-3"))
const N_CONV   = parse(Int,     get(ENV, "N_CONV", "5"))
const MIN_ADV  = 1000            # a segment with fewer steps = no progress; two in a row -> abort

stepidx(t::Float64) = round(Int, t / Δt)
jl_read(path, k) = jldopen(f -> f[k], path, "r")
jl_dict(path) = jldopen(f -> Dict(k => f[k] for k in keys(f)), path, "r")

mutable struct SteadyRun
    c::Cfg
    p_model::Any
    p_blocks::Any
    blocks::Any
    ξ_L0::Any
    ξ_R0::Any
    H0::Any
    sys::Any
    site_ranges::Any
    u::Vector{ComplexF64}            # state of the electrons at step i
    i::Int                           # last global step done (t = i Δt)
    M_last::Matrix{Float64}          # 3 x NS, dipoles at step i
    sigma_last::Matrix{Float64}      # Nx x 3, ⟨σ_i⟩ at step i (field of the F)
    strobe_n::Vector{Int}
    strobe_t::Vector{Float64}
    strobe_M::Vector{Matrix{Float64}} # 3 x NF per strobe
    seg::Int                         # number of the next segment
    i_stop::Int                      # -1 until convergence; then the global step where it stops
end

segdirs(outdir) = sort(filter(d -> occursin(r"^seg\d+$", d) && isdir(joinpath(outdir, d)), readdir(outdir)))

"d_n = max_i |M_i(t_n) - M_i(t_{n-1})| (free F), n = 1, 2, ..."
strobe_diffs(r::SteadyRun) = [maximum(norm(r.strobe_M[k][:, j] - r.strobe_M[k-1][:, j]) for j in 1:size(r.strobe_M[k], 2))
                             for k in 2:length(r.strobe_M)]

function is_converged(r::SteadyRun)
    d = strobe_diffs(r)
    return length(d) ≥ N_CONV && all(d[end-N_CONV+1:end] .< TOL_CONV)
end

"One segment: global steps r.i+1 .. i1. Returns (steps done, stalled?, message)."
function run_segment!(r::SteadyRun, i1::Int)
    c = r.c; NS = nspins(c); F = free_spins(c)
    i0 = r.i; N = i1 - i0
    llg_relax = Langevin(Δt; damping = damping_relax, kT = kT)
    llg_dyn = c.damping_dyn > 0 ? Langevin(Δt; damping = c.damping_dyn, kT = kT) : Sunny.ImplicitMidpoint(Δt)

    prob = ODEProblem(eom_tdnegf_blocks!, copy(r.u), (i0 * Δt, i1 * Δt), r.p_blocks)
    intg = init(prob, Vern7(); dt = Δt, save_everystep = false, adaptive = true, dense = false,
                maxiters = typemax(Int))

    obs = ObservablesTDNEGF(r.p_model; N_tmax = N, N_leads = 2)
    S_hist = Array{Float64}(undef, 3, NS, N)
    # output on the global grid of run_config: steps i_g with (i_g - 1) % OUT_STRIDE == 0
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
            isempty(msg) && (msg = @sprintf("t = %.4f (expected %.4f), retcode = %s",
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

        # strobe at t_n = t_on + n T (linear interpolation between steps)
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
            etapa = intg.t < t_leads ? "switching on leads" :
                    (intg.t < t_on ? "relaxation" :
                     (intg.t < t_on + t_rise ? "cone ramp" : "steady driver"))
            M = [r.sys.dipoles[m, 1, 1, 1] for m in F]
            @printf("  t=%9.1f (period %6.2f)  [%s]  M_F=%s  I_L=% .3e  elapsed=%.0fs\n", intg.t,
                    (intg.t - t_on) / T_drive, etapa,
                    join([@sprintf("(% .3f,% .3f,% .3f)", v[1], v[2], v[3]) for v in M], " "),
                    0.5 * obs.Iα[1, l], time() - started)
            flush(stdout)
        end
    end

    n = n_ok
    n == 0 && return 0, stalled, msg

    # state at the end of the segment (last good step): sys and H_ab are already at that step
    r.u = copy(u_prev)
    r.i = i0 + n
    r.M_last = S_hist[:, :, n]
    r.sigma_last = obs.σx_i[:, :, n]

    idx = l_out[1:io]
    segdir = joinpath(c.outdir, @sprintf("seg%02d", r.seg))
    rm(segdir; force = true, recursive = true); mkpath(segdir)
    eh = io > 0 ? maximum(maximum(abs.(rho_t[:, :, k] - adjoint(rho_t[:, :, k]))) for k in 1:io) : 0.0
    @printf("segment %d: steps %d..%d  (t = %.1f .. %.1f, periods %.2f .. %.2f)  %.0f s   max|ρ - ρ†| = %.2e\n",
            r.seg, i0 + 1, r.i, (i0 + 1) * Δt, r.i * Δt, ((i0 + 1) * Δt - t_on) / T_drive,
            (r.i * Δt - t_on) / T_drive, time() - started, eh)
    jldsave(joinpath(segdir, "fields.jld2");
            t = obs.t[idx], spins = S_hist[:, :, idx], sigma_i = obs.σx_i[:, :, idx],
            n_i = obs.n_i[:, idx], I_alpha = obs.Iα[:, idx], I_alpha_x = obs.Iαx[:, :, idx],
            t_rho = t_b[1:io], rho = rho_t[:, :, 1:io], H0 = Matrix(r.H0),
            i_first = i0 + 1, i_last = r.i, geometry = geometry(c),
            params = merge(prep_params(c), (t_final = r.i * Δt,)))
    return n, stalled, msg
end

function write_checkpoint(r::SteadyRun)
    segdir = joinpath(r.c.outdir, @sprintf("seg%02d", r.seg))
    jldsave(joinpath(segdir, "checkpoint.jld2");
            u = r.u, i = r.i, t = r.i * Δt, dipoles = r.M_last, sigma_last = r.sigma_last,
            strobe_n = r.strobe_n, strobe_t = r.strobe_t,
            strobe_M = isempty(r.strobe_M) ? zeros(3, 0, 0) : cat(r.strobe_M...; dims = 3),
            seg = r.seg, i_stop = r.i_stop)
end

"Resumes from the last checkpoint (segments without checkpoint = incomplete, they are deleted)."
function resume!(r::SteadyRun)
    c = r.c
    for d in reverse(segdirs(c.outdir))
        isfile(joinpath(c.outdir, d, "checkpoint.jld2")) && break
        println("incomplete segment without checkpoint, deleted: ", d)
        rm(joinpath(c.outdir, d); recursive = true)
    end
    ds = segdirs(c.outdir)
    isempty(ds) && return false
    ck = jl_dict(joinpath(c.outdir, ds[end], "checkpoint.jld2"))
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
    @printf("resuming from %s: step %d (t = %.1f, period %.2f)\n", ds[end], r.i, r.i * Δt,
            (r.i * Δt - t_on) / T_drive)
    return true
end

function write_strobe_csv(r::SteadyRun)
    F = free_spins(r.c)
    open(joinpath(r.c.outdir, "strobe.csv"), "w") do io
        println(io, "n,t," * join(["M$(m)_$(a)" for m in F for a in ("x", "y", "z")], ",") * ",dmax")
        for k in eachindex(r.strobe_n)
            d = k == 1 ? NaN : maximum(norm(r.strobe_M[k][:, j] - r.strobe_M[k-1][:, j]) for j in 1:length(F))
            println(io, r.strobe_n[k], ",", r.strobe_t[k], ",", join(vec(r.strobe_M[k]), ","), ",", d)
        end
    end
end

"Joins the segments (output grid) and writes the CSV files of the whole run."
function merge_segments(r::SteadyRun; only_spins::Bool = false)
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

function params_extra(r::SteadyRun, estado::AbstractString)
    d = strobe_diffs(r)
    dl = isempty(d) ? "-" : join([@sprintf("%.2e", x) for x in d[max(1, end-N_CONV+1):end]], " ")
    return ["",
            "run by segments (run_steady.jl, no anisotropy): SEG_PER = $(SEG_PER) periods   MAX_PER = $(MAX_PER)   segments done: $(length(segdirs(r.c.outdir)))",
            "convergence: strobe M_i(t_on + n T); steady if max_i |ΔM| < TOL_CONV = $(TOL_CONV) in the last N_CONV = $(N_CONV) periods",
            "estado: $estado   last |ΔM| of the strobe: $dl"]
end

function run_steady(fpos::AbstractVector{<:Integer}, axis::Symbol; outroot::AbstractString,
                    N_BUF::Int = 4, damping_dyn::Float64 = 0.0)
    axis in (:z, :y) || error("unknown precession axis: $axis")
    K_an == 0 || error("KANIS = $K_an: runs with anisotropy go with run_aniso.jl")
    c0 = make_cfg(fpos, axis, N_BUF, damping_dyn)
    outdir = joinpath(outroot, c0.layout, c0.sep, param_tag(c0))
    get(ENV, "FRESH", "0") == "1" && rm(outdir; force = true, recursive = true)
    i_max = stepidx(t_on + MAX_PER * T_drive)
    if isdir(outdir) && isempty(segdirs(outdir)) && isfile(joinpath(outdir, "spins_t.csv"))
        get(ENV, "REPLACE_OLD", "0") == "1" ||
            error("$outdir has a run without segments (run_config.jl); use REPLACE_OLD=1 to delete it and start again")
        println("deleting the old run without segments: ", outdir)
        rm(outdir; recursive = true)
    end
    fe = joinpath(outdir, "estado.txt")
    if isfile(fe)
        est = strip(read(fe, String))
        cks = [joinpath(outdir, d, "checkpoint.jld2") for d in segdirs(outdir)]
        if est == "convergido" || (est == "tope" && !isempty(cks) && isfile(cks[end]) && jl_read(cks[end], "i") ≥ i_max)
            println("already finished (", est, "): ", outdir)
            return outdir
        end
    end
    mkpath(outdir)
    c = make_cfg(fpos, axis, N_BUF, damping_dyn, outdir)
    BLAS.set_num_threads(N_BLAS)

    println("="^72)
    @printf("TDNEGF+LLG TO THE STEADY STATE (K = 0)   %s %s   precession around %s\n", c.layout, c.sep, axis)
    @printf("Nx=%d  N_BUF=%d  LMMs at sites %s  roles %s\n", c.Nx, N_BUF, string(c.sites), string(c.roles))
    @printf("γ=%.6f γso=%.3f j_sd=%.3f θ=%.1f° Ω=%.4f (T=%.1f)  damping relax/dyn = %.2f/%.2f\n",
            γ, γso, j_sd, rad2deg(θ_max), Ω, T_drive, damping_relax, damping_dyn)
    @printf("segments of %d periods, limit %d periods, convergence %.0e in %d periods\n",
            SEG_PER, MAX_PER, TOL_CONV, N_CONV)
    println("output in ", outdir)
    println("="^72); flush(stdout)
    write_geometry_csv(c)

    p_model, p_blocks, blocks, ξ_L0, ξ_R0, H0, u0 = build_electrons(c)
    sys = init_spins(c)
    site_ranges = [get_sub(i, p_model.N_loc) for i in 1:p_model.N_sites]
    M0 = [sys.dipoles[m, 1, 1, 1][a] for a in 1:3, m in 1:nspins(c)]
    r = SteadyRun(c, p_model, p_blocks, blocks, ξ_L0, ξ_R0, H0, sys, site_ranges, u0, 0, M0,
                 zeros(c.Nx, 3), Int[], Float64[], Matrix{Float64}[], 1, -1)
    resume!(r)

    len1, len = stepidx(t_on + SEG_PER * T_drive), stepidx(SEG_PER * T_drive)
    n_short = 0
    estado = "en curso"
    while true
        if r.i_stop > 0 && r.i ≥ r.i_stop
            estado = "convergido"; break
        elseif r.i ≥ i_max
            estado = "tope"; break
        end
        target = r.i == 0 ? len1 : r.i + len
        r.i_stop > 0 && (target = min(target, r.i_stop))
        target = min(target, i_max)
        adv, stalled, msg = run_segment!(r, target)
        if stalled
            println("WARNING: the integrator stopped after ", adv, " steps: ", msg)
            println("         restarting from the last good step (t = ", r.i * Δt, ")")
        end
        n_short = adv < MIN_ADV ? n_short + 1 : 0
        if n_short ≥ 2
            estado = "abortado"
            println("ERROR: two segments in a row without progress; aborted at t = ", r.i * Δt)
            adv > 0 && (write_checkpoint(r); r.seg += 1)
            break
        end
        adv == 0 && continue
        if r.i_stop < 0 && is_converged(r)
            r.i_stop = min(r.i + len, i_max)
            @printf("converged at period %.2f: one more segment, up to period %.2f\n",
                    (r.i * Δt - t_on) / T_drive, (r.i_stop * Δt - t_on) / T_drive)
        end
        write_checkpoint(r)
        write_strobe_csv(r)
        merge_segments(r; only_spins = true)
        d = strobe_diffs(r)
        isempty(d) || @printf("strobe: last |ΔM| = %s\n",
                              join([@sprintf("%.2e", x) for x in d[max(1, end-N_CONV+1):end]], " "))
        flush(stdout)
        r.seg += 1
    end

    println("final state: ", estado, "   t = ", r.i * Δt, "   (", round((r.i * Δt - t_on) / T_drive, digits = 2),
            " driver periods)")
    write_strobe_csv(r)
    merge_segments(r)
    write_params_txt(c; t_fin = r.i * Δt, extra = params_extra(r, estado))
    write(fe, estado * "\n")
    return outdir
end

length(ARGS) == 2 || error("usage: julia run_steady.jl <axis: y|z> <FPOS, e.g. -1,1>")
const AXIS = Symbol(ARGS[1])
run_steady(parse_fpos(ARGS[2]), AXIS; outroot = joinpath(@__DIR__, "$(AXIS)_precession", "output"))
