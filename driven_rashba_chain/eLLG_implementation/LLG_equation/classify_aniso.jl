#!/usr/bin/env julia
#=
classify_aniso.jl -- one table with the results of the eLLG scan with anisotropy (run_llg_aniso.sh):
type of attractor, harmonics and, in FDF, difference between the two moments. One row per case.

Input, for each ../<driver>_precession/<anisotropy>_anisotropy_output/<DFF|FDF>/<separation>/<tag>/K_<K>/
and, for the references with K = 0, ../<driver>_precession/output/<DFF|FDF>/<separation>/<tag>/ :
    spins_rot_llg.csv (rotating frame, M̄), spins_t_llg.csv (laboratory, M), params_llg.txt
Only the cases of the scan: those with the steady-state test of llg_two_moments.jl, i.e. with the line
"state = steady|tope" in params_llg.txt (any other result in the folders is counted and left out).
The columns state, change and periods are the ones of that line (change: last change between the two blocks).

Everything is measured in the last NPER = 30 periods. Criteria (approved by Juan, 2026-12-29):
  1. attractor, from M̄, with δ_p = max_{i,α,t} |M̄_i^α(t + p T/2) - M̄_i^α(t)| and TOL = 1e-3:
       fixed   every component of M̄ changes by less than TOL
       T/2     δ_1 < TOL
       T       δ_2 < TOL
       nT      δ_{2n} < TOL, n = 2..10 (the smallest n)
       none    not periodic: quasi-periodic, irregular or still in a transient (to decide with the figures)
  2. harmonics, from M: FFT power at 0, Ω, ..., 5Ω of each component, same definition as in the figures (Hann
     window; A cos(nΩt) gives (A/2)^2 and a constant c gives c^2), and "outside", the fraction of the variance
     of M (all the components of the two F) that is not in Ω, ..., 5Ω. For the attractors nT and none, also the
     strongest frequency that is not a multiple of Ω, nu (in units of Ω, up to 5; resolution 1/30), and its power.
  3. mirror (only FDF, sites -m and m): how far each moment is from what the mirror symmetry gives from the other
       y driver (C4):  max |M̄_{-m}(t) - R_y(-4mθ_SO) M̄_m(t)|
       z driver (C8):  max |M_{-m}(t) - R_z(π) M_m(t - T/2)|
     It says whether the two moments behave differently, not whether the couplings 1 -> 2 and 2 -> 1 differ.
     In DFF it is empty: there the moments are already different by geometry.

Output: ../classification_aniso.csv. Moments 1 and 2 = F1 and F2 (sites a < b). Column P1x_2 = power of M_1^x at 2Ω.

Usage (from LLG_equation, after run_llg_aniso.sh):
    julia -t 24 classify_aniso.jl
=#

using DelimitedFiles
using LinearAlgebra
using Printf

const ROOT        = joinpath(@__DIR__, "..")
const FOLDERS     = (("y", "z"), ("z", "z"), ("z", "y"))        # (driver, anisotropy)
const NPER        = 30
const TOL         = 1e-3
const NMAX        = 10
const NHARM       = 5
const COMP        = ("x", "y", "z")

Ry(φ) = [cos(φ) 0.0 sin(φ); 0.0 1.0 0.0; -sin(φ) 0.0 cos(φ)]
const RZPI = [-1.0 0.0 0.0; 0.0 -1.0 0.0; 0.0 0.0 1.0]

struct Case
    dir::String
    ax::String; kax::String; layout::String; sep::String; tag::String; Klab::String
    p::Dict{String,Float64}
    state::String
end
label(c::Case) = "C" * string((c.ax == "y" ? 1 : 5) + (c.layout == "DFF" ? 0 : 2) + (c.Klab == "0" ? 0 : 1))

"Parameters of params_llg.txt, or nothing if the run is not one of the scan."
function read_params(path::AbstractString)
    txt = read(path, String)
    st = match(r"^state = (steady|tope)   change = (\S+)   length = (\S+) periods"m, txt)
    st === nothing && return nothing
    p = Dict{String,Float64}()
    for k in ("J_sd", "Omega", "theta", "gammaSO", "t0", "t_final", "T", "K")
        m = match(Regex("(?<!\\S)" * k * " = ([-+0-9.eE]+)"), txt)
        m === nothing && error("$path: $k not found")
        p[k] = parse(Float64, m.captures[1])
    end
    p["change"] = parse(Float64, st.captures[2]); p["periods"] = parse(Float64, st.captures[3])
    return p, String(st.captures[1])
end

function find_cases()
    cases = Case[]; nout = 0
    for (ax, kax) in (FOLDERS..., ("y", "-"), ("z", "-"))         # "-": K = 0, no anisotropy axis
        base = joinpath(ROOT, "$(ax)_precession", kax == "-" ? "output" : "$(kax)_anisotropy_output")
        isdir(base) || continue
        for (dir, _, files) in walkdir(base)
            "params_llg.txt" in files || continue
            r = read_params(joinpath(dir, "params_llg.txt"))
            r === nothing && (nout += 1; continue)
            f = splitpath(relpath(dir, base))                    # DFF/F1-2/<tag>/K_<K>, or DFF/F1-2/<tag> with K = 0
            push!(cases, Case(dir, ax, kax, f[1], f[2], f[3], kax == "-" ? "0" : f[4][3:end], r...))
        end
    end
    sort!(cases; by = c -> (label(c), c.kax == "y", parse(Int, match(r"(\d+)$", c.sep).captures[1]), c.tag, c.p["K"]))
    return cases, nout
end

"Columns of F1 and F2 (6 in total) and first time and step of the (uniform) time grid."
function read_spins(path::AbstractString, layout::AbstractString)
    d = readdlm(path, ',', Float64; skipstart = 1)
    cols = layout == "DFF" ? (5:10) : [2:4; 8:10]                # D, F1, F2 in DFF and F1, D, F2 in FDF
    return d[:, cols], d[1, 1], (d[end, 1] - d[1, 1]) / (size(d, 1) - 1)
end

"X at the fractional row s (cubic interpolation with 4 points), column c."
@inline function at(X::Matrix{Float64}, s::Float64, c::Int)
    i = clamp(floor(Int, s), 2, size(X, 1) - 2); u = s - i
    return -u * (u - 1) * (u - 2) / 6 * X[i-1, c] + (u + 1) * (u - 1) * (u - 2) / 2 * X[i, c] -
           (u + 1) * u * (u - 2) / 2 * X[i+1, c] + (u + 1) * u * (u - 1) / 6 * X[i+2, c]
end

"δ_p, with t and t + p T/2 inside the window (rows k0 to the end); hs = (T/2)/step."
function delta(X, k0::Int, p::Int, hs::Float64)
    d = 0.0
    for c in axes(X, 2), k in k0:floor(Int, size(X, 1) - p * hs)
        d = max(d, abs(at(X, k + p * hs, c) - X[k, c]))
    end
    return d
end

function attractor(X, k0::Int, hs::Float64)
    d1, d2 = delta(X, k0, 1, hs), delta(X, k0, 2, hs)
    W = @view X[k0:end, :]
    maximum(maximum(W; dims = 1) .- minimum(W; dims = 1)) < TOL && return "fixed", d1, d2
    d1 < TOL && return "T/2", d1, d2
    d2 < TOL && return "T", d1, d2
    for n in 2:NMAX
        delta(X, k0, 2n, hs) < TOL && return "$(n)T", d1, d2
    end
    return "none", d1, d2
end

"FFT power of the 6 columns at j Ω/NPER, j = 0..NHARM*NPER (Hann window, as psd() of psd_setup.py)."
function power(X, k0::Int, h::Float64, Ω::Float64)
    W = X[k0:end, :]; N = size(W, 1)
    w = [0.5 - 0.5cos(2π * (n - 1) / (N - 1)) for n in 1:N]
    E = [w[n] * cis(j * Ω / NPER * (n - 1) * h) for j in 0:NHARM*NPER, n in 1:N]
    return abs2.(E * W) ./ sum(w)^2
end

function mirror(c::Case, Xr, Xl, k0::Int, hs::Float64)
    c.layout == "FDF" || return NaN
    m = parse(Int, match(r"(\d+)$", c.sep).captures[1]); d = 0.0
    if c.ax == "y"
        R = Ry(-4m * asin(c.p["gammaSO"]))
        for k in k0:size(Xr, 1); d = max(d, maximum(abs.(Xr[k, 1:3] .- R * Xr[k, 4:6]))); end
    else
        for k in k0:size(Xl, 1)
            d = max(d, maximum(abs.(Xl[k, 1:3] .- RZPI * [at(Xl, k - hs, q) for q in 4:6])))
        end
    end
    return d
end

function classify(c::Case)
    Ω, T = c.p["Omega"], c.p["T"]
    Xr, _, h = read_spins(joinpath(c.dir, "spins_rot_llg.csv"), c.layout)
    Xl, _, _ = read_spins(joinpath(c.dir, "spins_t_llg.csv"), c.layout)
    size(Xr) == size(Xl) || error("spins_rot_llg.csv and spins_t_llg.csv have different lengths")
    N = size(Xr, 1); hs = T / 2h
    k0 = N - ceil(Int, NPER * T / h - 1e-6) + 1                   # t > t_end - NPER T, as in the figures
    k0 - hs ≥ 2 || error("less than $(NPER + 1) periods in the CSV")
    att, d1, d2 = attractor(Xr, k0, hs)
    P = power(Xl, k0, h, Ω)
    har = [P[1+n*NPER, q] for n in 0:NHARM, q in 1:6]
    W = @view Xl[k0:end, :]
    var = sum(sum(abs2, W[:, q] .- sum(W[:, q]) / size(W, 1)) / size(W, 1) for q in 1:6)
    outside = var < 1e-12 ? 0.0 : clamp(1 - 2sum(har[2:end, :]) / var, 0.0, 1.0)
    ν, Pν = NaN, NaN
    if att == "none" || (endswith(att, "T") && att != "T")
        js = [j for j in 3:NHARM*NPER if 2 < mod(j, NPER) < NPER - 2]     # without the peaks at nΩ (Hann: ±2 bins)
        PM = [maximum(P[j+1, :]) for j in js]; i = argmax(PM)
        ν, Pν = js[i] / NPER, PM[i]
    end
    return (; att, d1, d2, outside, ν, Pν, mir = mirror(c, Xr, Xl, k0, hs), har)
end

function main()
    cases, nout = find_cases()
    println("cases of the scan: ", length(cases), " of 918   (other results in the folders, left out: ", nout, ")")
    res = Vector{Any}(undef, length(cases))
    Threads.@threads :dynamic for i in eachindex(cases)
        res[i] = try classify(cases[i]) catch e; sprint(showerror, e) end
    end
    fnum(x) = isnan(x) ? "" : @sprintf("%.3e", x)
    out = joinpath(ROOT, "classification_aniso.csv")
    open(out, "w") do io
        println(io, "config,driver,anisotropy,separation,tag,gammaSO,J_sd,theta_deg,Omega,K,state,change,periods,attractor,delta_T2,delta_T,outside,nu,P_nu,mirror,",
                join(["P$(i)$(a)_$n" for i in 1:2 for a in COMP for n in 0:NHARM], ","))
        for (c, r) in zip(cases, res)
            r isa String && continue
            println(io, join([label(c), c.ax, c.kax, c.sep, c.tag, @sprintf("%.6g", c.p["gammaSO"]), @sprintf("%g", c.p["J_sd"]),
                              @sprintf("%.6g", rad2deg(c.p["theta"])), @sprintf("%g", c.p["Omega"]), c.Klab,
                              c.state, fnum(c.p["change"]), @sprintf("%.0f", c.p["periods"]), r.att, fnum(r.d1), fnum(r.d2),
                              fnum(r.outside), isnan(r.ν) ? "" : @sprintf("%.3f", r.ν), fnum(r.Pν), fnum(r.mir),
                              [fnum(r.har[n, q]) for q in 1:6 for n in 1:NHARM+1]...], ","))
        end
    end
    bad = [i for i in eachindex(cases) if res[i] isa String]
    for i in bad; println("  ERROR in ", relpath(cases[i].dir, ROOT), ": ", res[i]); end
    types = ["fixed", "T/2", "T", ["$(n)T" for n in 2:NMAX]..., "none"]
    good = [(label(c), r.att) for (c, r) in zip(cases, res) if !(r isa String)]
    for C in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8")
        n = [count(==((C, t)), good) for t in types]
        println("  ", C, ": ", sum(n) == 0 ? "-" : join(["$t $k" for (t, k) in zip(types, n) if k > 0], "   "))
    end
    println("  not settled (tope): ", count(c -> c.state == "tope", cases))
    println("-> ", abspath(out), "   (", length(good), " rows)")
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
