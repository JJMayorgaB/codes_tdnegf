#!/usr/bin/env julia
#=
bond_current_llg.jl -- matriz densidad de los F (enlace a -> b y sitios a, b) a partir de la
G lesser vestida con los momentos de la LLG efectiva en el estado estacionario, calculada en
espacio de Floquet.

Funciones de Green del lead derecho con el driver por embedding (kernel_elements.jl, k = 0, ±1):

    G^μ_{mn}(t,t') = Σ_k e^{-ikΩt} ∫dω/2π e^{-iω(t-t')} 𝒢^μ_{mn,k}(ω)

con t el tiempo de Floquet (t_lab - t_on). Matriz de Floquet de una funcion de dos tiempos:
Ǎ_{pq}(ω) = A(ω+pΩ, ω+qΩ), es decir Ǧ^μ_{mn,pq}(ω) = 𝒢^μ_{mn,p-q}(ω+qΩ).

Momentos de los F en el estado estacionario (punto fijo de la LLG en el marco rotante):
M_j(t) = R_y(Ωt) M̄_j, de modo que

    σ·M_j(t) = Σ_{q=0,±1} e^{-iqΩt} V̌_{j,q},
    V̌_{j,0} = M̄^y_j σy,   V̌_{j,+1} = (M̄^z_j - i M̄^x_j) τ+,   V̌_{j,-1} = (M̄^z_j + i M̄^x_j) τ-,

y su matriz de Floquet es V̌_{j,pq} = V̌_{j,p-q}. Con H^sd_F = -J_sd Σ_{j=a,b} σ·M_j, la expansion
de Dyson 𝙂 = G + G H^sd_F G + G H^sd_F G H^sd_F G + ... da, por Langreth (V = -J_sd σ·M_j en el
sitio j, j = a, b):

    orden 0:  G^<
    orden 1:  G^r V G^<  +  G^< V G^a
    orden 2:  G^r V G^r V G^<  +  G^r V G^< V G^a  +  G^< V G^a V G^a

donde los productos en el tiempo son productos de matrices de Floquet (sitios a, b x armonicos
p = -P..P x espin). La matriz densidad a tiempos iguales:

    ρ_{mn}(t) = -i 𝙂^<_{mn}(t,t) = Σ_k e^{-ikΩt} ρ_{mn,k},   ρ_{mn,k} = -i ∫dω/2π [𝙂̌^<_{mn}]_{k0}(ω)

Cada factor cambia el indice de Floquet en a lo sumo 1, asi que con P ≥ 2·orden + 1 los
productos son exactos (sin error de truncamiento). La integral en ω se hace en la malla
ω = s dω, dω = Ω/nΩ, η = 5 dω (como s̄ en kernel_elements.jl --sbar), con nΩ y 2nΩ, y se
extrapola a η -> 0 (Richardson): ρ = 2 ρ(η/2) - ρ(η).

Salida, con el mismo formato que bond_rho_t.csv de TDNEGF (sitios de TDNEGF, lead = C,
rho_nm = ρ_{nm}(t), rho_mn = ρ_{mn}(t)), ordenes 0 .. --order sumados:
    ../y_precession/output/DFF/F<a>-<b>/<tag>/bond_rho_llg.csv     pares (n,m) = (a,b), (a,a), (b,b) y, si a = 1, (C,a)
                                              (enlace driver -> F1); tiempos de la LLG en sus
                                              ultimos --last + 1 periodos
La corriente y la figura las hace plot_bond_current_llg.py (con bond_currents, como TDNEGF).

Uso (desde LLG_equation):
    julia -t auto bond_current_llg.jl --tag gso0p1_jsd0p2_th10deg_Om0p005 --sites 1,2
        [--order 2] [--nomega 40] [--nfloq 6] [--margin 2.0] [--last 5]
=#

include(joinpath(@__DIR__, "..", "kernel_elements.jl"))

const HERE_B   = @__DIR__
const TDROOT_B = joinpath(HERE_B, "..", "..", "TDNEGF_LLG_implementation", "y_precession", "output", "DFF")
const SIGS = (σx, σy, σz)

# ---------------------------------------------------------------- bloques 2x2 de 𝒢^μ_{mn,k}(ω)
"""
Suma en G[r0+1:r0+2, c0+1:c0+2] el bloque 2x2 del armonico k de 𝒢^μ_{mn,k}(ω), con h la fila de
12 escalares (orden COEFS) e i0 = 0 (r), 4 (a), 8 (<):
    k = 0: α σ0 + β σy,   k = +1: γ+ τ+,   k = -1: γ- τ-.
"""
@inline function putblk!(G::Matrix{ComplexF64}, r0::Int, c0::Int, h, i0::Int, k::Int)
    if k == 0
        α = h[i0+1]; β = h[i0+2]
        G[r0+1, c0+1] += α;       G[r0+2, c0+2] += α
        G[r0+1, c0+2] += -im * β; G[r0+2, c0+1] += im * β
    elseif k == 1                                   # τ+ = (σz + iσx)/2
        g = h[i0+3] / 2
        G[r0+1, c0+1] += g;      G[r0+1, c0+2] += im * g
        G[r0+2, c0+1] += im * g; G[r0+2, c0+2] += -g
    else                                            # τ- = (σz - iσx)/2
        g = h[i0+4] / 2
        G[r0+1, c0+1] += g;       G[r0+1, c0+2] += -im * g
        G[r0+2, c0+1] += -im * g; G[r0+2, c0+2] += -g
    end
    return nothing
end

# ---------------------------------------------------------------- sitio central (driver)
"Bloque 2x2 del armonico k (0: α σ0 + β σy, +1: γ+ τ+, -1: γ- τ-) desde 12 escalares, i0 = 0 (r), 4 (a), 8 (<)."
@inline function blk2(h, i0::Int, k::Int)
    k == 0 && return h[i0+1] * σ0 + h[i0+2] * σy
    k == 1 && return h[i0+3] * τp
    return h[i0+4] * τm
end

"g^r, g^a, g^< del lead libre entre sitios con m - n = d: c^r e^{-i d θ_SO σy} (seccion Overview)."
@inline function bare_lead(cr::ComplexF64, f::Float64, d::Int, θs::Float64)
    U = cos(d * θs) * σ0 - im * sin(d * θs) * σy
    return cr * U, conj(cr) * U, (-2im * f * imag(cr)) * U
end

# ---------------------------------------------------------------- ρ_{mn,k} en Floquet
"""
    floquet_rho(p, sites, Mb, nΩ, P, margin, order) -> (ρ, ks, η, Nω)

ρ[ik, m, n, σ, σ', o+1] = contribucion de orden o (0..order) a ρ_{mn,k}, con m, n = 1 (F en
sites[1]), 2 (F en sites[2]), 3 (sitio central C, el driver); k = ks[ik]; un solo nΩ.

Armonicos con el sitio central (embedding a traves del sitio 1 del lead, H_{C1} = T = -γ - iγ_SO σy,
H_{1C} = T^dag, la misma convencion que bond_H.csv de TDNEGF):
    𝒢^r_{mC,k}(ω) = g^r_{m1}(ω+kΩ) T^dag 𝒢^r_{C,k}(ω)
    𝒢^<_{mC,k}(ω) = g^r_{m1}(ω+kΩ) T^dag 𝒢^<_{C,k}(ω) + g^<_{m1}(ω+kΩ) T^dag 𝒢^a_{C,k}(ω)
    𝒢^r_{Cm,k}(ω) = 𝒢^r_{C,k}(ω) T g^r_{1m}(ω)
    𝒢^<_{Cm,k}(ω) = 𝒢^r_{C,k}(ω) T g^<_{1m}(ω) + 𝒢^<_{C,k}(ω) T g^a_{1m}(ω)
(y 𝒢^a como 𝒢^r con r -> a). Con la misma construccion, g + g T^dag 𝒢_C T g reproduce los
𝒢_{mn,k} de kernel_elements.jl (comprobado a 1e-14).
"""
function floquet_rho(p::KParams, sites, Mb, nΩ::Int, P::Int, margin::Real, order::Int)
    dω = p.Ω / nΩ; η = 5 * dω
    Lmin = -(sqrt(4γt(p)^2 + p.J_sd^2) + margin) - (P + 1) * p.Ω           # banda + estados ligados
    Lmax = p.μ + (isfinite(p.β) ? 40 / p.β : 0.0) + (P + 1) * p.Ω           # Fermi + replicas
    s1 = floor(Int, Lmin / dω); s2 = ceil(Int, Lmax / dω)
    sh = P * nΩ                                                            # ω + qΩ, |q| ≤ P
    ωs = collect((s1 - sh):(s2 + sh)) .* dω
    pairs = [(sites[m], sites[n]) for m in 1:2 for n in 1:2]
    pos   = [(m, n) for m in 1:2 for n in 1:2]
    H = harmonics_grid(ωs, pairs, p; η = η)                                # (Nω, 4, 12)
    # sitio central: 12 escalares de 𝒢_C, c^r_{m1} del lead libre y la Fermi, en cada ω
    Nω = length(ωs); θs = θSO(p)
    HC = Matrix{ComplexF64}(undef, Nω, 12); cr1 = Matrix{ComplexF64}(undef, Nω, 2); fω = Vector{Float64}(undef, Nω)
    @threads for i in 1:Nω
        C = central(ωs[i], p, η)
        for (ic, v) in enumerate((C.A0r, C.B0r, C.Apr, C.Amr, C.A0a, C.B0a, C.Apa, C.Ama, C.A0l, C.B0l, C.Apl, C.Aml))
            HC[i, ic] = v
        end
        g11 = g11r(ωs[i], p, η)
        for j in 1:2
            m = sites[j]; cr1[i, j] = (-γt(p))^(m - 1) * g11^m              # c^r_{m1} = c^r_{1m}
        end
        fω[i] = fermi(ωs[i], p)
    end
    Tc = -p.γ * σ0 - im * p.γSO * σy; Td = Matrix(Tc')

    nF = 2P + 1; N = 6nF
    lin0(s, q) = ((s - 1) * nF + (q + P)) * 2                              # (sitio, armonico) -> fila - 1
    V = zeros(ComplexF64, N, N)
    for j in 1:2
        Mx, My, Mz = Mb[j]
        Vh = Dict(0 => My * σy, 1 => (Mz - im * Mx) * τp, -1 => (Mz + im * Mx) * τm)
        for q in -P:P, k in -1:1
            pq = q + k
            -P ≤ pq ≤ P || continue
            V[lin0(j, pq)+1:lin0(j, pq)+2, lin0(j, q)+1:lin0(j, q)+2] .= -p.J_sd .* Vh[k]
        end
    end
    cols = [lin0(n, 0) + b for n in 1:3 for b in 1:2]                      # columna q = 0
    K = 2order + 1
    ks = collect(-K:K)
    nint = s2 - s1 + 1
    # bloques de ω, uno por tarea (no se usa threadid(): en Julia ≥ 1.12 puede superar nthreads())
    chunks = collect(Iterators.partition(1:nint, cld(nint, nthreads())))
    acc = [zeros(ComplexF64, length(ks), 3, 3, 2, 2, order + 1) for _ in chunks]
    @threads for ic in eachindex(chunks)
      Gr = zeros(ComplexF64, N, N); Ga = zeros(ComplexF64, N, N); Gl = zeros(ComplexF64, N, N)
      A = acc[ic]
      for ii in chunks[ic]
        fill!(Gr, 0); fill!(Ga, 0); fill!(Gl, 0)
        i0 = ii + sh                                                       # ω de integracion en ωs
        for q in -P:P
            iq = i0 + q * nΩ                                               # ω + qΩ
            for (ip, (m, n)) in enumerate(pos)                             # F - F
                h = view(H, iq, ip, :)
                for k in -1:1
                    pq = q + k
                    -P ≤ pq ≤ P || continue
                    r0 = lin0(m, pq); c0 = lin0(n, q)
                    putblk!(Gr, r0, c0, h, 0, k); putblk!(Ga, r0, c0, h, 4, k); putblk!(Gl, r0, c0, h, 8, k)
                end
            end
            hc = view(HC, iq, :)
            for k in -1:1
                pq = q + k
                -P ≤ pq ≤ P || continue
                cCr, cCa, cCl = blk2(hc, 0, k), blk2(hc, 4, k), blk2(hc, 8, k)       # 𝒢_{C,k}(ω+qΩ)
                rC = lin0(3, pq); cC = lin0(3, q)
                putblk!(Gr, rC, cC, hc, 0, k); putblk!(Ga, rC, cC, hc, 4, k); putblk!(Gl, rC, cC, hc, 8, k)
                for j in 1:2
                    m = sites[j]
                    # (m, C): g_{m1}(ω+qΩ+kΩ) T^dag 𝒢_{C,k}(ω+qΩ)
                    gr, ga, gl = bare_lead(cr1[iq+k*nΩ, j], fω[iq+k*nΩ], m - 1, θs)
                    r0 = lin0(j, pq); c0 = lin0(3, q)
                    Gr[r0+1:r0+2, c0+1:c0+2] .+= gr * Td * cCr
                    Ga[r0+1:r0+2, c0+1:c0+2] .+= ga * Td * cCa
                    Gl[r0+1:r0+2, c0+1:c0+2] .+= gr * Td * cCl .+ gl * Td * cCa
                    # (C, m): 𝒢_{C,k}(ω+qΩ) T g_{1m}(ω+qΩ)
                    gr, ga, gl = bare_lead(cr1[iq, j], fω[iq], 1 - m, θs)
                    r0 = lin0(3, pq); c0 = lin0(j, q)
                    Gr[r0+1:r0+2, c0+1:c0+2] .+= cCr * Tc * gr
                    Ga[r0+1:r0+2, c0+1:c0+2] .+= cCa * Tc * ga
                    Gl[r0+1:r0+2, c0+1:c0+2] .+= cCr * Tc * gl .+ cCl * Tc * ga
                end
            end
        end
        X0 = Gl[:, cols]
        Xs = Matrix{ComplexF64}[X0]
        if order ≥ 1
            VX0 = V * X0; VGa = V * Ga[:, cols]
            push!(Xs, Gr * VX0 + Gl * VGa)                                 # G^r V G^< + G^< V G^a
            if order ≥ 2                                                   # los tres de orden 2
                push!(Xs, Gr * (V * (Gr * VX0)) + Gr * (V * (Gl * VGa)) + Gl * (V * (Ga * VGa)))
            end
        end
        for (o, X) in enumerate(Xs), (ik, k) in enumerate(ks), m in 1:3
            r0 = lin0(m, k)
            for n in 1:3, a in 1:2, b in 1:2
                A[ik, m, n, a, b, o] += X[r0+a, (n-1)*2+b]
            end
        end
      end
    end
    ρ = sum(acc) .* (-im * dω / (2π))
    return ρ, ks, η, nint
end

"ρ_{mn}(t) (2x2) a partir de los armonicos, con los ordenes os sumados."
function rho_t(ρ, ks, m::Int, n::Int, tF::Real, Ω::Real, os)
    r = zeros(ComplexF64, 2, 2)
    for o in os, (ik, k) in enumerate(ks)
        r .+= cis(-k * Ω * tF) .* ρ[ik, m, n, :, :, o+1]
    end
    return r
end

"Promedio en un periodo, en el marco rotante, de Tr[σ ρ_{mn}(t)] (vector complejo de 3)."
function rot_mean(ρ, ks, m, n, Ω, os; nt = 400)
    T = 2π / Ω; v = zeros(ComplexF64, 3)
    for it in 0:nt-1
        t = it * T / nt
        r = rho_t(ρ, ks, m, n, t, Ω, os)
        w = [tr(s * r) for s in SIGS]
        c, s = cos(Ω * t), sin(Ω * t)                                     # R_y(-Ωt) w
        v .+= [c * w[1] - s * w[3], w[2], s * w[1] + c * w[3]]
    end
    return v ./ nt
end

# ---------------------------------------------------------------- main
function main_bond(args = ARGS)
    opt = Dict("--tag" => "gso0p1_jsd0p2_th10deg_Om0p005", "--sites" => "1,2", "--last" => "5",
               "--order" => "2", "--nomega" => "40", "--nfloq" => "", "--margin" => "2.0", "--tdnegf" => "")
    i = 1
    while i ≤ length(args)
        haskey(opt, args[i]) && i < length(args) || error("argumento no reconocido: $(args[i])")
        opt[args[i]] = args[i+1]; i += 2
    end
    tag = opt["--tag"]
    a, b = parse.(Int, split(opt["--sites"], ','))
    order = parse(Int, opt["--order"])
    0 ≤ order ≤ 2 || error("--order: 0, 1 o 2")
    P = isempty(opt["--nfloq"]) ? 2order + 2 : parse(Int, opt["--nfloq"])
    P ≥ 2order + 1 || error("--nfloq tiene que ser ≥ 2·orden + 1 = $(2order + 1)")
    nΩ = parse(Int, opt["--nomega"]); margin = parse(Float64, opt["--margin"])
    BLAS.set_num_threads(1)                         # matrices pequeñas: el paralelismo va en ω

    llgdir = joinpath(HERE_B, "..", "y_precession", "output", "DFF", "F$a-$b", tag)
    ptxt = read(joinpath(llgdir, "params_llg.txt"), String)
    t_on = parse(Float64, match(r"t_on = ([-+0-9.eE]+)", ptxt).captures[1])
    tdir = opt["--tdnegf"]
    if isempty(tdir)
        tdir = strip(match(r"tdnegf = (.*)", ptxt).captures[1])
        isdir(tdir) || (tdir = joinpath(TDROOT_B, "F$a-$b", tag * "_buf4_adyn0p0"))
    end
    isdir(tdir) || error("no encuentro la corrida de TDNEGF: $tdir")
    p = read_params(joinpath(tdir, "params.txt"))
    T = 2π / p.Ω

    # ---- punto fijo de la LLG en el marco rotante: promedio del ultimo periodo
    Rr = readdlm(joinpath(llgdir, "spins_rot_llg.csv"), ',', Float64; skipstart = 1)
    w = findall(≥(Rr[end, 1] - T), Rr[:, 1])
    Mb = [vec(sum(Rr[w, c0:c0+2]; dims = 1)) ./ length(w) for c0 in (5, 8)]   # M2 = F1, M3 = F2
    amp = [maximum(sqrt.(sum((Rr[w, c0:c0+2] .- Mb[k]') .^ 2; dims = 2))) for (k, c0) in enumerate((5, 8))]
    @printf("y_precession/output/DFF/F%d-%d/%s   orden %d   P = %d   nΩ = %d y %d   hilos = %d\n", a, b, tag, order, P, nΩ, 2nΩ, nthreads())
    for (k, s) in enumerate((a, b))
        @printf("  M̄_%d = (%+.6f, %+.6f, %+.6f)   max|M̄(t) - M̄| en el ultimo periodo = %.1e\n", s, Mb[k]..., amp[k])
    end

    # ---- ρ_{mn,k} con nΩ y 2nΩ, extrapolado a η -> 0
    t0 = time()
    ρ1, ks, η1, N1 = floquet_rho(p, (a, b), Mb, nΩ, P, margin, order)
    ρ2, _,  η2, N2 = floquet_rho(p, (a, b), Mb, 2nΩ, P, margin, order)
    ρ = 2 .* ρ2 .- ρ1
    @printf("  ρ_(mn,k): η = %.3e y %.3e (%d y %d puntos en ω), extrapolado a η -> 0 (%.1f s)\n",
            η1, η2, N1, N2, time() - t0)
    @printf("  cambio η -> η/2 (relativo): %.1e\n", maximum(abs.(ρ2 .- ρ1)) / maximum(abs.(ρ)))
    for m in 1:2                                                       # control: orden cero en t = 0
        r0 = rho_t(ρ, ks, m, m, 0.0, p.Ω, 0:0)
        @printf("  orden cero, s̄_%d = (%+.6e, %+.6e, %+.6e)\n", (a, b)[m], (real(tr(s * r0)) for s in SIGS)...)
    end
    println("  promedio en el marco rotante de Tr[σ ρ^ab] (ρ^ab = ρ_(ba)), <σ_a> y <σ_b>, por orden:")
    for o in 0:order
        v = rot_mean(ρ, ks, 2, 1, p.Ω, o:o)
        sa = real.(rot_mean(ρ, ks, 1, 1, p.Ω, o:o)); sb = real.(rot_mean(ρ, ks, 2, 2, p.Ω, o:o))
        @printf("    orden %d: Tr[σ ρ^ab] = (%+.3e%+.3ei, %+.3e%+.3ei, %+.3e%+.3ei)   <σ_a> = (%+.5f, %+.5f, %+.5f)   <σ_b> = (%+.5f, %+.5f, %+.5f)\n",
                o, real(v[1]), imag(v[1]), real(v[2]), imag(v[2]), real(v[3]), imag(v[3]), sa..., sb...)
        u = rot_mean(ρ, ks, 1, 3, p.Ω, o:o)
        @printf("             Tr[σ ρ^Ca] = (%+.3e%+.3ei, %+.3e%+.3ei, %+.3e%+.3ei)   (enlace driver -> sitio a)\n",
                real(u[1]), imag(u[1]), real(u[2]), imag(u[2]), real(u[3]), imag(u[3]))
    end

    # ---- serie temporal en los tiempos de la LLG (ultimos --last + 1 periodos)
    L = readdlm(joinpath(llgdir, "spins_t_llg.csv"), ',', Float64; skipstart = 1)
    tL = L[:, 1]
    t_out = tL[findall(≥(tL[end] - (parse(Float64, opt["--last"]) + 1) * T - 1e-9), tL)]
    geo = readdlm(joinpath(tdir, "geometry.csv"), ',', String; skipstart = 1)
    sD = parse(Int, geo[findfirst(==("D"), geo[:, 3]), 2])
    path = joinpath(llgdir, "bond_rho_llg.csv")
    ent = ((1, 1), (1, 2), (2, 1), (2, 2))                             # uu, ud, du, dd
    os = 0:order
    open(path, "w") do io
        print(io, "t,lead,n,m")
        for blk in ("nm", "mn"), s in ("uu", "ud", "du", "dd")
            print(io, ",Re_rho_", blk, "_", s, ",Im_rho_", blk, "_", s)
        end
        println(io)
        site = (sD + a, sD + b, sD)                                        # sitios de TDNEGF (3 = driver)
        prs = a == 1 ? ((1, 2), (1, 1), (2, 2), (3, 1)) : ((1, 2), (1, 1), (2, 2))   # (3,1): enlace driver -> F1
        for (m, n) in prs
            for t in t_out
                tF = t - t_on
                @printf(io, "%.10g,C,%d,%d", t, site[m], site[n])
                for X in (rho_t(ρ, ks, m, n, tF, p.Ω, os), rho_t(ρ, ks, n, m, tF, p.Ω, os)), (r, s) in ent
                    @printf(io, ",%.15e,%.15e", real(X[r, s]), imag(X[r, s]))
                end
                println(io)
            end
        end
    end
    println("  -> ", path, "   (ordenes 0..", order, " sumados, ", length(t_out), " tiempos)")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_bond()
end
