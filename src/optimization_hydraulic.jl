"""
Collection of functions for optimizing hydraulic and water quality states
"""

using InlineStrings
using Parameters
using AutomaticDocstrings
using PyCall
using DataFrames
using LinearAlgebra
using SparseArrays
using JuMP
using Ipopt
using Gurobi
using SCIP
using NLsolve
using Polynomials
using LinearAlgebra
using Dates, Statistics, Random
import MathOptInterface as MOI
#using electricity_tariffs

@with_kw mutable struct OptParams
    obj_type::String
    Qmin::Union{Matrix{Float64}, Vector{Float64}}
    Qmax::Union{Matrix{Float64}, Vector{Float64}}
    pmin::Float64
    Hmin_j::Union{Matrix{Float64}, Vector{Float64}}
    Hmax_j::Union{Matrix{Float64}, Vector{Float64}}
    Hmin_tk::Union{Matrix{Float64}, Vector{Float64}}
    Hmax_tk::Union{Matrix{Float64}, Vector{Float64}}
    tk_init::Vector{Float64}
    a::Union{Vector{Float64}, Matrix{Float64}, Nothing}
    b::Union{Vector{Float64}, Matrix{Float64}, Nothing}
    sim_days::Int64
    Δk::Int64
    QA::Bool
    θmin::Union{Matrix{Float64}, Vector{Float64}}
    θmax::Union{Matrix{Float64}, Vector{Float64}}
    max_pump_switch::Int64 
    c_elec::Union{Matrix{Float64}, Vector{Float64}}
    p_pv::Union{Matrix{Float64}, Vector{Float64}}
    aic_tk::Union{Nothing,Float64}
    aic_pv::Union{Nothing,Float64}
end

Base.copy(o::OptParams) = OptParams(
    obj_type=deepcopy(o.obj_type),
    Qmin=deepcopy(o.Qmin),
    Qmax=deepcopy(o.Qmax),
    pmin=deepcopy(o.pmin),
    Hmin_j=deepcopy(o.Hmin),
    Hmax_j=deepcopy(o.Hmax),
    Hmin_tk=deepcopy(o.Hmin_tk),
    Hmax_tk=deepcopy(o.Hmax_tk),
    tk_init=deepcopy(o.tk_init),
    a=deepcopy(o.a),
    b=deepcopy(o.b),
    sim_days=deepcopy(o.sim_days),
    Δk=deepcopy(o.Δk),
    kb=deepcopy(o.kb),
    QA=deepcopy(o.QA),
    θmin=deepcopy(o.θmin),
    θmax=deepcopy(o.θmax),
    max_pump_switch=deepcopy(o.max_pump_switch),
    c_elec=deepcopy(o.c_elec),
    p_pv=deepcopy(o.p_pv),
    aic_tk=deepcopy(o.aic_tk),
    aic_pv=deepcopy(o.aic_pv)
)

@with_kw mutable struct OptResults
    q::Matrix{Float64}
    h_j::Matrix{Float64}
    h_tk::Union{Nothing, Matrix{Float64}}
    u_m::Union{Nothing, Matrix{Float64}}
    q⁺::Matrix{Float64}
    q⁻::Matrix{Float64}
    s::Matrix{Float64}
    θ::Matrix{Float64}
    θ⁺::Matrix{Float64}
    θ⁻::Matrix{Float64}
    z::Union{Nothing, Matrix{Float64}}
    p_pv::Union{Nothing, Vector{Float64}}
end

mutable struct ExtendedOptResults
    hyd_results::OptResults
    wq_results::Matrix{Float64}
end

Base.copy(res::OptResults) = OptResults(
    q=deepcopy(res.q),
    h_j=deepcopy(res.h_j),
    h_tk=deepcopy(res.h_tk),
    u_m=deepcopy(res.u_m),
    q⁺=deepcopy(res.q⁺),
    q⁻=deepcopy(res.q⁻),
    s=deepcopy(res.s),
    θ=deepcopy(res.θ),
    θ⁺=deepcopy(res.θ⁺),
    θ⁻=deepcopy(res.θ⁻),
    z=deepcopy(res.z),
    p_pv=deepcopy(res.p_pv)
)




"""
Function for making optimization parameters (hydraulic and water quality), which include:
    - state and control variable bounds
    - water quality discretization parameters
    - frictional loss formula
    - optimization objective

"""
function make_prob_data(network::Network, Δk, sim_days; pmin::Int64=15, pmax::Int64=200, Qmax_mul=1000, Qmin_mul=-1000, QA=false, quadratic_approx="relative", obj_type="AZP", max_pump_switch::Int64, c_elec::Union{Matrix{Float64}, Vector{Float64}}, p_pv::Union{Matrix{Float64}, Vector{Float64}})

    n_t = Int(get_hydraulic_time_steps(network, sim_days, Δk))
    sim_type = "hydraulic"
    sim_results = epanet_solver(network, sim_type; sim_days=sim_days, Δk=Δk)

    # h bounds at junctions
    j_demand = all(>(0), network.d, dims=2)
    Hmin_j = repeat([j ∈ j_demand ? pmin + network.elev[network.junction_idx[j]] : network.elev[network.junction_idx[j]] for j in 1:network.n_j], 1, n_t)
    Hmax_j = repeat([pmax + network.elev[network.junction_idx[j]] for j in 1:network.n_j], 1, n_t)

    # h bounds at tanks
    Hmin_tk = repeat(network.tank_min .+ network.elev[network.tank_idx], 1, n_t +1)
    Hmax_tk = repeat(network.tank_max .+ network.elev[network.tank_idx], 1, n_t + 1)
    tk_init = network.tank_init .+ network.elev[network.tank_idx]

    # q bounds across links
    v_init = Matrix(getfield(sim_results, :velocity))'
    v_max = vmax(network, v_init[2:end, :])
    link_area = (pi .* network.D .^ 2) ./ 4
    Qmin = -1 * v_max .* link_area .* 1000
    Qmax = v_max .* link_area .* 1000

    # q bounds for pumps
    if !isempty(network.pump_idx)
        for (i, p) ∈ enumerate(network.pump_idx)
            p = Polynomial([network.pump_C[i], network.pump_B[i], network.pump_A[i]])
            r = roots(p)
            r = r[r .> 0][1]
            Qmax[network.pump_idx, :] .= r .* 1000
            Qmin[network.pump_idx, :] .= 0
        end
    end

    # pump locations
    m_loc = findall(x -> x==1, network.B_pump)

    # frictional loss model
    if QA
        a, b = quadratic_app(network, v_max, quadratic_approx)
        θmin = (a .* abs.(Qmin) .^ 2 .+ b .* abs.(Qmin)) .* -1
        θmax = a .* Qmax .^ 2 .+ b .* Qmax
    else
        a, b = nothing, nothing
        θmin = (network.r .* Qmax .* abs.(Qmax) .^ (network.nexp .- 1)) .* -1
        θmax = network.r .* Qmax .* abs.(Qmax) .^ (network.nexp .- 1)
    end

    θmin[network.pump_idx, :] .= network.pump_C .* -1.5
    θmax[network.pump_idx, :] .= network.pump_C .* 1.5
    aic_tk, aic_pv = compute_annualized_costs()
    aic_tk = aic_tk*sim_days/365;
    aic_pv = aic_pv*sim_days/365;

    return OptParams(
        obj_type=obj_type,
        Qmin=Qmin,
        Qmax=Qmax,
        pmin=pmin,
        Hmin_j=Hmin_j,
        Hmax_j=Hmax_j,
        Hmin_tk=Hmin_tk,
        Hmax_tk=Hmax_tk,
        tk_init=tk_init,
        a=a,
        b=b,
        sim_days=sim_days,
        Δk=Δk,
        QA=QA,
        θmin=θmin,
        θmax=θmax,
        max_pump_switch=max_pump_switch,
        c_elec=c_elec,
        p_pv=p_pv,
        aic_tk=aic_tk,
        aic_pv=aic_pv
    )
end



"""
Determine the maximum v for a network
    vmul = multipliers to use
"""
function vmax(network, v_init; vmul::Vector{<:Real}=[1.5, 2, 3, 4, 5, 6])
    v_init = abs.(v_init)
    v_max = zeros(size(v_init, 1), size(v_init, 2))
    v_max[v_init.<0.5] .= vmul[1]
    v_max[0.5 .≤ v_init .< 1] .= vmul[2]
    v_max[1 .≤ v_init .< 2] .= vmul[3]
    v_max[2 .≤ v_init .< 3] .= vmul[4]
    v_max[3 .≤ v_init .< 4] .= vmul[5]
    v_max[4 .≤ v_init .< 5] .= vmul[6]
    return v_max
end



"""
Get quadratic approximation parameters
"""
function quadratic_app(network, v_max, quadratic_approx; ϵ=0.1)

    a = zeros(network.n_l, 1)
    b = zeros(network.n_l, 1)
    link_area = (pi .* network.D .^ 2) ./ 4
    Q = v_max .* link_area .* 1000 # convert to L/s

    if network.simtype == "H-W"

        r = network.r
        n = network.nexp[1]

        if quadratic_approx == "absolute"

            if findmax(Q) == Inf
                @error "Maximum flow value must be finite."
            end

            A1 = (Q .^ 5) ./ 5
            A2 = (Q .^ 3) ./ 3
            A3 = (Q .^ 4) ./ 4
            A4 = (Q .^ (3 + n)) ./ (3 + n)
            A5 = (Q .^ (2 + n)) ./ (2 + n)
        
            b = ((r .* (A5 .* A1 - A3 .* A4)) ./ (A2 .* A1 - A3 .^ 2))
            a = ((r .* A4) - (b .* A3)) ./ A1

        elseif quadratic_approx == "relative"

            function _k_eps(kk, ϵ)
                kk = kk[1]
                n = 1.852
                aa1 = (1 - kk .^ (5 - 2 * n)) / (5 - 2 * n)
                aa2 = (1 - kk .^ (3 - 2 * n)) / (3 - 2 * n)
                aa3 = (1 - kk .^ (4 - 2 * n)) / (4 - 2 * n)
                aa4 = (1 - kk .^ (3 - n)) / (3 - n)
                aa5 = (1 - kk .^ (2 - n)) / (2 - n)
                llb = (aa5 .* aa1 - aa4 .* aa3) ./ (aa2 .* aa1 - aa3 .^ 2)
                lla = (aa4 - llb .* aa3) ./ aa1
                z = lla^(n - 1) * llb^(2 - n) + (ϵ - 1) * (2 - n) * ((n - 1) / (2 - n))^(n - 1)
                return z
            end

            k0 = 1e-6
            k_eps(kk) = _k_eps(kk, ϵ)
        
            k = nlsolve(k_eps, [k0], autodiff=:forward).zero[1]
            a1 = (1 - k .^ (5 - 2 * n)) / (5 - 2 * n)
            a2 = (1 - k .^ (3 - 2 * n)) / (3 - 2 * n)
            a3 = (1 - k .^ (4 - 2 * n)) / (4 - 2 * n)
            a4 = (1 - k .^ (3 - n)) / (3 - n)
            a5 = (1 - k .^ (2 - n)) / (2 - n)
            lb = (a5 .* a1 - a4 .* a3) ./ (a2 .* a1 - a3 .^ 2)
            la = (a4 - lb .* a3) ./ a1
            a = r .* Q .^ (n - 2) * la
            b = r .* Q .^ (n - 1) * lb
            @assert all(0 .≤ a)
            @assert all(0 .≤ b)
        end

        a[network.valve_idx, :] .= network.r[network.valve_idx]
        b[network.valve_idx, :] .= 0
        a[network.pump_idx, :] .= 1e-4
        b[network.pump_idx, :] .= 0

        return a, b

    end

end




"""
Function for getting starting point values for optimal control problem
"""
function get_starting_point(network, opt_params)

    sim_type = "hydraulic"
    sim_results = epanet_solver(network, sim_type; sim_days=opt_params.sim_days, Δk=opt_params.Δk)
    h = Matrix(sim_results.head[:, 2:end])'
    q = Matrix(sim_results.flow[:, 2:end])'

    # initial flow values
    q_0 = q
    q⁺_0 = abs.(q_0); q⁺_0[q_0 .<= 0] .= 0
    q⁻_0 = abs.(q_0); q⁻_0[q_0 .>= 0] .= 0
    @assert(q_0 == q⁺_0 - q⁻_0)
    z_0 = zeros(size(q_0)); z_0[q_0 .< 0] .= 0; z_0[q_0 .> 0] .= 1

    # initial pump slack variables
    u_m_0 = zeros(network.n_m, size(q_0, 2))
    A = hcat(network.A12, network.A10_res, network.A10_tank)
    for i ∈ network.pump_idx
        node_start = findfirst(x -> x == -1, A[i, :])
        node_end = findfirst(x -> x == 1, A[i, :])
        u_m_0[findfirst(x -> x == i, network.pump_idx), :] = h[node_end, :] - h[node_start, :]
    end

    # initial head loss/gain values
    a, b, = opt_params.a, opt_params.b
    r, nexp = network.r, network.nexp
    θ⁺_0 = zeros(size(q_0))
    θ⁻_0 = zeros(size(q_0))
    for k ∈ 1:size(q, 2)
        # head loss across pipe and valve links
        for i ∈ vcat(network.pipe_idx, network.valve_idx)
            if opt_params.QA
                θ⁺_0[i, k] = a[i, k] * q⁺_0[i, k]^2 + b[i, k] * q⁺_0[i, k]
                θ⁻_0[i, k] = a[i, k] * q⁻_0[i, k]^2 + b[i, k] * q⁻_0[i, k]
            else
                θ⁺_0[i, k] = r[i] * q⁺_0[i, k]^nexp[i]
                θ⁻_0[i, k] = r[i] * q⁻_0[i, k]^nexp[i]
            end
        end
        # head gain across pump links
        for i ∈ network.pump_idx
            θ⁺_0[i, k] == -1 .* (network.pump_A[findfirst(x -> x == i, network.pump_idx)] * (q⁺_0[i, k] / 1000)^2 + network.pump_B[findfirst(x -> x == i, network.pump_idx)] * (q⁺_0[i, k] / 1000) + network.pump_C[findfirst(x -> x == i, network.pump_idx)]) + u_m_0[findfirst(x -> x == i, network.pump_idx), k]
            if z_0[i, k] == 0
                θ⁻_0[i, k] = u_m_0[findfirst(x -> x == i, network.pump_idx), k]
            end
        end
    end
    θ_0 = θ⁺_0 - θ⁻_0

    # initial head values
    h_j_0 = h[network.junction_idx, :]
    h_tk_0 = hcat(opt_params.tk_init,h[network.tank_idx, :]) #opt_params.tk_init


    return h_j_0, h_tk_0, q_0, q⁺_0, q⁻_0, z_0, θ_0, θ⁺_0, θ⁻_0, u_m_0
end




"""
    generate_demand_multipliers(year::Int; noise_std::Float64=0.04)

Returns a 24×365 vector of realistic water demand multipliers for the specified `year`.
Incorporates monthly scaling, weekly effects, and stochastic variation (default std = 4%).
"""
function generate_demand_multipliers(year::Int; noise_std::Float64=0.04, daily_pattern=[], weekly_pattern=[])
    # if available, provide the demand consumption pattern for an average day (daily_pattern) or an average week (weekly_pattern)

    # Define the base monthly multipliers (from Matrosov et al., Walsh et al.)
    monthly_multiplier = [ 0.92, 0.93, 0.96, 0.99, 1.03, 1.06, 1.10, 1.08, 1.02, 0.98, 0.95, 0.93 ]
    
    if isempty(weekly_pattern)
        if isempty(daily_pattern)
            # Simple weekly pattern (24x7 entries)
            weekly_pattern = [ ]
        else
            # compute weekly_pattern using provided daily_pattern
        end
    end

    #=if isempty(daily_pattern)
        # Simple diurnal pattern
        daily_pattern = [0.6, 0.5, 0.4, 0.4, 0.5, 0.8,
                1.2, 1.3, 1.1, 1.0, 1.0, 1.1,
                1.1, 1.0, 1.0, 1.1, 1.3, 1.5,
                1.4, 1.2, 1.0, 0.8, 0.7, 0.6]
    end=#

    # Create the date range
    days = Date(year):Day(1):Date(year,12,31)
    ndays = length(days)

    # Initialize result
    multipliers = Array{Float64}(undef, 24, ndays)

    for (i, day) in enumerate(days)
        # Get month and day-of-week (1 = Monday)
        m = month(day)
        dow = dayofweek(day)

        # Normalize profile to mean 1.0
        profile ./= mean(profile)

        # Add stochastic noise (Gaussian)
        noise = 1 .+ randn(24) .* noise_std

        # Total multiplier for the day
        multipliers[:, i] = monthly_multiplier[m] .* weekly_pattern[:, dow] .* noise
    end

    return multipliers
end



"""
Main function for solving the joint hydraulic and water quality optimization problem
"""
function optimize_hydraulic(network::Network, opt_params::OptParams, sim_days, Δk; problem="scheduling", solver="Gurobi", integer=true, warm_start=false, heuristic=false)

    ##### SET OPTIMIZATION PARAMETERS #####
    # unload network data
    net_name = network.name
    n_r = network.n_r
    n_j = network.n_j
    n_tk = network.n_tk
    n_n = network.n_n
    n_m = network.n_m
    n_v = network.n_v
    n_p = network.n_p
    n_l = network.n_l
    reservoir_idx = network.reservoir_idx
    junction_idx = network.junction_idx
    tank_idx = network.tank_idx
    pump_idx = network.pump_idx
    valve_idx = network.valve_idx
    pipe_idx = network.pipe_idx
    link_names = network.link_names
    node_names = network.node_names
    link_name_to_idx = network.link_name_to_idx
    node_name_to_idx = network.node_name_to_idx
    L_p = network.L[pipe_idx]
    D_p = network.D[pipe_idx]
    r = network.r
    nexp = network.nexp
    h0 = network.h0
    d = network.d
    A12 = network.A12
    A10_res = network.A10_res
    A10_tank = network.A10_tank
    A_inc = hcat(A12, A10_res, A10_tank)
    tk_elev = network.elev[tank_idx]
    tk_area = network.tank_area
    pump_A = network.pump_A
    pump_B = network.pump_B
    pump_C = network.pump_C
    # core_links = network.core_links
    pump_η = 0.78 # fixed pump efficiency

    # unload optimization parameters
    Qmin = opt_params.Qmin
    Qmax = opt_params.Qmax
    Hmin_j = opt_params.Hmin_j
    Hmax_j = opt_params.Hmax_j
    Hmin_tk = opt_params.Hmin_tk
    Hmax_tk = opt_params.Hmax_tk
    tk_init = opt_params.tk_init
    QA = opt_params.QA
    θmin = opt_params.θmin
    θmax = opt_params.θmax
    a = opt_params.a
    b = opt_params.b

    obj_type = opt_params.obj_type
    max_pump_switch = opt_params.max_pump_switch

    # simulation times
    n_t = Int(get_hydraulic_time_steps(network, sim_days, Δk)) #network.n_t

    # electricity costs and normalized (PV) production
    c_elec = opt_params.c_elec 
    pv_unit_prod = opt_params.p_pv
    aic_tk = opt_params.aic_tk
    aic_pv = opt_params.aic_pv

    # annualized CAPEX costs (pv & storage)
    #c_pv = opt_params.c_pv
    #c_tk = opt_params.c_tk

    # modify operational data times
    if size(h0, 2) != n_t
        print("h0 is...",h0)
        print("n_t is...",n_t)
        mult = n_t / size(h0, 2)
        if mult > 1
            h0 = repeat(h0, 1, Int(mult))
            d = repeat(d, 1, Int(mult))
        else
            @error "Operational data must be at least as long as the simulation time."
        end
    end

    # find junction, reservoir, and tank nodes
    junction_map = Dict(i => findall(A12[i, :].!=0) for i in 1:n_l)
    reservoir_map = Dict(i => findall(A10_res[i, :].!=0) for i in 1:n_l)
    tank_map = Dict(i => findall(A10_tank[i, :].!=0) for i in 1:n_l)
    link_junction_map = Dict(i => findall(A12'[i, :].!=0) for i in 1:n_j)
    link_tank_map = Dict(i => findall(A10_tank'[i, :].!=0) for i in 1:n_tk)


    ##### BUILD & SOLVE OPTIMIZATION MODEL #####

    if solver == "Gurobi"
        
        ### GUROBI
        model = direct_model(Gurobi.Optimizer())
        # model = Model(Gurobi.Optimizer)
        set_optimizer_attribute(model, "TimeLimit", 600) # 21600) # 6-hour time limit
        # set_optimizer_attribute(model,"Method", 2)
        # set_optimizer_attribute(model,"Presolve", 0)
        # set_optimizer_attribute(model,"Crossover", 0)
        # set_optimizer_attribute(model,"NumericFocus", 3)
        # set_optimizer_attribute(model,"NonConvex", 2)
        set_optimizer_attribute(model, "FeasibilityTol", 1e-4)
        set_optimizer_attribute(model, "IntFeasTol", 1e-4)
        set_optimizer_attribute(model, "OptimalityTol", 1e-4)
        set_optimizer_attribute(model, "MIPFocus", 1)
        set_optimizer_attribute(model, "MIPGap", 0.05)
        # set_optimizer_attribute(model, "Threads", 4)
        # for callback heuristic to work?
        # set_optimizer_attribute(model, "Heuristics", 1)
        if heuristic
            set_optimizer_attribute(model, "NoRelHeurTime", 60*15)
        end
        MOI.set(model, MOI.RawOptimizerAttribute("LazyConstraints"), 1)
        
        # set_silent(model)

    elseif solver == "Ipopt"

        ### IPOPT
        model = Model(Ipopt.Optimizer)
        # set_optimizer_attribute(model, "max_iter", 5000)
        set_optimizer_attribute(model, "warm_start_init_point", "yes")
        set_optimizer_attribute(model, "linear_solver", "ma57")
        # set_optimizer_attribute(model, "linear_solver", "spral")
        # set_optimizer_attribute(model, "linear_solver", "ma97")
        # set_attribute(model, "linear_solver", "pardiso")
        set_optimizer_attribute(model, "mu_strategy", "adaptive")
        set_optimizer_attribute(model, "mu_oracle", "quality-function")
        set_optimizer_attribute(model, "fixed_variable_treatment", "make_parameter")
        # set_optimizer_attribute(model, "tol", 1e-4)
        # set_optimizer_attribute(model, "constr_viol_tol", 1e-4)
        # set_optimizer_attribute(model, "fast_step_computation", "yes")
        set_optimizer_attribute(model, "print_level", 5)

        # @error "Optimization solver $solver has not been implemented in this work."

        # opt_results = ipopt_solver(network, opt_params, x_wq_0)


    elseif solver == "SCIP"

        ### SCIP
        model = Model(SCIP.Optimizer)
        set_optimizer_attribute(model, "limits/time", 3600.0) # 1-hour time limit
        set_attribute(model, "limits/gap", 0.05)

    else

        @error "Optimization solver $solver has not been implemented in this work."
        
    end

    current_incum = Ref(Inf)

    ### define variables

    # hydraulic variables
    @variable(model, Hmin_j[i, k] ≤ h_j[i=1:n_j, k=1:n_t] ≤ Hmax_j[i, k])
    @variable(model, h_tk[i=1:n_tk, k=1:n_t+1] ≥ Hmin_tk[i, k]) #≤ Hmax_tk[i, k])
    @variable(model, Qmin[i, k] ≤ q[i=1:n_l, k=1:n_t] ≤ Qmax[i, k])
    @variable(model, 0 ≤ q⁺[i=1:n_l, k=1:n_t])
    @variable(model, 0 ≤ q⁻[i=1:n_l, k=1:n_t])
    @variable(model, θ[i=1:n_l, k=1:n_t])
    @variable(model, θ⁺[i=1:n_l, k=1:n_t])  
    @variable(model, θ⁻[i=1:n_l, k=1:n_t])

    if solver ∈ ["Gurobi", "SCIP"]  && integer
        @variable(model, z[i=1:n_l, k=1:n_t], binary=true) # integer variables for pipe flow directions?
        # for i ∈ pump_idx
        #     fix.(z[i], 1; force=true)
        # end
    elseif solver ∈ ["Gurobi", "SCIP"] && !integer
        @variable(model, 0 ≤ z[i=1:n_l, k=1:n_t] ≤ 1)
        # @constraint(model, complementarity[i=1:n_l, k=1:n_t], z[i, k] * (1 - z[i, k]) == 0.0)
    else
        @variable(model, 0 ≤ z[i=1:n_l, k=1:n_t] ≤ 1)
        # @constraint(model, flow_complementarity[i=1:n_l, k=1:n_t], z[i, k] * (1 - z[i, k]) ≤ 1e-4)
    end

    if !isempty(pump_idx)
        @variable(model, 0 ≤ pump_switch[i=1:n_m, k=1:n_t-1] ≤ 1)
    end

    if problem == "planning"
        @variable(model, 0 ≤ pv_capacity) # installed PV capacity (number of PV units)
        @variable(model, 0 ≤ tk_capacity) # installed tank capacity (in m3)
        @variable(model, 0 ≤ pv_power_use[k=1:n_t]) # hourly PV power used for pumping (in kW)
        @constraint(model, maximum_pv_use[k=1:n_t], pv_power_use[k] ≤ pv_capacity*pv_unit_prod[k])
        @constraint(model, maximum_tk_level[i=1:n_tk, k=1:n_t+1], h_tk[i, k] ≤ Hmax_tk[i, k] + tk_capacity/(n_tk*tk_area[i]))
        # additional capacity is spread evenly over all tanks for now
    else
        @constraint(model,maximum_tk_level[i=1:n_tk, k=1:n_t+1], h_tk[i, k] ≤ Hmax_tk[i, k])
    end


    ### define constraints

    # initial conditions
    for i ∈ tank_idx
        fix.(h_tk[findfirst(x -> x == i, tank_idx), 1], tk_init[findfirst(x -> x == i, tank_idx)]; force=true)
    end

    # energy conservation
    if !isempty(tank_idx)
        @constraint(model, energy_conservation[i=1:n_l, k=1:n_t], θ[i, k] + sum(A12[i, j]*h_j[j, k] for j ∈ junction_map[i]) + sum(A10_res[i, j]*h0[j, k] for j ∈ reservoir_map[i]) + sum(A10_tank[i, j]*h_tk[j, k] for j ∈ tank_map[i]) == 0.0)
    else
        @constraint(model, energy_conservation[i=1:n_l, k=1:n_t], θ[i, k] + sum(A12[i, j]*h_j[j, k] for j ∈ junction_map[i]) + sum(A10_res[i, j]*h0[j, k] for j ∈ reservoir_map[i]) == 0.0)
    end

    # head loss/gain model constraints
    if problem == "scheduling"
        for k ∈ 1:n_t
            # head loss across pipe and valve links
            for i ∈ vcat(pipe_idx, valve_idx)
                if QA
                    @constraint(model, θ⁺[i, k] == a[i, k] * q⁺[i, k]^2 + b[i, k] * q⁺[i, k])
                    @constraint(model, θ⁻[i, k] == a[i, k] * q⁻[i, k]^2 + b[i, k] * q⁻[i, k])
                else
                    @constraint(model, θ⁺[i, k] == r[i] * q⁺[i, k]^nexp[i])
                    @constraint(model, θ⁻[i, k] == r[i] * q⁻[i, k]^nexp[i])
                end
            end
            # head gain across pump links
            for i ∈ pump_idx
                @constraint(model, θ⁺[i, k] == -1 .* (pump_A[findfirst(x -> x == i, pump_idx)] * (q⁺[i, k] / 1000)^2 + pump_B[findfirst(x -> x == i, pump_idx)] * (q⁺[i, k] / 1000) + pump_C[findfirst(x -> x == i, pump_idx)]) ) #+ u_m[findfirst(x -> x == i, pump_idx), k])
            end
        end    
    else
        for k ∈ 1:n_t
            # head loss across pipe and valve links
            for i ∈ vcat(pipe_idx, valve_idx)
                if Qmax[i, k] ≥ 0
                    @constraint(model, θ⁺[i, k] == q⁺[i, k]*(a[i,k]*Qmax[i,k] + b[i,k]) ) #a[i, k] * q⁺[i, k]^2 + b[i, k] * q⁺[i, k])
                else
                    @constraint(model, θ⁺[i, k] == 0)
                end
                if Qmin[i, k] ≤ 0
                    @constraint(model, θ⁻[i, k] == q⁻[i, k]*(a[i,k]*(-Qmin[i,k]) + b[i,k]) ) #a[i, k] * q⁻[i, k]^2 + b[i, k] * q⁻[i, k])
                else
                    @constraint(model, θ⁻[i, k] == 0)
                end
            end

            # head gain across pump links
            for i ∈ pump_idx
                #@constraint(model, θ⁺[i, k] == -1 .* (pump_A[findfirst(x -> x == i, pump_idx)] * (q⁺[i, k] / 1000)^2 + pump_B[findfirst(x -> x == i, pump_idx)] * (q⁺[i, k] / 1000) + pump_C[findfirst(x -> x == i, pump_idx)]) ) #+ u_m[findfirst(x -> x == i, pump_idx), k])
                #@constraint(model, θ⁺[i, k] ≤ -1 .* (pump_A[findfirst(x -> x == i, pump_idx)] * (q⁺[i, k] / 1000)^2 + pump_B[findfirst(x -> x == i, pump_idx)] * (q⁺[i, k] / 1000) + pump_C[findfirst(x -> x == i, pump_idx)]) ) 
                @constraint(model, θ⁺[i, k] ≤ -q⁺[i, k]/Qmax[i, k]*( pump_A[findfirst(x -> x == i, pump_idx)]*(Qmax[i, k] / 1000)^2 + pump_B[findfirst(x -> x == i, pump_idx)]*(Qmax[i, k] / 1000) ) - pump_C[findfirst(x -> x == i, pump_idx)] ) #+ u_m[findfirst(x -> x == i, pump_idx), k])
            end
        end  
        #=f(x) = -(pump_A[1]*(x/1000)^2 + pump_B[1]*(x/1000) + pump_C[1])
        x = 0:0.1:Qmax[pump_idx[1],1]  # Range from 0 to 1 in 0.01 states_to_plot
        y = f.(x)
        fig = Figure()
        ax = Axis(fig[1, 1], xlabel="x", ylabel="f(x)")
        lines!(ax, x, y)
        display(fig)
        g(x) = -x*( pump_A[1]*(Qmax[pump_idx[1],1]/1000)^2 + pump_B[1]*(Qmax[pump_idx[1],1]/1000) )/Qmax[pump_idx[1],1] - pump_C[1]
        y = g.(x)
        fig = Figure()
        ax = Axis(fig[1, 1], xlabel="x", ylabel="f(x)")
        lines!(ax, x, y)
        display(fig)=#
        #print("The maximum flow across the pump is ",Qmax[pump_idx[1],1])
    end

    # flow and head loss direction constraints
    @constraint(model, flow_value[i=1:n_l, k=1:n_t], q⁺[i, k] - q⁻[i, k] == q[i, k])
    @constraint(model, head_loss_value[i=1:n_l, k=1:n_t], θ⁺[i, k] - θ⁻[i, k] == θ[i, k])


    # complementarity constraints for flow direction: stopped here!
    if solver ∈ ["Gurobi", "SCIP"]
        @constraint(model, flow_direction_pos[i=1:n_l, k=1:n_t], q⁺[i, k] ≤ z[i, k] * Qmax[i, k])
        @constraint(model, flow_direction_neg[i=1:n_l, k=1:n_t], q⁻[i, k] ≤ (1 - z[i, k]) * abs(Qmin[i, k]))
    elseif solver == "Ipopt"
        @constraint(model, flow_direction[i=1:n_l, k=1:n_t], q⁺[i, k] * q⁻[i, k] ≤ 0)
    end
    
    # complementarity constraints for pump status and maximum number of pump switches
    if !isempty(pump_idx)
        if solver == "Gurobi"
            @constraint(model, pump_status_1[i=pump_idx, k=1:n_t],  θ⁻[i, k] ≤ 100*(1 - z[i, k]) )
            @constraint(model, pump_status_2[i=pump_idx, k=1:n_t],  θ⁻[i, k] ≥ -100*(1 - z[i, k]) )
            
            # maximum number of pump switches
            @constraint(model, max_pump_switch[i=1:n_m], sum(pump_switch[i, k] for k in 1:n_t-1) <= max_pump_switch)
            @constraint(model, max_pump_switch_ub[i=1:n_m, k=1:n_t-1], pump_switch[i, k] >= z[pump_idx[i], k+1] - z[pump_idx[i], k])  
            @constraint(model, max_pump_switch_lb[i=1:n_m, k=1:n_t-1], pump_switch[i, k] >= -(z[pump_idx[i], k+1] - z[pump_idx[i], k]))  # Lower bound for the absolute value
        elseif solver ∈ ["Ipopt", "SCIP"]
            @constraint(model, pump_status[i=pump_idx, k=1:n_t],  u_m[findfirst(x -> x == i, pump_idx), k] * q⁺[i, k] == 0)
        end
    end

    # tank balance
    if !isempty(tank_idx)
        @constraint(model, tank_balance[i=1:n_tk, k=1:n_t], h_tk[i, k+1] == h_tk[i, k] + sum(A10_tank[j, i]*(q[j, k] / 1000) for j ∈ link_tank_map[i]) * (Δk / tk_area[i]))
    end

    # mass conservation
    @constraint(model, mass_conservation[i=1:n_j, k=1:n_t], sum(A12'[i, j]*q[j, k] for j ∈ link_junction_map[i]) == d[i, k])

    #= flow bounds
    @constraint(model, q_bounds_up[i=1:n_l , k=1:n_t],  q[i, k] ≤ Qmax[i, k] )
    @constraint(model, q_bounds_lo[i=1:n_l , k=1:n_t],  Qmin[i, k] ≤ q[i, k] )
    @constraint(model, q_pos_bounds[i=1:n_l , k=1:n_t], 0 ≤ q⁺[i, k] )
    @constraint(model, q_neg_bounds[i=1:n_l , k=1:n_t], 0 ≤ q⁻[i, k] ) =#


    ### define objective functions
    if obj_type == "AZP"
        # insert code here...
    elseif obj_type == "cost"
        if problem == "scheduling"
            # use assumption of constant head gain
            @objective(model, Min, sum(-Δk/3600*c_elec[k]*9.81*(q⁺[i, k]/1000)*θ⁺[i, k]/pump_η for i ∈ pump_idx, k ∈ 1:n_t)) 
        else
            # according to Bonvin et al., a linear cost model λ[i]z[i,k] + μ[i]q[i,k], with λ and μ constant, is a good approx for an FSP
            # @constraint(model, no_power_export_bil[k=1:n_t], pv_power_use[k] ≤ -sum(Δk/3600*9.81*(q⁺[i, k]/1000).*θ⁺[i, k]/pump_η for i ∈ pump_idx) ) #Δk/3600*9.81/pump_η*sum(cb_q⁺[i, k]/1000*64 for i ∈ pump_idx) )
            @constraint(model, no_power_export_lin[k=1:n_t], pv_power_use[k] ≤ Δk/3600*9.81/pump_η*sum(q⁺[i, k]/1000*64 for i ∈ pump_idx) )
            # consider the impact of a no_power_export constraint: that means we have to pump throughout the day and never at night and will heavily constrain the feasibility of installed PV capacity
            # (we have to assume the energy is stored somewhere)
            @objective(model, Min, aic_tk*tk_capacity + aic_pv*pv_capacity + sum(c_elec[k]*( Δk/3600*9.81/pump_η*sum(q⁺[i, k]/1000*64 for i ∈ pump_idx) - pv_power_use[k] ) for k ∈ 1:n_t) ) 
        end
    else
        @objective(model, Min, 0.0)
    end
    # @objective(model, Min, sum(q[i, k] for i ∈ pump_idx, k ∈ 1:n_t))


    ### warm start optimization problem
    if warm_start
        h_j_0, h_tk_0, q_0, q⁺_0, q⁻_0, z_0, θ_0, θ⁺_0, θ⁻_0, u_m_0 = get_starting_point(network, opt_params)
        set_start_value.(h_j, h_j_0)
        set_start_value.(q⁺, q⁺_0)
        set_start_value.(q⁻, q⁻_0)
        if !isempty(tank_idx)
            set_start_value.(h_tk, h_tk_0)
        end
    end

    #=
    function optimize_hydraulic_fixed_schedule(cb_data::Gurobi.CallbackData, cb_where::Cint)

        if cb_where != Gurobi.GRB_CB_MIPSOL #&& cb_where != Gurobi.GRB_CB_MIPNODE
            return
        end

        if cb_where == Gurobi.GRB_CB_MIPNODE
            resultP = Ref{Cint}()
            Gurobi.GRBcbget(cb_data, cb_where, Gurobi.GRB_CB_MIPNODE_STATUS, resultP)
            if resultP[] != GRB_OPTIMAL
                return  # Solution is something other than optimal.
            end
        end

        # Otherwise, if we are at an integer feasible solution node, load the solution
        Gurobi.load_callback_variable_primal(cb_data, cb_where)
        z_fixed = [callback_value(cb_data, z[i, j]) for i in 1:size(z,1), j in 1:size(z,2)] #MOI.get(cb_data, MOI.CallbackVariablePrimal, z)
        # and define a new problem 

        ##### BUILD & SOLVE CALLBACK OPTIMIZATION MODEL #####
        cb_model = Model(Ipopt.Optimizer)
        set_optimizer_attribute(cb_model, "warm_start_init_point", "yes")
        #set_optimizer_attribute(cb_model, "linear_solver", "ma57")
        # set_optimizer_attribute(model, "linear_solver", "spral")
        # set_optimizer_attribute(model, "linear_solver", "ma97")
        # set_attribute(model, "linear_solver", "pardiso")
        set_optimizer_attribute(cb_model, "mu_strategy", "adaptive")
        set_optimizer_attribute(cb_model, "mu_oracle", "quality-function")
        set_optimizer_attribute(cb_model, "fixed_variable_treatment", "make_parameter")
        set_optimizer_attribute(cb_model, "tol", 1e-5)
        #set_optimizer_attribute(cb_model, "nlp_scaling_method", "gradient-based")
        # set_optimizer_attribute(model, "fast_step_computation", "yes")
        set_optimizer_attribute(cb_model, "print_level", 1)
        set_optimizer_attribute(cb_model, "max_cpu_time", Float64(1200))
        set_silent(cb_model)

        ### define variables

        # hydraulic variables
        @variable(cb_model, Hmin_j[i, k] ≤ cb_h_j[i=1:n_j, k=1:n_t] ≤ Hmax_j[i, k])
        @variable(cb_model, cb_h_tk[i=1:n_tk, k=1:n_t+1] ≥ Hmin_tk[i, k]) #≤ Hmax_tk[i, k])
        @variable(cb_model, Qmin[i, k] ≤ cb_q[i=1:n_l, k=1:n_t] ≤ Qmax[i, k])
        #@variable(cb_model, 0 ≤ cb_q⁺[i=1:n_l, k=1:n_t])
        #@variable(cb_model, 0 ≤ cb_q⁻[i=1:n_l, k=1:n_t])
        @variable(cb_model, cb_θ[i=1:n_l, k=1:n_t])
        #@variable(cb_model, cb_θ⁺[i=1:n_l, k=1:n_t])  
        #@variable(cb_model, cb_θ⁻[i=1:n_l, k=1:n_t])

        if problem == "planning"
            @variable(cb_model, 0 ≤ cb_pv_capacity) # installed PV capacity (number of PV units)
            @variable(cb_model, 0 ≤ cb_tk_capacity) # installed tank capacity (in m3)
            @variable(cb_model, 0 ≤ cb_pv_power_use[k=1:n_t]) # hourly PV power used for pumping (in kW)
            @constraint(cb_model, maximum_pv_use[k=1:n_t], cb_pv_power_use[k] ≤ cb_pv_capacity*pv_unit_prod[k])
            @constraint(cb_model, maximum_tk_level[i=1:n_tk, k=1:n_t+1], cb_h_tk[i, k] ≤ Hmax_tk[i, k] + cb_tk_capacity/(n_tk*tk_area[i]))
            # additional capacity is spread evenly over all tanks for now
        else
            @constraint(model,maximum_tk_level[i=1:n_tk, k=1:n_t+1], cb_h_tk[i, k] ≤ Hmax_tk[i, k])
        end


        ### define constraints

        # initial conditions
        for i ∈ tank_idx
            fix.(cb_h_tk[findfirst(x -> x == i, tank_idx), 1], tk_init[findfirst(x -> x == i, tank_idx)]; force=true)
        end

        # energy conservation
        if !isempty(tank_idx)
            @constraint(cb_model, energy_conservation[i=1:n_l, k=1:n_t], cb_θ[i, k] + sum(A12[i, j]*cb_h_j[j, k] for j ∈ junction_map[i]) + sum(A10_res[i, j]*h0[j, k] for j ∈ reservoir_map[i]) + sum(A10_tank[i, j]*cb_h_tk[j, k] for j ∈ tank_map[i]) == 0.0)
        else
            @constraint(cb_model, energy_conservation[i=1:n_l, k=1:n_t], cb_θ[i, k] + sum(A12[i, j]*cb_h_j[j, k] for j ∈ junction_map[i]) + sum(A10_res[i, j]*h0[j, k] for j ∈ reservoir_map[i]) == 0.0)
        end

        # head loss/gain model constraints
        #= if problem == "scheduling"
            for k ∈ 1:n_t
                # head loss across pipe and valve links
                for i ∈ vcat(pipe_idx, valve_idx)
                    if QA
                        @constraint(cb_model, cb_θ⁺[i, k] == a[i, k] * cb_q⁺[i, k]^2 + b[i, k] * cb_q⁺[i, k])
                        @constraint(cb_model, cb_θ⁻[i, k] == a[i, k] * cb_q⁻[i, k]^2 + b[i, k] * cb_q⁻[i, k])
                    else
                        @constraint(cb_model, cb_θ⁺[i, k] == r[i] * cb_q⁺[i, k]^nexp[i])
                        @constraint(cb_model, cb_θ⁻[i, k] == r[i] * cb_q⁻[i, k]^nexp[i])
                    end
                end
                # head gain across pump links
                for i ∈ pump_idx
                    @constraint(cb_model, cb_θ⁺[i, k] == -1 .* (pump_A[findfirst(x -> x == i, pump_idx)] * (cb_q⁺[i, k] / 1000)^2 + pump_B[findfirst(x -> x == i, pump_idx)] * (cb_q⁺[i, k] / 1000) + pump_C[findfirst(x -> x == i, pump_idx)]) ) #+ u_m[findfirst(x -> x == i, pump_idx), k])
                end
            end    =#
        # else
        for k ∈ 1:n_t
            # head loss across pipe and valve links
            for i ∈ vcat(pipe_idx, valve_idx)
                if Qmax[i, k] > 0
                    @constraint(cb_model, cb_θ[i, k] == cb_q[i, k]*(a[i,k]*Qmax[i,k] + b[i,k]) )
                elseif Qmin[i, k] < 0
                    @constraint(cb_model, cb_θ[i, k] == cb_q[i, k]*(-a[i,k]*Qmin[i,k] + b[i,k]) )
                else
                    @constraint(cb_model, cb_θ[i, k] == 0)
                end
                #=if Qmax[i, k] ≥ 0
                    @constraint(cb_model, cb_θ⁺[i, k] == cb_q⁺[i, k]*(a[i,k]*Qmax[i,k] + b[i,k]) ) #a[i, k] * q⁺[i, k]^2 + b[i, k] * q⁺[i, k])
                else
                    @constraint(cb_model, cb_θ⁺[i, k] == 0)
                end
                if Qmin[i, k] ≤ 0
                    @constraint(cb_model, cb_θ⁻[i, k] == cb_q⁻[i, k]*(a[i,k]*(-Qmin[i,k]) + b[i,k]) ) #a[i, k] * q⁻[i, k]^2 + b[i, k] * q⁻[i, k])
                else
                    @constraint(cb_model, cb_θ⁻[i, k] == 0)
                end=#
            end

            # head gain across pump links
            for i ∈ pump_idx
                @constraint(cb_model, cb_θ[i, k] ≤ -1 .* (pump_A[findfirst(x -> x == i, pump_idx)] * (cb_q[i, k] / 1000)^2 + pump_B[findfirst(x -> x == i, pump_idx)] * (cb_q[i, k] / 1000) + pump_C[findfirst(x -> x == i, pump_idx)]) + 100*(1 - z_fixed[i, k]) ) #+ u_m[findfirst(x -> x == i, pump_idx), k])
                @constraint(cb_model, cb_θ[i, k] ≥ -1 .* (pump_A[findfirst(x -> x == i, pump_idx)] * (cb_q[i, k] / 1000)^2 + pump_B[findfirst(x -> x == i, pump_idx)] * (cb_q[i, k] / 1000) + pump_C[findfirst(x -> x == i, pump_idx)]) - 100*(1 - z_fixed[i, k]) ) #+ u_m[findfirst(x -> x == i, pump_idx), k])
                #@constraint(cb_model, cb_θ⁺[i, k] == -1 .* (pump_A[findfirst(x -> x == i, pump_idx)] * (cb_q⁺[i, k] / 1000)^2 + pump_B[findfirst(x -> x == i, pump_idx)] * (cb_q⁺[i, k] / 1000) + pump_C[findfirst(x -> x == i, pump_idx)]) ) #+ u_m[findfirst(x -> x == i, pump_idx), k])
                ##@constraint(cb_model, cb_θ[i, k] ≤ -cb_q[i, k]/Qmax[i, k]*( pump_A[findfirst(x -> x == i, pump_idx)]*(Qmax[i, k] / 1000)^2 + pump_B[findfirst(x -> x == i, pump_idx)]*(Qmax[i, k] / 1000) ) - pump_C[findfirst(x -> x == i, pump_idx)] + 100*(1 - z_fixed[i, k]) ) #+ u_m[findfirst(x -> x == i, pump_idx), k])
                #@constraint(cb_model, cb_θ⁺[i, k] ≤ -cb_q⁺[i, k]/Qmax[i, k]*( pump_A[findfirst(x -> x == i, pump_idx)]*(Qmax[i, k] / 1000)^2 + pump_B[findfirst(x -> x == i, pump_idx)]*(Qmax[i, k] / 1000) ) - pump_C[findfirst(x -> x == i, pump_idx)] ) #+ u_m[findfirst(x -> x == i, pump_idx), k])
            end
        end  
        # end

        # flow and head loss direction constraints
        #@constraint(cb_model, flow_value[i=1:n_l, k=1:n_t], cb_q⁺[i, k] - cb_q⁻[i, k] == cb_q[i, k])
        #@constraint(cb_model, head_loss_value[i=1:n_l, k=1:n_t], cb_θ⁺[i, k] - cb_θ⁻[i, k] == cb_θ[i, k])
        #@constraint(cb_model, flow_direction_pos[i=1:n_l, k=1:n_t], cb_q⁺[i, k] ≤ z_fixed[i, k] * Qmax[i, k])
        #@constraint(cb_model, flow_direction_neg[i=1:n_l, k=1:n_t], cb_q⁻[i, k] ≤ (1 - z_fixed[i, k]) * abs(Qmin[i, k]))
        @constraint(cb_model, flow_direction_pos[i=pump_idx, k=1:n_t], cb_q[i, k] ≤ z_fixed[i, k] * Qmax[i, k])
        @constraint(cb_model, flow_direction_neg[i=pump_idx, k=1:n_t], cb_q[i, k] ≥ (1 - z_fixed[i, k]) * Qmin[i, k])
        
        # complementarity constraints for pump status 
        #= if !isempty(pump_idx)
            @constraint(cb_model, pump_status_1[i=pump_idx, k=1:n_t],  cb_θ⁻[i, k] ≤ 100*(1 - z_fixed[i, k]) )
            @constraint(cb_model, pump_status_2[i=pump_idx, k=1:n_t],  cb_θ⁻[i, k] ≥ -100*(1 - z_fixed[i, k]) )
        end =#

        # tank balance
        if !isempty(tank_idx)
            @constraint(cb_model, tank_balance[i=1:n_tk, k=1:n_t], cb_h_tk[i, k+1] == cb_h_tk[i, k] + sum(A10_tank[j, i]*(cb_q[j, k] / 1000) for j ∈ link_tank_map[i]) * (Δk / tk_area[i]))
        end

        # mass conservation
        @constraint(cb_model, mass_conservation[i=1:n_j, k=1:n_t], sum(A12'[i, j]*cb_q[j, k] for j ∈ link_junction_map[i]) == d[i, k])

        ### define objective functions
        if obj_type == "AZP"
            # insert code here...
        elseif obj_type == "cost"
            if problem == "scheduling"
                # use assumption of constant head gain
                @objective(cb_model, Min, sum(-Δk/3600*c_elec[k]*9.81*(cb_q[i, k]/1000)*cb_θ[i, k]/pump_η for i ∈ pump_idx, k ∈ 1:n_t)) 
            else
                #@constraint(cb_model, no_power_export[k=1:n_t], cb_pv_power_use[k] ≤ -sum(Δk/3600*9.81*(cb_q[i, k]/1000).*cb_θ[i, k]/pump_η for i ∈ pump_idx) ) #Δk/3600*9.81/pump_η*sum(cb_q⁺[i, k]/1000*64 for i ∈ pump_idx) )
                #@objective(cb_model, Min, aic_tk*cb_tk_capacity + aic_pv*cb_pv_capacity + sum(c_elec[k]*(-Δk/3600*sum(9.81*(cb_q[i, k]/1000).*cb_θ[i, k]/pump_η for i ∈ pump_idx) - cb_pv_power_use[k] for k ∈ 1:n_t)) ) 
                @objective(cb_model, Min, aic_tk*cb_tk_capacity + aic_pv*cb_pv_capacity + sum(c_elec[k]*( Δk/3600*9.81/pump_η*sum(cb_q[i, k]/1000*64 for i ∈ pump_idx) - cb_pv_power_use[k] ) for k ∈ 1:n_t) ) 
                #@constraint(cb_model, no_power_export[k=1:n_t], cb_pv_power_use[k] ≤ -Δk/3600*9.81/pump_η*sum(cb_q[i, k]/1000*64 for i ∈ pump_idx) )
            end
            # + new solution must improve on current incumbent
            if current_incum[] ≠ Inf
                @constraint(cb_model, improve_incumbent, aic_tk*cb_tk_capacity + aic_pv*cb_pv_capacity + sum( sum(-Δk/3600*c_elec[k]*9.81*(cb_q[i, k]/1000)*cb_θ[i, k]/pump_η for i ∈ pump_idx) - cb_pv_power_use[k] for k ∈ 1:n_t) ≤ current_incum[] ) 
                #@constraint(cb_model, improve_incumbent, aic_tk*cb_tk_capacity + aic_pv*cb_pv_capacity + sum(c_elec[k]*( -Δk/3600*9.81/pump_η*sum(cb_q[i, k]/1000*64 for i ∈ pump_idx) - cb_pv_power_use[k] ) for k ∈ 1:n_t) ≤ current_incum[] ) 
            end
            #end
        else
            @objective(cb_model, Min, 0.0)
        end
        

        ### solve optimization problem
        optimize!(cb_model)
        solution_summary(cb_model)
        term_status = termination_status(cb_model)
        println(term_status)
        accepted_status = [LOCALLY_SOLVED; ALMOST_LOCALLY_SOLVED; OPTIMAL; ALMOST_OPTIMAL] #;TIME_LIMIT]
        
        #println(all_variables(model))
        if term_status ∈ accepted_status # == OPTIMAL
            # Optionally: register new incumbent (not always trivial in Gurobi)
            println("Feasible integer assignment!") 
            println("The current incumbent solution is ",current_incum[])
            if objective_value(cb_model) ≤ current_incum[]
                println("Update incumbent: ",objective_value(cb_model))
                current_incum[] = objective_value(cb_model)
                q_fixed=value.(cb_q); 
                q⁺_fixed=max.(value.(cb_q),0); q⁻_fixed=max.(-value.(cb_q),0); 
                θ_fixed=value.(cb_θ); #θ⁺_fixed=value.(θ⁺); θ⁻_fixed=value.(θ⁻);
                #h_j_fixed=value.(cb_h_j); h_tk_fixed=value.(cb_h_tk); u_m_fixed=zeros(n_m,n_t); s_fixed=zeros(n_l,n_t); 
                tk_capacity_fixed=value.(cb_tk_capacity); pv_capacity_fixed=value.(cb_pv_capacity); pv_power_use_fixed=value.(cb_pv_power_use);
                println("Fixed values assigned.")

                #=for k in 1:n_t #i in pump_idx, 
                    println([q_fixed[pump_idx[1], k]/1000,θ_fixed[pump_idx[1], k],pv_power_use_fixed[k],sum(Δk/3600*9.81*(q_fixed[i, k]/1000).*θ_fixed[i, k]/pump_η for i ∈ pump_idx)])
                    #println(z_fixed[i, k])
                end
                pump_head_gain_res = zeros(length(pump_idx), n_t)
                for i in 1:length(pump_idx), k in 1:n_t
                    pump_head_gain_res[i,k] = θ_fixed[pump_idx[i],k] + (pump_A[i] * (q_fixed[pump_idx[i],k] / 1000)^2 + pump_B[i] * (q_fixed[pump_idx[i],k] / 1000) + pump_C[i])
                end
                println(pump_head_gain_res)=#

                MOI.submit(model, MOI.HeuristicSolution(cb_data), vcat(vec(q),vec(q⁺),tk_capacity,pv_capacity,pv_power_use), vcat(vec(q_fixed),vec(q⁺_fixed),tk_capacity_fixed,pv_capacity_fixed,pv_power_use_fixed))
                #=for i in 1:n_l, k in 1:n_t
                    MOI.submit(model, MOI.HeuristicSolution(cb_data), q[i,k], q_fixed[i,k])
                end=#
                #=for x in all_variables(model)
                    MOI.submit(model, MOI.HeuristicSolution(cb_data), x, value.(x))
                end=#
            else
                con = @build_constraint(sum(z[i,k]*(1 - 2*z_fixed[i,k]) for i in pump_idx, k in 1:n_t) >= 1)
                println("Adding cut $(con)")
                MOI.submit(model, MOI.LazyConstraint(cb_data), con)
            end
        else
            # The integer assignment is not feasible: cut it off
            con = @build_constraint(sum(z[i,k]*(1 - 2*z_fixed[i,k]) for i in pump_idx, k in 1:n_t) >= 1)
            println("Adding cut $(con)")
            MOI.submit(model, MOI.LazyConstraint(cb_data), con)
            
            #=for i in pump_idx, k in 1:n_t
                println(z_fixed[i, k])
            end
            q_fixed=value.(cb_q); θ_fixed=value.(cb_θ);
            pump_head_gain_res = zeros(length(pump_idx), n_t)
            for i in 1:length(pump_idx), k in 1:n_t
                pump_head_gain_res[i,k] = θ_fixed[pump_idx[i],k] + (pump_A[i] * (q_fixed[pump_idx[i],k] / 1000)^2 + pump_B[i] * (q_fixed[pump_idx[i],k] / 1000) + pump_C[i])
            end
            println(pump_head_gain_res)=#
        end
        
    end

    ### set callback function
    println(typeof(model))
    MOI.set(model, Gurobi.CallbackFunction(), optimize_hydraulic_fixed_schedule)
    #set_attribute(model, MOI.LazyConstraintCallback(), optimize_hydraulic_fixed_schedule)
    #set_attribute(model, MOI.HeuristicCallback(), optimize_hydraulic_fixed_schedule)
    #MOI.set(model, MOI.UserCutCallback(), (callback_data) -> optimize_hydraulic_fixed_schedule(network, opt_params, sim_days, Δk, callback_data, model; problem="planning", solver="Gurobi", warm_start=false, heuristic=false))
    =#

    
    ### solve optimization problem
    optimize!(model)
    solution_summary(model)
    term_status = termination_status(model)
    print(term_status)
    accepted_status = [LOCALLY_SOLVED; ALMOST_LOCALLY_SOLVED; OPTIMAL; ALMOST_OPTIMAL; TIME_LIMIT]
    
    if term_status ∉ accepted_status

        @error "Optimization problem did not converge. Please check the model formulation and solver settings."

        if termination_status(model) ∈ [INFEASIBLE; INFEASIBLE_OR_UNBOUNDED]
            
            println("Model is infeasible.")
            println("Model is infeasible. Computing IIS...")
            #=compute_conflict!(model)

            # print conflicting constraints
            #conflict_constraint_list = ConstraintRef[]
            for (F, S) in list_of_constraint_types(model)
                for con in all_constraints(model, F, S)
                    if MOI.get.(model, MOI.ConstraintConflictStatus(), con) == MOI.IN_CONFLICT
                        #push!(conflict_constraint_list, con)
                        println(con)
                    end
                end
            end=#
            
        end

        return OptResults(
            q=zeros(n_l, n_t),
            h_j=zeros(n_j, n_t),
            h_tk=zeros(n_tk, n_t),
            u_m=zeros(n_m,n_t),
            q⁺=zeros(n_l, n_t),
            q⁻=zeros(n_l, n_t),
            θ=zeros(n_l, n_t),
            θ⁺=zeros(n_l, n_t),
            θ⁻=zeros(n_l, n_t),
            z=zeros(n_l, n_t),
            p_pv=zeros(n_t),
        )

    else
        if term_status == TIME_LIMIT
            print("Maximum time limit reached. Returning best incumbent.")
        end

        ### extract results`
        return OptResults(
            q=value.(q),
            h_j=value.(h_j),
            h_tk=value.(h_tk),
            u_m=zeros(n_m,n_t), #value.(u_m),
            q⁺=value.(q⁺),
            q⁻=value.(q⁻),
            s=zeros(n_l,n_t), #value.(s),
            θ=value.(θ),
            θ⁺=value.(θ⁺),
            θ⁻=value.(θ⁻),
            z=value.(z),
            p_pv=value.(pv_power_use),
            )
    end
    
end

