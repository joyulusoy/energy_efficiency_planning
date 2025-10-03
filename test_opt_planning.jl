##### Optimal planning (linearized energy conservation constraints) #####

##### Load dependencies and network data, and optimization parameters #####
using energy_efficiency_planning
using Revise
using Plots
using CSV, DataFrames
using Dates
using HTTP, JSON3

# load network data
net_name = "Net1" #"Richmond" # "Threenode", "Net1", "Net3", "2loopsNet", "Net25", "modena", "BWFLnet", "L-town"
network = load_network(net_name);

# network layout
fig1 = plot_network_layout(network; pumps=true, legend=true, legend_pos=:lc, fig_size=(600, 450), save_fig=false)
display(fig1)

# create optimization parameters
sim_days = 100
Δk = 60 * 60
QA = true
obj_type = "cost" # available objective functions: "cost", "AZP"
max_pump_switch = 5*sim_days
pmin = 5

# define & load electricity tariff profile, PV power production profile
electricity_tariff = "user-defined" #"constant" # 
if electricity_tariff == "constant"
    c_elec = ones(network.n_t,1)
else
    # "user-defined" tariffs (in GBP/kWh) are extracted from Nord Pool UK prices
    # see https://data.nordpoolgroup.com/auction/n2ex/prices?deliveryDate=2024-12-13&currency=GBP&aggregation=DeliveryPeriod&deliveryAreas=UK 
    # - tariff_1 corresponds to the 13.12.2024 
    # --- select a year ---

    planning_year = 2023;

    # --- plot different tariff rates for the selected year ---
    plot_rates(["flexible"; "cosy"; "agile"], planning_year; week=1)
    
    # --- select a tariff and load rates ---
    tariff = "cosy"; # "agile"; #"flexible"; # 
    #df = CSV.read(["electricity_tariffs/" * tariff * ".csv"], DataFrame)  # Load the CSV file into a DataFrame
    c_elec = load_rates(tariff,planning_year)/100; #df.hourly_electricity_tariff
    c_elec = c_elec[1:2:end-1,1:sim_days]; #use only first #sim_days days
    c_elec = c_elec[:]

    # --- select a PV configuration and load rates ---
    p_PV = load_unit_PV_prod(planning_year)/1000; #(kW)
    p_PV = p_PV[:,1:sim_days];
    p_PV = p_PV[:]
    plot_unit_PV_prod(planning_year; week=1)
end

opt_params = make_prob_data(network, Δk, sim_days; pmin, QA=QA, obj_type=obj_type, max_pump_switch=max_pump_switch, c_elec=c_elec, p_pv=p_PV);

# run optimization solver
cpu_time = @elapsed begin
    solver = "Gurobi" # "Gurobi", "Ipopt"
    heuristic = false
    integer = true
    warm_start = false
    opt_results = optimize_hydraulic(network, opt_params, sim_days, Δk; problem="planning", solver="Gurobi", integer=true)
end 

h_tk = opt_results.h_tk;
q = opt_results.q;

###### plotting functions #####
# Plot optimization results
fig2 = plot_timeseries_opt(network, opt_results, "pumps"; sim_days=7, Δk=Δk, fig_size=(600, 450), save_fig=false)
fig3 = plot_timeseries_opt(network, opt_results, "tanks"; sim_days=7, Δk=Δk, fig_size=(600, 250), save_fig=false)
display(fig2)
display(fig3)

# once the planning problem has been solved, fix the design and solve the scheduling problem to validate costs
