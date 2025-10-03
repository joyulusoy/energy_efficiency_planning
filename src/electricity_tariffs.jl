"""
Collection of functions for analysing electricity tariffs
"""

using PyCall
using LinearAlgebra
using SparseArrays
using CSV, DataFrames, Dates, Statistics
using GraphPlot
using Graphs
using GraphMakie
using CairoMakie
using Colors
using ColorSchemes
using LaTeXStrings
using JSON3, HTTP


function load_rates(tariff::String, year::Int)

    # --- Load CSV file ---
    df = CSV.read(["electricity_tariffs/" * tariff * "_electricity_averaged.csv"], DataFrame)
    df.date = DateTime.(df.date, dateformat"dd/mm/yyyy HH:MM:SS")
    
    # --- Filter to selected year ---
    start_date = DateTime(year, 1, 1)
    end_date = DateTime(year + 1, 1, 1)
    df = filter(row -> start_date <= row.date < end_date, df)
    #println(tariff, " electricity rates for the year ", year, " are ", df)

    # --- Prepare time axis ---
    days = collect(Date(start_date):Day(1):Date(end_date - Day(1)))
    times = collect(Time(0,0,0):Minute(30):Time(23,30,0))
    
    # --- Initialize empty matrix rate ---
    if isleapyear(year)
        rates = fill(NaN, 48, 366)
    else
        rates = fill(NaN, 48, 365)
    end

    # --- Fill matrix ---
    current_rate = df[1,:].rate
    start_day_idx = findfirst(x -> x == Date(df[1,:].date), days)
    start_time_idx = findfirst(x -> x == Time(df[1,:].date), times)

    for tariff_change in eachrow(df)
        end_day_idx = findfirst(x -> x == Date(tariff_change.date), days)
        end_time_idx = findfirst(x -> x == Time(tariff_change.date), times)
        
        if end_day_idx == start_day_idx
            rates[start_time_idx:end_time_idx,start_day_idx] .= current_rate;
        elseif end_day_idx > start_day_idx
            rates[start_time_idx:end,start_day_idx] .= current_rate;
            rates[1:end_time_idx,end_day_idx] .= current_rate;
            rates[:,start_day_idx+1:end_day_idx-1] .= current_rate;
        #=rates[:, findall(x -> x < Date(tariff_change.date) && x > prev_date, days)] .= current_rate
        rates[findall(x -> x < Time(tariff_change.date) && x >= Time(prev_date), times), findfirst(x -> x == Date(tariff_change.date), days)] .= prev_rate
        rates[findall(x -> x >= Time(tariff_change.date), times), findfirst(x -> x == Date(tariff_change.date), days)] .= tariff_change.rate =#
        else 
            println("Error: the end_day_idx can't be smaller than the start_day_idx.")
        end

        current_rate = tariff_change.rate
        start_day_idx = findfirst(x -> x == Date(tariff_change.date), days)
        start_time_idx = findfirst(x -> x == Time(tariff_change.date), times)
    end

    rates[start_time_idx:end,start_day_idx] .= current_rate;
    rates[:,start_day_idx+1:end] .= current_rate;

    #=rates[:, findall(x -> x > Date(prev_date), days)] .= prev_rate
    rates[findall(x -> x >= Time(prev_date), times), findfirst(x -> x == Date(prev_date), days)] .= prev_rate=#
    
    #=elseif tariff == "cosy"
    elseif tariff == "agile"
        for tariff_change in eachrow(df)
            rates[:, findall(x -> x < Date(tariff_change.date) && x > prev_date, days)] .= prev_rate
            rates[findall(x -> x < Time(tariff_change.date), times), findfirst(x -> x == Date(tariff_change.date), days)] .= prev_rate
            rates[findall(x -> x >= Time(tariff_change.date), times), findfirst(x -> x == Date(tariff_change.date), days)] .= tariff_change.rate
            prev_rate = tariff_change.rate
            prev_date = tariff_change.date
        end
    end=#

    return rates

end

function plot_rates(tariffs::Vector{String}, year::Int; day=[], week=[])
    # plots the rates corresponding to the selected tariffs over a given year, 
    # zooming in on a specified day or week
    
    # --- Set up the time axis ---
    timestamps = DateTime(year):Minute(30):DateTime(year,12,31,23,30)
        
    # --- Initialize the plot ---
    fig = Figure(size = (1000, 600))
    ax = Axis(fig[1, 1]; title = "Tariff rates for year", xlabel = "Time", ylabel = "Rate")

    if !isempty(day) 
        timestamps = timestamps[(day-1)*48+1:day*48];
    elseif !isempty(week) 
        timestamps = timestamps[(week-1)*48*7+1:week*48*7];
    end

    for tariff in tariffs
        # --- load tariff data ---
        rates = load_rates(tariff, year)

        if !isempty(day) 
            rates = rates[:,day];
        elseif !isempty(week) 
            rates = rates[:,(week-1)*7+1:week*7];
        end

        # --- flatten rates matrix into a vector ---
        rates = vec(rates)

        # --- plot rates ---
        lines!(ax, timestamps, rates, label = tariff)
    end

    # --- add legend (to top right) and display figure
    axislegend(ax; position = :rt)  
    display(fig)
end

# 
function load_unit_PV_prod(year::Int; lat=51.42314, lon=-2.624621)
    # from https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis/pvgis-tools/hourly-radiation_en
    # outputs of PVGIS (by default, we use the location of the BW headquarters):
    # time [UTC]
    # P [W] - PV power output (if requested)
    # G(i) [W/m2] - Global in-plane irradiance (if radiation components are not requested
    # Gb(i) [W/m2] - Direct in-plane irradiance (if radiation components are requested)
    # Gd(i) [W/m2] - Diffuse in-plane irradiance (if radiation components are requested)
    # Gr(i) [W/m2] - Reflected in-plane irradiance (if radiation components are requested)
    # H_sun [°] - Sun height (elevation)
    # T2m [°C] - Air temperature
    # WS10m [m/s] - Wind speed at 10m

    url = "https://re.jrc.ec.europa.eu/api/seriescalc"
    query = [
        "lat=$lat",
        "lon=$lon",
        "startyear=$year",
        "endyear=$year",
        "outputformat=json",
        "pvcalculation=1",         # Enable PV power output
        "peakpower=1",             # 1 kWp
        "optimalangles=1",         # Optimized tilt/azimuth
        "loss=14"                  # Default system losses
    ]

    full_url = "$url?" * join(query, "&")
    #print(full_url)

    # === Get data from API and convert to DataFrame ===
    response = HTTP.get(full_url)
    data = JSON3.read(String(response.body))
    hourly_data = DataFrame(data["outputs"]["hourly"])

    # === Extract PV power output ===
    power = hourly_data.P

    if isleapyear(year)
        power = reshape(power, 24, 366)
    else
        power = reshape(power, 24, 365)
    end

    return power
    
end

function plot_unit_PV_prod(year::Int; lat=51.42314, lon=-2.624621, day=[], week=[])
    # plots the rates corresponding to the selected tariffs over a given year, 
    # zooming in on a specified day or week
    
    # --- Set up the time axis ---
    timestamps = DateTime(year):Hour(1):DateTime(year,12,31,23,30)
        
    # --- Initialize the plot ---
    fig = Figure(size = (1000, 600))
    ax = Axis(fig[1, 1]; title = "Unit PV power production for (lat=$(lat), lon=$(lon))", xlabel = "Time", ylabel = "Power (kW)")

    if !isempty(day) 
        timestamps = timestamps[(day-1)*24+1:day*24];
    elseif !isempty(week) 
        timestamps = timestamps[(week-1)*24*7+1:week*24*7];
    end

    # --- load power data ---
    power = load_unit_PV_prod(year; lat=lat, lon=lon)

    if !isempty(day) 
        power = power[:,day];
    elseif !isempty(week) 
        power = power[:,(week-1)*7+1:week*7];
    end

    # --- flatten rates matrix into a vector ---
    power = vec(power)

    # --- plot rates ---
    lines!(ax, timestamps, power, label="year=$year")

    # --- add legend (to top right) and display figure
    axislegend(ax; position = :rt)  
    display(fig)
end

function compute_annualized_costs(; wacc=0.017, crp_tk=50, crp_pv=20, unit_capex_pv=1000)
    # wacc = weighted average capital costs
    # crp = capital recovery period
    # aic = annualized investment costs
    # capex = unit capex per m3 (tank) & kW (PV)
    
    # ground storage tank civil works and equipment cost unit (in euro/m3) functions (for a single tank unit)
    # derived from European engineering-based benchmarks from the literature~\cite{marchionni2015,marchionni2016}
    capex_tk(V) = 2388*V^(1-0.38) + 11709*V^(1-0.7)
    # linearize tank unit cost over the range 40:150 m3
    unit_capex_tk = (capex_tk(150)-capex_tk(40))/(150-40) 
    annual_factor_tk = wacc>0 ? wacc / (1 - (1 + wacc)^-crp_tk) : 1.0
    aic_tk = unit_capex_tk * annual_factor_tk;
    
    annual_factor_pv = wacc>0 ? wacc / (1 - (1 + wacc)^-crp_pv) : 1.0
    aic_pv = unit_capex_pv * annual_factor_pv;
    
    return aic_tk, aic_pv
end

# need to code a function to compute for which days the optimization needs to be run