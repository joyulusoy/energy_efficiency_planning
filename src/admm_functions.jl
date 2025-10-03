################## Functions for ADMM ##################

function adjust_data_for_MPC( auxdata, t*dtm, dtm, 1 )
    return auxdata
end

function make_var_and_cons_bounds_admm(network, params)
    return params
end       

function add_matrices_admm_constraints(network, params)
    return params
end

function solve_primal_update( x, y, z, lambda_y, lambda_z, network, params, rho )
    # implement solution of primal update problem (solved separately for each individual time step)

    
    info.status = 0
    return x, info
end

function nlp_obj_NC( x, auxdata )
    return 0
end

function make_var_and_cons_bounds_admm_aux(network, params)
    return params
end   

function add_matrices_admm_aux_constraints(network, params)
    return params
end

function solve_admm_aux_update( xk, yk, zk, lambda_yk, lambda_zk, temp_data )
    info.status = 0
    return y, z, info
end

function extract_network_params_timestep( network, opt_params, t, Δk, horizon, n_t )

    network_t = copy(network); 
    params_t = copy(opt_params);
    network_t.h0 = network_t.h0[:,t]
    network_t.d = network_t.d[:,d]
    params_t.Hmin = opt_params.Hmin[:,t]

    #=a = repmat( net_data.a , 1 , 2 );              
    b = repmat( net_data.b , 1 , 2 );               
    c = repmat( net_data.c , 1 , 2 );   
    ResCoeff = repmat( net_data.ResCoeff , 1 , 2 );  
    Q_max = repmat( net_data.Q_max , 1 , 2 );       
    Q_min = repmat( net_data.Q_min , 1 , 2 );       
    tou = repmat( net_data.tou , 1 , 2 ); =#  
    
    #=adjusted_data.a = a( : , start_index : f : end_index );  
    adjusted_data.b = b( : , start_index : f : end_index ); 
    adjusted_data.c = c( : , start_index : f : end_index ); 
    adjusted_data.H0 = H0( : , start_index : f : end_index );
    adjusted_data.ResCoeff = ResCoeff( : , start_index : f : end_index ); 
    adjusted_data.Q_max = Q_max( : , start_index : f : end_index );       
    adjusted_data.Q_min = Q_min( : , start_index : f : end_index );       
    if net_data.nn == 2
        adjusted_data.Q_max(1:net_data.np-net_data.nFSpumps,:) = adjusted_demands;       
        adjusted_data.Q_min(1:net_data.np-net_data.nFSpumps,:) = adjusted_demands;       
    end
    adjusted_data.tou = tou( : , start_index : f : end_index );           
       
    adjusted_data.nt = horizon_steps; 
    adjusted_data.dt = 60*dtm;        
    adjusted_data.dth = dtm/60;       
    adjusted_data.dtm = dtm;=#
    return network_t, params_t
end