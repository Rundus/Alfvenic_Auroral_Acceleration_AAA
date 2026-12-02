# --- Set the File I/O for the simulation ---

# --- Choose the run configuration ---
dict_run_settings = {
    'custom_0':False, # KH2001 - High Rez everything. EXCELLENT output
    'custom_1':True, # KH2001 - reduced density, higher energy rez
    'custom_2':False, # KH2001 - higher energy rez (alpha=0.25)
    'custom_3':False, # KH2001 - Lower initial wave launch altitude
    'custom_4':False, # KH2001 - double time rez
    'uniform_medium':False,
    'kletzing&Hu2001': False ,
    'chaston2003_nightside':False,
    'chaston2003_sunlit_boundary':False,
    'tanaka2005':False
}

# --- subroutines to execute for the chosen run ---
dict_subroutines = {
    'regen_EVERYTHING': 1,
    'regen_environment_expressions': 0,
    'regen_spatial_grid': 0,
    'regen_plasma_environment': 0,
    'regen_wave_potentials': 0,
    'animate_wave_potentials': 0,
    'regen_liouville_mapping': 0,
    'regen_detector_flux':0,
    'regen_field_particle_correlation': 1,
}

# --- Run the Simulation ---
if __name__ == "__main__":
    from src.Alfvenic_Auroral_Acceleration_AAA.runners.execute_subroutines import run_AAA
    run_AAA(dict_run_settings, dict_subroutines)