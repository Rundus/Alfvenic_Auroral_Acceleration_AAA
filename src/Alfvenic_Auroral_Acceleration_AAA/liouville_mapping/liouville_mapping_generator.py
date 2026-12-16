from timebudget import timebudget

@timebudget
def liouville_mapping_generator():

    # --- general imports ---
    import spaceToolsLib as stl
    import numpy as np
    from glob import glob
    import os

    # --- File-specific imports ---
    from src.Alfvenic_Auroral_Acceleration_AAA.runners.FileIO import FileIOClass
    from src.Alfvenic_Auroral_Acceleration_AAA.runners.executable_classes import ExecutableClasses
    run_module = ExecutableClasses().load_configuration_module()
    LiouvilleToggles = run_module.LiouvilleToggles

    from src.Alfvenic_Auroral_Acceleration_AAA.liouville_mapping.liouville_mapping_classes import LiouvilleMapping

    # --- Delete any old/previous files ---
    old_files = glob(f'{FileIOClass.path_sim_output}/liouville_mapping/*.cdf*')
    for old_file in old_files:
        os.remove(old_file)

    # --- Load in some simulated data ---
    data_dict_spatial = stl.loadDictFromFile(f'{FileIOClass.path_sim_output}/spatial_grid/spatial_grid.cdf')

    for z_obs in LiouvilleToggles.mapping_alts:

        print('-----------------------')
        print(stl.color.RED + f'--- Altitude {z_obs} km ---' + stl.color.END)
        print('-----------------------')

        #######################################################
        ### EXECUTE LIOUVILLE MAPPING (Parallel Processing) ###
        #######################################################
        mapping_object = LiouvilleMapping(z_obs)
        if LiouvilleToggles.store_particle_trajs_bool:
            distribution_function, Spara, Vpara = mapping_object.liouville_mapper()
        else:
            distribution_function = mapping_object.liouville_mapper()

        ##############################
        # --- OBSERVED WAVE FIELDS ---
        ##############################
        E_mu_obs, E_perp_obs, B_perp_obs, obs_waves_times = mapping_object.observed_fields()

        ################
        # --- OUTPUT ---
        ################
        data_dict_output = {
            'time': [np.array(mapping_object.observation_times), {'UNITS': 's', 'LABLAXIS': 'Time', 'VAR_TYPE': 'data'}],
            'time_waves': [np.array(obs_waves_times), {'UNITS': 's', 'LABLAXIS': 'Time', 'VAR_TYPE': 'data'}],
            'distribution_function': [np.array(distribution_function), {'DEPEND_0': 'time', 'DEPEND_1': 'pitch_angle', 'DEPEND_2': 'energy', 'UNITS': 'm!A-6!Ns!A-3!N', 'LABLAXIS': 'Distribution Function', 'VAR_TYPE': 'data'}],
            'energy': [np.array(LiouvilleToggles.energy_range_obs), {'UNITS': 'eV', 'LABLAXIS': 'energy'}],
            'pitch_angle': [np.array(LiouvilleToggles.pitch_range_obs), {'UNITS': 'deg', 'LABLAXIS': 'Pitch Angle'}],
            'B_perp_obs': [B_perp_obs, {'DEPEND_0': 'time_waves', 'UNITS': 'T', 'LABLAXIS': 'B!B&perp;!N', 'VAR_TYPE': 'data'}],
            'E_perp_obs': [E_perp_obs, {'DEPEND_0': 'time_waves', 'UNITS': 'V/m', 'LABLAXIS': 'E!B&perp;!N', 'VAR_TYPE': 'data'}],
            'E_mu_obs': [E_mu_obs, {'DEPEND_0': 'time_waves', 'UNITS': 'V/m', 'LABLAXIS': 'E!B&mu;!N', 'VAR_TYPE': 'data'}],
            'z_obs':[np.array([z_obs]),{'DEPEND_0': None, 'UNITS': 'km', 'LABLAXIS': 'Observation Altitude', 'VAR_TYPE': 'support_data'}],
        }

        if LiouvilleToggles.store_particle_trajs_bool:
            data_dict_output = {**data_dict_output,
                **{
            'Spara': [Spara, {'DEPEND_0': 'pitch_angle', 'DEPEND_1': 'energy', 'DEPEND_2': 'time', 'DEPEND_3': 'time', 'UNITS': 'km', 'LABLAXIS': 'S!B&parallel;!N (Altitude)'}],
            'Vpara': [Vpara, {'DEPEND_0': 'pitch_angle', 'DEPEND_1': 'energy', 'DEPEND_2': 'time', 'DEPEND_3': 'time', 'UNITS': 'm/s', 'LABLAXIS': 'v!B&parallel;!N'}]
                }}


        if LiouvilleToggles.use_invertedV_bool:
            data_dict_output.update(
                {
                    'E_inV':[mapping_object.inV_E_interp(data_dict_spatial['mu'][0]),{'DEPEND_0':'alt','UNITS':'V/m'}],
                    'alt':data_dict_spatial['alt'].copy()
                 }
            )

        outputPath = rf'{FileIOClass.path_sim_output}/liouville_mapping/liouville_mapping_{z_obs}km.cdf'
        stl.outputDataDict(outputPath, data_dict_output)





