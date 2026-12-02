import spaceToolsLib as stl
import numpy as np
import os

class EnvironmentExpressionsToggles:

    environment_density_dict ={
            'chaston2006':False,
            'shroeder2021':True, # Note this is EXACTLY the Kletzing & Torbert Model + Kletzing Hu 2001
            'Kletzing&Torbert': False,  # Note this is EXACTLY the Kletzing & Torbert Model
            'chaston2003_nightside':False,
            'chaston2003_sunlit_boundary': False,
            'tanaka2005':False
        }

    alpha = 0.5 # scalar that's multiplies the density profile to increase/decrease it


class SpatialGridToggles:

    ##################################
    # --- SPATIAL ENVIRONMENT GRID ---
    ##################################
    # DEFINE SIMULATION EXTENT in terms of geophysical parameters
    L_Shell = 8.5
    s_para_min = 500 # [km] distance along a geomagnetic field starting from Earth's surface, NOT altitude
    s_para_max = 3.4 * stl.Re  # [km] distance along a geomagnetic field starting from Earth's surface, NOT altitude

    ######################
    # --- MU-Dimension ---
    ######################
    N_mu = 20000  # number of points in mu direction

class PlasmaEnvironmentToggles:

    # Plasma Sheet (Hot)
    Te_PS = 200  # [eV] Temperature of the isotropic Plasma Sheet Distribution
    n0_PS = 0.5  # [cm^-3] Density of the plasma sheet population at the dipole geomagnetic equator
    Emin_PS = 0 # [eV]
    Emax_PS = 1E4  # [eV]

    # Ionosphere/Plasmasphere/Exosphere (Cold)
    Te_cold = 2.5 # [eV] Temperature of the cold ionospheric plasma up to 20,000 km
    Emin_cold = 0  # [eV]
    Emax_cold = 1E4  # [eV]

    # --- Loss Cone Information ---
    use_loss_cone_bool = False
    alt_lost = 100  # [km] altitude which any particles which reach this have distribution=0. The exobase is where particles are essentially collisionless

class WavePotentialsToggles:

    # ====================
    # === WAVE TOGGLES ===
    # ====================
    # Initial Electric Wave Field Strength - At the initial position
    Phi_0 = -1*2*175  # Amplitude of the potential pulse in the perpendicular direction [in Volts]. Note: The 2* comes
    # from the conversion between a CHARACTERISTIC and ACTUAL potential. On RHS boundary: Φ = Z (W⁺ − W⁻)/2
    # which we specify W⁺ =0, W⁻ = W⁻ = −Φ₀/(v_A \sqrt{1+\lambda k_{\perp}}^{2}), so Φ = Z · (0 + Φ₀/Z)/2 = Φ₀/2
    # Note: The -1* out front is to flip from parallel electric field to modified dipole coordinate electric field

    # Perpendicular Scale at The Ionosphere
    Lambda_perp0 = 3 # [km] Perpendicular scale of wave at Z_min (ionosphere). Mapping using flux tube scaling.

    # Wave Frequeuency
    f_0 = 5 # [Hz] Frequency of injected wave

    driver_dict = {
        'gaussian_pulse': [False, [Lambda_perp0, 1]],
        'gaussian_wavepacket': [False, [Phi_0, f_0]],
        'tapered_half_sine_pulse': [True, [Phi_0, f_0]],
        'tapered_sine_pulse': [False, [Phi_0, f_0]]
    }

    # ===========================
    # === BOUNDARY CONDITIONS ===
    # ===========================
    SIGMA_P = 1 # [S] Pedersen Conductance in Ionosphere
    absorbing_ionosphere_bool = True

    # =============================
    # === RK45 Time Integration ===
    # =============================
    t_start, t_end = 0.0, 5 #[seconds] Time from z_max the wave is allowed to propogate
    n_out = 1000  # number of time-points to store for output
    cfl = 0.4

class LiouvilleToggles:

    #############################
    # --- PARALLEL PROCESSING ---
    #############################
    processes_count = os.cpu_count()-1  # Number of CPU cores to commit to this operation

    #############################
    # --- RK45 solver toggles ---
    #############################
    RK45_method = 'RK45' # 'LSODA'
    RK45_rtol = 1E-3  # controls the relative accuracy.
    RK45_atol = 1E-4  # controls the absolute accuracy

    ################
    # --- FORCES ---
    ################
    use_invertedV_bool = False
    use_alfven_wave_bool = True
    use_magnetic_mirror_bool = True

    ##############################
    # --- PARTICLE OBSERVATION ---
    ##############################

    # --- PHYSICAL TOGGLES ---
    # mapping_alts = [500, 700] + [1000 + i*250 for i in range(76+1)]  # [km] This is the altitude where the Louisville mapping is measured
    mapping_alts = [700,1000,2000] + [2000 + i * 250 for i in range(22+1)] + [8000,8500,9000,9500,10000]  # [km] This is the altitude where the Louisville mapping is measured

    upper_termination_altitude = SpatialGridToggles.s_para_max # [km] upper altitude limit where to stop the Rk45 solver
    lower_termination_altitude = SpatialGridToggles.s_para_min # [km] lower altitude limit where to stop the Rk45

    # --- ESA ENERGY/PITCH COORDINATES ---
    N_energy_space_points = 50
    E_max_obs = 3.6  # the POWER of 10^E_max for the maximum energy
    E_min_obs = 1.7  # the POWER of 10^E_min for the minimum energy
    pitch_range_obs = np.linspace(0, 180, 18+1)
    # pitch_range_obs = np.linspace(0, 180, 18 + 1)
    energy_range_obs = np.logspace(E_min_obs, E_max_obs, N_energy_space_points)

    # --- ESA particle sampling ---
    time_rez = 0.025 # [in seconds] the time resolution of the simulation
    time_obs_start = 0  # in seconds
    time_obs_end = 4 # in seconds
    N_obs_points = int(time_obs_end/time_rez)+1 # number of particle observation points

    ###########################
    # --- WAVE OBSERVATIONS ---
    ###########################

    # --- Observation Wave-Sampling ---
    time_rez_waves = 1/256 # [seconds] deltaT sample rate for the waves

    # --- Injected Wave ---
    injected_wave_time_delay = 0 # [seconds] Time delay added to the wave data to cause it to inject later. Defaults to 0 if set to <=0

class DetectorFluxToggles:

    use_esa_specs_bool = False
    count_threshold = 1 # count level required for flux to output non-zero value
    esa_geometric_factor = 1.74E-4
    esa_deadtime = 674E-9 # [seconds]
    esa_acqusition_time = 0.9E-3 # [seconds]

class FPCToggles:

    tau=(0,4) # [seconds] correlation window. Set == None if you want the full interval

