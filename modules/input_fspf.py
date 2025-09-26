import os

EXECUTABLE      = '/home/marklund/Make_Mags/fsps/src/output_mag.exe'
SIMULATION      = 'SIM_A_R2_ff05' #'SIM_D_R4_ff02_lk'
METALLICITY     = 0.001            #check system.dat for MOCCA
LOS_VELOCITY    = 0.0
RUN_PARALLEL    = True
MAX_FILES       = None

SIMTYPE         = 'NBODY'

if SIMTYPE == 'NBODY':
    PATH    = f"/home/pbianchini/SimulationsGCs/{SIMULATION}/"
    OUTP    = f'output/output_{SIMULATION}'
    COLUMNS = [0, 1, 9, 10, 14]     # Should be in order:  id, mass, radius, luminosity, stellar type
    SYMBOL  = 'single.40_'
    SYMBOL2 = ''
    SKIPROW = 1
    EXCLUDE = []

    SYMBOL3 = 'binary.40_'
    COLUMN3 = [0,3,22,24,32] #second star has indices + 1
    SYMBOL4 = 'merger.40_'
    COLUMN4 = [0,4,32,35,47] #second star has indices + 1, third star + 2


elif SIMTYPE == 'MOCCA':
    PATH    = f"/home/marklund/MOCCA/{SIMULATION}/Snapshots/Projections/"
    OUTP    = f'output/output_{SIMULATION}'
    COLUMNS = [0, 8, 10, 9, 7]          # Should be in order:  id, sm1, rad1, slum1, ik1 
    SYMBOL  = 'projection0_snap'
    SYMBOL2 = '.dat'
    SKIPROW = 0
    EXCLUDE = ['w_binaries']

    SYMBOL3 = ''                        # Empty string disables
    COLUMN3 = None                      # None disables
    SYMBOL4 = ''
    COLUMN4 = None

else:
    raise ValueError('Simulation code is not supported')


#make a default version of COLUMNS for Abbas' output files?


#All simulations:

#MOCCA
# N2e6-rh2-w08
# N2e6-rh1-w08
# N2e6-rh05-w08
# N2e6-rh05-w05
# N2e6-rh025-w08


#NBODY:
#SIM_500k_A_R2_ff02                     |
#SIM_500k_A_R4_ff05                     |
#SIM_500k_A_R4_ff05_beijing_levelC      |
#SIM_500k_D_R4_ff05                     |
#
#SIM_A_R2_ff01                          |   Running mags1
#SIM_A_R2_ff01_vlk                      |
#SIM_A_R2_ff02                          |
#SIM_A_R2_ff05                          |   Running mags2
#SIM_A_R2_ff1                           |
#SIM_A_R2_ff01_escape_extra             |
#SIM_A_R4_ff02                          |
#SIM_A_R4_ff02_lk                       |
#SIM_A_R4_ff02_retr                     |
#SIM_A_R4_ff02_vlk                      |
#   
#SIM_A_R4_ff05                          |
#SIM_A_R4_ff05_retr                     |
#SIM_A_R4_ff1                           |
#SIM_A_R4_ff2                           |
#SIM_B_R4_ff02                          |
#SIM_B_R4_ff02_lk                       |
#SIM_C_R4_ff02                          |
#SIM_D_R2_ff02                          |
#SIM_D_R4_ff02                          |
#SIM_D_R4_ff02_lk                       |
#SIM_D_R4_ff05                          |



