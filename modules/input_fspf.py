import os

EXECUTABLE      = '/home/marklund/Make_Mags/fsps/src/output_mag.exe'
SIMULATION      = 'N2e6-rh2-w08'
METALLICITY     = 0.0005            #check system.dat for MOCCA
LOS_VELOCITY    = 0.0
RUN_PARALLEL    = False
MAX_FILES       = 1

SIMTYPE         = 'MOCCA'

if SIMTYPE == 'NBODY':
    PATH    = f"/home/pbianchini/SimulationsGCs/{SIMULATION}/"
    OUTP    = f'output/output_{SIMULATION}'
    COLUMNS = [0, 1, 9, 10, 14]     # Should be in order:  id, sm1, rad1, slum1, ik1 
    SYMBOL  = 'single.40_'
    SYMBOL2 = ''
    SKIPROW = 2
    EXCLUDE = []

elif SIMTYPE == 'MOCCA':
    PATH    = f"/home/marklund/MOCCA/{SIMULATION}/Snapshots/Projections/"
    OUTP    = f'output/output_{SIMULATION}'
    COLUMNS = [0, 8, 10, 9, 7]        # Should be in order:  id, sm1, rad1, slum1, ik1 
    SYMBOL  = 'projection0_snap'
    SYMBOL2 = '.dat'
    SKIPROW = 0
    EXCLUDE = ['w_binaries']

else:
    raise ValueError('Simulation code is not supported')


#make a default version of COLUMNS for Abbas' output files?



