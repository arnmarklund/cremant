EXECUTABLE      = '../fsps/src/output_mag.exe'
SIMULATION      = '47Tuc/w05-rh05' 
METALLICITY     = 0.00332 # 0.001 | check mocca.ini for MOCCA | 0.001 for Nbody
LOS_VELOCITY    = 0.0   
RUN_PARALLEL    = True
MAX_FILES       = None
MAX_AGE         = None  #In Myr

SIMTYPE         = 'MOCCA'

if SIMTYPE == 'NBODY':    
    PATH    = f"/home/pbianchini/SimulationsGCs/{SIMULATION}/"
    OUTP    = f'output/output_{SIMULATION}/'
    COLUMNS = [0, 1, 9, 10, 14]     # Should be in order:  id, mass, radius, luminosity, stellar type
    SYMBOL  = 'single.40_'
    SYMBOL2 = ''
    EXCLUDE = []
    
    if '3GCs_rot' in PATH or 'continued_1' in PATH:
        SHIFT   = 2
        SKIPROW = 2     #2 for 3GCs_rot
    else:
        SHIFT   = 0
        SKIPROW = 1     #1
    
    SYMBOL3 = 'binary.40_'
    COLUMN3 = [0,3,22,24,32] #second star has indices + 1
    SYMBOL4 = 'merger.40_'
    COLUMN4 = [0,4,32,35,47] #second star has indices + 1, third star + 2
    
    MOCK_COLUMNS = [0,1,*range(2,5), *range(5,8), 9,14] #name mass pos vel radius stellar-type

elif SIMTYPE == 'MOCCA':
    PATH    = f"/home/marklund/MOCCA/{SIMULATION}/Snapshots/Projections/"
    OUTP    = f'output/output_{SIMULATION}/'
    COLUMNS = [0, 8, 10, 9, 7]          # Should be in order:  id, sm1, rad1, slum1, ik1 
    SYMBOL  = 'projection0_snap'
    SYMBOL2 = '.dat'
    SKIPROW = 0
    EXCLUDE = ['w_binaries']

    SYMBOL3 = ''                        # Empty string disables
    COLUMN3 = None                      # None disables
    SYMBOL4 = ''
    COLUMN4 = None

    MOCK_COLUMNS = [0,8,*range(1,4), *range(4,7), 10, 7] #name/id mass pos vel radius stellar-type

elif SIMTYPE == 'LIMEPY':
    PATH    = f"/Users/arnmarklund/piDOC/GC-models/output"
    OUTP    = f'output/'
    COLUMNS = [0, 1, 8, 9, 10]          # Should be in order:  id, sm1, rad1, slum1, ik1 
    SYMBOL  = SIMULATION+'_'
    SYMBOL2 = '.dat'
    SKIPROW = 0
    EXCLUDE = []

    SYMBOL3 = ''                        # Empty string disables
    COLUMN3 = None                      # None disables
    SYMBOL4 = ''
    COLUMN4 = None

    MOCK_COLUMNS = None    

else:
    raise ValueError('Simulation code is not supported')


# Mock image generator related paramaters
NSNAPS      = 3000  # maximum amount of snaps to consider (minimum of NSNAPS and actual snapshots will be used)
NEXTRA1     = 3     # rotations/inclincations
NEXTRA2     = 2     # distances
INSTRUMENT  = 'HST' # or PanSTARRS
DISTANCE    = 785.0 #kpc
SIGMA_DIS   = 100.0 #kpc (uniform distirbution between DISTANCE±SIGMA_DIS) ~4 sigma

if INSTRUMENT.upper() == 'HST':
    FILTERS             = slice(1,4)
    PIXSCALE            = 0.04 #arcseconds/pixel
    FOV                 = 12.0 #arcseconds
    PHOTOMETRIC_FILTERS = ('F336W', 'F475W', 'F814W')
    PSF                 = 'psfs/HST/'

elif INSTRUMENT.upper() == 'PANSTARRS':
    FILTERS = slice(4,7)
