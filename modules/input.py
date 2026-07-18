EXECUTABLE      = 'fsps/src/output_mag.exe' #Or full path
SIMULATION      = '250k-A-R1-10'            #Simulation folder 
METALLICITY     = 0.001  
LOS_VELOCITY    = 0.0

RUN_PARALLEL    = False #Parallelised if True
MAX_FILES       = None  #Set an upper limit to the files

SIMTYPE         = 'nbody'.upper() #nbody, mocca, or other?

PATH            = f"Simulations/{SIMTYPE}/{SIMULATION}/"
OUTP            = f'output/{SIMULATION}/'

#Examples:
if SIMTYPE == 'NBODY':           
    
    COLUMNS = [0, 1, 9, 10, 14]     # Should be in order:  id, mass, radius, luminosity, stellar type
    SYMBOL  = 'single.40_'          # Files identifier
    SYMBOL2 = ''                    # File extension, to ignore
    EXCLUDE = []
        
    SKIPROW = 1

    #Columns of interest | normally 1, 2:5, 5:8, 9
    MASS_ID = 1
    POS_ID = slice(2,5)
    VEL_ID = slice(5,8)
    RAD_ID = 9
            
    MOCK_COLUMNS = [0,MASS_ID,*range(*POS_ID.indices(100)), *range(*VEL_ID.indices(100)), RAD_ID, -1] #name mass pos vel radius stellar-type
    COLUMN3 = None #[0,3,22,24,32] #second star has indices + 1
    COLUMN4 = None #[0,4,32,35,47] #second star has indices + 1, third star + 2

    SYMBOL3 = 'binary.40_'    
    SYMBOL4 = 'merger.40_'
    
elif SIMTYPE == 'MOCCA':
    
    COLUMNS = [0, 8, 10, 9, 7]          # Should be in order:  id, sm1, rad1, slum1, ik1 
    SYMBOL  = 'projection'
    SYMBOL2 = '.dat'
    SKIPROW = 0
    EXCLUDE = ['w_binaries']            #Exclude certain files with a common identifier

    SYMBOL3 = ''                        # Empty string disables
    COLUMN3 = None                      # None disables
    SYMBOL4 = ''
    COLUMN4 = None

    MOCK_COLUMNS = [0,8,*range(1,4), *range(4,7), 10, 7] #name/id mass pos vel radius stellar-type

elif SIMTYPE == 'LIMEPY':    
    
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
    raise ValueError('SIMTYPE is not supported')


# Mock image generator related paramaters

NSNAPS      = 5         # maximum amount of snaps to consider (minimum of NSNAPS and actual snapshots will be used)
NEXTRA1     = 2         # rotations/inclincations
NEXTRA2     = 2         # distances
INSTRUMENT  = 'HST'    # or PanSTARRS
SEED        = None

UPSAMPLE    = True    # Upsample the images and psfs
FACTOR      = 4       # using this value


if INSTRUMENT.upper() == 'HST':
    FILTERS             = slice(1,4)
    PIXSCALE            = 0.04 #arcseconds/pixel
    FOV                 = [32, 12, 3] #arcseconds
    OFFSET              = [8., 1., 0.1] #arcseconds
    PHOTOMETRIC_FILTERS = ('F336W', 'F475W', 'F814W')
    PSF                 = 'psfs/HST/'
    PSFs_ARE_UPSAMPLED  = False #Is PSF already upsampled?
    TARGETS             = ['MW', 'M31']
    DISTANCE            = [20., 785.0] #kpc
    SIGMA_DIS           = [10., 100.0] 

elif INSTRUMENT.upper() == 'PANSTARRS':
    FILTERS = slice(4,7)
    print('Not implemented (no PSF currently exists)')

elif INSTRUMENT.upper() == 'JWST':
    FILTERS             = slice(4,9)
    PIXSCALE            = 0.031 #arcseconds/pixel
    FOV                 = [16, 4, 1.5] #arcseconds
    OFFSET              = [1, 0.2, 0.1] #arcseconds
    PHOTOMETRIC_FILTERS = ('F090W', 'F150W', 'F200W', 'F356W', 'F444W')
    PSF                 = 'psfs/JWST/'
    PSFs_ARE_UPSAMPLED  = True
    TARGETS             = ['M33', 'NGC300', 'M87']
    DISTANCE            = [785.0, 4000.0, 20000.] #kpc
    SIGMA_DIS           = [100.0, 2000.0, 4000.] 


elif INSTRUMENT.upper() == 'LSST':
    FILTERS             = slice(9,13)
    PHOTOMETRIC_FILTERS = ('u', 'g', 'r', 'i')    
    print('Not implemented (no PSF currently exists)')

elif INSTRUMENT.upper() == 'EUCLID':
    print('Using Euclid')
    FILTERS             = slice(13,17)
    PIXSCALE            = 0.1 #arcseconds/pixel
    FOV                 = [128, 12, 6] #arcseconds
    OFFSET              = [12, 1., 0.1] #arcseconds
    PHOTOMETRIC_FILTERS = ('VIS', 'NISP-Y', 'NISP-J', 'NISP-H')
    PSF                 = 'psfs/Euclid/'
    PSFs_ARE_UPSAMPLED  = True
    TARGETS             = ['MW', 'M81', 'Fornax']
    DISTANCE            = [50., 4000., 16000.] #kpc
    SIGMA_DIS           = [45., 1000., 4000.] 