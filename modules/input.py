EXECUTABLE      = '/home/marklund/Make_Mags/fsps/src/output_mag.exe'
SIMULATION      = 'SIM_A_R4_ff01_escape_extra' #'47Tuc/w05-rh05' #N2e6-rh05-w05 SIM_500k_D_R4_ff05
METALLICITY     = 0.001 # 0.00332 # 0.001 #check mocca.ini for MOCCA | 0.001 for Nbody?
LOS_VELOCITY    = 0.0   #TODO: How much would individual stars change with M31's velocity towards us?
RUN_PARALLEL    = True
MAX_FILES       = None
MAX_AGE         = None  #In Myr

SIMTYPE         = 'NBODY'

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
SIGMA_DIS   = 100.0 #kpc (uniform distirbution between DISTANCE±SIGMA_DIS) ~2 sigma F. Vilardell 2010


if INSTRUMENT.upper() == 'HST':
    FILTERS             = slice(1,4)
    PIXSCALE            = 0.04 #arcseconds/pixel
    FOV                 = 12.0 #arcseconds
    PHOTOMETRIC_FILTERS = ('F336W', 'F475W', 'F814W')
    PSF                 = 'psfs/HST/'

elif INSTRUMENT.upper() == 'PANSTARRS':
    FILTERS = slice(4,7)




# Bar analysis related
NCOLS = 4
NROWS = 4
MULTI = ['N', 'vR', 'beta'] #keys of data to plot
RADII = [0.95]              #Lagrangian radii, choose from 0.1, 0.3, 0.5, 0.9, 0.95
CMAP  = 'magma'
NORM = 'Normalize'
WIDTH = 0.02 
GRIDS = True
#Different colorbar plots
CMAPS = {'N':'magma', 'm':'gist_heat', 'vR':'seismic', 'beta':'cividis'}
NORMS = {'N':'LogNorm', 'm':'Normalize', 'vR':'Normalize', 'beta':'Normalize'}
CLIMS = {'N':(1,500), 'm':(0.1,2.),'vR':(-2,2), 'beta':(-0.2, 0.8)}
CLABS = {'N':'Number of stars', 'm':r'$m~[\mathrm{M}_\odot]$', 'vR':r'$v_r~[km/s]$', 'beta':r'$\beta$'}
RASTS = {k:True for k in MULTI}

WSPC1 = 0.25
HSPC1 = 0.25
FIGS1 = (12,12)
XLIMS = (-30, 30)
YLIMS = (-30, 30)

START_FROM_FILE     = 0
MAKE_MULTI_SAME     = True
MAKE_MULTI_DIFF     = True
FIGS_NOT_SAVED      = True
MAKE_ANIMATION      = True









#make a default version of COLUMNS for Abbas' output files?




#All simulations:

#MOCCA
# N2e6-rh025-w08                        |   mags_mocca1
# N2e6-rh05-w08                         |   mags_mocca2
# N2e6-rh05-w05                         |   mags_mocca3
# N2e6-rh1-w08                          |   mags_mocca4
# N2e6-rh2-w08                          |   mags_mocca5


#NBODY:
#SIM_500k_A_R2_ff02                     |   mags3   (4560)                                  DONE
#SIM_500k_A_R4_ff05                     |   mags16  (3135)                                  DONE
#SIM_500k_A_R4_ff05_beijing_levelC1     |               mags19
#SIM_500k_A_R4_ff05_beijing_levelC2     |               mags19c
#SIM_500k_D_R4_ff05                     |   mags17  (1572)                                  DONE

#SIM_A_R2_ff01                          |   mags1   (3071)                                  DONE
#SIM_A_R2_ff01_vlk                      |               mags20 --> include in mags          DONE
#SIM_A_R2_ff02                          |   mags4   (3598)                                  DONE
#SIM_A_R2_ff05                          |   mags2   (6142)                                  DONE
#SIM_A_R2_ff1                           |   mags5   (1427)
#SIM_A_R4_ff01_escape_extra             |               mags21                              DONE
#SIM_A_R4_ff02                          |   mags8   (2280)                                  DONE
#SIM_A_R4_ff02_lk                       |               mags22                              DONE
#SIM_A_R4_ff02_retr                     |   mags6   (2169)  --> dont do mock for this one   DONE
#SIM_A_R4_ff02_vlk                      |               mags23 --> same for this            DONE
#   
#SIM_A_R4_ff05                          |   mags18  (2280)                                  DONE
#SIM_A_R4_ff05_retr                     |   mags7   (2177)                                  DONE
#SIM_A_R4_ff1                           |   mags9   hmmm error
#SIM_A_R4_ff2                           |   mags10  hmmm                                    
#SIM_B_R4_ff02                          |   mags11  (2211)                                  DONE
#SIM_B_R4_ff02_lk                       |               mags24 redo                         DONE
#SIM_C_R4_ff02                          |   mags12  (4966)                                  DONE
#SIM_D_R2_ff02                          |   mags13  (3074)                                  DONE
#SIM_D_R4_ff02                          |   mags14  (2249)                                  DONE
#SIM_D_R4_ff02_lk                       |               mags25 redo                         DONE
#SIM_D_R4_ff05                          |   mags15  (2247)                                  DONE

#W6_R4_rot                              |   mags 26
#W6_R4_retr_rot                         |   mags 27
#W6_R4_norot                            |   mags 28

#SIM_A_R4_ff02_escape_extra_inclined45  |   mags 29                                         running - MIGHT HAVE TO RE-ORIENT BHs AND NSs?

#SIM_A_R1_d10                           |   mags 30                                         DONE

# 15 simulations with 45731 snapshots (excluding ff > 0.05)
#TODO: Add the W06 simulations as well?

# Ellipticity with rotation angle:
#Mags 29 oui
#Mags 7, 18 (oui, oui)
#Mags 12 oui??
#Mags 2 oui

#EM31KW2JS5RD3NA6