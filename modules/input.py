import os

EXECUTABLE      = '/Users/arnmarklund/piDOC/fsps/src/output_mag.exe'
SIMULATION      = 'NGC-288' #
METALLICITY     = 0.0407            #check system.dat for MOCCA
LOS_VELOCITY    = 0.0   #TODO: How much would individual stars change with M31's velocity towards us?
RUN_PARALLEL    = False
MAX_FILES       = None

SIMTYPE         = 'LIMEPY'

if SIMTYPE == 'NBODY':    
    PATH    = f"/home/pbianchini/SimulationsGCs/{SIMULATION}/"
    OUTP    = f'output/output_{SIMULATION}/'
    COLUMNS = [0, 1, 9, 10, 14]     # Should be in order:  id, mass, radius, luminosity, stellar type
    SYMBOL  = 'single.40_'
    SYMBOL2 = ''
    EXCLUDE = []
    
    if '3GCs_rot' in PATH:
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

    MOCK_COLUMNS = None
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
NSNAPS      = 3000
NEXTRA1     = 3 # rotations/inclincations
NEXTRA2     = 2 # distances
INSTRUMENT  = 'HST' #PanSTARRS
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




#make a default version of COLUMNS for Abbas' output files?


#All simulations:

#MOCCA
# N2e6-rh2-w08
# N2e6-rh1-w08
# N2e6-rh05-w08
# N2e6-rh05-w05
# N2e6-rh025-w08


#NBODY:
#SIM_500k_A_R2_ff02                     |   mags3   (4560) redo
#SIM_500k_A_R4_ff05                     |   mags16  (3135)
#SIM_500k_A_R4_ff05_beijing_levelC      |               mags19
#SIM_500k_D_R4_ff05                     |   mags17  (1572)
#
#SIM_A_R2_ff01                          |   mags1   (3071)
#SIM_A_R2_ff01_vlk                      |               mags20 --> include in mags
#SIM_A_R2_ff02                          |   mags4   (3598)
#SIM_A_R2_ff05                          |   mags2   (6142)
#SIM_A_R2_ff1                           |   mags5   (1427)
#SIM_A_R4_ff01_escape_extra             |               mags21 
#SIM_A_R4_ff02                          |   mags8   (2280)
#SIM_A_R4_ff02_lk                       |               mags22
#SIM_A_R4_ff02_retr                     |   mags6   (2169)  --> dont do mock for this one 
#SIM_A_R4_ff02_vlk                      |               mags23 --> same for this
#   
#SIM_A_R4_ff05                          |   mags18  (2280)
#SIM_A_R4_ff05_retr                     |   mags7   (2177)
#SIM_A_R4_ff1                           |   mags9   hmmm error
#SIM_A_R4_ff2                           |   mags10  hmmm
#SIM_B_R4_ff02                          |   mags11  (2211)
#SIM_B_R4_ff02_lk                       |               mags24 redo
#SIM_C_R4_ff02                          |   mags12  (4966)
#SIM_D_R2_ff02                          |   mags13  (3074)
#SIM_D_R4_ff02                          |   mags14  (2249)
#SIM_D_R4_ff02_lk                       |               mags25 redo
#SIM_D_R4_ff05                          |   mags15  (2247)

#W6_R4_rot                              |   mags 26
#W6_R4_retr_rot                         |   mags 27
#W6_R4_norot                            |   mags 28

#SIM_A_R4_ff02_escape_extra_inclined45  |   mags 29

# 15 simulations with 45731 snapshots (excluding ff > 0.05)
#TODO: Add the W06 simulations as well?
#

# Ellipticity with rotation angle:
#Mags 29 oui
#Mags 7, 18 (oui, oui)
#Mags 12 oui??
#Mags 2 oui