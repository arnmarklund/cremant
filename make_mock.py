import os
import re
import glob
import time
import h5py 

import multiprocessing

import numpy as np

from modules.constants import *
from modules.input import *
from modules.modules import Mock, load_star_data

files = glob.glob(os.path.join(PATH,SYMBOL+'*'))[:MAX_FILES]        #take all the files 
files = [f for f in files if all(pat not in f for pat in EXCLUDE)]
files.sort(key=lambda f: int(re.sub('\D', '', f)))                  #sort files by increasing snapshot number
print('Number of files:', len(files))
outp_folder = os.path.join(OUTP,f'Mocks/')
os.makedirs(outp_folder, exist_ok=True)

if SIMTYPE == 'NBODY':
    g30_s   = os.path.join('/',*files[0].split('/')[:-1], 'global.30')
    g30     = np.loadtxt(g30_s, skiprows=1)
    t_conv = g30[1,1]/g30[1,0]
else:
    t_conv = 1.0

if MAX_FILES is not None:
    NSNAPS = min(MAX_FILES, NSNAPS)
else:
    NSNAPS = min(NSNAPS, len(files))

files = np.repeat(np.repeat(np.random.choice(files, NSNAPS, replace = False), NEXTRA1),NEXTRA2).tolist()

masking = []
existing_files = glob.glob(os.path.join(outp_folder, 'img_*'))
for i in range(len(files)):
    if os.path.join(outp_folder, f'img_{i}.hd5') in existing_files:
        masking.append(False)
    else:
        masking.append(True)


# Define offsets and distances
offsets = np.arange(-1., 1.+0.05, 0.05)  # max ±1 arcsec (images are 12x12 arcsec)

# For X, Y, D: two values per rotation variation
# Each X,Y,D value repeated for all NEXTRA1 rotation variations
X = np.tile(np.random.choice(offsets, NSNAPS * NEXTRA2), NEXTRA1)
Y = np.tile(np.random.choice(offsets, NSNAPS * NEXTRA2), NEXTRA1)
D = np.tile(np.random.uniform(DISTANCE - SIGMA_DIS, DISTANCE + SIGMA_DIS, NSNAPS * NEXTRA2), NEXTRA1)

# For rotations: three per snapshot, repeated for both X,Y,D variations
ux = np.repeat(np.random.randint(0, 2, NSNAPS * NEXTRA1), NEXTRA2)
uy = np.where(ux == 0, 1, 0)
uz = np.zeros_like(uy)

u   = np.repeat(np.random.uniform(0, 1, NSNAPS * NEXTRA1), NEXTRA2)
the = np.arccos(1 - 2 * u) * 180 / np.pi       # 3D rotation angle (uniform over sphere)
phi = np.repeat(np.random.randint(0, 180, NSNAPS * NEXTRA1), NEXTRA2)  # 2D projection rotation

def create_mock(i):
    
    if masking[i]:
        single  = files[i]
        mags    = single.replace(PATH, OUTP).replace(SYMBOL,'mags_').replace(SYMBOL2,'')
        snap    = single.split(SYMBOL)[-1]

        data = []
        print(len(MOCK_COLUMNS), np.loadtxt(single).shape, single)
        data.append(np.loadtxt(single)[:,MOCK_COLUMNS])
        if SIMTYPE == 'NBODY':
            binary  = single.replace('single', 'binary')
            merger  = single.replace('single', 'merger')

            # 2 stars (binary.40_)
            if os.path.isfile(binary):
                data.append(load_star_data(
                    binary,
                    n_stars=2,
                    shared_pos_slice=slice(5, 8),
                    shared_vel_slice=slice(8, 11),
                    per_star_cols={"name":0, "mass":3, "radius":22, "stellar_type":32},
                    block_offsets=[0, 1],  # per-star offset shifts
                    skiprow=SKIPROW
                ))
            else:
                print('Did not find binary file:', binary)

            # 3 stars (merger.40_)
            if os.path.isfile(merger):
                data.append(load_star_data(
                    merger,
                    n_stars=3,
                    shared_pos_slice=slice(7, 10),
                    shared_vel_slice=slice(10, 13),
                    per_star_cols={"name":0, "mass":4, "radius":32, "stellar_type":47},
                    block_offsets=[0, 1, 2],
                    skiprow=SKIPROW
                ))
            else:
                print('Did not find merger file:', merger)

        else:
            binary = ''
            merger = ''

        data = np.vstack(data)
        magn = np.loadtxt(mags, skiprows=1)
        age  = float(single.replace(PATH,'').replace(SYMBOL,'').replace(SYMBOL2,''))*t_conv * 1e-3 #Gyr

        if not data.shape[0] == magn.shape[0]:
            print('Incompatible shapes')        
            print('data shape', data.shape[0], 'magn shape', magn.shape[0])
            print()
            print('index', i)
            print('age', age)
            print('snap', files[i].split('_')[-1])

        #Order should already be the same, but to be sure:
        try:
            if not np.all(data[:,0] == magn[:,0]):            
                order               = data[:, 0].astype(int)
                magn_ids            = magn[:, 0].astype(int)
                # 1. Sort magn by its ID so we can binary search
                sort_idx            = np.argsort(magn_ids) 
                magn_sorted_by_id   = magn[sort_idx]
                magn_ids_sorted     = magn_ids[sort_idx]
                # 2. Find where each ID from `order` occurs in `magn_ids_sorted`
                lookup_idx          = np.searchsorted(magn_ids_sorted, order)
                # 3. Reorder magn accordingly
                magn                 = magn_sorted_by_id[lookup_idx]
        except ValueError as e:
            print('data shape', data.shape[0], 'magn shape', magn.shape[0])
            print('index', i)
            print('age', age)
            print('snap', float(files[i].split('_')[-1]))        
            print('Binary file:', os.path.isfile(binary), binary)
            print('merger file:', os.path.isfile(merger), merger)
            raise e


        mocker = Mock(
            data                =   data,
            mags                =   magn[:,FILTERS],
            pix_scale           =   PIXSCALE,
            fov                 =   FOV,
            X_C                 =   X[i],
            Y_C                 =   Y[i],
            versor              =   (ux[i], uy[i], uz[i]),
            rotation_angle_3d   =   the[i],
            rotation_angle_2d   =   phi[i],
            distance            =   D[i],
            output_folder       =   os.path.join(OUTP, 'Mocks'),            
            photometric_filter  =   PHOTOMETRIC_FILTERS,
            #Below are the default values (works if MOCK_COLUMNS is used above)
            stellar_index       =   0,
            mass_index          =   1,
            pos_index           =   [2,3,4],
            vel_index           =   [5,6,7],
            radius_index        =   8,
            type_index          =   9
            )

        #Makes a dictionary of psfs with keys of photometric_filter
        if INSTRUMENT == 'HST':
            rnd     = np.random.choice(['circular', 'empirical', 'normal', 'smoothed'])        
            dtype   = '.npy' #TODO: Give psfs in hd5 as well?
        else:
            rnd     = ''
            dtype   = '.dat'
        psf     = os.path.join(PSF, rnd)
        psfs    = mocker.get_psfs(psf, dtype=dtype)
        
        if True:
            #Creates a dict with flux, mass and number map | keys: photometric_filter, mass, nums
            images  = mocker.create_mock()
            mock    = mocker.convolve(images, psfs, sigma = None)
        else:
            mock    = mocker.create_upsampled_mock(psfs, 3, sol_mags=sol_mags)
        
        #In create_mock we calculate ellipticity and position_angle within the FoV
        ellipticity = mocker.ellipticity
        pos_angle   = mocker.position_angle
        mocker.get_remnants()               #Get numbers and masses of stellar remnants!


        #Convolves the images with psf | mass (and nums) are not convolved, optional with sigma: gaussian kernel.
        

        #Voila! We can now save the mock image and derived properties into a binary file
        
        with h5py.File(os.path.join(outp_folder,f'img_{i}.hd5'), "w") as f:
            
            
            f.attrs["simulation"]   = SIMULATION
            f.attrs["instrument"]   = INSTRUMENT
            f.attrs["psf"]          = str(rnd)
            f.attrs["snapshot"]     = snap
            f.attrs["filters"]      = PHOTOMETRIC_FILTERS

            f.attrs["ellipticity"]  = ellipticity
            f.attrs["pos_angle"]    = pos_angle
            f.attrs["age"]          = age
            f.attrs["dis"]          = D[i]
            f.attrs["N_BHs"]        = mocker.NBHs
            f.attrs["M_BHs"]        = mocker.MBHs
            f.attrs["N_NSs"]        = mocker.NNSs
            f.attrs["M_NSs"]        = mocker.MNSs
            f.attrs["N_WDs"]        = mocker.NWDs
            f.attrs["M_WDs"]        = mocker.MWDs
            f.attrs["rot3D"]        = the[i]
            f.attrs["rot2D"]        = phi[i]
            f.attrs["X_C"]          = X[i]
            f.attrs["Y_C"]          = Y[i]

            f.attrs["ux"]           = ux[i]
            f.attrs["uy"]           = uy[i]
            f.attrs["uz"]           = uz[i]        
        
            for layer, img in mock.items():
                
                #TODO: ADD TOTAL MAGNITUDE OF CLUSTER? AND PASSBANDS USED ETC? SHOULD ALSO RANDOMISE PSF --> indicate which one is used

                f.create_dataset(layer, data=img, compression="gzip", compression_opts=4) #4 --> 2.7MB/file, 8 gives same



if __name__ == '__main__':
    
    iters = np.arange(len(files))
    start = time.time()
    print(f'Using simulation: {SIMULATION}')
    print(f'Creating {iters[-1]+1} mock images with {INSTRUMENT} photometry...')
    if RUN_PARALLEL:
        Nproc = multiprocessing.cpu_count()
        print(f'Initializing run on {Nproc} CPUs')        
        
        with multiprocessing.Pool(processes = Nproc) as pool:
            pool.map(create_mock, iters)
    else:
        for i in iters:
            create_mock(i)
    tot_time = (time.time() - start)
    print(f'Calculations took {tot_time/60:.3f} min ({tot_time/iters[-1]:.3f} s per snapshot)\n')
else:
    print('what the helly')