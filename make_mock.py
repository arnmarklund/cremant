import os
import re
import glob
import time
import h5py 

import multiprocessing

import numpy as np

from modules.constants import *
from modules.input import *
from modules.modules import Mock, load_star_data, get_psfs

if SEED is not None:
    print('TODO: Implement a random seed generator')

mag_files = glob.glob(os.path.join(OUTP,'mags_*'))[:MAX_FILES]        #take all the files 
files = glob.glob(os.path.join(PATH,SYMBOL+'*'))[:MAX_FILES]        #take all the files 
files = [f for f in files if all(pat not in f for pat in EXCLUDE)]
files.sort(key=lambda f: int(re.sub('\D', '', f)))                  #sort files by increasing snapshot number

if len(mag_files) < len(files):
    print(f'Only {len(mag_files)} magnitude files exist for the {len(files)} simulation output files...')
    print('Retrieving the matched pairs')

    def get_num(f):
        return int(re.search(r'(\d+)(\.\w+)?$', os.path.basename(f)).group(1))

    mag_nums  = {get_num(f): f for f in mag_files}
    file_nums = {get_num(f): f for f in files}

    common = sorted(mag_nums.keys() & file_nums.keys())

    mag_files = [mag_nums[n]  for n in common]
    files     = [file_nums[n] for n in common]
    

print('Number of files:', len(files))
outp_folder = os.path.join(OUTP,f'Mocks/{INSTRUMENT}')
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



if isinstance(DISTANCE, (tuple, list)):
    assert isinstance(SIGMA_DIS, (tuple, list))
    assert isinstance(FOV, (tuple, list))

    X = []
    Y = []
    D = []
    ux = []
    uy = []
    uz = []
    the = []
    phi = []
    for i,(dis,sig_dis,fov,offs) in enumerate(zip(DISTANCE, SIGMA_DIS, FOV, OFFSET)):

        offsets = np.arange(-offs, offs+PIXSCALE, PIXSCALE) 

        # Each X,Y,D value repeated for all NEXTRA1 rotation variations
        X.append(np.tile(np.random.choice(offsets, NSNAPS * NEXTRA2), NEXTRA1))
        Y.append(np.tile(np.random.choice(offsets, NSNAPS * NEXTRA2), NEXTRA1))
        D.append(np.tile(np.random.uniform(dis - sig_dis, dis + sig_dis, NSNAPS * NEXTRA2), NEXTRA1))

    # For rotations: repeated for each X,Y,D variation
    ux = [np.repeat(np.random.randint(0, 2, NSNAPS * NEXTRA1), NEXTRA2)]*len(FOV)
    uy = [np.where(u_x == 0, 1, 0) for u_x in ux]
    uz = [np.zeros_like(u_y) for u_y in uy]

    u   = np.repeat(np.random.uniform(0, 1, NSNAPS * NEXTRA1), NEXTRA2)
    the = [np.arccos(1 - 2 * u) * 180 / np.pi]*len(FOV)       # 3D rotation angle (uniform over sphere)
    phi = [np.repeat(np.random.randint(0, 180, NSNAPS * NEXTRA1), NEXTRA2)]*len(FOV)  # 2D projection rotation


else:
    if NEXTRA1 > 1 or NEXTRA2 > 1:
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

    else:
        X = [0]*NSNAPS ; Y = [0]*NSNAPS
        D = [DISTANCE]*NSNAPS
        ux = [1]*NSNAPS ; uy = [0]*NSNAPS ; uz = [0]*NSNAPS ; u=[0]*NSNAPS
        the = [0]*NSNAPS ; phi = [0]*NSNAPS



def create_mock(i):
    
    if masking[i]:
        single  = files[i]
        mags    = single.replace(PATH, OUTP).replace(SYMBOL,'mags_').replace(SYMBOL2,'')
        snap    = single.split(SYMBOL)[-1]
        print('Mocking', single, flush = True)
        data = []        
        data.append(np.loadtxt(single,skiprows=SKIPROW)[:,MOCK_COLUMNS])
        if SIMTYPE == 'NBODY':
            binary  = single.replace('single', 'binary')
            merger  = single.replace('single', 'merger')

            if COLUMN3 is not None:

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

            if COLUMN4 is not None:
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

            magn = magn[:len(data)]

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

        #Variables to loop over
        if isinstance(DISTANCE, (tuple, list)):
            _FOV = FOV ; _X = X ; _Y = Y ; _ux = ux ; _uy = uy ; _uz = uz
            _the = the ; _phi = phi ; _D = D
            _TARGETS = TARGETS
        else:
            _FOV = [FOV] ; _X = [X] ; _Y = [Y] ; _ux = [ux] ; _uy = [uy] ; _uz = [uz]
            _the = [the] ; _phi = [phi] ; _D = [D]
            _TARGETS = [TARGETS]

        print(_FOV)
        ellipticity_ = []
        pos_angle_ = []
        remnants_ = []
        mocks_ = []
        default_shapes = []
        for fov_,x_,y_,ux_,uy_,uz_,the_,phi_,d_ in zip(_FOV, _X, _Y, _ux, _uy, _uz, _the, _phi, _D):

            #Get correct PSFs
            #Makes a dictionary of psfs with keys of photometric_filter
            if INSTRUMENT == 'HST':
                rnd     = np.random.choice(['circular', 'empirical', 'normal', 'smoothed'])        
                dtype   = '.npy'
                oversamp = None
            elif INSTRUMENT == 'JWST': #FITS file
                rnd = ''
                dtype = '.fits'
                oversamp = None
            elif INSTRUMENT == 'Euclid': #FITS file
                rnd = ''
                dtype = '.fits'
                oversamp = 10
            else:
                rnd     = ''
                dtype   = '.dat'
                oversamp = None
                
            psf     = os.path.join(PSF, rnd)
            psfs,psf_meta = get_psfs(psf, PHOTOMETRIC_FILTERS, dtype=dtype, oversamp=oversamp)

            if psf_meta is not None:
                print('PSF_meta', psf_meta)

                if UPSAMPLE:
                    pixel_scale = {f:psf_meta[f]['pixelscl'] for f in PHOTOMETRIC_FILTERS}
                    true_pixel_scale = {f:psf_meta[f]['det_pixelscl'] for f in PHOTOMETRIC_FILTERS}
                    oversamp = {f:psf_meta[f]['oversamp'] for f in PHOTOMETRIC_FILTERS}
                else:
                    pixel_scale = {f:psf_meta[f]['det_pixelscl'] for f in PHOTOMETRIC_FILTERS}
                    true_pixel_scale = pixel_scale
                    oversamp = None

                pixel_scale_nones = [ps is None for ps in pixel_scale.values()]

                if any(pixel_scale_nones):
                    if PIXSCALE is None:
                        raise ValueError('No pixelscale set')
                    else:
                        for f,mask in zip(pixel_scale.keys(), pixel_scale_nones):
                            if mask:
                                pixel_scale[f] = true_pixel_scale[f] = PIXSCALE            

            else:
                if UPSAMPLE and FACTOR is not None:
                    pixel_scale      = PIXSCALE / int(FACTOR)   # oversampled scale for histogram
                    true_pixel_scale = PIXSCALE
                    oversamp         = FACTOR
                else:
                    pixel_scale = true_pixel_scale = PIXSCALE   
                    oversamp    = None

            print('over-writing mocker pixelscale and re-computing grid')
            if UPSAMPLE:
                if psf_meta is not None:
                    oversamp = {f: psf_meta[f]['oversamp'] for f in PHOTOMETRIC_FILTERS}
                elif FACTOR is not None:
                    oversamp = int(FACTOR)   # scalar: same oversamp for all filters (HST)
                else:
                    oversamp = None
            else:
                oversamp = None


            if isinstance(true_pixel_scale, dict):
                # Identify the coarsest band (largest pixel scale = smallest image)
                coarsest_filter = max(true_pixel_scale, key=true_pixel_scale.get)
                coarsest_pix    = true_pixel_scale[coarsest_filter]
            else:
                coarsest_filter = None
                coarsest_pix    = true_pixel_scale

            current_fov      = fov
            raw_coarse_shape = current_fov / coarsest_pix   # float number of pixels in coarsest band

            # Snap coarsest band to nearest acceptable shape
            snapped_coarse = acceptible_image_shapes[
                np.argmin(np.abs(acceptible_image_shapes - raw_coarse_shape))
            ]

            # Back-derive FOV from the snapped coarse shape — this is the authoritative FOV
            fov_eff = snapped_coarse * coarsest_pix

            print(f'Coarsest band ({coarsest_filter}): raw={raw_coarse_shape:.1f} → snapped={snapped_coarse}')
            print(f'Derived FOV: {fov_eff:.4f} arcsec')
            if isinstance(true_pixel_scale, dict):
                for f, pix in true_pixel_scale.items():
                    implied = fov_eff / pix
                    print(f'  {f}: implied shape = {implied:.2f} px (pix_scale={pix})')
            #Comment: How it should work: provide the "upsampled pixelscale" (automatic if psf is upsampled) and the corresponding factor!

            mocker = Mock(
                data                =   data,
                mags                =   magn[:,FILTERS],
                pix_scale           =   pixel_scale,
                fov                 =   fov_,
                X_C                 =   x_[i],
                Y_C                 =   y_[i],
                versor              =   (ux_[i], uy_[i], uz_[i]),
                rotation_angle_3d   =   the_[i],
                rotation_angle_2d   =   phi_[i],
                distance            =   d_[i],
                output_folder       =   os.path.join(OUTP, 'Mocks', INSTRUMENT),            
                photometric_filter  =   PHOTOMETRIC_FILTERS,
                #Below are the default values (works if MOCK_COLUMNS is applied before)
                stellar_index       =   0,
                mass_index          =   1,
                pos_index           =   [2,3,4],
                vel_index           =   [5,6,7],
                radius_index        =   8,
                type_index          =   9,
                #Necessary if upsampled
                true_pix_scale      =   true_pixel_scale, 
                oversamp            =   oversamp,                 
                )

            
            print(f'Using a FoV of {mocker.fov_x} at a distance of {d_[i]:.4f} kpc')

            print('Auto-correcting image shape to be consistent with a multiple of 2')
            mocker.compute_grid()
            default_shapes.append(snapped_coarse)
            mocker.get_padding(psfs)
            

            if UPSAMPLE: #TODO: If PSF is oversampled, then re-sample it and do things normally!
                print(f'Creating upsampled mocks')# using factors of {f:m['Oversample'] for f,m in meta.items()}')
                if psf_meta is not None:
                    print(psf_meta.keys())
                    print(psf_meta[mocker.filters[0]].keys())
                    factors = {f:m['oversamp'] for f,m in psf_meta.items()}
                else:
                    factors = FACTOR
                mock    = mocker.create_upsampled_mock(psfs, factors, sol_mags=sol_mags, upsample_psf = not PSFs_ARE_UPSAMPLED)
            else:
                images  = mocker.create_mock()
                mock    = mocker.convolve(images, psfs, sigma = None)
            
            #In create_mock we calculate ellipticity and position_angle within the FoV
            print('Computing ellipticity and position angle within maximum circular radius inside FoV')
            ellipticity = mocker.ellipticity
            pos_angle   = mocker.position_angle
            print('Extracting remnants within FoV')
            mocker.get_remnants()               #Get numbers and masses of stellar remnants!

            ellipticity_.append(ellipticity)
            pos_angle_.append(pos_angle)
            remnants_.append([mocker.NBHs, mocker.MBHs, mocker.NNSs, mocker.MNSs, mocker.NWDs, mocker.MWDs])
            mocks_.append(mock)


        print('Lengths', ellipticity_, len(ellipticity_), len(pos_angle_), len(mocks_))
        #Convolves the images with psf | mass (and nums) are not convolved, optional with sigma: gaussian kernel.
        
        #Voila! We can now save the mock image and derived properties into a binary file
        print('Saving mock images for', _TARGETS, flush = True)
        #TODO: make the same file include all the different shapes and distances!
        with h5py.File(os.path.join(outp_folder,f'img_{i}.hd5'), "w") as f:
            
            #FOV-independent
            f.attrs["simulation"]   = SIMULATION
            f.attrs["metallicity"]  = METALLICITY
            f.attrs["instrument"]   = INSTRUMENT
            f.attrs["psf"]          = str(rnd)
            f.attrs["snapshot"]     = snap
            f.attrs["filters"]      = PHOTOMETRIC_FILTERS
            f.attrs["lambda_ref"]   = [lambda_ref[filt] for filt in PHOTOMETRIC_FILTERS]
            f.attrs["lambda_min"]   = [lambda_min[filt] for filt in PHOTOMETRIC_FILTERS]
            f.attrs["lambda_max"]   = [lambda_max[filt] for filt in PHOTOMETRIC_FILTERS]            
            f.attrs["pixelscale"]   = list(mocker.true_pix_scale.values()) if isinstance(mocker.true_pix_scale, dict) else mocker.true_pix_scale

            f.attrs["age"]          = age
            f.attrs["ux"]           = _ux[0][i]     #ux_[i]?
            f.attrs["uy"]           = _uy[0][i]     #uy_[i]?
            f.attrs["uz"]           = _uz[0][i]     #uz_[i]?
            f.attrs["rot3D"]        = _the[0][i]    #the_[i]?
            f.attrs["rot2D"]        = _phi[0][i]    #phi_[i]?

            for j, (name,fov_) in enumerate(zip(_TARGETS,_FOV)):
                
                #shape = mocks_[j].values[0].shape

                #grp = f.create_group(f"shape_{shape[0]}") #GIVE SHAPE
                grp = f.create_group(name) #GIVE SHAPE

                #fov dependent
                grp.attrs["fov"]          = fov_
                grp.attrs["ellipticity"]  = ellipticity_[j]
                grp.attrs["pos_angle"]    = pos_angle_[j]
                grp.attrs["dis"]          = _D[j][i]
                grp.attrs["N_BHs"]        = remnants_[j][0]
                grp.attrs["M_BHs"]        = remnants_[j][1]
                grp.attrs["N_NSs"]        = remnants_[j][2]
                grp.attrs["M_NSs"]        = remnants_[j][3]
                grp.attrs["N_WDs"]        = remnants_[j][4]
                grp.attrs["M_WDs"]        = remnants_[j][5]
                grp.attrs["X_C"]          = _X[j][i]
                grp.attrs["Y_C"]          = _Y[j][i]


                for layer, img in mocks_[j].items():
                    
                    #TODO: ADD TOTAL MAGNITUDE OF CLUSTER? AND PASSBANDS USED ETC? SHOULD ALSO RANDOMISE PSF --> indicate which one is used

                    grp.create_dataset(layer, data=img, compression="gzip", compression_opts=4) #4 --> 2.7MB/file, 8 gives same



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