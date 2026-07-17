#Example script to make one mock image
import time
start = time.time()
import os
import re
import glob
import h5py 

import numpy as np
import matplotlib.pyplot as plt

from modules.modules import Mock, load_star_data, get_psfs

simulation          = 'SIM_A_R1_d10' #simulation of choice
instrument          = 'HST' #example instrument
filters             = slice(1,4) #Get the indices of the associated passbands in the mag files
pixelscale          = 0.04 #Pixelscale, can also be read from a PSF file's meta data (if applicable)
phot_filter         = 'F336W', 'F475W', 'F814W'
PSF_path            = os.path.join('psfs', instrument)
FOV                 = 12.0 #Field of view in arcsec
upsample            = True #Should images/psfs be upsampled during creation (final output is NOT upsampled)
factor              = 4
psf_is_upsampled    = False #is the psf upsampled? Yes for JWST and Euclid


#These are the base sizes we allow the coarsest image to have (relevant for AI)
acceptible_image_shapes = np.array([16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536])


#Solar magnitudes in different passbands | Values from SVO
#HST: ST mags | JWST, Euclid, LSST: AB mags
sol_mags = {
    'F336W': 5.582, 'F475W': 4.783, 'F814W': 5.357, #HST
    'F070W': 4.561, 'F090W': 4.511, 'F115W': 4.541, 'F150W': 4.629, 'F200W': 4.982, 'F277W': 5.571, 'F356W': 6.06, 'F444W': 6.54, #JWST
    'VIS': 4.586, 'NISP-Y': 4.526, 'NISP-J': 4.584, 'NISP-H': 4.794, #Euclid
    'u': 6.252, 'g': 5.081, 'r': 4.638, 'i': 4.532 #LSST
    }


#data columns
mass_id = 1
pos_id  = slice(2,5)
vel_id  = slice(5,8)
rad_id  = 9

#We need:
#name mass pos vel radius stellar-type | from raw "single" output file
mock_columns = [
    0,
    mass_id,
    *range(*pos_id.indices(100)), 
    *range(*vel_id.indices(100)), 
    rad_id, 
    -1
    ] 

# Augmentation
X = Y = 0                   #Offset from centre in arcsec
D = 785.0                   #Distance in kpc

ux = 1 ; uy = 0 ; uz = 0    #Versor around which rotation happens (cartesian space)

th = 45.0                   #3D rotation angle in deg
ph = 45.0                   #2D rotation angle in deg (rotates projected position)

#________________________________ Paths and data ________________________________

#Example folder with magnitudes
mag_path    = os.path.join('output', 'output_'+simulation)
mag_file_   = os.path.join(mag_path, 'mags_*')
mag_files   = glob.glob(mag_file_)
mag_files.sort(key=lambda f: int(re.sub('\D', '', f))) #Ordered

#Get the corressponding simulation snapshot files
data_path   = f"/home/pbianchini/SimulationsGCs/{simulation}/" 
snap_type   = 'single.40_'
data_file_  = os.path.join(data_path, snap_type + '*')
data_files  = [f.replace(mag_file_[:-1], data_file_[:-1]) for f in mag_files]

#Nbody simulations have a global info file, get physical timestep
g30_s   = os.path.join('/',*data_files[0].split('/')[:-1], 'global.30')
g30     = np.loadtxt(g30_s, skiprows=1)
t_conv  = g30[1,1]/g30[1,0]

#Example output folder (same parent directory as magnitude files)
#outp_folder = os.path.join(mag_path,f'Mocks/{instrument}')
outp_folder = os.path.join(f'Mock_Example/{instrument}')
os.makedirs(outp_folder, exist_ok=True)

index   = -1 #last snapshot
mag_f   = mag_files[index]
data_f  = data_files[index]

#Nbody simulation is split into single stars, binaries, and triples
data = []        
data.append(np.loadtxt(data_f,skiprows=1)[:,mock_columns])
binary  = data_f.replace('single', 'binary')
merger  = data_f.replace('single', 'merger')

if False: #Ignore binaries and triplets
    if os.path.isfile(binary):
        data.append(load_star_data(
            binary,
            n_stars=2,
            shared_pos_slice=slice(5, 8),
            shared_vel_slice=slice(8, 11),
            per_star_cols={"name":0, "mass":3, "radius":22, "stellar_type":32},
            block_offsets=[0, 1],  # per-star offset shifts
            skiprow=1 
        ))
    else:
        print('Did not find binary file:', binary)

    if os.path.isfile(merger):
        data.append(load_star_data(
            merger,
            n_stars=3,
            shared_pos_slice=slice(7, 10),
            shared_vel_slice=slice(10, 13),
            per_star_cols={"name":0, "mass":4, "radius":32, "stellar_type":47},
            block_offsets=[0, 1, 2],
            skiprow=1
        ))
    else:
        print('Did not find merger file:', merger)

#Get snapshot number/id
def get_num(f):
    return int(re.search(r'(\d+)(\.\w+)?$', os.path.basename(f)).group(1))

#merge datafiles
data    = np.vstack(data)
magn    = np.loadtxt(mag_f, skiprows=1)
sim_id  = get_num(mag_f)
age  = float(sim_id)*t_conv * 1e-3 #Gyr

if not data.shape[0] == magn.shape[0]:
    print('Incompatible shapes')        
    print('data shape', data.shape[0], 'magn shape', magn.shape[0])        
    print('age', age)
    print('snap', mag_f.split('_')[-1])

    magn = magn[:len(data)]


#________________________________ PSFs ________________________________

#Get PSFs | default HST
psf     = os.path.join(PSF_path, 'normal') #check Cremant/psfs
psfs,psf_meta = get_psfs(psf, phot_filter, dtype='.npy', oversamp=None) #oversamp is read from meta if applicable

#Different passbands can have different pixelscales which we allow for
if psf_meta is not None:
    print('PSF_meta', psf_meta)

    if upsample:
        pixel_scale         = {f:psf_meta[f]['pixelscl'] for f in phot_filter}
        true_pixel_scale    = {f:psf_meta[f]['det_pixelscl'] for f in phot_filter}
        oversamp            = {f:psf_meta[f]['oversamp'] for f in phot_filter}
    else:
        pixel_scale         = {f:psf_meta[f]['det_pixelscl'] for f in phot_filter}
        true_pixel_scale    = pixel_scale
        oversamp            = None

    pixel_scale_nones = [ps is None for ps in pixel_scale.values()]

    if any(pixel_scale_nones):
        if pixelscale is None:
            raise ValueError('No pixelscale set')
        else:
            for f,mask in zip(pixel_scale.keys(), pixel_scale_nones):
                if mask:
                    pixel_scale[f] = true_pixel_scale[f] = pixelscale            

else:
    if upsample and factor is not None:
        pixel_scale      = pixelscale / int(factor)   # oversampled scale for histogram
        true_pixel_scale = pixelscale
        oversamp         = factor
    else:
        pixel_scale = true_pixel_scale = pixelscale   
        oversamp    = None

# If passbands have different pixel-scales, we also want to allow for a common scale
# such that every star ends up in the same pixel, a must for rgb images!

if isinstance(true_pixel_scale, dict):
    # Identify the coarsest band (largest pixel scale = smallest image)
    coarsest_filter = max(true_pixel_scale, key=true_pixel_scale.get)
    coarsest_pix    = true_pixel_scale[coarsest_filter]
else:
    coarsest_filter = None
    coarsest_pix    = true_pixel_scale

current_fov      = FOV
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


#________________________________ MOCK ________________________________

#Instantiate the Mock class

mocker = Mock(
    data                =   data,
    mags                =   magn[:,filters],
    pix_scale           =   pixel_scale,
    fov                 =   fov_eff,
    X_C                 =   X,
    Y_C                 =   Y,
    versor              =   (ux, uy, uz),
    rotation_angle_3d   =   th,
    rotation_angle_2d   =   ph,
    distance            =   D,
    output_folder       =   outp_folder,            
    photometric_filter  =   phot_filter,
    #Below are the default values (works if mock_columns is applied when loading data)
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


print(f'Using a FoV of {mocker.fov_x} at a distance of {mocker.distance:.4f} pc')

mocker.compute_grid()       #Computes a pixel grid for each passband
mocker.get_padding(psfs)    #Pads the grid

# Upsampled or normal mock

if upsample:
    if psf_meta is not None:
        factors = {f:m['oversamp'] for f,m in psf_meta.items()}
    else:
        factors = factor

    mock = mocker.create_upsampled_mock(
        psfs        = psfs, 
        factor      = factors, 
        sol_mags    = sol_mags, 
        upsample_psf= not psf_is_upsampled)

else:
    images  = mocker.create_mock()
    mock    = mocker.convolve(images, psfs, sigma = None)


print('Computing ellipticity and position angle within maximum circular radius inside FoV')
ellipticity = mocker.ellipticity
pos_angle   = mocker.position_angle
print('Extracting remnants within FoV')
mocker.get_remnants()               #Get numbers and masses of stellar remnants!


#________________________________ Save ________________________________

with h5py.File(os.path.join(outp_folder, f'img_{sim_id}.hd5'), 'w') as f:

    #meta data of choice

    f.attrs["simulation"] = simulation
    f.attrs["instrument"] = instrument
    f.attrs["passbands"]  = phot_filter
    
    f.attrs["fov"]  = fov_eff #Error if dict
    
    #augmentation
    f.attrs["ux"] = ux
    f.attrs["uy"] = uy
    f.attrs["uz"] = uz
    f.attrs["th"] = th
    f.attrs["ph"] = ph
    f.attrs["X"]  = X
    f.attrs["Y"]  = Y

    #remnanants
    f.attrs["N_BHs"]        = mocker.NBHs
    f.attrs["M_BHs"]        = mocker.MBHs
    f.attrs["N_NSs"]        = mocker.NNSs
    f.attrs["M_NSs"]        = mocker.MNSs
    f.attrs["N_WDs"]        = mocker.NWDs
    f.attrs["M_WDs"]        = mocker.MWDs

    #properties
    f.attrs["age"] = age
    f.attrs["dis"] = mocker.distance
    f.attrs["ell"] = ellipticity
    f.attrs["p_a"] = pos_angle

    for layer, img in mock.items():
        f.create_dataset(layer, data=img, compression="gzip", compression_opts=4)

        fig, ax = plt.subplots()
        ax.imshow(img, cmap = 'bone' if layer in phot_filter else 'gist_heat', norm = 'log')
        ax.axis('off')
        fig.savefig(os.path.join(outp_folder, layer+'.png'), dpi = 400)
        plt.close()

print(f'Creation of mock image took {(time.time()-start):.2f} seconds')
#EOF