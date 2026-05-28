import os

import numpy as np
import astropy.units as u
from astropy.io import fits
from astropy.convolution import convolve_fft #change to scipy?
from scipy.ndimage import gaussian_filter, fourier_shift, zoom
from numpy.fft import fft2, ifft2

from .constants import *
from .functions import get_ellipticity, read_psf_meta

#TODO: Make the rotation take the data as inputs so we can do multiple versions directly! Instead of using self.data

class Mock:
    def __init__(
            self, 
            data, 
            mags, 
            pix_scale,                          #arcsec / pixel
            fov,                                #arcsec
            fov_y               =   None,             
            X_C                 =   0.0,        #arcsec
            Y_C                 =   0.0,        #arcsec
            versor              =   (1,0,0),
            rotation_angle_3d   =   0.0,        #deg
            rotation_angle_2d   =   0.0,        #deg
            distance            =   1.0,        #kpc
            output_folder       =   "output",
            photometric_filter  = ('F336W', 'F475W', 'F814W'),
            **kwargs
            ):
        """
        inputs:
        data                :   datafile/snapshot of a simulation
        mags                :   datafile with corresponding magnitudes
        pix_scale           :   pixelscale
        fov                 :   Field of view
        fov_y               :   Number of pixels along y if different to x, default: None,
        X_C                 :   Offset from center of image to place the cluster in x, default: 0
        Y_C                 :   Offset from center of image to place the cluster in y, default: 0
        versor              :   Axis around which the cluster is rotated by rotation_angle_3d, default: (1,0,0)
        rotation_angle_3d   :   Rotate the cluster in 3D cartesian coordinates [deg], default: 0
        rotation_angle_2d   :   Rotate the projected cluster in the image [deg], default: 0
        distance            :   Distance at which to place the cluster [kpc], default: 1
        output_folder       :   Path to the outputfolder where the mock images will be saved
        phometric_filter    :   Tuple of the photometric passbands to consider for the mock image generator

        kwargs:
        stellar_index   :   column index of stellar id in data
        mass_index      :   column index of stellar mass in data
        pos_index       :   column indices of x,y,z in data
        vel_index       :   column indices of vx,vy,vz in data
        radius_index    :   column index of stellar type in data
        type_index      :   column index of stellar type in data
        """
        #TODO: take as input only the paths to data and mags? Need to work out how to specify the indices?
        # accept as kwargs the mass_index etc. and if not present then default to Paolo's nbody6++gpu outputs?

        self.filters    = photometric_filter
        self.data       = data
        self.mags       = {f: mags[...,i] for i,f in enumerate(self.filters)}
        
        if fov_y is None:
            self.fov_x = self.fov_y = fov
        else:
            self.fov_x = fov
            self.fov_y = fov_y
        
        self.pix_scale          = pix_scale
        self.versor             = np.array(versor)/np.linalg.norm(versor)
        self.rotation_angle_3d  = np.radians(rotation_angle_3d)
        self.rotation_angle_2d  = np.radians(rotation_angle_2d)
        self.X_C                = X_C
        self.Y_C                = Y_C
        self.distance           = distance * 1000. #kpc --> pc
        self.output_folder      = output_folder

        if kwargs.get('compute_grid', True):
            self.compute_grid()
            print('Auto-computing grid.')
        else:
            print('Auto-computing grid has been turned off.')

        self.stellar_id     = kwargs.get('stellar_index', 0)        
        self.stellar_mass   = kwargs.get('mass_index', 1)        
        self.xyz            = kwargs.get('pos_index', [2,3,4])
        self.vxyz           = kwargs.get('vel_index', [5,6,7])
        self.radius         = kwargs.get('radius_index', 8)
        self.stellar_type   = kwargs.get('type_index', 9)

        # Ensure output folder exists
        os.makedirs(self.output_folder, exist_ok=True)

        self.rad_2_arcsec   = u.rad.to(u.arcsec)
        self.sol_mags       = sol_mags

    def compute_grid(self):
        # For defining the FoV
        if isinstance(self.pix_scale, dict):
            
            self.nx = {} ; self.ny = {}
            self.x_grid = {} ; self.y_grid = {}
            self.X_grid = {} ; self.Y_grid = {}

            for f,pix in self.pix_scale.items():

                # If oversamp is known, snap to n_det * oversamp so downsampling is exact
                if hasattr(self, 'oversamp') and self.oversamp is not None:
                    self.nx[f] = int(np.round(self.fov_x / self.true_pix_scale[f])) * self.oversamp[f]
                    self.ny[f] = int(np.round(self.fov_y / self.true_pix_scale[f])) * self.oversamp[f]
                else:
                    self.nx[f] = int(np.round(self.fov_x / pix))
                    self.ny[f] = int(np.round(self.fov_y / pix))

                # Create 2D grid
                self.x_grid[f] = np.linspace(0, self.fov_x, self.nx[f], endpoint=False)
                self.y_grid[f] = np.linspace(0, self.fov_y, self.ny[f], endpoint=False)
                self.X_grid[f], self.Y_grid[f] = np.meshgrid(self.x_grid[f], self.y_grid[f], indexing='xy')
                print('DEBUG GRID', self.nx[f], self.X_grid[f].shape)

        else:        
            self.nx = int(np.round(self.fov_x / self.pix_scale))
            self.ny = int(np.round(self.fov_y / self.pix_scale))

            # Create 2D grid
            self.x_grid = np.linspace(0, self.fov_x, self.nx, endpoint=False)
            self.y_grid = np.linspace(0, self.fov_y, self.ny, endpoint=False)
            self.X_grid, self.Y_grid = np.meshgrid(self.x_grid, self.y_grid, indexing='xy')
        

    def rotate_3d(self, positions):
        """
        Rotate 3D positions around self.versor by self.rotation_angle_3d
        Using Rodrigues' rotation formula
        """
        k           = self.versor
        theta       = self.rotation_angle_3d
        kx, ky, kz  = k

        # Rodrigues rotation matrix
        K = np.array([[0, -kz, ky],
                      [kz, 0, -kx],
                      [-ky, kx, 0]])

        I = np.eye(3)
        R = I + np.sin(theta)*K + (1-np.cos(theta))*(K @ K)
        return positions @ R.T

    def rotate_2d(self, x, y):
        """
        Rotate projected x,y coordinates in the 2D plane
        """
        theta = self.rotation_angle_2d
        x_new = x*np.cos(theta) - y*np.sin(theta)
        y_new = x*np.sin(theta) + y*np.cos(theta)
        return x_new, y_new

    def project_to_grid(self, to_indices = True):
        """
        Apply 3D rotation, shift, distance scaling, 2D rotation, 
        and convert to pixel coordinates
        """

        positions = self.data[:, self.xyz]
        
        # Rotate in 3D
        positions = self.rotate_3d(positions)

        # Scale by distance (small angle approximation)
        positions_proj = positions[:, :2] / self.distance * self.rad_2_arcsec

        # 2D rotation
        x_rot, y_rot = self.rotate_2d(positions_proj[:, 0], positions_proj[:, 1])

        x_rot += self.X_C
        y_rot += self.Y_C

        #Compute ellipticity within a radius set by the closest edge
        max_rad = min(
            self.X_C - (-self.fov_x/2)  , #x_left
            (self.fov_x/2) - self.X_C   , #x_right
            self.Y_C - (-self.fov_y/2)  , #y_bottom
            (self.fov_y/2) - self.Y_C   , #y_top
        )

        self.ellipticity, self.position_angle = get_ellipticity(
            x_rot,
            y_rot,
            self.X_C,
            self.Y_C,
            R_max=max_rad
        )
        if isinstance(self.pix_scale, dict):

            if to_indices:
                # Convert to pixel indices
                i_pix = {f:np.floor(x_rot / pix_scale).astype(int) for f,pix_scale in self.pix_scale.items()}
                j_pix = {f:np.floor(y_rot / pix_scale).astype(int) for f,pix_scale in self.pix_scale.items()}                
            else:
                i_pix = {f:x_rot / pix_scale for f,pix_scale in self.pix_scale.items()}
                j_pix = {f:y_rot / pix_scale for f,pix_scale in self.pix_scale.items()}

            print('DEBUG:', i_pix.keys(), j_pix.keys())
            print('DEBUG:', type(i_pix[self.filters[0]]), type(j_pix[self.filters[0]]))
            #print('DEBUG:', i_pix[self.filters[0]], j_pix[self.filters[0]])

            mags = {} ; data = {}
            for f in self.filters:
                #Center the image
                i_pix[f] = i_pix[f] + self.nx[f] / 2
                j_pix[f] = j_pix[f] + self.ny[f] / 2

                # Mask out-of-bounds
                mask    = (i_pix[f] >= 0) & (i_pix[f] < self.nx[f]) & (j_pix[f] >= 0) & (j_pix[f] < self.ny[f])
                i_pix[f]   = i_pix[f][mask]
                j_pix[f]   = j_pix[f][mask]

                mags[f]    = self.mags[f][mask]
                data[f]    = self.data[mask]
                
        else:

            if to_indices:
                # Convert to pixel indices

                i_pix = np.floor(x_rot / self.pix_scale).astype(int)
                j_pix = np.floor(y_rot / self.pix_scale).astype(int)
            else:
                i_pix = x_rot / self.pix_scale
                j_pix = y_rot / self.pix_scale

            #Center the image
            i_pix = i_pix + self.nx / 2
            j_pix = j_pix + self.ny / 2      

            # Mask out-of-bounds
            mask    = (i_pix >= 0) & (i_pix < self.nx) & (j_pix >= 0) & (j_pix < self.ny)
            i_pix   = i_pix[mask]
            j_pix   = j_pix[mask]

            mags    = {f:self.mags[f][mask] for f in self.filters}        
            data    = self.data[mask]        

        return i_pix, j_pix, mags, data

    def create_mock(self):
        """
        Main function for generating the mock images, and the computationally cheapest.

        Variations of this function exist in create_true_mock and create_upsampled_mock,
        and can be combined with the self.convolve(...) function to generate mock images.
        
        """

        i_pix, j_pix, mags, data = self.project_to_grid(True)
        
        images = {}
        
        for f in self.filters:
            flux = (np.where(
                data[:,self.stellar_type] > 12,                 #NS or BH
                1e-9,
                np.power(10, (0.4 * (sol_mags[f] - mags[f])))
            ) if not isinstance(self.pix_scale, dict) else 
            np.where(
                data[f][:,self.stellar_type] > 12,                 #NS or BH
                1e-9,
                np.power(10, (0.4 * (sol_mags[f] - mags[f])))
            ) 
            )

            img, _, _ = (np.histogram2d(
                j_pix, i_pix,
                bins=[self.ny, self.nx],
                range=[[0, self.ny], [0, self.nx]],
                weights=flux
            ) if not isinstance(self.pix_scale, dict) else 
            np.histogram2d(
                j_pix[f], i_pix[f],
                bins=[self.ny[f], self.nx[f]],
                range=[[0, self.ny[f]], [0, self.nx[f]]],
                weights=flux
            )
            )

            images[f] = img

        # Mass map
        mass_map, _, _ = (np.histogram2d(
            j_pix, i_pix,
            bins=[self.ny, self.nx],
            range=[[0, self.ny], [0, self.nx]],
            weights=data[:,self.stellar_mass]
        )  if not isinstance(self.pix_scale, dict) else 
        np.histogram2d(
            j_pix[self.filters[0]], i_pix[self.filters[0]],
            bins=[self.ny[self.filters[0]], self.nx[self.filters[0]]],
            range=[[0, self.ny[self.filters[0]]], [0, self.nx[self.filters[0]]]],
            weights=data[self.filters[0]][:,self.stellar_mass]
        )
        )

        images['mass'] = mass_map

        # Number map
        nums_map, _, _ = (np.histogram2d(
            j_pix, i_pix,
            bins=[self.ny, self.nx],
            range=[[0, self.ny], [0, self.nx]]         
        ) if not isinstance(self.pix_scale, dict) else 
        np.histogram2d(
            j_pix[self.filters[0]], i_pix[self.filters[0]],
            bins=[self.ny[self.filters[0]], self.nx[self.filters[0]]],
            range=[[0, self.ny[self.filters[0]]], [0, self.nx[self.filters[0]]]]
        )
        )
        images['nums'] = nums_map
        
        return images

    def get_psfs(self, path, filters = None, dtype = '.dat', oversamp = None):
        psfs = {}
        meta = {} if dtype == '.fits' else None
        if filters is None:
            iterate = self.filters
        else:
            iterate = filters
        for f in iterate:
            file = os.path.join(path, f'PSF_{f}{dtype}')
            if dtype == '.dat':
                psf_data = np.loadtxt(file)
                Npsf = int(np.sqrt(psf_data.shape[0]))    
                psfs[f] = psf_data[:,-1].reshape((Npsf, Npsf))
            elif dtype == '.npy':                
                psfs[f] = np.load(file)
            elif dtype == '.fits':
                with fits.open(file) as hdul:
                    psfs[f] = hdul[0].data
                    meta[f] = read_psf_meta(hdul, oversamp)
            else:
                raise ValueError('file format currently not supported')
        return psfs, meta

    def convolve(self, images, psfs, sigma = None):
        
        mock_images = {}
        for f in self.filters:
            mock_images[f] = convolve_fft(images[f], psfs[f])
        
        #mock_images['mass'] = convolve_fft(images['mass'], psfs['F475W'])
        if sigma is None:
            mock_images['mass'] = images['mass']
        else:
            if images['mass'].ndim > 2:
                kernel = (0, sigma, sigma)
            else:
                kernel = (sigma, sigma)
            mock_images['mass'] = gaussian_filter(images['mass'], kernel)
        return mock_images

    def get_remnants(self, BHid = 14, NSid = 13, WDid = [10,11,12]):

        st_types = self.data[:,self.stellar_type]

        BHs = self.data[st_types == BHid]
        NSs = self.data[st_types == NSid]
        WDs = self.data[np.isin(st_types, WDid)]

        self.NBHs = len(BHs)
        self.MBHs = np.sum(BHs[:,self.stellar_mass])

        self.NNSs = len(NSs)
        self.MNSs = np.sum(NSs[:,self.stellar_mass])

        self.NWDs = len(WDs)
        self.MWDs = np.sum(WDs[:,self.stellar_mass])


    def create_true_mock(self, psfs, sol_mags = sol_mags): #WARNING: DOES NOT WORK, GIVES NANS! DO NOT USE
        "Allows for sub-pixel variation of the PSFs, e.g. each star is convolved individually"

        i_pix, j_pix, mags, data = self.project_to_grid(False)        
        images = {}
                
        for f in self.filters:        

            flux = np.where(
                data[:,self.stellar_type] > 12,                 #NS or BH
                1e-9,
                np.power(10, (0.4 * (sol_mags[f] - mags[f])))
            )
            
            psf = psfs[f]
                        
            image0 = np.zeros((self.nx, self.ny))                        
            
            image = looper(image0, i_pix, j_pix, flux, psf)
                        
            images[f] = image

        # Mass map
        mass_map, _, _ = np.histogram2d(
            j_pix, i_pix,
            bins=[self.ny, self.nx],
            range=[[0, self.ny], [0, self.nx]],
            weights=data[:,self.stellar_mass]
        )
        images['mass'] = mass_map

        # Number map
        nums_map, _, _ = np.histogram2d(
            j_pix, i_pix,
            bins=[self.ny, self.nx],
            range=[[0, self.ny], [0, self.nx]]         
        )
        images['nums'] = nums_map
        
        return images


    def create_upsampled_mock(self, psfs, factor, sigma = 0, sol_mags = sol_mags, upsample_psf = True): 
        """
        Computationally cheaper than create_true_mock, still expensive

        zx: binary refinement factor e.g. 2^zx -- since psf always uneven
        
        """              
        if not isinstance(self.pix_scale, dict):                
            factor = int(factor)

        print(f'Upsampling each pixel into {factor}x{factor} new pixels')
        
        i_pix, j_pix, mags, data = self.project_to_grid(False)        

        images = {}
        upsampled_psf = {}

        for f in self.filters:        
            flux = (np.where(
                data[:,self.stellar_type] > 12,                 #NS or BH
                1e-9,
                np.power(10, (0.4 * (sol_mags[f] - mags[f])))
            ) if not isinstance(self.pix_scale, dict) else 
            np.where(
                data[f][:,self.stellar_type] > 12,                 #NS or BH
                1e-9,
                np.power(10, (0.4 * (sol_mags[f] - mags[f])))
            )
            )

            #Upsampled approach
            img, _, _ = (np.histogram2d(
                j_pix, i_pix,
                bins=[self.ny, self.nx], #bins=[self.ny*factor, self.nx*factor],
                range=[[0, self.ny], [0, self.nx]],
                weights=flux
            ) if not isinstance(self.pix_scale, dict) else 
            np.histogram2d(
                j_pix[f], i_pix[f],
                bins=[self.ny[f], self.nx[f]], #bins=[self.ny[f]*factor[f], self.nx[f]*factor[f]],
                range=[[0, self.ny[f]], [0, self.nx[f]]],
                weights=flux
            )
            )

            #Do the same for the PSF
            psf = psfs[f]
            if upsample_psf:
                print('Upsampling the PSFs')
                if isinstance(self.pix_scale, dict):
                    psf_hi = np.repeat(np.repeat(psf, factor[f], axis=0), factor[f], axis=1) / (factor[f] * factor[f])
                else:
                    psf_hi = np.repeat(np.repeat(psf, factor, axis=0), factor, axis=1) / (factor * factor)
                upsampled_psf[f] = psf_hi
            else:
                upsampled_psf[f] = psf

            images[f] = img

        # Mass map
        mass_map, _, _ = (np.histogram2d(
            j_pix, i_pix,
            bins=[self.ny, self.nx],
            range=[[0, self.ny], [0, self.nx]],
            weights=data[:,self.stellar_mass]
        )  if not isinstance(self.pix_scale, dict) else 
        np.histogram2d(
            j_pix[self.filters[0]], i_pix[self.filters[0]],
            bins=[self.ny[self.filters[0]], self.nx[self.filters[0]]],
            range=[[0, self.ny[self.filters[0]]], [0, self.nx[self.filters[0]]]],
            weights=data[self.filters[0]][:,self.stellar_mass]
        )
        )

        images['mass'] = mass_map
        # Number map
        nums_map, _, _ = (np.histogram2d(
            j_pix, i_pix,
            bins=[self.ny, self.nx],
            range=[[0, self.ny], [0, self.nx]]         
        ) if not isinstance(self.pix_scale, dict) else 
        np.histogram2d(
            j_pix[self.filters[0]], i_pix[self.filters[0]],
            bins=[self.ny[self.filters[0]], self.nx[self.filters[0]]],
            range=[[0, self.ny[self.filters[0]]], [0, self.nx[self.filters[0]]]]
        )
        )
        images['nums'] = nums_map

        print("PRE-CONVOLVING IMG:", [(f,im.shape) for f,im in images.items()])
        print("PRE-CONVOLVING PSF:", [(f,im.shape) for f,im in upsampled_psf.items()])
        mock_images = self.convolve(images, upsampled_psf, sigma)

        for f in self.filters:
            print('DOWNSAMPLING', f, self.ny/factor if not isinstance(self.pix_scale, dict) else self.ny[f]/factor[f])
            mock_images[f] = (mock_images[f].reshape(self.ny//factor, factor, self.nx//factor, factor).sum(axis=(1, 3))
                              if not isinstance(self.pix_scale, dict) else 
                              mock_images[f].reshape(self.ny[f]//factor[f], factor[f], self.nx[f]//factor[f], factor[f]).sum(axis=(1, 3))
            )

        return mock_images


def load_star_data(path, n_stars, shared_pos_slice, shared_vel_slice, per_star_cols, block_offsets, skiprow):
    """
    path: path to files
    n_stars: number of stars per row
    shared_pos_slice: slice for positions
    shared_vel_slice: slice for velocities
    per_star_cols: dict of per-star field offsets (relative to star block)
    block_offsets: list of absolute offsets for each star's block
    """

    data = np.loadtxt(path, skiprows=skiprow)

    all_star_blocks = []
    for i in range(n_stars):
        # compute absolute columns for this star
        cols = [
            block_offsets[i] + per_star_cols["name"],
            block_offsets[i] + per_star_cols["mass"],
            *range(shared_pos_slice.start, shared_pos_slice.stop),
            *range(shared_vel_slice.start, shared_vel_slice.stop),
            block_offsets[i] + per_star_cols["radius"],
            block_offsets[i] + per_star_cols["stellar_type"],
        ]
        if data.ndim > 1:
            all_star_blocks.append(data[:, cols])
        else:
            all_star_blocks.append(data[cols])

    # concatenate vertically: one row per star
    return np.vstack(all_star_blocks)


def looper(image, i_pix, j_pix, flux, psf):
    
    image_shape = image.shape
    psf_shape = psf.shape
    psf_center = (psf_shape[0] // 2, psf_shape[1] // 2)    
    if np.isnan(psf).any():        
        raise ValueError('NaN detected in psf')

    counter = 0
    for i,j,F in zip(i_pix, j_pix, flux):
        
        if F == 1e-9: #Stellar remnant
            print("Stellar remnant! Skipping")
            continue
        elif np.isnan(F):
            print("Flux is nan! Skipping")
            continue
        elif F < 0:
            print("Flux is negative! Skipping")
            continue            

        # Calculate integer and fractional offsets
        int_x, frac_x = divmod(i, 1)
        int_y, frac_y = divmod(j, 1)

        # Shift PSF by fractional pixel offset using Fourier shift
        shifted_psf = ifft2(fourier_shift(fft2(psf), [-frac_y, -frac_x])).real
        
        #shifted_psf = np.clip(shifted_psf, 0, np.inf)
        shifted_psf = np.abs(shifted_psf)
        shifted_psf /= shifted_psf.sum()

        if np.isnan(shifted_psf).any():
            np.nan_to_num(shifted_psf, False)
            print('psf_shifted nan')
            print('psf_shifted max', np.nanmax(shifted_psf))
            print('psf_shifted sum', np.nansum(shifted_psf))        
        elif (shifted_psf < 0).any():
            print('psf_shifted < 0')
            print('psf_shifted min', np.nanmin(shifted_psf))
            print('psf_shifted max', np.nanmax(shifted_psf))
            print('psf_shifted sum', np.nansum(shifted_psf))                

        # Calculate pixel ranges to place PSF
        x_start = int(int_x) - psf_center[1]
        y_start = int(int_y) - psf_center[0]

        # Handle boundary conditions and add scaled PSF
        x_end = x_start + psf_shape[1]
        y_end = y_start + psf_shape[0]

        # Add to image with boundary checks
        x_slice_img = slice(max(x_start, 0), min(x_end, image_shape[1]))
        y_slice_img = slice(max(y_start, 0), min(y_end, image_shape[0]))

        x_slice_psf = slice(max(0, -x_start), psf_shape[1] - max(0, x_end - image_shape[1]))
        y_slice_psf = slice(max(0, -y_start), psf_shape[0] - max(0, y_end - image_shape[0]))

        convolved_star = F * shifted_psf[y_slice_psf, x_slice_psf]

        if np.isnan(convolved_star).any():
            print('convolved_star nan!')
            print('Flux is', F)
            print('x_slice_img is', x_slice_img)
            print('y_slice_img is', y_slice_img)
            print('x_slice_psf is', x_slice_psf)
            print('y_slice_psf is', y_slice_psf)
        elif np.any(convolved_star < 0):
            print('convolved_star < 0!')
            print('Flux is', F)            
            print('x_slice_img is', x_slice_img)
            print('y_slice_img is', y_slice_img)
            print('x_slice_psf is', x_slice_psf)
            print('y_slice_psf is', y_slice_psf)


        image[y_slice_img, x_slice_img] += convolved_star
        counter += 1

    print(counter, len(i_pix))
    return image
