import os

import numpy as np
import astropy.units as u
from astropy.io import fits
from astropy.convolution import convolve_fft #change to scipy?
from scipy.ndimage import gaussian_filter

from .constants import *
from .conversions import *
from .functions import get_ellipticity, read_psf_meta

#TODO: Make the rotation take the data as inputs so we can do multiple versions directly! Instead of using self.data
#TODO: Make mass maps not need padding, upsampling etc?

#TODO: Do we use the PSF's respective upsampling factor or have we reduced it to a common one?
#TODO: Increase JWST M87 to 24x24 pixels?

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

def get_psfs(path, filters, dtype = '.dat', oversamp = None, **kwargs):
            
    psfs = {}
    meta = {} if dtype == '.fits' else None    
    for f in filters:
        file = os.path.join(path, f'PSF_{f}{dtype}')
        if dtype == '.dat':
            psf_data = np.loadtxt(file)
            Npsf = int(np.sqrt(psf_data.shape[0]))    
            psfs[f] = psf_data[:,-1].reshape((Npsf, Npsf))
        elif dtype == '.npy':                
            psfs[f] = np.load(file)
        elif dtype == '.fits':
            with fits.open(file) as hdul:
                psfs[f] = hdul[kwargs.get('fits_id',0)].data
                meta[f] = read_psf_meta(hdul, oversamp)
                if np.isnan(psfs[f]).any():
                    print(f'NaNs detected in PSF: {np.isnan(psfs[f]).sum()} out of {len(psfs[f].ravel())} pixels')
                elif (psfs[f] < 0).any():
                    print(f'<0 detected in PSF: {(psfs[f] < 0).sum()} out of {len(psfs[f].ravel())} pixels')
        else:
            raise ValueError('file format currently not supported')
    return psfs, meta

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
                
        self.true_pix_scale = kwargs.get('true_pix_scale', None)
        self.oversamp       = kwargs.get('oversamp', None)

        # Ensure output folder exists
        os.makedirs(self.output_folder, exist_ok=True)

        self.rad_2_arcsec   = u.rad.to(u.arcsec)        

    def compute_grid(self):
        # For defining the FoV
        if isinstance(self.pix_scale, dict):

            self.nx = {}        ;   self.ny = {}
            self.nx_0 = {}      ;   self.ny_0 = {}
            self.x_grid = {}    ;   self.y_grid = {}
            self.X_grid = {}    ;   self.Y_grid = {}

            for f,pix in self.pix_scale.items():

                # If oversamp is known, snap to n_det * oversamp so downsampling is exact
                if hasattr(self, 'oversamp') and self.oversamp is not None:
                    raw_nx = self.fov_x / self.true_pix_scale[f]
                    raw_ny = self.fov_y / self.true_pix_scale[f]

                    # Round to the nearest even integer: preserves spatial consistency
                    # (same physical FoV for all filters, deviating by at most 1 fine pixel)
                    # while guaranteeing divisibility by 2 after downsampling.
                    det_nx = 2 * int(np.round(raw_nx / 2))
                    det_ny = 2 * int(np.round(raw_ny / 2))
                    self.nx[f] = det_nx * self.oversamp[f]
                    self.ny[f] = det_ny * self.oversamp[f]
                else:
                    self.nx[f] = int(np.round(self.fov_x / pix))
                    self.ny[f] = int(np.round(self.fov_y / pix))

                # Create 2D grid
                self.x_grid[f] = np.linspace(0, self.fov_x, self.nx[f], endpoint=False)
                self.y_grid[f] = np.linspace(0, self.fov_y, self.ny[f], endpoint=False)
                self.X_grid[f], self.Y_grid[f] = np.meshgrid(self.x_grid[f], self.y_grid[f], indexing='xy')                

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

        if not hasattr(self, 'pad'):
            pad = 0
        else:                                    
            pad = self.pad

        if isinstance(self.pix_scale, dict):

            if to_indices:
                # Convert to pixel indices
                i_pix = {f:np.floor(x_rot / pix_scale).astype(int) for f,pix_scale in self.pix_scale.items()}
                j_pix = {f:np.floor(y_rot / pix_scale).astype(int) for f,pix_scale in self.pix_scale.items()}                
            else:
                i_pix = {f:x_rot / pix_scale for f,pix_scale in self.pix_scale.items()}
                j_pix = {f:y_rot / pix_scale for f,pix_scale in self.pix_scale.items()}

            #print('DEBUG:', i_pix.keys(), j_pix.keys())
            #print('DEBUG:', type(i_pix[self.filters[0]]), type(j_pix[self.filters[0]]))
            #print('DEBUG:', i_pix[self.filters[0]], j_pix[self.filters[0]])

            mags = {} ; data = {}
            for f in self.filters:
                pad_f = pad[f] if isinstance(pad, dict) else pad
                #Center the image
                i_pix[f] = i_pix[f] + self.nx[f] / 2
                j_pix[f] = j_pix[f] + self.ny[f] / 2

                # Mask out-of-bounds
                mask    = (i_pix[f] >= -pad_f) & (i_pix[f] < self.nx[f]+pad_f) & (j_pix[f] >= -pad_f) & (j_pix[f] < self.ny[f]+pad_f)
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
            mask    = (i_pix >= -pad) & (i_pix < self.nx+pad) & (j_pix >= -pad) & (j_pix < self.ny+pad)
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

        if not hasattr(self, 'pad'):
            pad = 0
        else:                                    
            pad = self.pad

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
                bins=[self.ny+2*pad, self.nx+2*pad],
                range=[[-pad, self.ny+pad], [-pad, self.nx+pad]],
                weights=flux
            ) if not isinstance(self.pix_scale, dict) else 
            np.histogram2d(
                j_pix[f], i_pix[f],
                bins=[self.ny[f]+2*pad[f], self.nx[f]+2*pad[f]],
                range=[[-pad[f], self.ny[f]+pad[f]], [-pad[f], self.nx[f]+pad[f]]],
                weights=flux
            )
            )

            img = self.apply_smoothing(
                img, 
                i_pix if not isinstance(i_pix, dict) else i_pix[f], 
                j_pix if not isinstance(j_pix, dict) else j_pix[f],
                limit = 2
                )


            images[f] = img

        # Mass map (no padding needed) #TODO: Choose mass map with highest res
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

        # Number map (no padding needed)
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


    def create_upsampled_mock(self, psfs, factor, sigma = 0, sol_mags = sol_mags, upsample_psf = True): 
        """
        Oversample the grid of the image (and psf) with factor
        
        #TODO: Allow further upsampling pf PSF and image even if psf is already upsampled?

        """              
        if not isinstance(self.pix_scale, dict):                
            factor = int(factor)

        print(f'Upsampling each pixel into {factor}x{factor} new pixels')
        
        i_pix, j_pix, mags, data = self.project_to_grid(False)        

        images = {}
        upsampled_psf = {}

        if not hasattr(self, 'pad'):
            pad = 0
        else:                                    
            pad = self.pad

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
                bins=[self.ny+2*pad, self.nx+2*pad],
                range=[[-pad, self.ny+pad], [-pad, self.nx+pad]],
                weights=flux
            ) if not isinstance(self.pix_scale, dict) else 
            np.histogram2d(
                j_pix[f], i_pix[f],
                bins=[self.ny[f]+2*pad[f], self.nx[f]+2*pad[f]],
                range=[[-pad[f], self.ny[f]+pad[f]], [-pad[f], self.nx[f]+pad[f]]],
                weights=flux
            )
            )
            
            img = self.apply_smoothing(
                img, 
                i_pix if not isinstance(i_pix, dict) else i_pix[f], 
                j_pix if not isinstance(j_pix, dict) else j_pix[f],
                limit = 2*factor[f] if isinstance(self.pix_scale, dict) else 10
                )
            
            #Do the same for the PSF
            psf = psfs[f]
            if upsample_psf:
                
                if isinstance(self.pix_scale, dict):
                    psf_hi = np.repeat(np.repeat(psf, factor[f], axis=0), factor[f], axis=1) / (factor[f] * factor[f])
                else:
                    psf_hi = np.repeat(np.repeat(psf, factor, axis=0), factor, axis=1) / (factor * factor)
                upsampled_psf[f] = psf_hi
            else:
                upsampled_psf[f] = psf

            images[f] = img


        #TODO: Instead of using the first filter, use the highest res filter!
        # Reuse oversampled pixel positions — integer-divide to get detector pixel coords
        # This is equivalent to projecting at detector resolution
        f0   = self.filters[0]
        fact = factor if not isinstance(self.pix_scale, dict) else factor[f0]
        ny0  = self.ny  if not isinstance(self.pix_scale, dict) else self.ny[f0]
        nx0  = self.nx  if not isinstance(self.pix_scale, dict) else self.nx[f0]

        if not isinstance(self.pix_scale, dict):
            i_det = (i_pix / fact).astype(int)
            j_det = (j_pix / fact).astype(int)
            weights_mass = data[:, self.stellar_mass]            
        else:
            i_det = (i_pix[f0] / fact).astype(int)
            j_det = (j_pix[f0] / fact).astype(int)
            weights_mass = data[f0][:, self.stellar_mass]            

        ny_det = ny0 // fact
        nx_det = nx0 // fact

        mass_map, _, _ = np.histogram2d(
            j_det, i_det,
            bins=[ny_det, nx_det],
            range=[[0, ny_det], [0, nx_det]],
            weights=weights_mass
        )
        nums_map, _, _ = np.histogram2d(
            j_det, i_det,
            bins=[ny_det, nx_det],
            range=[[0, ny_det], [0, nx_det]],
        )

        images['mass'] = mass_map
        images['nums'] = nums_map

        #print("PRE-CONVOLVING IMG:", [(f,im.shape) for f,im in images.items()])
        #print("PRE-CONVOLVING PSF:", [(f,im.shape) for f,im in upsampled_psf.items()])
        
        mock_images = self.convolve(images, upsampled_psf, sigma)

        # Downsample filter images
        for f in self.filters:
            fact = factor if not isinstance(self.pix_scale, dict) else factor[f]
            ny   = self.ny  if not isinstance(self.pix_scale, dict) else self.ny[f]
            nx   = self.nx  if not isinstance(self.pix_scale, dict) else self.nx[f]
            #print('DOWNSAMPLING', f, ny/fact)
            mock_images[f] = mock_images[f].reshape(ny//fact, fact, nx//fact, fact).sum(axis=(1, 3))

        return mock_images


    def convolve(self, images, psfs, sigma = None):
        
        mock_images = {}

        for f in images.keys():

            if f in self.filters:
                psf_f = psfs[f] if isinstance(psfs,dict) else psfs #np.clip(psfs[f], 0, None)    # zero Airy-ring troughs; re-normalised below
                mock_images[f] = convolve_fft(images[f], psf_f, allow_huge=True, normalize_kernel=True)
                if hasattr(self, 'pad'):
                    pad_f = self.pad[f] if isinstance(self.pad, dict) else self.pad                
                    if pad_f > 0:
                        mock_images[f] = mock_images[f][pad_f:-pad_f, pad_f:-pad_f]
                mock_images[f] = np.clip(mock_images[f], 0, None)  # remove residual Gibbs ringing negatives
            else:
                if sigma is None:
                    mock_images[f] = images[f]            
                else:
                    if images[f].ndim > 2:
                        kernel = (0, sigma, sigma)
                    else:
                        kernel = (sigma, sigma)
                    mock_images[f] = gaussian_filter(images[f], kernel)

        return mock_images

    def get_padding(self, psf, pad = None):
        if pad is None:
            if isinstance(self.nx, dict):
                self.pad = {f: min(self.nx[f]//2, psf[f].shape[0]//2) for f in self.filters}
            else:
                self.pad = min(self.nx//2, psf[self.filters[0]].shape[0]//2)
        else:
            self.pad = pad
        print('Adding padding:', self.pad)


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

    def apply_smoothing(self, img, i_pix, j_pix, limit=10):
        r = np.sqrt(i_pix**2 + j_pix**2)
        sigma_pix = np.median(r)      # ≈ half-light radius in oversampled pixels
        #print('sigma_pix', sigma_pix)
        if sigma_pix < limit:
            print('Applying gaussian smoothing on mock image')
            sigma_kernel = max(sigma_pix, 1.0)   # avoid sigma=0
            img = gaussian_filter(img, sigma_kernel)
        return img


class MockBackgroundConverter:

    """Combine mock images and backgrounds"""

    #TODO: If background is bigger, not really an issue. Just add mock image at centre
    # so implement this at some point! 


    def __init__(self, M_sol: dict, do_extinction=False, return_unit = 'mag'):
        self.M_sol = M_sol  # Solar magnitude
        # avoid name clash with method
        self.do_extinction_flag = do_extinction
        self.return_unit      = return_unit

    @staticmethod
    def _broadcast_like(param, ref):
        """
        Make scalar/(B,) params broadcast correctly against ref image:
        ref can be (H,W) or (B,H,W).
        """
        arr = np.asarray(param)

        # scalar
        if arr.ndim == 0:
            return arr

        # already aligned
        if arr.shape == ref.shape:
            return arr

        # (B,) -> (B,1,1) for batched images
        if ref.ndim >= 3 and arr.ndim == 1 and arr.shape[0] == ref.shape[0]:
            return arr.reshape((arr.shape[0],) + (1,) * (ref.ndim - 1))

        # let numpy try normal broadcasting otherwise
        return arr

    def _apply_extinction(self, img, A_lambda, deredden=True):
        if deredden:  # Applied to background in flux units
            return img * 10 ** (0.4 * A_lambda)
        return img * 10 ** (-0.4 * A_lambda)

    def do_noise(self, image, back, threshold = 1e4):
                
        if back.ndim == 3:
            axis = (1,2)
        else:
            axis = (0,1)

        median  = np.nanmedian(back, axis = axis)

        if back.ndim == 3:
            image     += median[:,None,None]
        else:
            image     += median


        lam             = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        lam             = np.clip(lam, 0, 1e9)
        noised_image    = np.empty_like(lam, dtype=np.float32)

        mask    = lam < threshold

        #Eaxct Poisson
        noised_image[mask]  = np.float32(np.random.poisson(lam[mask]))
        noised_image[~mask] = np.random.normal(loc=lam[~mask], scale=np.sqrt(lam[~mask]))

        if back.ndim == 3:
            noised_image     -= median[:,None,None]
        else:
            noised_image     -= median

        return noised_image

    # HST
    def HST_mock(self, image, d, PHOTFLAM, EXPTIME, ZP, f):
        """
        Convert mock image from Lsun to electron counts for HST.
        """
        d        = self._broadcast_like(d, image)
        PHOTFLAM = self._broadcast_like(PHOTFLAM, image)
        EXPTIME  = self._broadcast_like(EXPTIME, image)
        ZP       = self._broadcast_like(ZP, image)

        m_st        = L2m(image, d, f.upper(), self.M_sol)
        f_lambda    = stmag_to_flam(m_st, ZP)
        cps         = f_lambda / PHOTFLAM
        counts      = cps * EXPTIME        
        return counts

    def HST_back(self, background, EXPTIME, background_unit='rate'):
        EXPTIME = self._broadcast_like(EXPTIME, background)
        if background_unit == 'rate':
            return background * EXPTIME
        if background_unit == 'electrons':
            return background
        raise ValueError("background_unit must be 'rate' or 'electrons'.")

    def HST_electrons_to_STmag_arcsec2(self, counts, PHOTFLAM, EXPTIME, pxsc, ZP):
        PHOTFLAM = self._broadcast_like(PHOTFLAM, counts)
        EXPTIME  = self._broadcast_like(EXPTIME , counts)
        pxsc     = self._broadcast_like(pxsc    , counts)
        ZP       = self._broadcast_like(ZP      , counts)

        cps = counts / EXPTIME
        flam_pix = cps * PHOTFLAM
        if self.return_unit == 'flam':
            return flam_pix        
        flam_arcsec2 = flam_pix / (pxsc ** 2)
        return flam_to_stmag(flam_arcsec2, ZP)

    def HST(self, image, background, d, conversions, f, band_idx=None, with_background=None, background_unit='rate',):
        pxsc     = conversions['pxsc']
        photflam = conversions['photflam']
        exptime  = conversions['exptime']
        photzpt  = conversions['photzpt']

        #printer = lambda x: print(np.nanmin(x), np.nanmean(x), np.nanmax(x))
        #print('pxsc') ; printer(pxsc)
        #print('photflam') ; printer(photflam)
        #print('exptime') ; printer(exptime)
        #print('photzpt') ; printer(photzpt)

        if with_background is None and image.ndim > 3:
            mask = np.array([True]*len(image))[:,None,None]
        elif image.ndim > 3:
            mask = np.asarray(with_background)[:,None,None]

        # Select current passband if arrays are stored as (B, nbands)
        if band_idx is not None:
            image       = image[...,band_idx]
            background  = background[...,band_idx]

            if np.ndim(pxsc) == 2:     pxsc = pxsc[:, band_idx]
            if np.ndim(photflam) == 2: photflam = photflam[:, band_idx]
            if np.ndim(exptime) == 2:  exptime = exptime[:, band_idx]
            if np.ndim(photzpt) == 2:  photzpt = photzpt[:, band_idx]

        if self.do_extinction_flag:
            A_lambda = conversions['A_lambda']
            if band_idx is not None and np.ndim(A_lambda) == 2:
                A_lambda = A_lambda[:, band_idx]
            A_lambda = self._broadcast_like(A_lambda, background)
            background = self._apply_extinction(background, A_lambda)

        mock = self.HST_mock(image, d, photflam, exptime, photzpt, f)
        back = self.HST_back(background, exptime, background_unit=background_unit)

        mock_n = self.do_noise(mock, back)

        merged_counts   = np.where(mask, mock_n + back, back)
        #print('merged:', np.nanmin(merged_counts), np.nanmean(merged_counts), np.nanmax(merged_counts))

        if self.return_unit == 'counts':
            return merged_counts

        return self.HST_electrons_to_STmag_arcsec2(
            merged_counts, photflam, exptime, pxsc, photzpt
        )

    # JWST
    def JWST_mock(self, image, d, pxsc, PHOTMJSR, WHT, f): #TODO: Just pass conversions along into here as well!!
        d        = self._broadcast_like(d, image)
        pxsc     = self._broadcast_like(pxsc, image)
        PHOTMJSR = self._broadcast_like(PHOTMJSR, image)

        m = L2m(image, d, f.upper(), self.M_sol)
        Jy = m_to_Jy(m)
        MJy_sr = Jy * 1.e-6 / sr_to_arcsec2(pxsc**2, inv=True)
        counts = MJy_sr / PHOTMJSR * WHT
        return counts

    def JWST_back(self, background, PHOTMJSR, WHT):
        PHOTMJSR = self._broadcast_like(PHOTMJSR, background)
        return background / PHOTMJSR * WHT

    def JWST_electrons_to_ABmag_arcsec2(self, img, wht, photmjsr):
        photmjsr = self._broadcast_like(photmjsr, img)
        merged_SB = img * 1e6 / wht * photmjsr  # Jy / sr
        if self.return_unit == 'Jy/sr':
            return merged_SB
        merged_Jy_arcsec2 = merged_SB * sr_to_arcsec2(1., inv=True)
        return m_to_Jy(merged_Jy_arcsec2, inv=True)

    def JWST(self, image, background, d, conversions, f, band_idx=None, with_background=None):
        pxsc     = conversions['pxsc']
        photmjsr = conversions['photmjsr']
        wht      = conversions['wht']        

        if with_background is None and image.ndim > 3:
            mask = np.array([True]*len(image))[:,None,None]
        elif image.ndim > 3:
            mask = np.asarray(with_background)[:,None,None]

        # Select current passband:
        # pxsc/photmjsr: (B, nbands) -> (B,)
        # wht:          (B,H,W,nbands) -> (B,H,W)
        if band_idx is not None:
            image       = image[..., band_idx]
            background  = background[..., band_idx]

            if np.ndim(pxsc) == 2:      pxsc = pxsc[:, band_idx]
            if np.ndim(photmjsr) == 2:  photmjsr = photmjsr[:, band_idx]
            if np.ndim(wht) == 4:       wht = wht[..., band_idx]

        if self.do_extinction_flag:
            A_lambda = conversions['A_lambda']
            if band_idx is not None and np.ndim(A_lambda) == 2:
                A_lambda = A_lambda[:, band_idx]
            A_lambda = self._broadcast_like(A_lambda, background)
            background = self._apply_extinction(background, A_lambda)

        mock = self.JWST_mock(image, d, pxsc, photmjsr, wht, f)
        back = self.JWST_back(background, photmjsr, wht)

        mock_n = self.do_noise(mock, back)

        merged_counts = np.where(mask, mock_n + back, back)

        if self.return_unit == 'counts':
            return merged_counts
        return self.JWST_electrons_to_ABmag_arcsec2(merged_counts, wht, photmjsr)

    # Euclid
    def Euclid_mock(self, image, d, ZP, gain, f):
        d    = self._broadcast_like(d, image)
        ZP   = self._broadcast_like(ZP, image)
        gain = self._broadcast_like(gain, image)

        m = L2m(image, d, f, self.M_sol)
        ADU = 10 ** (0.4 * (ZP - m))
        return ADU * gain

    def Euclid_back(self, background, gain):
        gain = self._broadcast_like(gain, background)
        return background * gain

    def Euclid(self, image, background, d, pxsc, ZP, gain, f, A_lambda=None):
        if A_lambda is not None:
            A_lambda = self._broadcast_like(A_lambda, background)
            background = self._apply_extinction(background, A_lambda)

        pxsc = self._broadcast_like(pxsc, image)
        ZP   = self._broadcast_like(ZP, image)
        gain = self._broadcast_like(gain, image)

        mock = self.Euclid_mock(image, d, ZP, gain, f)
        back = self.Euclid_back(background, gain)

        mock_n = self.do_noise(mock)
        merged_n = mock_n + back  # electron counts
        merged_adu = merged_n / gain
        return ZP - 2.5 * np.log10(merged_adu / pxsc**2)
