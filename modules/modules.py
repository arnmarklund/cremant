import os

import numpy as np
import astropy.units as u

from astropy.convolution import convolve_fft #change to scipy?
from scipy.ndimage import gaussian_filter

from .constants import *
from .functions import get_ellipticity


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
            rotation_angle_3d   =   0.0,        #deg
            versor              =   (1,0,0),
            rotation_angle_2d   =   0.0,        #deg
            distance            =   1.0,        #kpc
            output_folder       =   "output",            
            photometric_filter  = ('F336W', 'F475W', 'F814W'),
            **kwargs
            ):
        """
        
        
        kwargs:
        stellar_index   :   column index of stellar id in data
        mass_index      :   column index of stellar mass in data
        pos_index       :   column index of x,y,z in data
        vel_index       :   column index of vx,vy,vz in data
        radius_index    :   column index of stellar type in data
        type_index      :   column index of stellar type in data
        """
        #TODO: take as input only the paths to data and mags? Need to work out how to specify the indices?
        # accept as kwargs the mass_index etc. and if not present then default to Paolo's nbody6++gpu?

        self.filters    = photometric_filter
        self.data       = data
        self.mags       = {f: mags[...,i] for i,f in enumerate(self.filters)}
        
        if fov_y is None:
            self.fov_x = self.fov_y = fov
        else:
            self.fov_x = fov
            self.fov_y = fov_y
        
        self.pix_scale          = pix_scale
        self.rotation_angle_3d  = np.radians(rotation_angle_3d)
        self.versor             = np.array(versor)/np.linalg.norm(versor)
        self.rotation_angle_2d  = np.radians(rotation_angle_2d)
        self.X_C                = X_C
        self.Y_C                = Y_C
        self.distance           = distance * 1000. #kpc --> pc
        self.output_folder      = output_folder

        # For defining the FoV
        self.nx = int(np.ceil(self.fov_x / self.pix_scale))
        self.ny = int(np.ceil(self.fov_y / self.pix_scale))

        # Create 2D grid
        self.x_grid = np.linspace(0, self.fov_x, self.nx, endpoint=False)
        self.y_grid = np.linspace(0, self.fov_y, self.ny, endpoint=False)
        self.X_grid, self.Y_grid = np.meshgrid(self.x_grid, self.y_grid, indexing='xy')



        passed_kwargs = list(kwargs.keys())     #Defaults to nbody
        if 'stellar_index' in passed_kwargs:
            self.stellar_id = kwargs['stellar_index']
        else:
            self.stellar_id = 0
        
        if 'mass_index' in passed_kwargs:
            self.stellar_mass = kwargs['mass_index']
        else:
            self.stellar_mass = 1

        if 'pos_index' in passed_kwargs:
            self.xyz = kwargs['pos_index']
        else:
            self.xyz = [2,3,4]

        if 'vel_index' in passed_kwargs:
            self.vxyz = kwargs['vel_index']
        else:
            self.vxyz = [5,6,7]

        if 'radius_index' in passed_kwargs:
            self.stellar_type = kwargs['radius_index']
        else:
            self.stellar_type = 8

        if 'type_index' in passed_kwargs:
            self.stellar_type = kwargs['mass_index']
        else:
            self.stellar_type = 9

        # Ensure output folder exists
        os.makedirs(self.output_folder, exist_ok=True)

        self.rad_2_arcsec   = u.rad.to(u.arcsec)
        self.sol_mags       = sol_mags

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

    def project_to_grid(self):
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

        self.ellip, self.position_angle = get_ellipticity(
            x_rot,
            y_rot,
            self.X_C,
            self.Y_C,
            R_max=max_rad
        )

        # Convert to pixel indices
        i_pix = np.floor(x_rot / self.pix_scale).astype(int)
        j_pix = np.floor(y_rot / self.pix_scale).astype(int)

        #Center the image
        i_pix = i_pix + self.nx / 2
        j_pix = j_pix + self.ny / 2        

        # Mask out-of-bounds
        mask    = (i_pix >= 0) & (i_pix <= self.nx) & (j_pix >= 0) & (j_pix <= self.ny)
        i_pix   = i_pix[mask]
        j_pix   = j_pix[mask]

        mags    = {f:self.mags[f][mask] for f in self.filters}        
        data    = self.data[mask]        

        return i_pix, j_pix, mags, data

    def create_mock(self):

        i_pix, j_pix, mags, data = self.project_to_grid()
        
        images = []
        
        for f in self.filters:        
            flux = np.where(
                data[:,self.stellar_type] > 12,                 #NS or BH
                1e-9,
                np.power(10, (0.4 * (sol_mags[f] - mags[f])))
            )

            img, _, _ = np.histogram2d(
                j_pix, i_pix,
                bins=[self.ny, self.nx],
                range=[[0, self.ny], [0, self.nx]],
                weights=flux
            )
            images.append(img)

        # Mass map
        mass_map, _, _ = np.histogram2d(
            j_pix, i_pix,
            bins=[self.ny, self.nx],
            range=[[0, self.ny], [0, self.nx]],
            weights=data[:,self.stellar_mass]
        )
        images.append(mass_map)

        # Number map
        nums_map, _, _ = np.histogram2d(
            j_pix, i_pix,
            bins=[self.ny, self.nx],
            range=[[0, self.ny], [0, self.nx]]         
        )
        images.append(nums_map)
        
        return np.array(images)

    def convolve(self, images, psfs, sigma = None):
        
        mock_images = {}
        for i,f in enumerate(self.filters):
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







#TODO: hist the simulation onto the grid. Make cases depending on the stellar type
#TODO: make a class/functions for determining properties of the simulation, e.g. ellipticity
