import os
import numpy as np
from scipy.optimize import curve_fit
from scipy.ndimage import zoom
from scipy.signal import fftconvolve

from astropy.io import fits as _fits
from pathlib import Path



import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.animation import FuncAnimation, PillowWriter
from PIL import Image



def get_ellipticity(x, y, x_c = 0., y_c = 0., m = 1.0, R_min = 0, R_max = np.inf, mask = None):
    
    """
    Compute the elliptical radius for a set of (x, y) coordinates.
    Uses the second moment tensor method.

    Parameters
    ----------
    x : array
        x-coordinates of the data points.
    y : array
        y-coordinates of the data points.
    x_c : float, optional
        x-coordinate of the ellipse center. Default is 0.
    y_c : float, optional
        y-coordinate of the ellipse center. Default is 0.
    m : float or array, optional
        Mass of the stars, default is 1.0 --> mass-independent
    R_max : float, optional
        Maximum radius to consider; points outside are removed.
        Default is np.inf
    
    Returns
    -------
    ellip : float
    
    """

    relx = x - x_c
    rely = y - y_c
    
    relx2 = relx*relx
    rely2 = rely*rely
    relxy = relx*rely

    if mask is None:
        r       = np.sqrt(relx2 + rely2)
        mask    = (r > R_min) & (r <= R_max)
    
    Ntot    = len(relx[mask])

    if not isinstance(m, (float, int)):
        m = m[mask]

    Ixx     = np.sum(relx2[mask] * m) / Ntot
    Iyy     = np.sum(rely2[mask] * m) / Ntot
    Ixy     = np.sum(relxy[mask] * m) / Ntot

    trace   = Ixx + Iyy                             #Trace
    det     = Ixx * Iyy - Ixy * Ixy                 #Determinant
    discr   = trace * trace - 4 * det               #Discriminant
    
    lambda1 = 0.5 * (trace + np.sqrt(discr))        #Larger eigenvalue
    lambda2 = 0.5 * (trace - np.sqrt(discr))        #Smaller eigenvalue
    
    ellip   = 1.0 - np.sqrt(lambda2 / lambda1)      #Ellipticity

    position_angle = 0.5 * np.arctan2(2 * Ixy, Ixx - Iyy)

    return ellip, position_angle #semi_major, semi_minor

def get_triaxiality(x, y, z, x_c=0., y_c=0., z_c=0., m=1.0, R_min = 0, R_max=np.inf, mask = None):
    """
    Compute the 3D shape tensor and triaxiality of a distribution of points.

    Parameters
    ----------
    x, y, z : array
        Coordinates of the data points.
    x_c, y_c, z_c : float, optional
        Coordinates of the ellipsoid center. Default is (0,0,0).
    m : float or array, optional
        Mass of the particles. Default is 1.0 (mass-independent).
    R_max : float, optional
        Maximum spherical radius to include. Default is np.inf.

    Returns
    -------
    axis_ratios : tuple
        (b/a, c/a) - intermediate-to-major and minor-to-major axis ratios.
    triaxiality : float
        Triaxiality parameter (0: oblate, 1: prolate).
    eigenvectors : ndarray
        3x3 matrix whose columns are the principal axes unit vectors.
        
        # Rotate points into this principal frame
        rotated_points = eigenvectors.T @ np.vstack([x, y, z])


    """

    # Shift to center
    relx = x - x_c
    rely = y - y_c
    relz = z - z_c

    if mask is None:
        # Apply radial cut
        r = np.sqrt(relx**2 + rely**2 + relz**2)
        mask = (r > R_min) & (r <= R_max)

    relx, rely, relz = relx[mask], rely[mask], relz[mask]
    if not isinstance(m, (float, int)):
        m = m[mask]

    Ntot = len(relx)

    # Entries to 3D moment tensor
    Ixx = np.sum(m * relx * relx) / Ntot
    Iyy = np.sum(m * rely * rely) / Ntot
    Izz = np.sum(m * relz * relz) / Ntot
    Ixy = np.sum(m * relx * rely) / Ntot
    Ixz = np.sum(m * relx * relz) / Ntot
    Iyz = np.sum(m * rely * relz) / Ntot

    I = np.array([[Ixx, Ixy, Ixz],
                  [Ixy, Iyy, Iyz],
                  [Ixz, Iyz, Izz]])

    # Diagonalize
    eigvals, eigvecs = np.linalg.eigh(I)  # eigh because it's symmetric
    idx = np.argsort(eigvals)[::-1]       # Sort largest to smallest
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    # Axis lengths ~ sqrt of eigenvalues
    a, b, c = np.sqrt(eigvals)
    b_a = b / a
    c_a = c / a

    # Triaxiality
    T = (a**2 - b**2) / (a**2 - c**2)

    return (b_a, c_a), T, eigvecs


def read_psf_meta(source, oversamp=None):
    """
    Extract pixel-scale and oversampling metadata from a PSF FITS HDU or header.

    Works with STPSF-generated files (JWST/HST) and custom PSFs (e.g. Euclid ERO)
    that store PIXELSCL but lack a DET_SAMP keyword.

    Parameters
    ----------
    source : fits.HDUList | fits.Header | str | Path
        Open HDUList, a single Header, or a path to a FITS file.
        When an HDUList or path is given, extension 0 is used.
    oversamp : int, optional
        Oversampling factor relative to the native detector pixel scale.
        If provided, overrides any DET_SAMP / OVERSAMP keyword in the header.
        Required for PSFs that do not carry this keyword (e.g. Euclid ERO).

    Returns
    -------
    dict with keys
        pixelscl     : float       – oversampled pixel scale [arcsec/pix]
        oversamp     : int | None  – oversampling factor (None if unknown)
        det_pixelscl : float | None – native detector pixel scale [arcsec/pix]
        fov_arcsec   : float       – full field-of-view [arcsec] (NaN if absent)
        filter       : str         – filter name (empty string if absent)
        instrume     : str         – instrument name (empty string if absent)
    """


    if isinstance(source, (str, Path)):
        with _fits.open(source) as hdul:
            hdr = hdul[0].header
    elif isinstance(source, _fits.HDUList):
        hdr = source[0].header
    else:
        hdr = source  # assume it's already a Header

    # Pixel scale of the PSF array itself
    if 'PIXELSCL' in hdr:
        pixelscl = float(hdr['PIXELSCL'])
    else:
        # Fall back to WCS CD matrix (degrees → arcsec)
        cd = abs(hdr.get('CD1_1', hdr.get('CDELT1', np.nan)))
        pixelscl = cd * 3600.0

    # Oversampling factor: explicit argument > header keyword > unknown
    if oversamp is not None:
        oversamp_val = int(oversamp)
    elif 'DET_SAMP' in hdr:
        oversamp_val = int(hdr['DET_SAMP'])
    elif 'OVERSAMP' in hdr:
        oversamp_val = int(hdr['OVERSAMP'])
    else:
        oversamp_val = None  # not known from header alone

    det_pixelscl = pixelscl * oversamp_val if oversamp_val is not None else None

    return {
        'pixelscl':     pixelscl,
        'oversamp':     oversamp_val,
        'det_pixelscl': det_pixelscl,
        'fov_arcsec':   float(hdr.get('FOV', np.nan)),
        'filter':       hdr.get('FILTER', '').strip(),
        'instrume':     hdr.get('INSTRUME', '').strip(),
    }


def get_radial_profile(img, x_c : int = 0, y_c : int = 0, axis = (0,1)):

    H = img.shape[1] 
    W = img.shape[0] 

    Y, X = np.meshgrid(range(H), range(W), indexing="ij")   # [H,W]
    X_C, Y_C = H // 2 + x_c, W // 2 + y_c

    R = np.sqrt((X - X_C)**2 + (Y - Y_C)**2)

    R_flat  = np.ravel(R)
    M_flat  = np.ravel(img)
    R_close = np.argsort(R_flat)
    
    R_ = R_flat[R_close]
    M_ = M_flat[R_close]
    return R_, M_



def get_rotation_axis(positions, velocities, masses=None, center_pos=None, center_vel=None,
                        return_unit=True, R_min = 0, R_max = np.inf, mask = None):
    """
    Compute angular momentum vector, PA (deg) in xy plane, and polar angle theta (deg from +z).
    
    positions: (N,3) array (x,y,z)
    velocities: (N,3) array (vx,vy,vz)
    masses: None or (N,) array
    center_pos: None or (3,) subtract from positions
    center_vel: None or (3,) subtract from velocities
    return_unit: if True, return unit vector for axis
    fold_axis: if True, return PA in [0,180) and theta folded into [0,90]
    
    Returns: L_vec (3,), L_mag, unit_vec (3,), PA_deg, theta_deg
    """
    # center
    if center_pos is None:
        center_pos = np.mean(positions, axis = 0)
    if center_vel is None:
        center_vel = np.mean(velocities, axis = 0)
    
    if mask is None:
        x,y,z = positions.T
        x_c, y_c, z_c = center_pos
        # Shift to center
        relx = x - x_c
        rely = y - y_c
        relz = z - z_c

        # Apply radial cut
        r = np.sqrt(relx**2 + rely**2 + relz**2)
        mask = (r > R_min) & (r <= R_max)

    pos = positions[mask]
    vel = velocities[mask]

    pos = pos - center_pos
    vel = vel - center_vel

    # masses
    if masses is None:
        masses = np.ones(pos.shape[0], dtype=float)
    else:
        masses = masses[mask]
    masses = np.asarray(masses, dtype=float).reshape(-1, 1)  # (N,1) for broadcasting

    # compute per-particle angular momentum m (r x v)
    per_L = masses * np.cross(pos, vel)    # shape (N,3)
    L = per_L.sum(axis=0)                  # total angular momentum vector
    L_mag = np.linalg.norm(L)
    if L_mag == 0:
        print("WARNING: Total angular momentum is zero.")

    # projected position angle in xy-plane: arctan2(Ly, Lx)
    pa_rad = np.arctan2(L[1], L[0])   # radians in (-pi, pi]
    pa_deg = np.degrees(pa_rad)

    # polar/inclination angle measured from +z axis
    # note: v_z = cos(theta) if unit vector
    theta_rad = np.arccos(np.clip(L[2] / L_mag, -1.0, 1.0)) if L_mag else np.nan
    theta_deg = np.degrees(theta_rad)

    return L, L_mag, pa_deg, theta_deg


def rotated_ellipse(x, a, b, theta): #Perplexity's implementation
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    xc = x[0]
    yc = x[1]
    xct = xc * cos_theta + yc * sin_theta
    yct = -xc * sin_theta + yc * cos_theta
    return ((xct / a) ** 2 + (yct / b) ** 2) - 1

def fit_ellipse(x, y): #Perplexity
    p0 = np.array([np.std(x), np.std(y), 0])
    coords = np.row_stack((x, y))
    params, pcov = curve_fit(rotated_ellipse, coords, np.zeros_like(x), p0=p0)
        
    if params[0] < params[1]: #We do not require any given orientation
        params, pcov = curve_fit(rotated_ellipse, coords[::-1], np.zeros_like(x), p0=p0[[1,0,2]])
    
    return params, pcov #np.sqrt(np.diag(pcov)) #WARNING: ADD CORRELATION??


def ellipse_errors(a, b, sigma_a, sigma_b, cov_ab=None, rho=None):
    """
    Return r_eq, sigma_r, ellip, sigma_ellip.
    a, b, sigma_a, sigma_b may be scalars or numpy arrays (broadcastable).
    Provide either cov_ab (covariance) OR rho (correlation) to include covariance.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    sa = np.asarray(sigma_a, dtype=float)
    sb = np.asarray(sigma_b, dtype=float)

    if cov_ab is None and rho is not None:
        cov_ab = rho * sa * sb
    if cov_ab is None:
        cov_ab = np.zeros_like(sa)

    # Sanity: avoid division by zero
    tiny = 1e-6
    a_safe = np.where(a == 0, tiny, a)
    b_safe = np.where(b == 0, tiny, b)

    r_eq = np.sqrt(a_safe * b_safe)
    # sigma_r^2
    term_a = (r_eq / (2.0 * a_safe))**2 * sa**2
    term_b = (r_eq / (2.0 * b_safe))**2 * sb**2
    term_cov = 2.0 * (r_eq / (2.0 * a_safe)) * (r_eq / (2.0 * b_safe)) * cov_ab
    var_r = term_a + term_b + term_cov
    sigma_r = np.sqrt(np.maximum(var_r, 0.0))

    # ellipticity e = 1 - b/a
    ellip = 1.0 - b_safe / a_safe
    deda = (b_safe / a_safe**2)
    dedb = -1.0 / a_safe
    var_e = (deda**2) * sa**2 + (dedb**2) * sb**2 + 2.0 * deda * dedb * cov_ab
    sigma_ellip = np.sqrt(np.maximum(var_e, 0.0))

    #return r_eq, sigma_r, ellip, sigma_ellip
    return sigma_r, sigma_ellip


def histN(x, nbin): #Credit to farenorth | Stockoverflow
    npt = len(x)
    return np.interp(np.linspace(0, npt, nbin + 1),
                     np.arange(npt),
                     np.sort(x))

def get_bins(radius, particles_per_bin):
    """
    Assign particles to bins such that each bin contains the same number of particles.
    
    Parameters
    ----------
    data : array-like, shape (N,)
        1D array of particle values (e.g., radii, masses, etc.)
    particles_per_bin : int
        Number of particles desired in each bin
    
    Returns
    -------
    bin_indices : ndarray of shape (N,)
        Integer bin index assigned to each particle
    edges : ndarray
        Bin edges corresponding to the first and last values in each bin
    """
    
    N = len(radius)    
    # Sort data and keep track of original indices
    sort_idx = np.argsort(radius)
    sorted_data = radius[sort_idx]
    
    # Determine number of bins
    n_bins = int(np.ceil(N / particles_per_bin))
    
    # Assign bin numbers
    bin_indices_sorted = np.repeat(np.arange(n_bins), particles_per_bin)[:N]
    
    # Recover original order
    bin_indices = np.empty_like(bin_indices_sorted)
    bin_indices[sort_idx] = bin_indices_sorted
    
    # Compute bin edges (min and max of each bin)
    edges = [sorted_data[i*particles_per_bin:(i+1)*particles_per_bin][-1] 
             if (i+1)*particles_per_bin <= N else sorted_data[-1] 
             for i in range(n_bins)]
    edges = np.array([sorted_data[0]] + edges)  # include leftmost edge
    
    #return bin_indices, edges
    return edges

def get_ellipticity_iso(
        DATA, 
        K = 20, 
        N = 100, 
        m_min = 0., 
        m_max = 1000.,
        levels = np.array([0.2, 0.4, 0.6, 0.8]),         
        percentile = 0.95,
        cmap = 'seismic',
        angles = np.linspace(0., 2*np.pi, 1000),
        fbin = None):

    xi,yi,zi = 2,3,4

    if K < 15 and K > -1: #Stellar type mask
        data = DATA[DATA[:,-1] == K].copy()
    else:
        data = DATA.copy()
    
    data = data[(data[:,1] > m_min)*(data[:,1] < m_max)] 

    rfo   = cartesian_to_spherical(*data[:,2:8].T)
    rfo   = np.array(rfo).T
    
    order = np.argsort(rfo[:,0])

    data = data[order]
    rfo  = rfo[order]
    
    xylim = rfo[int(percentile*len(rfo)),0]
    #print(xylim)
    if fbin is None:
        bins = [np.linspace(-xylim, xylim, N)]*2 #applied in all directions
    
    #elif isinstance(fbin, str) and fbin == 'voronoi':
    #    vb = VoronoiBinning(x, y, np.ones_like(x), N)
    #    vb.run_voronoi()
    #    bin_numbers = vb.bin_number
    
    else:
        bins = [np.clip(fbin(data[:,2], N),-xylim,xylim)]*2 #do this along x 
        print(bins)

    Hxy, x1, y1 = np.histogram2d(data[:,xi], data[:,yi], bins = bins, density = False)
    x, y = 0.5*(x1[:-1] + x1[1:]), 0.5*(y1[:-1] + y1[1:])
    
    Hxz, _, z1 = np.histogram2d(data[:,xi], data[:,zi], bins = bins, density = False)
    z = 0.5*(z1[:-1] + z1[1:])
    
    Hyz, _, _ = np.histogram2d(data[:,yi], data[:,zi], bins = bins, density = False)
    
    #norm = mpl.colors.LogNorm(vmin=None, vmax=np.max((Hxy.max(), Hxz.max(), Hyz.max())))
    norm = plt.Normalize(vmin=None, vmax=np.max((Hxy.max(), Hxz.max(), Hyz.max()))) #

    not_a_figure = plt.figure()
    csxy = plt.contour(x, y, Hxy.T, norm = norm, levels = levels*Hxy.max(), linestyles = 'solid', cmap = cmap)
    csxz = plt.contour(x, z, Hxz.T, norm = norm, levels = levels*Hxz.max(), linestyles = 'solid', cmap = cmap)
    csyz = plt.contour(y, z, Hyz.T, norm = norm, levels = levels*Hyz.max(), linestyles = 'solid', cmap = cmap)
    plt.close(not_a_figure)

    ellipse_xy       = np.empty((3, len(csxy.get_paths())))
    ellipse_xy_err   = np.empty_like(ellipse_xy) #Doesn't include correlation

    ellipse_xz       = np.empty((3, len(csxz.get_paths())))
    ellipse_xz_err   = np.empty_like(ellipse_xz) #Doesn't include correlation

    ellipse_yz       = np.empty((3, len(csyz.get_paths())))
    ellipse_yz_err   = np.empty_like(ellipse_yz) #Doesn't include correlation

    XY = np.empty((len(csxy.get_paths()), 2, len(angles))) #X,Y data for best fit ellipses
    XZ = np.empty((len(csxz.get_paths()), 2, len(angles))) #X,Y data for best fit ellipses
    YZ = np.empty((len(csyz.get_paths()), 2, len(angles))) #X,Y data for best fit ellipses

    for P,XX,exx,exx_err in zip((csxy, csxz, csyz), (XY, XZ, YZ),
                                (ellipse_xy, ellipse_xz, ellipse_yz),
                                (ellipse_xy_err, ellipse_xz_err, ellipse_yz_err)):

        for i, path in enumerate(P.get_paths()):
            lvl = P.levels[i]
            #color = cmap(norm(lvl))
            
            x_l, y_l = path.vertices.T

            try:
                (a,b,theta), pcov = fit_ellipse(x_l, y_l) #a, b, theta
                #corr = np.outer(np.sqrt(np.diag(pcov)), np.sqrt(np.diag(pcov)))
                corr = np.zeros(3)
                #corr[2:4] = pcov[2,3]
                       
                if a < b:                
                    exx[:,i] = b,a,theta + 0.5*np.pi
                else:
                    exx[:,i] = a,b,theta


                exx_err[:,i] = np.sqrt(np.diag(pcov) + 2*corr)
                
            except RuntimeError and ValueError:
                exx[:,i] = np.nan
            
            XX[i,0,:] = ( exx[0,i]*np.cos(exx[2,i])*np.cos(angles)
                        - exx[1,i]*np.sin(exx[2,i])*np.sin(angles))
            
            XX[i,1,:] = (exx[0,i]*np.sin(exx[2,i])*np.cos(angles)
                        + exx[1,i]*np.cos(exx[2,i])*np.sin(angles))
    
    container = {
        'XY':               XY,
        'XZ':               XZ,
        'YZ':               YZ,        
        'x':                x, 
        'y':                y, 
        'z':                z, 
        'Hxy':              Hxy, 
        'Hxz':              Hxz, 
        'Hyz':              Hyz, 
        'norm':             norm, 
        'ellipse_xy':       ellipse_xy,     #a,b,theta!
        'ellipse_xz':       ellipse_xz, 
        'ellipse_yz':       ellipse_yz,
        'ellipse_xy_err':   ellipse_xy_err, 
        'ellipse_xz_err':   ellipse_xz_err, 
        'ellipse_yz_err':   ellipse_yz_err,
        'csxy':             csxy, 
        'csxz':             csxz, 
        'csyz':             csyz
        }
    
    return container

def cartesian_to_spherical(x, y, z, vx, vy, vz):
    """
    Convert Cartesian positions and velocities to spherical coordinates.
    
    Returns:
        r, theta, phi, vr, vtheta, vphi
        - theta: polar angle from +z [0, pi]
        - phi: azimuthal angle in xy-plane [-pi, pi]
    """
    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)
    vx = np.asarray(vx)
    vy = np.asarray(vy)
    vz = np.asarray(vz)
    
    #r = np.clip(np.sqrt(x**2 + y**2 + z**2), 1e-2, None)
    r = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arccos(np.clip(z / r, -1.0, 1.0))
    phi = np.arctan2(y, x)
    

    sin = np.sin
    cos = np.cos
    vel = np.vstack([vx, vy, vz]).T
    #
    R = np.array([
        [sin(theta)*cos(phi), sin(theta)*sin(phi), cos(theta)],
        [cos(theta)*cos(phi), cos(theta)*sin(phi), -sin(theta)],
        [-sin(phi),            cos(phi),            np.zeros_like(r)]
    ]).transpose(2, 0, 1)  # shape (N, 3, 3)

    vr, vphi, vtheta = np.einsum('ijk,ik->ij', R, vel).T
    
    return r, theta, phi, vr, vphi, vtheta


def cartesian_to_cylindrical(x, y, z, vx, vy, vz):
    """
    Convert Cartesian positions and velocities to cylindrical coordinates.
    
    Returns:
        R, phi, z, vR, vphi, vz
        - phi: azimuthal angle in xy-plane [-pi, pi]
    """    
    R = np.sqrt(x**2 + y**2)    
    phi = np.arctan2(y, x)
    
    vR = (x*vx + y*vy) / R
    vphi = (x*vy - y*vx) / R
    
    return R, phi, z, vR, vphi, vz


def sph_to_cart(theta, phi):
    """
    Convert polar (theta) and azimuthal (phi) angles in degrees to a unit Cartesian vector.
    """
    th = np.radians(theta)
    ph = np.radians(phi)
    x = np.sin(th) * np.cos(ph)
    y = np.sin(th) * np.sin(ph)
    z = np.cos(th)
    return np.array([x, y, z])


def rotation_matrix_spherical(theta, phi):
    """
    Rotation that points the +z-axis toward spherical direction (theta, phi).
    theta = polar angle from +z (0..pi)
    phi   = azimuth angle in xy-plane (-pi..pi)
    """

    ct = np.cos(theta)
    st = np.sin(theta)
    cp = np.cos(phi)
    sp = np.sin(phi)

    R = np.array([
        [ cp*ct,  -sp,   cp*st ],
        [ sp*ct,   cp,   sp*st ],
        [  -st ,    0,     ct  ]
    ])
    return R


def rotate_data(x, y, z, vx, vy, vz, theta, phi):
    R = rotation_matrix_spherical(theta, phi)

    pos = np.vstack([x, y, z])          # shape (3, N)
    vel = np.vstack([vx, vy, vz])

    pos_rot = R @ pos
    vel_rot = R @ vel

    return (*pos_rot, *vel_rot)

def construct_rotation_matrix(Jhat, zhat = np.array([0.0, 0.0, 1.0]), eps = 1e-9):
    v = np.cross(Jhat, zhat)
    c = np.dot(Jhat, zhat)
    s = np.linalg.norm(v)

    # already aligned
    if s < eps and c > 0:
        return np.eye(3)

    # anti-aligned: rotate pi around any perpendicular axis
    if s < eps and c < 0:
        return np.array([[ 1,  0,  0],
                         [ 0, -1,  0],
                         [ 0,  0, -1]])

    vx = np.array([[    0, -v[2],  v[1]],
                   [ v[2],     0, -v[0]],
                   [-v[1],  v[0],     0]])

    R = np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)
    return R.T



def get_pa(vec, plane='xy'):
    """
    Compute polar (theta) and azimuthal (phi) angles of eigenvectors projected
    onto a specified Cartesian plane.

    Parameters
    ----------
    vec : ndarray
        Eigenvector array, shape (N, 3, 3) or (3, 3) or (3,)
    plane : str
        Projection plane: 'xy', 'xz', or 'yz'

    Returns
    -------
    theta : ndarray
        Inclination angle (deg) relative to the axis perpendicular to the plane
    phi : ndarray
        Azimuthal position angle (deg) within the specified plane
    """
    # Identify which axes correspond to the projection plane
    plane = plane.lower()
    if plane == 'xy':
        i1, i2, iperp = 0, 1, 2  # z is perpendicular
    elif plane == 'xz':
        i1, i2, iperp = 0, 2, 1  # y is perpendicular
    elif plane == 'yz':
        i1, i2, iperp = 1, 2, 0  # x is perpendicular
    else:
        raise ValueError("plane must be one of 'xy', 'xz', or 'yz'")

    # Handle array shape variations
    if vec.ndim == 3:
        x1, x2, xp = vec[:, i1, :], vec[:, i2, :], vec[:, iperp, :]
    elif vec.ndim == 2:
        x1, x2, xp = vec[i1, :], vec[i2, :], vec[iperp, :]
    elif vec.ndim == 1:
        x1, x2, xp = vec[i1], vec[i2], vec[iperp]
    else:
        raise ValueError("vec must have ndim of 1, 2, or 3")

    # Compute inclination and azimuth
    theta = np.degrees(np.arccos(xp))  # angle to perpendicular axis
    #theta    = np.minimum(theta, 180 - theta)
    phi   = np.degrees(np.arctan2(x2, x1)) % 180       # azimuth in plane
    phi   = np.unwrap(np.radians(phi), axis=0)
    phi   = np.degrees(phi)
    #phi    = np.minimum(phi, 180 - phi)
    return theta, phi


def shared_colorbar(fig, mappable, ax_list, width=0.03, pad=0.01, label=None):
    """
    Create a custom vertical colorbar centered between multiple axes.
    
    Parameters:
        fig      : matplotlib Figure
        mappable : the result of imshow/pcolormesh/etc.
        ax_list  : list of axes the colorbar spans (e.g. [ax_top, ax_bottom])
        width    : width of colorbar in figure fraction (default 0.02)
        pad      : horizontal offset to the right of the rightmost axis
        label    : label for the colorbar
    """
    # Get positions of all axes
    bboxes = [ax.get_position() for ax in ax_list]
    x1 = max(b.x1 for b in bboxes)  # rightmost edge
    y0 = min(b.y0 for b in bboxes)  # bottom of lowest axis
    y1 = max(b.y1 for b in bboxes)  # top of highest axis

    # Create new axes for colorbar, placed to the right with some padding
    cax = fig.add_axes([x1 + pad, y0, width, y1 - y0])  # [left, bottom, width, height]

    # Add colorbar
    cbar = fig.colorbar(mappable, cax=cax)
    if label:
        cbar.set_label(label)
    return cbar


def global_m2_amplitude(R, phi, z, masses=None, R_max=None, R_min=0.0):
    """
    Compute global m=2 Fourier amplitude and phase in cylindrical coordinates.
    
    Parameters
    ----------
    pos : (N, 3) array
        Cartesian positions in the "bar plane" frame.
    masses : (N,) array or None
        Particle masses. If None, equal mass.
    R_max : float or None
        Maximum cylindrical radius to include. If None, use all.
    R_min : float
        Minimum cylindrical radius to include.
    
    Returns
    -------
    A2 : float
        Normalized m=2 amplitude.
    phi_bar : float
        Bar phase (orientation) in radians, in [0, 2*pi).
    complex_M2 : complex
        Raw complex m=2 moment sum_j m_j e^{i 2 phi_j}.
    """
    
    if masses is None:
        w = np.ones(len(R))
    else:
        w = np.asarray(masses)
    
    mask = np.ones(len(R), dtype=bool)
    if R_max is not None:
        mask &= (R <= R_max)
    if R_min is not None:
        mask &= (R >= R_min)
    
    Rm = R[mask]
    phim = phi[mask]
    wm = w[mask]
    
    if len(Rm) == 0:
        return np.nan, np.nan, 0.0 + 0.0j
    
    M2 = np.sum(wm * np.exp(2j * phim))
    M0 = np.sum(wm)
    A2 = np.abs(M2) / M0
    phi_bar = 0.5 * np.angle(M2)
    phi_bar = np.mod(phi_bar, 2.0 * np.pi)
    
    return A2, phi_bar, M2


def radial_m2_profile(R, phi, z, masses=None, R_bins=None):
    """
    Compute m=2 amplitude and phase in radial bins.
    
    Parameters
    ----------
    pos : (N, 3) array
        Cartesian positions.
    masses : (N,) array or None
        Particle masses.
    R_bins : (Nbins+1,) array or None
        Edges of cylindrical radial bins. If None, choose automatically.
    
    Returns
    -------
    R_mid : (Nbins,) array
        Bin centers in R.
    A2_R : (Nbins,) array
        m=2 amplitude in each bin.
    phi_bar_R : (Nbins,) array
        Bar phase in each bin.
    counts : (Nbins,) array
        Number of particles per bin.
    """    
    N = len(R)
    if masses is None:
        w = np.ones(N)
    else:
        w = np.asarray(masses)

    if R_bins is None:
        R_min = 0.0
        R_max = np.percentile(R, 99.0)  # ignore outliers
        R_bins = np.linspace(R_min, R_max, 20)
    
    R_mid = 0.5 * (R_bins[1:] + R_bins[:-1])
    A2_R = np.zeros_like(R_mid)
    phi_bar_R = np.zeros_like(R_mid)
    counts = np.zeros_like(R_mid, dtype=int)
    
    for i in range(len(R_mid)):
        mask = (R >= R_bins[i]) & (R < R_bins[i+1])
        counts[i] = np.sum(mask)
        if counts[i] < 10:  # require minimum particles
            A2_R[i] = np.nan
            phi_bar_R[i] = np.nan
            continue
        wm = w[mask]
        phim = phi[mask]
        M2 = np.sum(wm * np.exp(2j * phim))
        M0 = np.sum(wm)
        A2_R[i] = np.abs(M2) / M0
        phi_bar_R[i] = 0.5 * np.mod(np.angle(M2), 2.0 * np.pi)
    
    return R_mid, A2_R, phi_bar_R, counts


def radial_fourier_profile(
    R,
    phi,
    masses=None,
    R_bins=None,
    m_modes=(0, 1, 2, 3, 4),
    min_count=10
):
    N = len(R)

    if masses is None:
        w = np.ones(N)
    else:
        w = np.asarray(masses)

    if R_bins is None:
        R_min = 0.0
        R_max = np.percentile(R, 99.0)
        R_bins = np.linspace(R_min, R_max, 20)

    R_mid = 0.5 * (R_bins[1:] + R_bins[:-1])
    nbins = len(R_mid)

    counts = np.zeros(nbins, dtype=int)

    # Output containers
    A_m = {m: np.full(nbins, np.nan) for m in m_modes}
    phi_m = {m: np.full(nbins, np.nan) for m in m_modes if m > 0}

    for i in range(nbins):
        mask = (R >= R_bins[i]) & (R < R_bins[i+1])
        counts[i] = np.sum(mask)

        if counts[i] < min_count:
            continue

        wm = w[mask]
        phim = phi[mask]

        # m = 0 (total mass)
        M0 = np.sum(wm)
        A_m[0][i] = 1.0   # by definition

        for m in m_modes:
            if m == 0:
                continue

            Mm = np.sum(wm * np.exp(1j * m * phim))
            A_m[m][i] = np.abs(Mm) / M0
            phi_m[m][i] = (np.angle(Mm) / m) % (2.0 * np.pi)

    return R_mid, A_m, phi_m, counts


def animate_pngs(image_paths,
                 interval=200,
                 loop=True,
                 repeat_delay=1000,
                 figsize=None,
                 cmap=None,
                 save_path=None,
                 fps=10,
                 dpi=100):
    """
    Create a matplotlib animation from a list of PNG image file paths.

    Parameters
    ----------
    image_paths : list[str]
        Ordered list of paths to PNG images.
    interval : int
        Delay between frames in milliseconds for display.
    loop : bool
        If True the animation will repeat when displayed in notebooks.
    repeat_delay : int
        Delay before repeating in milliseconds.
    figsize : tuple or None
        Figure size in inches (width, height). If None, derived from first image.
    cmap : str or None
        Colormap for grayscale images (passed to imshow).
    save_path : str or None
        If provided, save animation to this path. Extension ".gif" recommended.
    fps : int
        Frames per second when saving (used if save_path provided).
    dpi : int
        DPI for saved animation.

    Returns
    -------
    fig, anim
        Matplotlib Figure and FuncAnimation objects. If save_path is provided,
        the file is also written to disk.
    """
    if not image_paths:
        raise ValueError("image_paths must contain at least one path")

    # read images (PIL ensures consistent RGBA / RGB)
    imgs = []
    for p in image_paths:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Image not found: {p}")
        im = Image.open(p).convert("RGBA")
        imgs.append(np.asarray(im))

    # determine figure size
    h, w = imgs[0].shape[:2]
    if figsize is None:
        # convert pixels to inches assuming dpi
        figsize = (w / dpi, h / dpi)

    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')

    # initial display (use first image)
    imshow_obj = ax.imshow(imgs[0], cmap=cmap, origin='upper', interpolation='nearest')

    def _update(frame):
        imshow_obj.set_data(imgs[frame])
        return (imshow_obj,)

    anim = FuncAnimation(
        fig,
        _update,
        frames=len(imgs),
        interval=interval,
        blit=True,
        repeat=bool(loop),
        repeat_delay=repeat_delay
    )

    # optionally save
    if save_path is not None:
        save_dir = os.path.dirname(save_path)
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)

        ext = os.path.splitext(save_path)[1].lower()
        if ext == '.gif':
            writer = PillowWriter(fps=fps)
            anim.save(save_path, writer=writer, dpi=dpi)
        else:
            # attempt to use PillowWriter for other extensions (e.g., .mp4 may need ffmpeg)
            try:
                writer = PillowWriter(fps=fps)
                anim.save(save_path, writer=writer, dpi=dpi)
            except Exception as e:
                raise RuntimeError(f"Could not save animation to {save_path}: {e}")

    return fig, anim
