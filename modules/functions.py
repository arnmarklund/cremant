import os
import h5py
import subprocess           #to run fortran program
from pathlib import Path

import numpy as np
from astropy.io import fits as _fits

from scipy.ndimage import zoom as nd_zoom

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from PIL import Image

#================================
# Subprocess
#================================

def run_fortran(exe_path, inputs):

    try:
        input_str = list(map(str, inputs))    
        process = subprocess.run([exe_path] + input_str, text=True, capture_output=True, check=True)
        
        print("Fortran code output:")
        print(process.stdout)

        # Save the output to a file (e.g., output.txt)
        with open('output.txt', 'w') as f:
            f.write(process.stdout)
    except subprocess.CalledProcessError as e:
        print("Captured stdout:")
        print(e.stdout)
        print("Captured stderr:")
        print(e.stderr)

#================================
# Derive properties from snapshot
#================================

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

    return ellip, position_angle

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


#================================
# Data loading based functions
#================================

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
            with _fits.open(file) as hdul:
                psfs[f] = hdul[kwargs.get('fits_id',0)].data
                meta[f] = read_psf_meta(hdul, oversamp)
                if np.isnan(psfs[f]).any():
                    print(f'NaNs detected in PSF: {np.isnan(psfs[f]).sum()} out of {len(psfs[f].ravel())} pixels')
                elif (psfs[f] < 0).any():
                    print(f'<0 detected in PSF: {(psfs[f] < 0).sum()} out of {len(psfs[f].ravel())} pixels')
        else:
            raise ValueError('file format currently not supported')
    return psfs, meta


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

def load_mock(images, subresolution, passbands, group):
    """
    Returns
    -------
    maps : (N, H, W, n_passbands + 1)  — last channel is mass
    info : (N, 5)  — age, metallicity, dis, ellipticity, pos_angle
    cond : {key: (N, n_passbands)}  — per-band conditioning, selected to match passbands
    """

    if not isinstance(images, (tuple, list, np.ndarray)):
        images = [images]
    if not isinstance(passbands, (tuple, list, np.ndarray)):
        passbands = [passbands]

    # Determine actual image resolution from first file (may differ from subresolution)
    with h5py.File(images[0], 'r') as d_pre:
        actual_res = [d_pre[group][pb.upper()][:].shape[0] for pb in passbands]
        
    if len(set(actual_res)) <= 1: #are all passbands the same?
        actual_res  = actual_res[0]
        match_res   = False
    else: #shape variation within figures!
        actual_res = min(actual_res)
        match_res  = True

    if subresolution is None or actual_res < subresolution: #well we can't create more pixels!
        subresolution = actual_res

    N           = len(images) if isinstance(images, (tuple, list, np.ndarray)) else 1
    N_passbands = len(passbands)

    maps = np.zeros((N, actual_res, actual_res, N_passbands + 1), dtype=np.float32)
    info = np.zeros((N, 5), dtype=np.float32)    

    for j,fpath in enumerate(images):
        with h5py.File(fpath, 'r') as d:

            grp = d[group]
            info[j, 0] = d.attrs['age']
            info[j, 1] = d.attrs['metallicity']            
            info[j, 2] = grp.attrs['dis']
            info[j, 3] = grp.attrs['ellipticity']
            info[j, 4] = grp.attrs['pos_angle']            
            
            for i, pb in enumerate(passbands):
                pb = pb.upper()
                img = grp[pb][:]                

                if match_res:
                    img = match_resolutions(img, actual_res)

                maps[j, ..., i] = img

            mass = grp['mass'][:]
            
            if mass.shape[1] != actual_res:
                mass = match_resolutions(mass, actual_res)
            
            maps[j, ..., N_passbands] = mass

    if actual_res != subresolution:
        maps = match_subres(maps, subresolution, axis=1)

    final_res = maps.shape[1]
       
    return maps, info, final_res


def load_back_JWST(backgrounds, subresolution, passbands):

    N  = len(backgrounds) if isinstance(backgrounds, (tuple, list, np.ndarray)) else 1
    nb = len(passbands)

    back       = np.zeros((N, subresolution, subresolution, nb), dtype=np.float32)

    conversions = {
        "wht"       : np.zeros_like(back),
        "pxsc"      : np.zeros((N, nb), dtype=np.float32),
        "photmjsr"  : np.zeros((N, nb), dtype=np.float32),
        "A_lambda"  : np.zeros((N, nb), dtype=np.float32),
    }

    if N == 1:
        backgrounds = [backgrounds]

    for j, fpath in enumerate(backgrounds):
        with h5py.File(fpath, 'r') as b:
            for i, pb in enumerate(passbands):
                pb = pb.lower()
                background  = b[pb]['sci']
                wht         = b[pb]['wht']

                if background.shape[1] != subresolution:
                    background  = match_subres(background, subresolution)
                    wht         = match_subres(wht, subresolution)

                if np.isnan(background).all():
                    print(f'WARNING: all-nan background encountered ({fpath}, {pb})')

                back[j, ..., i]  = background

                conversions['wht'][j ,..., i]   = wht
                conversions['pxsc'][j, i]       = b[pb].attrs[f'pixar_a2']**0.5
                conversions['photmjsr'][j, i]   = b[pb].attrs[f'photmjsr']
                conversions['A_lambda'][j, i]   = b[pb].attrs[f'A_lambda']                

    return back, conversions

def load_back_HST(backgrounds, subresolution, passbands):

    N  = len(backgrounds) if isinstance(backgrounds, (tuple, list, np.ndarray)) else 1
    nb = len(passbands)

    back       = np.zeros((N, subresolution, subresolution, nb), dtype=np.float32)

    conversions = {        
        "pxsc"      : np.zeros((N, nb), dtype=np.float32),
        "photflam"  : np.zeros((N, nb), dtype=np.float32),
        "exptime"   : np.zeros((N, nb), dtype=np.float32),
        "photzpt"   : np.zeros((N, nb), dtype=np.float32),
        "A_lambda"  : np.zeros((N, nb), dtype=np.float32),
    }

    if N == 1:
        backgrounds = [backgrounds]

    for j, fpath in enumerate(backgrounds):
        with h5py.File(fpath, 'r') as b:
            for i, pb in enumerate(passbands):
                pb = pb.lower()
                background  = b[pb]['sci']                

                if background.shape[1] != subresolution:
                    background  = match_subres(background, subresolution)

                if np.isnan(background).all():
                    print(f'WARNING: all-nan background encountered ({fpath}, {pb})')

                back[j, ..., i]  = background

                conversions['pxsc'][j, i]       = b[pb].attrs[f'pixar_a2']**0.5
                conversions['photflam'][j, i]   = b[pb].attrs[f'photflam']
                conversions['exptime'][j, i]    = b[pb].attrs[f'exptime']
                conversions['photzpt'][j, i]    = b[pb].attrs[f'photzpt']                
                conversions['A_lambda'][j, i]   = b[pb].attrs[f'A_lambda']                

    return back, conversions


def load_back(backgrounds, subresolution, passbands, survey):
    """Load sky background patches for a batch.
    All images in the batch share the same passbands.
    """
    if survey.upper() == 'HST':
        return load_back_HST(backgrounds, subresolution, passbands)
    elif survey.upper() == 'JWST':
        return load_back_JWST(backgrounds, subresolution, passbands)


#================================
# Image based operation functions
#================================

def match_subres(img, subresolution, axis = 0):
    half_sub_res = subresolution // 2
    center_of_im = img.shape[axis] // 2 #assume square image
    
    if axis:
        new_img = img[:,
            center_of_im-half_sub_res:center_of_im+half_sub_res,
            center_of_im-half_sub_res:center_of_im+half_sub_res]
    else:
        new_img = img[
            center_of_im-half_sub_res:center_of_im+half_sub_res,
            center_of_im-half_sub_res:center_of_im+half_sub_res]

    return new_img

def match_resolutions(filter_images, target_shape=None):
    """
    Downsample image(s) to target spatial shape.

    Accepted inputs:
      - (H, W)
      - (B, H, W)
      - (H, W, C)
      - (B, H, W, C)
    Returns same layout as input.
    """
    arr = np.asarray(filter_images)
    if arr.ndim not in (2, 3, 4):
        raise ValueError(f"Expected 2D/3D/4D input, got shape={arr.shape}")

    # Normalize to BHWC + remember original layout
    if arr.ndim == 2:
        mode = "HW"
        work = arr[None, ..., None]  # (1,H,W,1)

    elif arr.ndim == 3:
        # Heuristic:
        # - (H,W,C): first two dims equal, last dim small
        # - (B,H,W): otherwise
        if arr.shape[0] == arr.shape[1] and arr.shape[2] < arr.shape[1]:
            mode = "HWC"
            work = arr[None, ...]     # (1,H,W,C)
        else:
            mode = "BHW"
            work = arr[..., None]     # (B,H,W,1)

    else:  # arr.ndim == 4
        mode = "BHWC"
        work = arr

    B, H, W, C = work.shape

    if target_shape is None:
        target_shape = min(H, W)

    if H < target_shape or W < target_shape:
        raise ValueError(
            f"Input spatial shape {(H, W)} < target {target_shape}; "
            "upsampling is not supported here."
        )

    # Fast path
    if H == target_shape and W == target_shape:
        out = work.astype(np.float32, copy=False)
    else:
        fy = target_shape / H
        fx = target_shape / W
        out = np.empty((B, target_shape, target_shape, C), dtype=np.float32)

        for b in range(B):
            for c in range(C):
                out[b, ..., c] = nd_zoom(
                    work[b, ..., c],
                    (fy, fx),             # spatial only
                    order=4,
                    prefilter=False
                )

    # Restore original layout
    if mode == "HW":
        return out[0, ..., 0]
    if mode == "BHW":
        return out[..., 0]
    if mode == "HWC":
        return out[0]
    return out  # BHWC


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

# RGB images
def fit_rgb_scaler(images, q_bg=30, q_hi=99.8, stretch=8.0, gamma=1.2, weights=(1.0, 0.9, 1.05)):
    stack = np.concatenate([np.asarray(im).reshape(-1, 3) for im in images], axis=0)

    bg = np.percentile(stack, q_bg, axis=0)
    x = np.clip(stack - bg[None, :], 0, None)

    hi = np.percentile(x, q_hi, axis=0) + 1e-12
    w = np.asarray(weights, dtype=float)

    x = (x / hi[None, :]) * w[None, :]
    g = np.percentile(x, q_hi) + 1e-12

    return {"bg": bg, "hi": hi, "w": w, "g": g, "stretch": stretch, "gamma": gamma}


def apply_rgb_scaler(image, s):
    x = np.asarray(image, dtype=float).copy()

    x = np.clip(x - s["bg"][None, None, :], 0, None)
    x = (x / s["hi"][None, None, :]) * s["w"][None, None, :]
    x = x / s["g"]

    x = np.clip(x, 0, 1)
    x = np.arcsinh(s["stretch"] * x) / np.arcsinh(s["stretch"])
    x = x ** s["gamma"]

    return x[..., ::-1]  # RGB: [R=F814W, G=F475W, B=F336W]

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