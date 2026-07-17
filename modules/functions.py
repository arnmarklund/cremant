import os
import numpy as np

from astropy.io import fits as _fits
from pathlib import Path

import matplotlib.pyplot as plt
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
