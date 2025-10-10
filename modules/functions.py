import numpy as np

def get_ellipticity(x, y, x_c = 0., y_c = 0., m = 1.0, R_min = 0, R_max = np.inf):
    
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

    r       = np.sqrt(relx2 + rely2)
    mask    = (r > R_min) & (r <= R_max)
    Ntot    = len(r[mask])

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
                                
    if np.abs(Ixy) < 1e-10:
        position_angle = 0.0 if Ixx > Iyy else np.pi / 2
    else:
        position_angle = 0.5 * np.arctan2(2 * Ixy, Ixx - Iyy)

    #semi_major = np.sqrt(lambda1)
    #semi_minor = np.sqrt(lambda2)
    return ellip, position_angle #semi_major, semi_minor

def get_triaxiality(x, y, z, x_c=0., y_c=0., z_c=0., m=1.0, R_min = 0, R_max=np.inf):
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









