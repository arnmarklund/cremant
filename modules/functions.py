import numpy as np


def get_ellipticity(x, y, x_c = 0., y_c = 0., m = 1.0, R_max = np.inf):
    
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
    mask    = r <= R_max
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









