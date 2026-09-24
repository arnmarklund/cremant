import numpy as np

import astropy.units as u

# Unit conversion functions | HST ZP is negative hence the sign change below

def stmag_to_flam(m_st, ZP):
    """ST magnitude -> f_lambda [erg s^-1 cm^-2 A^-1]."""
    return 10 ** (-0.4 * (m_st - ZP))


def flam_to_stmag(f_lambda, ZP):
    """f_lambda [erg s^-1 cm^-2 A^-1] -> ST magnitude."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(f_lambda > 0, -2.5 * np.log10(f_lambda) + ZP, np.nan)

def sr_to_arcsec2(sr, inv = False):
    if inv:
        return sr / (4.2545e10) #sr given in arcsec2
    return sr * (4.2545e10)

def m_to_Jy(m, inv = False):
    if inv:
        with np.errstate(divide='ignore', invalid='ignore'): #nans are dealt with later
            return -2.5 * np.log10(m/3631) #m given in Jy
    return 3631 * 10**(-0.4*m)

# -- For Luminosity -- #
def distance_modulus(d):
    return 5*np.log10(d*1000) - 5 #distance in pc

def m2L(m, d, f, MS):
    #MS is solar magnitude in the given filter and magnitude system!
    M = m - distance_modulus(d)
    L = 10 ** (-0.4 * (M - MS[f])) #mags[f]    
    return L

def L2m(L, d, f, MS):
    M = -2.5*np.log10(np.maximum(L,1e-3)) + MS[f]
    m = M + distance_modulus(d)
    return m

# -- For flux density -- #

def ergs2lsun():
    return (u.erg/u.s/u.cm**2).to(u.Lsun/u.kpc**2)

def lsun2ergs():
    return (u.Lsun/u.kpc**2).to(u.erg/u.s/u.cm**2)

def lsun2mags(img,photzpt):
    img_ergs = img*lsun2ergs()
    return  -2.5*np.log10(img_ergs) + photzpt

def ergs2mags(img,photzpt):    
    return  -2.5*np.log10(img) + photzpt

def mags2ergs(img, photzpt):
    F = 10**(-0.4*(img - photzpt)) #ergs/cm2/s/Å
    return F

def mags2lsun(img, photzpt):
    F = mags2ergs(img,photzpt) * ergs2lsun() #lsun/kpc2/Å
    return F

# -- To get flux -- #
def flux_density2flux(img,photbw):
    return img * photbw

# CPS to other quantities

def cps2mags(img, photflams, photzpt):    

    if img.ndim >= 3:
        if img.shape[0] == img.shape[1] and img.ndim == 3:
            B = 1
        else:
            B = img.shape[0]                 
    else:
        B = 1
    
    if photflams.ndim > 1:
        N = photflams.shape[-1]   
    else:
        N = photflams.shape[0]

    mags = np.zeros_like(img)

    for i in range(N):

        if B > 1:
            if img[...,i].ndim == 3:
                photf   = photflams[:,i][:, np.newaxis, np.newaxis]
                zpt     = photzpt[:,i][:, np.newaxis, np.newaxis]
            elif img[...,i].ndim == 2:
                photf   = photflams[:,i][:, np.newaxis]
                zpt     = photzpt[:,i][:, np.newaxis]      
            elif img[...,i].ndim == 1:
                photf   = photflams[:,i]
                zpt     = photzpt[:,i]    
        else:
            if photflams.ndim == 2:
                photf   = photflams[:,i]
                zpt     = photzpt[:,i]
            else:
                photf   = photflams[i]
                zpt     = photzpt[i]
                                    
        flux = img[...,i] * photf # [electron/s] * [erg / cm^2 / s / (electron/s) / Å]                    
        mags[...,i] = ergs2mags(flux, zpt)
    
    return mags

def mags2cps(img, photflams, photzpt):    

    if img.ndim >= 3:
        if img.shape[0] == img.shape[1] and img.ndim == 3:
            B = 1
        else:
            B = img.shape[0]                 
    else:
        B = 1

        
    if photflams.ndim > 1:
        N = photflams.shape[-1]
    else:
        N = photflams.shape[0]

    #Flux density!!
    cps = np.zeros_like(img)

    for i in range(N):

        if B > 1:
            if img[...,i].ndim == 3:
                photf   = photflams[:,i][:, np.newaxis, np.newaxis]
                zpt     = photzpt[:,i][:, np.newaxis, np.newaxis]
            elif img[...,i].ndim == 2:
                photf   = photflams[:,i][:, np.newaxis]
                zpt     = photzpt[:,i][:, np.newaxis]      
            elif img[...,i].ndim == 1:
                photf   = photflams[:,i]
                zpt     = photzpt[:,i]
        else:
            if photflams.ndim == 2:
                photf   = photflams[:,i]
                zpt     = photzpt[:,i]
            else:
                photf   = photflams[i]
                zpt     = photzpt[i]
        
        flux = mags2ergs(img[...,i], zpt) #flux_density                
        flux /= photf # [erg/cm^2/s/Å] * [erg / cm^2 / s / (electron/s) / Å]^-1                
        cps[...,i] = flux
    
    return cps