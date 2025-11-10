import os
import re
import glob
import time
import h5py
import multiprocessing

import numpy as np

from modules.input import *
from modules.functions import *

files = glob.glob(os.path.join(PATH,SYMBOL+'*'))[:MAX_FILES]   #take all the files 
files = [f for f in files if all(pat not in f for pat in EXCLUDE)]
files.sort(key=lambda f: int(re.sub('\D', '', f))) #sort all the file single by increasing snapshot number

os.makedirs(OUTP, exist_ok=True)
profiles = os.path.join(OUTP, 'Profiles')
os.makedirs(profiles, exist_ok=True)

outfile1 = os.path.join(OUTP, 'evolution.dat')
outfile2 = os.path.join(OUTP, 'evolution_rhalf.dat')
outfile3 = os.path.join(OUTP, 'evolution_rhalf_rtide.dat')

do1, do2, do3, do4 = True, True, True, True

if do1:
    with open(outfile1, 'w') as f: 
        f.write("# Age[Myr] rtide[pc] e_xy pa_xy e_xz pa_xz e_yz pa_yz b_a c_a triax " + 
                "eig_x1 eig_x2 eig_x3 eig_y1 eig_y2 eig_y3 eig_z1 eig_z2 eig_z3 " +
                "Lx Ly Lz Ltot L_pa_phi L_pa_theta\n")
if do2:
    with open(outfile2, 'w') as f: 
        f.write("# Age[Myr] rhalf[pc] e_xy pa_xy e_xz pa_xz e_yz pa_yz b_a c_a triax " + 
                "eig_x1 eig_x2 eig_x3 eig_y1 eig_y2 eig_y3 eig_z1 eig_z2 eig_z3" +
                "Lx Ly Lz Ltot L_pa_phi L_pa_theta\n")
if do3:
    with open(outfile3, 'w') as f: 
        f.write("# Age[Myr] rhalf[pc] rtide[pc] e_xy pa_xy e_xz pa_xz e_yz pa_yz b_a c_a triax " + 
                "eig_x1 eig_x2 eig_x3 eig_y1 eig_y2 eig_y3 eig_z1 eig_z2 eig_z3" +
                "Lx Ly Lz Ltot L_pa_phi L_pa_theta\n")
if do4:
    ages = np.arange(141)*100.0 #Myr

g30_s   = os.path.join('/',*files[0].split('/')[:-1], 'global.30')
g30     = np.loadtxt(g30_s, skiprows=1)
deltat = g30[1,1]
t_conv = deltat/g30[1,0]

def write_data(i):

    file = files[i]
    data = np.loadtxt(file, skiprows=SKIPROW)
    
    age     = float(file.split('_')[-1]) * t_conv
    closest = np.argmin(abs(g30[:,1]-age))
    
    rhalf   = g30[closest,5]
    rtide   = g30[closest,6]    

    r, theta, phi, vr, vphi, vtheta = cartesian_to_spherical(*data[:,2:8].T)

    # Global (within tidal radius)
    if do1:

        mask = r <= rtide

        ellip_xy, position_angle_xy = get_ellipticity(data[:,2+SHIFT], data[:,3+SHIFT], mask=mask)
        ellip_xz, position_angle_xz = get_ellipticity(data[:,2+SHIFT], data[:,4+SHIFT], mask=mask)
        ellip_yz, position_angle_yz = get_ellipticity(data[:,3+SHIFT], data[:,4+SHIFT], mask=mask)
        (b_a, c_a), triax, eigv     = get_triaxiality(data[:,2+SHIFT], data[:,3+SHIFT], data[:,4+SHIFT], mask=mask)

        L, L_mag, pa_deg, theta_deg = get_rotation_axis(
            positions   = data[:,2+SHIFT:5+SHIFT], 
            velocities  = data[:,5+SHIFT:8+SHIFT],
            masses      = data[:,1],
            mask        = mask)

    #Within half-light radius
    if do2:

        mask = r <= rhalf

        ellip_xy2, position_angle_xy2 = get_ellipticity(data[:,2+SHIFT], data[:,3+SHIFT], mask=mask)
        ellip_xz2, position_angle_xz2 = get_ellipticity(data[:,2+SHIFT], data[:,4+SHIFT], mask=mask)
        ellip_yz2, position_angle_yz2 = get_ellipticity(data[:,3+SHIFT], data[:,4+SHIFT], mask=mask)
        (b_a2, c_a2), triax2, eigv2   = get_triaxiality(data[:,2+SHIFT], data[:,3+SHIFT], data[:,4+SHIFT], mask=mask)


        L2, L_mag2, pa_deg2, theta_deg2 = get_rotation_axis(
            positions   = data[:,2+SHIFT:5+SHIFT], 
            velocities  = data[:,5+SHIFT:8+SHIFT],
            masses      = data[:,1],
            mask        = mask)


    if do3:

        mask = (rhalf < r) & (r <= rtide)

        ellip_xy3, position_angle_xy3 = get_ellipticity(data[:,2+SHIFT], data[:,3+SHIFT], mask=mask)
        ellip_xz3, position_angle_xz3 = get_ellipticity(data[:,2+SHIFT], data[:,4+SHIFT], mask=mask)
        ellip_yz3, position_angle_yz3 = get_ellipticity(data[:,3+SHIFT], data[:,4+SHIFT], mask=mask)
        (b_a3, c_a3), triax3, eigv3   = get_triaxiality(data[:,2+SHIFT], data[:,3+SHIFT], data[:,4+SHIFT], mask=mask)

        L3, L_mag3, pa_deg3, theta_deg3 = get_rotation_axis(
            positions   = data[:,2+SHIFT:5+SHIFT], 
            velocities  = data[:,5+SHIFT:8+SHIFT],
            masses      = data[:,1],
            mask        = mask)


    if do1:
        global_properties = [
            age, 
            rtide,
            ellip_xy, 
            position_angle_xy,
            ellip_xz,
            position_angle_xz,
            ellip_yz,
            position_angle_yz,
            b_a,
            c_a,
            triax,
            *eigv.flatten(),
            *L.flatten(), 
            L_mag,             
            pa_deg, 
            theta_deg
            ]
    if do2:
        rhalf_properties = [
            age,
            rhalf,
            ellip_xy2, 
            position_angle_xy2,
            ellip_xz2,
            position_angle_xz2,
            ellip_yz2,
            position_angle_yz2,
            b_a2,
            c_a2,
            triax2,
            *eigv2.flatten(),
            *L2.flatten(), 
            L_mag2,         
            pa_deg2, 
            theta_deg2
            ]            
            
    if do3:
        rhalf_rtide_prop = [
            age,
            rhalf,
            rtide,
            ellip_xy3, 
            position_angle_xy3,
            ellip_xz3,
            position_angle_xz3,
            ellip_yz3,
            position_angle_yz3,
            b_a3,
            c_a3,
            triax3,
            *eigv3.flatten(),
            *L3.flatten(), 
            L_mag3,             
            pa_deg3, 
            theta_deg3
            ]
            


    # Get radial properties - save to hd5?
    if do4 and np.any(abs(age - ages) <= deltat*0.8):

        num_per_bin = max(500, int(0.01*len(data)))

        #Get radial profiles for snapshots defined by 'ages' | each bin has num_per_bin stars
        Rrange = get_bins(r, num_per_bin)
        Rmid = 0.5 * (Rrange[:-1] + Rrange[1:])
        
        r_profiles = {
            'r_mid'     : Rmid,
            'e_xy'      : [],
            'e_xz'      : [],
            'e_yz'      : [],
            'pa_xy'     : [],
            'pa_xz'     : [],
            'pa_yz'     : [],
            'b_a'       : [],
            'c_a'       : [],
            'T'         : [],
            'eigv'      : [],
            'L'         : [],
            'Ltot'      : [],
            'Lvec'      : [],
            'L_phi'     : [],
            'L_theta'   : [],
            'beta'      : []
        }

        # Triaxiality, Ellipticity, Angular Momentum, Anisotropy!
        for r_min, r_max in zip(Rrange[:-1], Rrange[1:]):
            
            mask = (r_min <= r) & (r < r_max)

            ellip_xy, position_angle_xy = get_ellipticity(data[:,2+SHIFT], data[:,3+SHIFT], mask = mask)
            ellip_xz, position_angle_xz = get_ellipticity(data[:,2+SHIFT], data[:,4+SHIFT], mask = mask)
            ellip_yz, position_angle_yz = get_ellipticity(data[:,3+SHIFT], data[:,4+SHIFT], mask = mask)
            (b_a, c_a), triax, eigv     = get_triaxiality(data[:,2+SHIFT], data[:,3+SHIFT], data[:,4+SHIFT], mask = mask)
            
            L, L_mag, pa_deg, theta_deg = get_rotation_axis(
                data[:,2+SHIFT:5+SHIFT], 
                data[:,5+SHIFT:8+SHIFT], 
                masses = data[:,1], 
                mask = mask)


            r_profiles['e_xy'].append(ellip_xy)
            r_profiles['e_xz'].append(ellip_xz)
            r_profiles['e_yz'].append(ellip_yz)
            r_profiles['pa_xy'].append(np.degrees(position_angle_xy))
            r_profiles['pa_xz'].append(np.degrees(position_angle_xz))
            r_profiles['pa_yz'].append(np.degrees(position_angle_yz))
            r_profiles['b_a'].append(b_a)
            r_profiles['c_a'].append(c_a)
            r_profiles['T'].append(triax)
            r_profiles['eigv'].append(eigv)
            r_profiles['L'].append(L)
            r_profiles['Ltot'].append(L_mag)
            r_profiles['L_phi'].append(pa_deg)
            r_profiles['L_theta'].append(theta_deg)
            r_profiles['beta'].append(1. - (np.std(vtheta[mask])**2 + np.std(vphi[mask])**2) / (2*np.std(vr[mask])**2))

        
            

        filename = f"profile_{file.split('_')[-1]}.hd5"

        with h5py.File(os.path.join(profiles, filename), "w") as f_p:
            f_p.attrs["bins"]       = Rrange
            f_p.attrs["Ntot"]       = len(data)
            f_p.attrs["Mtot"]       = data[:,1].sum()
            f_p.attrs["N_per_bin"]  = num_per_bin
            f_p.attrs["age"]        = age
            f_p.attrs["r_tide"]     = rtide
            f_p.attrs["r_half"]     = rhalf
            f_p.attrs["delta_t"]    = deltat

            for key, val in r_profiles.items():

                f_p.create_dataset(key, data=np.array(val), compression='gzip', compression_opts=4)


    with multiprocessing.Lock():
        if do1:
            with open(outfile1, 'a') as f: 
                f.write(" ".join(f"{x:.5e}" for x in global_properties) + "\n")
        if do2:
            with open(outfile2, 'a') as f2: 
                f2.write(" ".join(f"{x:.5e}" for x in rhalf_properties) + "\n")
        if do3:
            with open(outfile3, 'a') as f3: 
                f3.write(" ".join(f"{x:.5e}" for x in rhalf_rtide_prop) + "\n")

if __name__ == '__main__':

    iters = np.arange(len(files))

    start = time.time()
    if RUN_PARALLEL:
        Nproc = multiprocessing.cpu_count()
        print(f'Initializing run on {Nproc} CPUs')        
        print('Starting...')
        with multiprocessing.Pool(processes = Nproc) as pool: #change back
            pool.map(write_data, iters)
    else:
        for i in iters:
            write_data(i)
    tot_time = (time.time() - start)
    print(f'Calculations took {tot_time/60:.3f} min ({tot_time/iters[-1]:.3f} sec/snapshot)\n')


    #Re-order the data
    if do1:
        with open(outfile1, 'r') as f:
            header = f.readline().strip()
    if do2:
        with open(outfile2, 'r') as f2:
            header2 = f2.readline().strip()
    if do3:
        with open(outfile3, 'r') as f3:
            header3 = f3.readline().strip()
    
    #Rtide
    if do1:
        data    = np.loadtxt(outfile1, skiprows=1, delimiter=' ')
        order   = np.argsort(data[:,0])
        data    = data[order]
        np.savetxt(outfile1, data, header = header[2:], fmt = '%5e')
        print('Data has been saved to', outfile1)   

    #Rhalf
    if do2:
        data2    = np.loadtxt(outfile2, skiprows=1, delimiter=' ')
        order2   = np.argsort(data2[:,0])
        data2    = data2[order2]
        np.savetxt(outfile2, data2, header = header2[2:], fmt = '%5e')
        print('Data has been saved to', outfile2)    
        
    #Rhalf - Rtide
    if do3:
        data3    = np.loadtxt(outfile3, skiprows=1, delimiter=' ')
        order3   = np.argsort(data3[:,0])
        data3    = data3[order3]
        np.savetxt(outfile3, data3, header = header3[2:], fmt = '%5e')
        print('Data has been saved to', outfile3)    

    print('Completed!')
     
    