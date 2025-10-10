import os
import re
import glob
import time
import multiprocessing

import numpy as np

from modules.input import *
from modules.functions import *

files = glob.glob(os.path.join(PATH,SYMBOL+'*'))[:MAX_FILES]   #take all the files 
files = [f for f in files if all(pat not in f for pat in EXCLUDE)]
files.sort(key=lambda f: int(re.sub('\D', '', f))) #sort all the file single by increasing snapshot number

os.makedirs(OUTP, exist_ok=True)


outfile1 = os.path.join(OUTP, 'evolution.dat')
outfile2 = os.path.join(OUTP, 'evolution_rhalf.dat')
outfile3 = os.path.join(OUTP, 'evolution_rhalf_rtide.dat')

do1, do2, do3 = True, True, False

if do1:
    with open(outfile1, 'w') as f: 
        f.write("# Age[Myr] rtide[pc] e_xy pa_xy e_xz pa_xz e_yz pa_yz b_a c_a triax " + 
                "eig_x1 eig_x2 eig_x3 eig_y1 eig_y2 eig_y3 eig_z1 eig_z2 eig_z3\n")
if do2:
    with open(outfile2, 'w') as f: 
        f.write("# Age[Myr] rhalf[pc] e_xy pa_xy e_xz pa_xz e_yz pa_yz b_a c_a triax " + 
                "eig_x1 eig_x2 eig_x3 eig_y1 eig_y2 eig_y3 eig_z1 eig_z2 eig_z3\n")
if do3:
    with open(outfile3, 'w') as f: 
        f.write("# Age[Myr] rhalf[pc] rtide[pc] e_xy pa_xy e_xz pa_xz e_yz pa_yz b_a c_a triax " + 
                "eig_x1 eig_x2 eig_x3 eig_y1 eig_y2 eig_y3 eig_z1 eig_z2 eig_z3\n")


g30_s   = os.path.join('/',*files[0].split('/')[:-1], 'global.30')
g30     = np.loadtxt(g30_s, skiprows=1)
t_conv = g30[1,1]/g30[1,0]

def write_data(i):

    file = files[i]
    data = np.loadtxt(file, skiprows=SKIPROW)
    
    age     = float(file.split('_')[-1]) * t_conv
    closest = np.argmin(abs(g30[:,1]-age))
    
    rhalf   = g30[closest,5]
    rtide   = g30[closest,6]    

    # Global (within tidal radius)
    if do1:
        ellip_xy, position_angle_xy = get_ellipticity(data[:,2+SHIFT], data[:,3+SHIFT], R_max=rtide)
        ellip_xz, position_angle_xz = get_ellipticity(data[:,2+SHIFT], data[:,4+SHIFT], R_max=rtide)
        ellip_yz, position_angle_yz = get_ellipticity(data[:,3+SHIFT], data[:,4+SHIFT], R_max=rtide)
        (b_a, c_a), triax, eigv     = get_triaxiality(data[:,2+SHIFT], data[:,3+SHIFT], data[:,4+SHIFT], R_max=rtide)

    #Within half-light radius
    if do2:
        ellip_xy2, position_angle_xy2 = get_ellipticity(data[:,2+SHIFT], data[:,3+SHIFT], R_max=rhalf)
        ellip_xz2, position_angle_xz2 = get_ellipticity(data[:,2+SHIFT], data[:,4+SHIFT], R_max=rhalf)
        ellip_yz2, position_angle_yz2 = get_ellipticity(data[:,3+SHIFT], data[:,4+SHIFT], R_max=rhalf)
        (b_a2, c_a2), triax2, eigv2   = get_triaxiality(data[:,2+SHIFT], data[:,3+SHIFT], data[:,4+SHIFT], R_max=rhalf)

    if do3:
        ellip_xy3, position_angle_xy3 = get_ellipticity(data[:,2+SHIFT], data[:,3+SHIFT], R_min=rhalf, R_max=rtide)
        ellip_xz3, position_angle_xz3 = get_ellipticity(data[:,2+SHIFT], data[:,4+SHIFT], R_min=rhalf, R_max=rtide)
        ellip_yz3, position_angle_yz3 = get_ellipticity(data[:,3+SHIFT], data[:,4+SHIFT], R_min=rhalf, R_max=rtide)
        (b_a3, c_a3), triax3, eigv3   = get_triaxiality(data[:,2+SHIFT], data[:,3+SHIFT], data[:,4+SHIFT], R_min=rhalf, R_max=rtide)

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
            *eigv2.flatten()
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
            *eigv3.flatten()
            ]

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
     
    