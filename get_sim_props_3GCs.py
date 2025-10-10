import os
import re
import glob
import time
import multiprocessing

import numpy as np

from modules.input_fspf import *
from modules.functions import *

files = glob.glob(os.path.join(PATH,SYMBOL+'*'))[:MAX_FILES]   #take all the files 
files = [f for f in files if all(pat not in f for pat in EXCLUDE)]
files.sort(key=lambda f: int(re.sub('\D', '', f))) #sort all the file single by increasing snapshot number

os.makedirs(OUTP, exist_ok=True)
outfile = os.path.join(OUTP, 'evolution.dat')
outfile2 = os.path.join(OUTP, 'evolution_rhalf.dat')

with open(outfile, 'w') as f: 
    f.write("# Age[Myr] rtide[pc] e_xy pa_xy e_xz pa_xz e_yz pa_yz b_a c_a triax " + 
            "eig_x1 eig_x2 eig_x3 eig_y1 eig_y2 eig_y3 eig_z1 eig_z2 eig_z3\n")
with open(outfile2, 'w') as f: 
    f.write("# Age[Myr] rhalf[pc] e_xy pa_xy e_xz pa_xz e_yz pa_yz b_a c_a triax " + 
            "eig_x1 eig_x2 eig_x3 eig_y1 eig_y2 eig_y3 eig_z1 eig_z2 eig_z3\n")

g30_s   = os.path.join('/',*files[0].split('/')[:-1], 'global.30')
g30     = np.loadtxt(g30_s, skiprows=1)
t_conv = g30[1,1]/g30[1,0]

def write_data(i):

    file = files[i]
    data = np.loadtxt(file, skiprows=1)
    
    age     = float(file.split('_')[-1]) * t_conv
    closest = np.argmin(abs(g30[:,1]-age))
    
    rhalf   = g30[closest,5]
    rtide   = g30[closest,6]

    # Global (within tidal radius)
    ellip_xy, position_angle_xy = get_ellipticity(data[:,4], data[:,5], R_max=rtide)
    ellip_xz, position_angle_xz = get_ellipticity(data[:,4], data[:,6], R_max=rtide)
    ellip_yz, position_angle_yz = get_ellipticity(data[:,5], data[:,6], R_max=rtide)
    (b_a, c_a), triax, eigv     = get_triaxiality(data[:,4], data[:,5], data[:,6], R_max=rtide)

    #Within half-light radius
    ellip_xy2, position_angle_xy2 = get_ellipticity(data[:,4], data[:,4], R_max=rhalf)
    ellip_xz2, position_angle_xz2 = get_ellipticity(data[:,4], data[:,6], R_max=rhalf)
    ellip_yz2, position_angle_yz2 = get_ellipticity(data[:,5], data[:,6], R_max=rhalf)
    (b_a2, c_a2), triax2, eigv2   = get_triaxiality(data[:,4], data[:,5], data[:,6], R_max=rhalf)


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

    with multiprocessing.Lock():
        with open(outfile, 'a') as f: 
            f.write(" ".join(f"{x:.5e}" for x in global_properties) + "\n")
        with open(outfile2, 'a') as f2: 
            f2.write(" ".join(f"{x:.5e}" for x in rhalf_properties) + "\n")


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
    with open(outfile, 'r') as f:
        header = f.readline().strip()
    with open(outfile2, 'r') as f2:
        header2 = f2.readline().strip()
    
    #Rtide
    data    = np.loadtxt(outfile, skiprows=1, delimiter=' ')
    order   = np.argsort(data[:,0])
    data    = data[order]
    np.savetxt(outfile, data, header = header[2:], fmt = '%5e')
    
    #Rhalf
    data2    = np.loadtxt(outfile2, skiprows=1, delimiter=' ')
    order2   = np.argsort(data2[:,0])
    data2    = data2[order2]
    np.savetxt(outfile2, data2, header = header2[2:], fmt = '%5e')

    print('Completed!')
    print('Data has been saved to', outfile)    
    print('Data has been saved to', outfile2)    