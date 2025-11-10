import os
import re
import glob
import time
import multiprocessing

import numpy as np

from modules.input import *
from modules.functions import *
from modules.modules import load_star_data

files = glob.glob(os.path.join(PATH,SYMBOL+'*'))[:MAX_FILES]   #take all the files 
files = [f for f in files if all(pat not in f for pat in EXCLUDE)]
files.sort(key=lambda f: int(re.sub('\D', '', f))) #sort all the file single by increasing snapshot number

os.makedirs(OUTP, exist_ok=True)
outfile1 = os.path.join(OUTP, 'remnants.dat')

with open(outfile1, 'w') as f: 
    f.write('# Age Mtot MBH NBH MNS NNS MWD NWD NBH_rh NBH_rj NNS_rh NNS_rj NWD_rh NWD_rj\n')
writelock = multiprocessing.Lock()


g30_s   = os.path.join('/',*files[0].split('/')[:-1], 'global.30')
g30     = np.loadtxt(g30_s, skiprows=1)
deltat = g30[1,1]
t_conv = deltat/g30[1,0]


def write_data(i):

    single = files[i]
    binary  = single.replace('single', 'binary')
    merger  = single.replace('single', 'merger')

    data = []
    data.append(np.loadtxt(single)[:,MOCK_COLUMNS])
    # 2 stars (binary.40_)
    if os.path.isfile(binary):
        data.append(load_star_data(
            binary,
            n_stars=2,
            shared_pos_slice=slice(5, 8),
            shared_vel_slice=slice(8, 11),
            per_star_cols={"name":0, "mass":3, "radius":22, "stellar_type":32},
            block_offsets=[0, 1]  # per-star offset shifts
        ))

    # 3 stars (merger.40_)
    if os.path.isfile(merger):
        data.append(load_star_data(
            merger,
            n_stars=3,
            shared_pos_slice=slice(7, 10),
            shared_vel_slice=slice(10, 13),
            per_star_cols={"name":0, "mass":4, "radius":32, "stellar_type":47},
            block_offsets=[0, 1, 2]
        ))

    data = np.vstack(data)

    Mtot = data[:,1].sum()
    age     = float(single.split('_')[-1]) * t_conv
    closest = np.argmin(abs(g30[:,1]-age))
    
    rhalf   = g30[closest,5]
    rtide   = g30[closest,6]    

    # Convert coordinates
    r, theta, phi, vr, vphi, vtheta = cartesian_to_spherical(*data[:, 2:8].T)

    def within_rh(mask):
        return np.where(mask & (r < rhalf))[0]

    def within_rj(mask):
        return np.where(mask & (r < rtide))[0]

    def safe_sum(arr):
        return np.nansum(arr) if arr.size > 0 else 0.0

    def safe_len(arr):
        return len(arr) if arr.size > 0 else 0

    # Compact helper for each population
    def pop_stats(mask):
        m = data[mask, 1]
        return {
            "Mtot": safe_sum(m),
            "N": safe_len(m),
            "N_rh": safe_len(data[within_rh(mask), 1]) if rhalf == rhalf else 0,
            "N_rj": safe_len(data[within_rj(mask), 1]) if rtide == rtide else 0,
        }

    BHs = data[:, -1] == 14
    NSs = data[:, -1] == 13
    WDs = np.isin(data[:, -1], [10, 11, 12])

    stats_BH = pop_stats(BHs)
    stats_NS = pop_stats(NSs)
    stats_WD = pop_stats(WDs)

    full_data = [
        age, Mtot,
        stats_BH["Mtot"], stats_BH["N"],
        stats_NS["Mtot"], stats_NS["N"],
        stats_WD["Mtot"], stats_WD["N"],
        stats_BH["N_rh"], stats_BH["N_rj"],
        stats_NS["N_rh"], stats_NS["N_rj"],
        stats_WD["N_rh"], stats_WD["N_rj"],
    ]

    # --- Safe parallel writing ---
    line = " ".join(f"{x:.5e}" for x in full_data) + "\n"
    with writelock:
        with open(outfile1, "a") as f:
            f.write(line)


if __name__ == '__main__':
    
    iters = np.arange(len(files))
    start = time.time()
    print(f'Using simulation: {SIMULATION}')
    if RUN_PARALLEL:
        Nproc = multiprocessing.cpu_count()
        print(f'Initializing run on {Nproc} CPUs')        
        
        with multiprocessing.Pool(processes = Nproc) as pool:
            pool.map(write_data, iters)
    else:
        for i in iters:
            write_data(i)
    tot_time = (time.time() - start)
    print(f'Calculations took {tot_time/60:.3f} min ({tot_time/iters[-1]:.3f} s per snapshot)\n')


    with open(outfile1, 'r') as f:
        header = f.readline().strip()
        data    = np.loadtxt(outfile1, skiprows=1, delimiter=' ')
        order   = np.argsort(data[:,0])
        data    = data[order]
        np.savetxt(outfile1, data, header = header[2:], fmt = '%5e')
        print('Data has been saved to', outfile1)   


else:
    print('what the helly')