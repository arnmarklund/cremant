import os
import concurrent.futures
import glob
import re
import subprocess           #to run fortran program

from modules.input import *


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

def compute_mags(i, files):

    sim = files[i]
    print(f"Processing index {i} on process ID {os.getpid()}")
    
    num_snap = sim.split(SYMBOL,1)[-1]  #take the number after the stirng "single.40_"
    num_snap = num_snap.replace(SYMBOL2, "")

    #NBODY binaries
    if binaries is not None and COLUMN3 is not None:
        if sim.replace(SYMBOL, SYMBOL3) in binaries:
            simbinary = sim.replace(SYMBOL, SYMBOL3)
            with open(simbinary, 'r') as f:
                for _ in range(SKIPROW):  # skip header lines
                    next(f)
                first_data_line = next(f)  # this is the first actual data line
            Ncols_binary        = len(first_data_line.split())        
        else:
            simbinary       = ''
            Ncols_binary    = 0
    else:
        simbinary       = ''
        Ncols_binary    = 0
    
    #NBODY triples
    if mergers is not None and COLUMN4 is not None:
        if sim.replace(SYMBOL, SYMBOL4) in mergers:
            simmerger = sim.replace(SYMBOL, SYMBOL4)

            with open(simmerger, 'r') as f:
                for _ in range(SKIPROW):  # skip header lines
                    next(f)
                first_data_line = next(f)  # this is the first actual data line
            Ncols_merger        = len(first_data_line.split())      

        else:
            simmerger       = ''
            Ncols_merger    = 0
    else:
        simmerger       = ''
        Ncols_merger    = 0


    with open(sim, 'r') as f:
        for _ in range(SKIPROW):  # skip header lines
            next(f)
        first_data_line = next(f)  # this is the first actual data line
    Ncols = len(first_data_line.split())
    
    input_1=sim                                                         #simualtion snapshot
    input_2=f"{OUTP}/Mags/mags_"+num_snap                       #name of output file 1
    input_3=f"{OUTP}/Mags/integrated_mag_"+num_snap             #name of output file 2
    input_4=METALLICITY                                                 #metallicyt of the simulation
    input_5=LOS_VELOCITY                                                #velcoity of the cluster along the line-of-sight (only needed to redshift/blueshit the spectra)
    input_6=",".join(str(c) for c in COLUMNS)
    input_7=SKIPROW
    input_8=Ncols
    input_9=simbinary                                       #Path
    input_10=",".join(str(c) for c in COLUMN3) if COLUMN3 is not None else ""             #Columns (star1, +1 for star2)
    input_11=Ncols_binary                                   #Number of columns of datafile
    input_12=simmerger
    input_13=",".join(str(c) for c in COLUMN4) if COLUMN4 is not None else ""              #Columns (star1, +1 for star2, +2 for star3)
    input_14=Ncols_merger
    

    input_values=[
        input_1,
        input_2,
        input_3,
        input_4,
        input_5,
        input_6,
        input_7,
        input_8,
        input_9,
        input_10,
        input_11,
        input_12,
        input_13,
        input_14,
        ]
    
    print('Input parameters to FSPF:')
    print(input_values)
    

    if __name__ == "__main__":
        # Get input from the user or provide a specific input value
        run_fortran(EXECUTABLE, input_values)

all_files = glob.glob(os.path.join(PATH,SYMBOL+'*'))[:MAX_FILES]   #take all the files 
all_files = [f for f in all_files if all(pat not in f for pat in EXCLUDE)]
all_files.sort(key=lambda f: int(re.sub('\D', '', f))) #sort all the file single by increasing snapshot number

done_files = glob.glob(os.path.join(OUTP,'mags*'))
print(done_files, all_files)

if len(done_files): 
    def extract_snapshot_num(filename):
        m = re.search(r'(\d+)$', filename)
        return int(m.group(1)) if m else None

    snaps1 = {extract_snapshot_num(f):f for f in all_files}
    snaps2 = {extract_snapshot_num(f):f for f in done_files}
    print(snaps1, snaps2)
    files = [path for num,path in snaps1.items() if num not in snaps2]
else:
    files = all_files
os.makedirs(OUTP, exist_ok=True)


#Get all the binaries and merger files, later check if current snapshot has any of these
if SYMBOL3 != '':
    binaries = glob.glob(os.path.join(PATH,SYMBOL3+'*'))
else:
    binaries = None
if SYMBOL4 != '':
    mergers = glob.glob(os.path.join(PATH,SYMBOL4+'*'))
else:
    mergers = None


#Number of snapshots to read
number_snapshots=len(files)
loop_range = range(number_snapshots)

print(f'Computing magnitudes for {number_snapshots} snapshots')
print(f'Using simulation: {SIMULATION} of type {SIMTYPE}')

if __name__ == '__main__':
    if RUN_PARALLEL:
        num_processes = os.cpu_count() if SIMTYPE != 'LIMEPY' else 4
        print('Working on ', num_processes, ' cpus')
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_processes) as executor:
            
            futures = [executor.submit(compute_mags,index,files) for index in loop_range]

            # Wait for all tasks to complete
            concurrent.futures.wait(futures)

    else:
        for i in loop_range:
            compute_mags(i, files)