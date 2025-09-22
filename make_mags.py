import os
import concurrent.futures
import glob
import re
import subprocess           #to run fortran program

from modules.input_fspf import *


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

    with open(sim, 'r') as f:
        for _ in range(SKIPROW):  # skip header lines
            next(f)
        first_data_line = next(f)  # this is the first actual data line
    Ncols = len(first_data_line.split())
    print('here:', first_data_line)
    input_1=sim                                                         #simualtion snapshot
    input_2=f"{OUTP}/mags_"+num_snap                       #name of output file 1
    input_3=f"{OUTP}/integrated_mag_"+num_snap             #name of output file 2
    input_4=METALLICITY                                                 #metallicyt of the simaultion
    input_5=LOS_VELOCITY                                                #velcoity of the cluster along the line-of-sight (only needed to redshift/blueshit the spectra)
    input_6=",".join(str(c) for c in COLUMNS)
    input_7=SKIPROW
    input_8=Ncols

    input_values=[
        input_1,
        input_2,
        input_3,
        input_4,
        input_5,
        input_6,
        input_7,
        input_8
        ]
    
    print('Input parameters to FSPF:')
    print(input_values)
    

    if __name__ == "__main__":
        # Get input from the user or provide a specific input value
        run_fortran(EXECUTABLE, input_values)


files = glob.glob(os.path.join(PATH,SYMBOL+'*'))[:MAX_FILES]   #take all the files 
files = [f for f in files if all(pat not in f for pat in EXCLUDE)]
files.sort(key=lambda f: int(re.sub('\D', '', f))) #sort all the file single by increasing snapshot number
os.makedirs(OUTP, exist_ok=True)

#Number of snapshots to read
number_snapshots=len(files)
loop_range = range(number_snapshots)

if RUN_PARALLEL:

    num_processes = os.cpu_count()
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_processes) as executor:
        
        futures = [executor.submit(compute_mags,index,files) for index in loop_range]

        # Wait for all tasks to complete
        concurrent.futures.wait(futures)

else:
    for i in loop_range:
        compute_mags(i, files)