# Creating REalistic Mock imAges for Numerical simulaTions


# TODO:

- Make a python wrapper that calls fspf
- Make a python wrapper that provides fspf with the data/simulation file, but where you simply have to specify what columns to use?








# Installation

python -m venv path/to/your/venv
source path/to/your/venv/bin/activate

git install git@github.com:arnmarklund/Cremant.git

cd Cremant




Install fsps, git? Once we have a folder /fsps

git clone https://github.com/cconroy20/fsps.git

TODO: setenv SPS_home to the path which has the src folder for FSPS

cd fsps
cp ../cremant-fsps/* src/
or
cp ../cremant-fsps/FSPS-Makefile src/. 
cp ../cremant-fsps/output_mag.f90 src/. 
cp ../cremant-fsps/sps_vars.f90 src/. 

cp src
make -f FSPS-Makefile

Voila!



# TODO in setup.py:
- Make a setup python file that moves the fspf Makefile and output mag things correctly?
- install fsps
- move the Cremant/fspf/ files into the real fsps and make/compile

