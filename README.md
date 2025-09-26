# Creating REalistic Mock imAges for Numerical simulaTions

# Installation

python -m venv path/to/your/venv
source path/to/your/venv/bin/activate

git clone git@github.com:arnmarklund/Cremant.git

cd Cremant

pip install requirements.txt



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

