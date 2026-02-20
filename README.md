# Creating REalistic Mock imAges for Numerical simulaTions

# Installation

python -m venv path/to/your/venv

source path/to/your/venv/bin/activate

git clone git@github.com:arnmarklund/Cremant.git

cd Cremant

pip install requirements.txt



Install fsps outside Cremant, use git? Once we have a folder /fsps

git clone https://github.com/cconroy20/fsps.git

TODO: setenv SPS_home to the path which has the src folder for FSPS
E.g. in your .bashrc (or equivalent) export SPS_HOME="/Users/username/fsps/"


Enter the actual fsps folder (e.g. real FSPS path)

cd fsps

cp ../Cremant/fsps/* src/



cd src
make -f FSPF-Makefile

Voila!



# TODO in setup.py:
- Make a setup python file that moves the fspf Makefile and output mag things correctly?
- install fsps
- move the Cremant/fspf/ files into the real fsps and make/compile

