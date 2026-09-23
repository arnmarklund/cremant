# Creating REalistic Mock imAges for Numerical simulaTions

# Installation

Clone CREMANT, create a virtual environment, and install requirements

```
git clone https://github.com/arnmarklund/cremant.git

cd cremant

python -m venv path/to/your/venv

source path/to/your/venv/bin/activate

pip install -r requirements.txt
```


Install FSPS outside of CREMANT (or rename CREMANT's fsps folder). CREMANT's custom
`sps_vars.f90` currently predates FSPS's alpha-element-enhanced isochrone support
(added after the `v3.3` release), so you must check out the `v3.3` tag rather than
`master` until CREMANT is updated to match the newer FSPS API.
```
cd ..
git clone https://github.com/cconroy20/fsps.git
cd fsps
git checkout v3.3
cd ..
```

You must then "setenv SPS_home" to the path which has the src folder for FSPS. In your .bashrc (or equivalent) 
```
export SPS_HOME="/Users/username/fsps/"
```

Move into the real FSPS directory and copy CREMANT's fsps files into src
```
cd fsps

cp ../cremant/fsps/* src/
```

Move into the src and run the custom Makefile script
```
cd src

make -f cremant-Makefile
```

Voila! You should now be able to use CREMANT


# Examples

## Using FSPS on a simulation snapshot

In simulations/NBODY/ there is a zipped snapshot from the ROLLIN' simulation "250k-A-R1-10" (see https://ui.adsabs.harvard.edu/abs/2026A%26A...708A..10B/abstract). To compute the magnitudes:

1. Choose which filters you want to use in filters.txt (currently PSFs are only available for a selected number of passbands for HST and JWST, see psfs/)
2. Update the FILTERS indices and the PHOTOMETRIC_FILTERS in modules/input.py
3. Run 
```
python make_mags.py
```

## Using CREMANT on a simulation snapshot

A very basic example on how to create a mock image can be found in "example_notebook.py" while a more thourough example can be found in "make_mock_example.py". To build a dataset of mock images, see "make_mock.py" and associated modules (e.g. input.py).


## Downloading additional PSF files (Git LFS)

This repo uses Git LFS (https://git-lfs.github.com) to store JWST PSF files (`psfs/JWST/*.fits`).

Install git-lfs (once per machine):
```
conda install -c conda-forge git-lfs
``` 
or by using your OS package manager, then run
```
git lfs install
```

If you have not yet cloned this repo, follow the [Installation](#installation) above. Otherwise, if you already cloned the repo before installing git-lfs, run this from inside the repo to fetch the actual PSF files:
```
git lfs pull
```
