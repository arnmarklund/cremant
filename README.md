# Creating REalistic Mock imAges for Numerical simulaTions

# Installation
```
python -m venv path/to/your/venv

source path/to/your/venv/bin/activate

git clone git@github.com:arnmarklund/Cremant.git

cd Cremant

pip install requirements.txt
```


Install fsps outside of CREMANT (or rename CREMANT's fsps folder)
```
git clone https://github.com/cconroy20/fsps.git
```
TODO: setenv SPS_home to the path which has the src folder for FSPS
In your .bashrc (or equivalent) export SPS_HOME="/Users/username/fsps/"

Enter the real FSPS directory and copy CREMANT's fsps files into src
```
cd fsps

cp ../Cremant/fsps/* src/
```

Enter the src and run the custom Makefile script
```
cd src

make -f FSPF-Makefile
```

Voila! You should now be able to use CREMANT


# Examples
A very basic example on how to create a mock image can be found in "example_notebook.py" while a more thourough example script "make_mock_example.py".

