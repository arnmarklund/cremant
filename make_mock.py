import os
import re
import glob

import multiprocessing

import numpy as np

from modules.input_fspf import *







files = glob.glob(os.path.join(PATH,SYMBOL+'*'))[:MAX_FILES]        #take all the files 
files = [f for f in files if all(pat not in f for pat in EXCLUDE)]
files.sort(key=lambda f: int(re.sub('\D', '', f)))                  #sort files by increasing snapshot number

os.makedirs(OUTP, exist_ok=True)