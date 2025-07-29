"""Simulation code for the validation of WinTAur Lite
"""

# Copyright 2025 Josephine Pockelé
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from noisetools.sound_levels import ospl_t
from noisetools.wavfile import WavFile
from noisetools.pysqat import PySQAT
from wintaur_lite import WinTAurCase
from wetb.hawc2 import HTCFile
import pandas as pd
import numpy as np
import shutil
import time
import os


# Get the location of APPDATA
appdata = os.getenv('APPDATA')
# HAWC2 should be in APPDATA, so get the path there.
h2_path = os.path.join(appdata, 'HAWC2 32-bit', 'HAWC2MB.exe')


def run_validation_simulation(dte: int,
                              interval: int
                              ) -> None:
    """
    Code to run the validation simulations.

    Parameters
    ----------
    dte: int
        Date number for the interval to simulate (15 or 23).
    interval: int
        Interval number for the interval to simulate.

    """
    # Run the TURBINE simulations (ie noise_mode = 2).
    t0 = time.time()
    htc = HTCFile(filename=f'ntk500-41/htc/{dte}_interval{interval}_n2.htc')
    try:
        htc.simulate(h2_path)
    except Exception as e:
        print('Encountered expected exception:')
        print(e)

    # Run the NOISE simulations (ie noise_mode = 3).
    t1 = time.time()
    htc = HTCFile(filename=f'ntk500-41/htc/{dte}_interval{interval}_n3.htc')
    try:
        htc.simulate(h2_path)
    except Exception as e:
        print('Encountered expected exception:')
        print(e)
    # Save the final time.
    t2 = time.time()

    # Run the WinTAur lite part of the simulation
    case = WinTAurCase('ntk500-41', f'{dte}_interval{interval}')
    case.run()
    # Save the final time.
    t3 = time.time()

    # Create the timing folder if it doesn't exist yet.
    if not os.path.isdir('ntk500-41/timing/'):
        os.mkdir('ntk500-41/timing/')

    # Save the simulation timing to a very simple text file.
    with open(f'ntk500-41/timing/{dte}_interval{interval}.txt', 'w') as f:
        f.writelines([f'{t0},{t1},{t2},{t3}\n', f'{t3 - t0},{t1 - t0},{t2 - t1},{t3 - t2}'])

    # Copy the simulation outputs to the validation folder
    if not os.path.isdir('validation/processed_data/sim_wav'):
        os.mkdir('validation/processed_data/sim_wav')

    for fname in os.listdir('ntk500-41/wav'):
        if f'{dte}_interval{interval}' in fname and fname.endswith('.wav'):
            shutil.copy(f'ntk500-41/wav/{fname}', f'validation/processed_data/sim_wav/{fname}')


if __name__ == '__main__':
    for dt, interv in ((15, 0), (15, 1), (23, 0), (23, 1), (23, 2)):
        print(dt, interv)
        run_validation_simulation(dt, interv)
