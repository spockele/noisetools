""" Code to run the HAWC2 part of the validation simulations.
"""

# Copyright 2024 Josephine Pockelé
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

from wetb.hawc2 import HTCFile
import time
import os


# Get the location of APPDATA
appdata = os.getenv('APPDATA')
# HAWC2 should be in APPDATA, so get the path there.
h2_path = os.path.join(appdata, 'HAWC2 32-bit', 'HAWC2MB.exe')


if __name__ == '__main__':
    # Ask for the information of which simulation to run.
    dte, interval = input('Enter information (day, interval no.) separated by spaces: ').split(' ')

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

    # Create the timing folder if it doesn't exist yet.
    if not os.path.isdir('ntk500-41/timing/'):
        os.mkdir('ntk500-41/timing/')

    # Save the simulation timing to a very simple text file.
    with open(f'ntk500-41/timing/{dte}_interval{interval}.txt', 'w') as f:
        f.writelines([f'{t0},{t1},{t2}\n', f'{t2-t0},{t1-t0},{t2-t1}'])
