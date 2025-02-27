""" Main validation code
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

import matplotlib.pyplot as plt
import matplotlib as mpl
import scipy.signal as spsig
import pandas as pd
import numpy as np


font = {'family' : 'Arial',
        'weight' : 'normal',
        'size'   : 10}
mpl.rc('font', **font)


dte_interval = ((15, 0), (15, 1), (23, 0), (23, 1), (23, 2))


def pre_selection():
    time_calibration = pd.read_csv('validation/processed_data/time_calibration.csv', index_col=[0, 1])

    selection = pd.DataFrame(columns=['dte', 'interval', 't_end', 'std', 'ws', 'ws bin'])
    ti = 0

    for dte, interval in dte_interval:
        t0, t1 = time_calibration.loc[(dte, interval), :]

        interval_data = pd.read_csv(f'validation/processed_data/interval_data/{dte}_interval{interval}.csv',
                                    index_col=0)

        dt = interval_data.index[1] - interval_data.index[0]
        roll_time = 30.

        if dte == 15:
            threshold = 1.0
        elif dte == 23:
            threshold = 0.4
        else:
            break

        ws = interval_data.loc[:, ['ws_sonic_345', ]]

        ws.loc[:, '30s rolling std'] = ws.loc[:, 'ws_sonic_345'].rolling(int(roll_time / dt)).std()
        ws.loc[:, '30s rolling mean'] = ws.loc[:, 'ws_sonic_345'].rolling(int(roll_time / dt)).mean()
        ws.loc[:, '30s rolling mean bin'] = np.round(ws.loc[:, '30s rolling mean'])
        ws.loc[:, 'min of 30s rolling std'] = ws['30s rolling std'].iloc[
            spsig.argrelmin(ws.loc[:, '30s rolling std'].to_numpy(), order=int(10./dt))]

        t_select = ws.index[ws['min of 30s rolling std'] <= threshold]
        for t in t_select:
            selection.loc[ti] = [dte, interval, t, ws.loc[t, '30s rolling std'],
                                 ws.loc[t, '30s rolling mean'], ws.loc[t, '30s rolling mean bin']]
            ti += 1

        plt.figure(f'{dte}_interval{interval}')
        ax1 = plt.subplot()
        ax1.set_xlabel('t (s)')

        ax1.plot(ws.loc[:, '30s rolling std'], color='tab:blue')
        ax1.scatter(ws.index[ws['min of 30s rolling std'] <= threshold],
                    ws.loc[ws['min of 30s rolling std'] <= threshold, 'min of 30s rolling std'], color='k')

        xlim = ax1.get_xlim()
        ax1.plot(xlim, [threshold, threshold], color='tab:blue')
        ax1.set_xlim(*xlim)

        if dte == 15:
            ax1.set_ylim(0.49, 1.51)
            ax1.set_yticks([0.5, 0.75, 1.0, 1.25, 1.5])
        elif dte == 23:
            ax1.set_ylim(-0.01, 1.01)
            ax1.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])

        ax1.tick_params(axis='y', labelcolor='tab:blue')
        ax1.set_ylabel('Wind Speed 30s rolling standard deviation (m/s)')
        ax1.yaxis.label.set_color('tab:blue')
        ax1.grid(which='both')

        ax2 = ax1.twinx()
        ax2.plot(ws.loc[:, '30s rolling mean bin'], color='tab:orange')
        ax2.scatter(ws.index[ws['min of 30s rolling std'] <= threshold],
                    ws.loc[ws['min of 30s rolling std'] <= threshold, '30s rolling mean bin'], color='k')
        if dte == 15:
            ax2.set_ylim(3.9, 14.1)
            ax2.set_yticks([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
        elif dte == 23:
            ax2.set_ylim(5.95, 10.05)
            ax2.set_yticks([6, 7, 8, 9, 10, ])

        ax2.tick_params(axis='y', labelcolor='tab:orange')
        ax2.set_ylabel('Wind Speed 30s rolling mean (m/s)')
        ax2.yaxis.label.set_color('tab:orange')

        plt.savefig(f'validation/plots/{dte}_interval{interval}.png', dpi=600)

    plt.show()
    selection.to_csv('validation/pre_selection.csv')


if __name__ == '__main__':
    pre_selection()

