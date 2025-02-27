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

from noisetools.wavfile import WavFile
import matplotlib.pyplot as plt
import matplotlib as mpl
import scipy.signal as spsig
import pandas as pd
import numpy as np
import os


font = {'family' : 'Arial',
        'weight' : 'normal',
        'size'   : 10}
mpl.rc('font', **font)


dte_interval = ((15, 0), (15, 1), (23, 0), (23, 1), (23, 2))
time_calibration = pd.read_csv('validation/processed_data/time_calibration.csv', index_col=[0, 1])


def pre_selection():
    if not os.path.isdir('validation/selection'):
        os.mkdir('validation/selection')

    selection = pd.DataFrame(columns=['dte', 'interval', 't_end', 'std', 'ws', 'ws bin'])
    ti = 0

    for dte, interval in dte_interval:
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

        plt.savefig(f'validation/selection/{dte}_interval{interval}.png', dpi=600)

    plt.show()
    selection.to_csv('validation/selection/pre_selection.csv')

    selection.loc[:, 'delta ws'] = np.abs(selection['ws bin'] - selection['ws'])
    selection.loc[:, 'clip severity'] = 0.

    if not os.path.isdir('validation/selection/sim'):
        os.mkdir('validation/selection/sim')

    if not os.path.isdir('validation/selection/rec'):
        os.mkdir('validation/selection/rec')

    for idx_select in selection.index:
        [dte, interval, t_end, _, _, ws_bin, _, _] = selection.loc[idx_select]
        dte, interval, ws_bin = int(dte), int(interval), int(ws_bin)
        fname = f'{dte}_{str(ws_bin).zfill(2)}_{interval}'

        sim_rec = 'rec'
        wav_path = f'validation/processed_data/{sim_rec}_wav'
        selection_path = f'validation/selection/{sim_rec}'

        t0 = time_calibration.loc[(dte, interval), 'start']

        for mi, mic in enumerate({15: (6, 7, 2, 5), 23: (3, 4, 7, 2)}[dte]):
            wav = WavFile(f'{wav_path}/{dte}_interval{interval}_mic{mic}.wav')

            wav = wav.export(t0 + t_end - 30., t0 + t_end, f'{selection_path}/{fname}_iec{mi + 1}.wav',
                             fs=48000, write=False)

            wav_clips = (-1.0 > wav.wav_left) | (wav.wav_left > 1.0)
            severity = np.trapezoid(np.abs(wav.wav_left[wav_clips]) - 1., wav.t[wav_clips])

            print(idx_select, mi+1, severity)

            selection.loc[idx_select, 'clip severity'] += severity

    selection.loc[:, 'criterion'] = selection['clip severity'] + selection['delta ws']
    selection.to_csv('validation/selection/pre_selection.csv')


def segment_selection():
    selection = pd.read_csv('validation/selection/pre_selection.csv', index_col=0,
                            dtype={'dte': int, 'interval': int, 'ws bin': int})

    selection.drop(9, axis='index', inplace=True)  # Unidentifiable hum.
    selection.drop(10, axis='index', inplace=True)  # Propeller aircraft.
    selection.drop(11, axis='index', inplace=True)  # Propeller aircraft.
    selection.drop(41, axis='index', inplace=True)  # Crows.
    selection.drop(22, axis='index', inplace=True)  # Bloody seagulls (Yoda would be proud).
    selection.drop(27, axis='index', inplace=True)  # More seagulls.
    selection.drop(19, axis='index', inplace=True)  # Something at the end.
    selection.drop(38, axis='index', inplace=True)  # Propeller aircraft.
    selection.drop(35, axis='index', inplace=True)  # Propeller aircraft.

    selection = selection.loc[selection.groupby(['dte', 'ws bin'])['criterion'].idxmin()]
    selection.to_csv('validation/selection/selection.csv')

    for idx_select in selection.index:
        dte, interval, t_end, _, _, ws_bin, *_ = selection.loc[idx_select]
        dte, interval, ws_bin = int(dte), int(interval), int(ws_bin)
        fname = f'{dte}_{str(ws_bin).zfill(2)}_{interval}'

        t0 = time_calibration.loc[(dte, interval), 'start']

        for sim_rec in ('sim', 'rec'):
            wav_path = f'validation/processed_data/{sim_rec}_wav'
            selection_path = f'validation/selection/{sim_rec}'

            ts, te = t_end - 30., t_end

            ts += t0 if sim_rec == 'rec' else 0.
            te += t0 if sim_rec == 'rec' else 0.

            for mi, mic in enumerate({15: (6, 7, 2, 5), 23: (3, 4, 7, 2)}[dte]):
                wav = WavFile(f'{wav_path}/{dte}_interval{interval}_mic{mic}.wav')

                wav.export(ts, te, f'{selection_path}/{fname}_iec{mi + 1}.wav',
                           fs=48000, write=True)


if __name__ == '__main__':
    # pre_selection()
    segment_selection()
