"""Selection of audio segments for final validation analysis.
"""

# Copyright 2026 Josephine Pockelé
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
import scipy.signal as spsig
import pandas as pd
import numpy as np
import os


mic_fs = {15: 50000, 23: 25000, }
mics = {15: (6, 7, 2, 5), 23: (3, 4, 7, 2)}
dte_interval = ((15, 0), (15, 1), (23, 0), (23, 1), (23, 2))
time_calibration = pd.read_csv('validation/processed_data/time_calibration.csv', index_col=[0, 1])


def segment_selection():
    """
    Selection and filtering of 30s segments.
    """

    # Create a folder to store the selected segments and associated data.
    if not os.path.isdir('validation/selection'):
        os.mkdir('validation/selection')

    # Start a dataframe to store segment selection information.
    selection = pd.DataFrame(columns=['dte', 'interval', 't_end', 'std', 'ws', 'ws bin'])
    ti = 0

    # Loop over the simulation intervals.
    for dte, interval in dte_interval:
        # Read the interval SCADA and metmast data from the respective csv.
        interval_data = pd.read_csv(f'validation/processed_data/interval_data/{dte}_interval{interval}.csv',
                                    index_col=0)

        # Calculate the timestep of the interval data.
        dt = interval_data.index[1] - interval_data.index[0]

        # Set the wind speed standard deviation threshold for selection.
        if dte == 15:
            threshold = 1.0
        elif dte == 23:
            threshold = 0.4
        else:
            break

        # Extract the wind speed at thub height, from the sonic anemometer
        ws = interval_data.loc[:, ['ws_sonic_345', ]]

        # Calculate the rolling standard deviation over the 30 seconds interval
        ws.loc[:, '30s rolling std'] = ws.loc[:, 'ws_sonic_345'].rolling(int(30. / dt)).std()
        # Calculate the rolling mean over the 30 seconds interval.
        ws.loc[:, '30s rolling mean'] = ws.loc[:, 'ws_sonic_345'].rolling(int(30. / dt)).mean()
        # Determine the mean wind speed bin, with 1 m/s width, centred on integer speeds.
        ws.loc[:, '30s rolling mean bin'] = np.round(ws.loc[:, '30s rolling mean'])
        # Determine local minima (with 10s spacing) of the rolling standard deviation.
        ws.loc[:, 'min of 30s rolling std'] = ws['30s rolling std'].iloc[
            spsig.argrelmin(ws.loc[:, '30s rolling std'].to_numpy(), order=int(10./dt))]

        # Obtain the timestamps of the local minimum std below the threshold.
        t_select = ws.index[ws['min of 30s rolling std'] <= threshold]
        # Put the necessary data of these timestamps in the selection DataFrame.
        for t in t_select:
            selection.loc[ti] = [dte, interval, t, ws.loc[t, '30s rolling std'],
                                 ws.loc[t, '30s rolling mean'], ws.loc[t, '30s rolling mean bin']]
            ti += 1

        # Plot the rolling std and mean ws bin.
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
    # Store this preliminary selection to a csv file.
    selection.to_csv('validation/selection/pre_selection.csv')

    # For each selected datapoint, calculate the difference between the binned and actual mean ws.
    selection.loc[:, 'delta ws'] = np.abs(selection['ws bin'] - selection['ws'])
    # Initialise the measure for noise clipping.
    selection.loc[:, 'clip severity'] = 0.

    # Create folders to put the selected sound files.
    if not os.path.isdir('validation/selection/sim'):
        os.mkdir('validation/selection/sim')

    if not os.path.isdir('validation/selection/rec'):
        os.mkdir('validation/selection/rec')

    # ==================================================================================================================
    # Determination of the clipping severity of the preliminary selection.
    # ==================================================================================================================

    # Loop over the preliminary selection.
    for idx_select in selection.index:
        # Determine the corresponding file name of the interval files.
        [dte, interval, t_end, _, _, ws_bin, _, _] = selection.loc[idx_select]
        dte, interval, ws_bin = int(dte), int(interval), int(ws_bin)
        fname = f'{dte}_{str(ws_bin).zfill(2)}_{interval}'

        wav_path = f'validation/processed_data/rec_wav'
        selection_path = f'validation/selection/rec'

        # Obtain the calibration time delta for the measurements.
        t0 = time_calibration.loc[(dte, interval), 'start']

        # Loop over the microphone.
        for mi, mic in enumerate(mics[dte]):
            # Get the correct wav file.
            wav = WavFile(f'{wav_path}/{dte}_interval{interval}_mic{mic}.wav')
            wav = wav.resample(48000)
            # Obtain the part of the wav file that is pre-selected.
            wav = wav.export(t0 + t_end - 30., t0 + t_end, f'{selection_path}/{fname}_iec{mi + 1}.wav',
                             write=False
                             )

            wav_clips = (-1.0 > wav.wav_left) | (wav.wav_left > 1.0)
            severity = np.trapezoid(np.abs(wav.wav_left[wav_clips]) - 1., wav.t[wav_clips])

            print(idx_select, mi+1, severity)

            selection.loc[idx_select, 'clip severity'] += severity

    # Calculate the final selection criterion for each segment.
    selection.loc[:, 'criterion'] = selection['clip severity'] + selection['delta ws']
    selection.to_csv('validation/selection/pre_selection.csv')

    # ==================================================================================================================
    # Final selection of the 30s segments for the validation.
    # ==================================================================================================================

    # Drop some segments with audible disturbances,
    selection.drop(9, axis='index', inplace=True)  # Unidentifiable hum (probably the aircraft).
    selection.drop(10, axis='index', inplace=True)  # Propeller aircraft.
    selection.drop(11, axis='index', inplace=True)  # Propeller aircraft.
    selection.drop(19, axis='index', inplace=True)  # Something at the end.
    selection.drop(22, axis='index', inplace=True)  # Seagulls.
    selection.drop(27, axis='index', inplace=True)  # More seagulls.
    selection.drop(35, axis='index', inplace=True)  # Propeller aircraft.
    selection.drop(38, axis='index', inplace=True)  # Propeller aircraft.
    selection.drop(41, axis='index', inplace=True)  # Crows.

    # Choose the indices where the selection criterion is minimum for each date and ws bin.
    selection = selection.loc[selection.groupby(['dte', 'ws bin'])['criterion'].idxmin()]
    # Store this selection.
    selection.to_csv('validation/selection/selection.csv')

    # ==================================================================================================================
    # Storing the selected segments
    # ==================================================================================================================
    for idx_select in selection.index:
        # Determine the interval wav file name.
        dte, interval, t_end, _, _, ws_bin, *_ = selection.loc[idx_select]
        dte, interval, ws_bin = int(dte), int(interval), int(ws_bin)
        fname = f'{dte}_{str(ws_bin).zfill(2)}_{interval}'

        # Set the calibration time.
        t0 = time_calibration.loc[(dte, interval), 'start']

        for sim_rec in ('sim', 'rec'):
            wav_path = f'validation/processed_data/{sim_rec}_wav'
            selection_path = f'validation/selection/{sim_rec}'

            # Set the start and end time of the selected segments.
            ts, te = t_end - 30., t_end
            ts += t0 if sim_rec == 'rec' else 0.
            te += t0 if sim_rec == 'rec' else 0.

            # Export this segment for each microphone.
            for mi, mic in enumerate(mics[dte]):
                wav = WavFile(f'{wav_path}/{dte}_interval{interval}_mic{mic}.wav')
                wav = wav.resample(48000)
                wav.export(ts, te, f'{selection_path}/{fname}_iec{mi + 1}.wav',
                           write=True
                           )


def bgn_selection():
    """
    Selection of 30s segments from the BGN intervals.
    """

    # Create necessary output folders.
    if not os.path.isdir('validation/selection/bgn'):
        os.mkdir('validation/selection/bgn')
    if not os.path.isdir('validation/selection/sim_bgn'):
        os.mkdir('validation/selection/sim_bgn')

    # Match BGN intervals with simulation intervals.
    bgn_interval = {'15_interval0': '15_interval00',
                    '15_interval1': '15_interval01',
                    '23_interval0': '23_interval00',
                    '23_interval1': '23_interval01',
                    '23_interval2': '23_interval12',
                    }

    # Selected timestamps of the BGN intervals. These are judgement calls of the most steady, undisturbed BGN segments.
    bgn_select = {'15_interval00': (330, 360),  # 5:30-6:00
                  '15_interval01': (450, 480),  # 7:30-8:00
                  '23_interval00': (165, 195),  # 2:45-3:15
                  '23_interval01': (420, 450),  # 7:00-7:30
                  '23_interval12': (420, 450),  # 7:00-7:30
                  }

    # Loop through the simulated WTN samples.
    for fname in os.listdir('validation/selection/sim'):
        if fname.endswith('.wav'):
            dte = int(fname[:2])
            interval = int(fname[6:7])
            pos = int(fname[-5:-4])
            print(fname, dte, interval, pos)

            interval_name = f'{dte}_interval{interval}'
            bgn = bgn_interval[interval_name]

            mic = mics[dte][pos - 1]

            # Obtain the right sample and cut out the selected segments. Write this sample to a new wav file.
            bgn_wav = WavFile(f'validation/processed_data/bgn_wav/{bgn}_mic{mic}.wav')
            bgn_wav = bgn_wav.export(bgn_select[bgn][0], bgn_select[bgn][1],
                                     f'validation/selection/bgn/{interval_name}_iec{pos}.wav'
                                     )
            bgn_wav = bgn_wav.resample(48000)
            bgn_wav.write()

            # Obtain the simulation wav file.
            sim_wav = WavFile(f'validation/selection/sim/{fname}')
            if sim_wav.size < bgn_wav.size:
                bgn_wav = bgn_wav.export(sim_wav.time[0], sim_wav.time[-1])

            # Add the BGN to the WTN sample and write that to a file.
            sim_bgn_path = f'validation/selection/sim_bgn/{fname}'
            sim_bgn_wav = sim_wav + bgn_wav
            sim_bgn_wav.write(filename=sim_bgn_path)


if __name__ == '__main__':
    segment_selection()
    bgn_selection()
