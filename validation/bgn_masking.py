from noisetools.wavfile import WavFile
import pandas as pd
import numpy as np


mic_fs = {15: 50000, 23: 25000, }


def bgn_to_wav():
    with open('validation/processed_data/bgn_intervals.dat') as f:
        lines = f.readlines()

    interval_data = {}
    for line in lines:
        interval, tim_files = line.split(':')
        tim_files = tim_files.split(',')[:-1]

        if not tim_files:
            continue

        dte = int(interval[:2])
        fs = mic_fs[dte]

        mic_df = []

        for file in tim_files:
            dat = np.fromfile(f'validation/NTK_{dte}Oct2015/Mic_data_calib/{file}', dtype=np.float32).reshape((-1, 8))
            mic_df.append(dat)

        mic_df = pd.DataFrame(np.concatenate(mic_df), columns=range(1, 9))

        for mic in range(1, 9):
            wavfile = WavFile(f'validation/processed_data/bgn_wav/{interval}_mic{mic}.wav',
                              wav=mic_df.loc[:, mic].to_numpy().flatten(),
                              fs=fs)

            wavfile.write()


def interval_select():
    # Only look at upstream and downstream microphones.
    mics = {15: (2, 6), 23: (3, 7)}
    # Selection of a few representative segments.
    t_select = {'15_interval0': [(180, 210), (700, 730)],  # 3:00-3:30 and 11:40-12:10
                '15_interval1': [(150, 180), (430, 460)],  # 2:30-3:00 and 07:10-07:40
                '23_interval0': [(100, 130), (490, 520)],  # 1:40-2:10 and 08:10-08:40
                '23_interval1': [(170, 200), (300, 330)],  # 2:50-3:20 and 05:00-05:30
                '23_interval2': [(250, 280), (420, 450)]   # 4:10-4:40 and 07:00-07:30
                }

    time_calibration = pd.read_csv('validation/processed_data/time_calibration.csv', index_col=[0, 1])

    bgn_interval = {'15_interval0': '15_interval00',
                    '15_interval1': '15_interval01',
                    '23_interval0': '23_interval00',
                    '23_interval1': '23_interval01',
                    '23_interval2': '23_interval12',
                    }
    bgn_select = {'15_interval00': (330, 360),  # 5:30-6:00
                  '15_interval01': (450, 480),  # 7:30-8:00
                  '23_interval00': (165, 195),  # 2:45-3:15
                  '23_interval01': (420, 450),  # 7:00-7:30
                  '23_interval12': (420, 450),  # 7:00-7:30
                  }

    for dte, interval in ((15, 0), (15, 1), (23, 0), (23, 1), (23, 2)):
        t0, t1 = time_calibration.loc[(dte, interval), :]
        interval_name = f'{dte}_interval{interval}'
        bgn = bgn_interval[interval_name]

        for mic in mics[dte]:
            rec_wav = WavFile(f'validation/processed_data/rec_wav/{interval_name}_mic{mic}.wav')
            bgn_wav = WavFile(f'validation/processed_data/bgn_wav/{bgn}_mic{mic}.wav')



if __name__ == '__main__':
    interval_select()
