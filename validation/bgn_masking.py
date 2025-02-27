import os

from noisetools.wavfile import WavFile
from noisetools.pysqat import PySQAT
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


mic_fs = {15: 50000, 23: 25000, }
dte_interval = ((15, 0), (15, 1), (23, 0), (23, 1), (23, 2))


def bgn_to_wav():
    with open('validation/processed_data/bgn_intervals.dat') as f:
        lines = f.readlines()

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

    time_calibration = pd.read_csv('validation/processed_data/time_calibration.csv', index_col=[0, 1])
    # Match BGN intervals with simulation intervals.
    bgn_interval = {'15_interval0': '15_interval00',
                    '15_interval1': '15_interval01',
                    '23_interval0': '23_interval00',
                    '23_interval1': '23_interval01',
                    '23_interval2': '23_interval12',
                    }

    # Selection of a few representative segments.
    t_select = {'15_interval0': [(180, 210), (700, 730)],  # 3:00-3:30 and 11:40-12:10
                '15_interval1': [(150, 180), (430, 460)],  # 2:30-3:00 and 07:10-07:40
                '23_interval0': [(100, 130), (490, 520)],  # 1:40-2:10 and 08:10-08:40
                '23_interval1': [(170, 200), (300, 330)],  # 2:50-3:20 and 05:00-05:30
                '23_interval2': [(250, 280), (420, 450)]   # 4:10-4:40 and 07:00-07:30
                }
    bgn_select = {'15_interval00': (330, 360),  # 5:30-6:00
                  '15_interval01': (450, 480),  # 7:30-8:00
                  '23_interval00': (165, 195),  # 2:45-3:15
                  '23_interval01': (420, 450),  # 7:00-7:30
                  '23_interval12': (420, 450),  # 7:00-7:30
                  }

    for dte, interval in dte_interval:
        t0, _ = time_calibration.loc[(dte, interval), :]
        interval_name = f'{dte}_interval{interval}'
        bgn = bgn_interval[interval_name]

        for mic in mics[dte]:
            print(mic)
            rec_wav = WavFile(f'validation/processed_data/rec_wav/{interval_name}_mic{mic}.wav')
            sim_wav = WavFile(f'validation/processed_data/sim_wav/{interval_name}_mic{mic}.wav')
            bgn_wav = WavFile(f'validation/processed_data/bgn_wav/{bgn}_mic{mic}.wav')

            bgn_wav = bgn_wav.export(bgn_select[bgn][0], bgn_select[bgn][1],
                                     f'validation/bgn_masking/bgn_wav/{bgn}_mic{mic}.wav')
            bgn_wav.write()

            rec_wav.resample(48000)
            sim_wav.resample(48000)
            bgn_wav.resample(48000)

            for ti, (t0_sel, t1_sel) in enumerate(t_select[interval_name]):
                rec_wav_path = f'validation/bgn_masking/rec_wav/{interval_name}_mic{mic}_s{ti}.wav'
                rec_wav.export(t0_sel + t0, t1_sel + t0, rec_wav_path, write=True)

                sim_wav_path = f'validation/bgn_masking/sim_wav/{interval_name}_mic{mic}_s{ti}.wav'
                sim_wav.export(t0_sel, t1_sel, sim_wav_path, write=True)

                sim_bgn_wav_path = f'validation/bgn_masking/sim_bgn_wav/{interval_name}_mic{mic}_s{ti}.wav'
                sim_bgn_wav = sim_wav.export(t0_sel, t1_sel, sim_bgn_wav_path) + bgn_wav
                sim_bgn_wav.write()


def run_sqat() -> None:
    pysqat = PySQAT()

    for src in ('rec', 'sim', 'sim_bgn'):
        base_path = os.path.abspath(f'validation/bgn_masking/{src}_wav')
        sqat_path = base_path.replace('wav', 'sqat')

        if not os.path.isdir(sqat_path):
            os.mkdir(sqat_path)

        for fname in os.listdir(base_path):
            if fname.endswith('.wav'):
                print(src, fname)
                l_res = pysqat.loudness_iso532_1(os.path.join(base_path, fname))
                loudness_df, specific_loudness_df = pysqat.extract_instantaneous_loudness(l_res)

                loudness_df.index = loudness_df.index.round(3)
                specific_loudness_df.index = specific_loudness_df.index.round(3)

                loudness_df.to_csv(os.path.join(sqat_path, fname.replace('.wav', '_loudness.csv')))
                specific_loudness_df.to_csv(os.path.join(sqat_path, fname.replace('.wav', '_specific_loudness.csv')))

    pysqat.stop_sqat()


if __name__ == '__main__':
    # bgn_to_wav
    interval_select()
    # run_sqat()

    # base_path = os.path.abspath('validation/bgn_masking/')
    # rec_path = os.path.join(base_path, 'rec_sqat')
    # sim_path = os.path.join(base_path, 'sim_sqat')
    # sim_bgn_path = os.path.join(base_path, 'sim_bgn_sqat')
    #
    # for fname in os.listdir(rec_path):
    #     if 'specific' not in fname:
    #         rec_sqat = pd.read_csv(os.path.join(rec_path, fname), index_col=0)
    #         sim_sqat = pd.read_csv(os.path.join(sim_path, fname), index_col=0)
    #         sim_bgn_sqat = pd.read_csv(os.path.join(sim_bgn_path, fname), index_col=0)
    #
    #         plt.figure(fname)
    #         plt.plot(sim_sqat.loc[:, 'N'], alpha=0.5, label='sim')
    #         plt.plot(rec_sqat.loc[:, 'N'], alpha=0.5, label='rec')
    #         plt.plot(sim_bgn_sqat.loc[:, 'N'], alpha=0.5, label='sim_bgn')
    #
    #         plt.legend()
    #         plt.grid()
    #         plt.ylim(5, 30)
    # plt.show()
