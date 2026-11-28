import numpy as np
from scipy.signal import butter, sosfilt

# Filter class
class HydrophoneBandpassFilter:

    def __init__(self, low_cutoff, high_cutoff, sample_rate, order=5):
        self.lowcut = low_cutoff
        self.highcut = high_cutoff
        self.fs = sample_rate
        self.order = order

        # check requested band is valid for nyquist frequency
        nyquist_frequency = sample_rate / 2
        if not 0 < low_cutoff < high_cutoff < nyquist_frequency:
            raise ValueError("Invalid filter band. Ensure 0 < lowcut < highcut < Nyquist frequency.")

        # build numerically stable bandpass filter
        self.filter_coefficients = butter(order,
                                          [low_cutoff, high_cutoff],
                                          btype="bandpass",
                                          fs=sample_rate,
                                          output="sos")


    def filter(self, samples):

        # expect one row per hydrophone and one column per time sample
        sample = np.asarray(samples, dtype=float)

        if samples.ndim != 2:
            raise ValueError("samples must have shape (hydrophones, time_samples).")

        # filter each row (along time axis)
        return sosfilt(self.filter_coefficients, samples, axis=1)
    

