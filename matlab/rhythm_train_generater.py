import numpy as np
import scipy
from scipy.signal import butter, freqz
from scipy import signal
import scipy.io


# this script generates a matrix of N test sequences containing V channels of features with T time steps
dt = 1.0  # time step in milliseconds
T = 30 * np.floor(1000 / dt).astype(int)  # number of steps, default 60 seconds
V = 2  # number of channels, 2 channels could be seen as a drum and a cymbal e.g.
N = 100  # number of randomly generated train / test samples
embed_metadata = True

BPM = [66, 168]  # range of frequencies in beats per minute
interval = np.floor(60.0 / np.array(BPM) * 1000 / dt).astype(int)  # interval between beats in time steps
multiples = [1, 2, 3]  # two for binary, three for ternary; both channels will have different structure
frac_non_rythmic = 0.25  # fraction of the signals that are non-rhythmic

t0 = np.floor(2000 / dt).astype(int)  # first beat location in time
startBeating = [np.floor(0.5 * t0), t0]  # in this time range the beating starts
Beating = [t0 + np.floor(0.05 * T), np.floor(0.95 * T)]  # in this time range within T a time for ending of beating is randomly choosen

# encoding metadata at a higher cognitive level by band pass filtering reflecting embodiment
# using low pass filters
dt_resample = 40.0  # resample to this timestep in msec to allow easier filtering
dt_max_rhythm = 2.0 * 1000.0  # longest time interval in msec that is perceived as rhythm
f_max = BPM[1] / 60.0 / 2.0  # half of highest frequency still considered as a beat
f_min = 1000.0 / dt_max_rhythm  # lowest frequency in Hz that a beat can still follow
f_sample = 1000.0 / dt
f_resample = 1000.0 / dt_resample

# now create filter; we opt for Butterworth because of lowest phase
# nonlinearity
b, a = butter(1, [f_min/(f_resample / 2), f_max/(f_resample / 2)], 'bandpass')  # using a very low order to reflect biology
freqz(b, a)

# basic response pattern, rather than a single peak, to make error
# definition easier; can be seen as the envelope of the sound of a dum hit
sigma = 200 / dt
t_basis = np.arange(1, np.floor(1000 / dt).astype(int) + 1)
basis = np.reshape(t_basis * np.exp(-np.square(t_basis) / np.square(sigma)), [1, 1, len(t_basis)])


# now start generating the data
if embed_metadata:
    series = np.zeros((N, np.ceil(V + 2).astype(int), T))
else:
    series = np.zeros((N, V, T))
metadata = np.zeros((N, V + 1))

# generate examples
for ex in range(N):
    # randomly generate a beat
    beat = interval[0] + np.random.rand() * (interval[1] - interval[0])

    # randomly generate a multiple for each channel
    multiple = []
    ind = np.random.randint(len(multiples), size=V)
    for i in range(len(ind)):
        multiple.append(multiples[ind[i]])
        # multiples[np.random.randint(len(multiples), size=V)]

    total_interval = np.floor(beat * multiple).astype(int)
    t_start = startBeating[0] + np.random.randint(startBeating[1] - startBeating[0])
    t_end_fundamental = 0

    for channel in range(V):
        t_end = Beating[0] + np.random.randint(Beating[1] - Beating[0])

        if np.random.rand() > frac_non_rythmic:
            hit_locations = np.arange(t_start, t_end + 1, total_interval[channel])
            t_end_fundamental = max(t_end_fundamental, t_end)
        else:
            noh = np.floor((t_end - t_start) / total_interval[channel]).astype(int)
            hit_locations = (t_start + np.floor(
                (np.arange(noh) + np.random.rand(noh) / 2) * total_interval[channel])).astype(int)
            multiple[channel] = 0  # indicating no rhythm

        for hit in hit_locations:
            if hit + len(basis) - 1 < T:
                series[ex, channel, hit:hit + len(basis)] += basis

    if embed_metadata:
        fundamental = np.zeros(T)
        hit_locations = np.arange(t_start, t_end_fundamental, floor(beat))
        for hit in hit_locations:
            if hit + len(basis) - 1 < T:
                fundamental[hit:hit + len(basis) - 1] += np.squeeze(basis)
        downsampled = np.zeros((V, int(np.ceil(T * f_resample / f_sample))))

        # construct a dual pole filter (oscillator) at the fundamental frequency
        f0 = 1000.0 / beat
        r0 = 0.95
        x0 = r0 * np.cos(2 * np.pi / f_resample * f0)
        a0 = [1, -2 * x0, r0 ** 2]
        b0 = [1, 0, -1]
        r1 = 1 - ((1 - 0.95) / multiple)
        x1 = r1 * np.cos(2 * np.pi / f_resample * f0 / multiple)
        a1 = np.vstack(([1, -2 * x1[0], r1[0] ** 2], [1, -2 * x1[1], r1[1] ** 2]))
        b1 = [1, 0, -0.98]
        if multiple[0] == multiple[1]:
            f_comb = f0 / multiple[0]
        else:
            f_comb = f0 / (multiple[1] * multiple[0])
        x3 = np.max(r1) * np.cos(2 * np.pi / f_resample * f_comb)
        a3 = [1, -2 * x3, np.max(r1) ** 2]
        b3 = [1, 0, -0.98]

        ds = signal.resample(fundamental, int(f_resample / f_sample * T))
        tmp0 = signal.lfilter(b, a, ds)
        tmp = signal.lfilter(b0, a0, tmp0)
        series[ex, V + 1, :] = signal.resample(tmp, int(f_sample / f_resample * T))

        for channel in range(V):
            downsampled[channel, :] = signal.resample(series[ex, channel, :], int(f_resample / f_sample * T))
            tmp0 = signal.lfilter(b1[channel, :], a1[channel, :], downsampled[channel, :])
            tmp = signal.lfilter(b, a, tmp0)
            if multiple[channel] > 0:
                series[ex, V + 1 + channel, :] = signal.resample(tmp, int(f_sample / f_resample * T))

        allchannels = np.abs(np.prod(downsampled, axis=0)) ** (1 / V)
        tmp0 = signal.lfilter(b3, a3, allchannels)
        tmp = signal.lfilter(b, a, tmp0)
        if min(multiple) > 0:
            series[ex, 2 * V + 2, :] = signal.resample(tmp, int(f_sample / f_resample * T))
    metadata[ex, 0] = beat
    metadata[ex, 1:] = multiple



# load the data
data = scipy.io.loadmat('rhythm_train2_1000.mat')
series = data['series']
metadata = scipy.io.loadmat('rhythm_metadata2_1000.mat')

# plot a few tests
ex1 = 21
ex1_series = series[ex1, :, :]
import matplotlib.pyplot as plt
plt.plot(ex1_series.T)
plt.legend()

# store the matrix
scipy.io.savemat('rhythm_train2_1000.mat', {'series': series})
scipy.io.savemat('rhythm_metadata2_1000.mat', metadata)



