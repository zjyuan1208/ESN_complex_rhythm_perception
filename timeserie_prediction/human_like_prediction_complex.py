#!/usr/bin/python
# -*- coding:utf-8 -*-
import os
import sys
from scipy.signal import find_peaks

curPath = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(curPath)[0]
sys.path.append(rootPath)

# Imports
import torch
# from TimeSeriesDataset import TimeSeriesDataset
# from EuESN_maml import EuESN_maml
from echotorch.datasets.TimeSeriesDataset import TimeSeriesDataset
import echotorch.nn.reservoir as etrs
import echotorch.utils
from torch.autograd import Variable
from torch.utils.data.dataloader import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import os
import time
import torch.nn.functional as F
import json
import random
from scipy.signal import butter, lfilter, hilbert
import seaborn as sns

import warnings
warnings.filterwarnings('ignore')
warnings.filterwarnings("ignore", category=UserWarning)

# os.environ["CUDA_VISIBLE_DEVICES"] = "1"

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")


# eval state
eval_state = True
mask_state = False
if eval_state is True:
    train_weight_state = False
else:
    train_weight_state = True


num_layer = 1

# shift = 160
shift = 200

# Length of training samples
train_sample_length = 24000
# train_sample_length = 640


# Length of test samples
test_sample_length = 29800
# test_sample_length = 640

# How many training/test samples
n_train_samples = 1000
# n_train_samples = 20
n_test_samples = 1

# Batch size (how many sample processed at the same time?)
batch_size = 40
# batch_size = 12

# Reservoir hyper-parameters
spectral_radius = 0.6
leaky_rate = [0.03, 0.3]
input_dim = 1
output_dim = 1
reservoir_size = 4800
connectivity = 1.0
ridge_param = 0.0000001

# Predicted/target plot length
plot_length = 30000
# plot_length = 4966
# plot_length = 15000

# # Use CUDA?
# use_cuda = False
# use_cuda = torch.cuda.is_available() if use_cuda else False

# pt_file = f'./euler_esn_{leaky_rate[0]}_woadapt_wotranspose_{n_train_samples}samples_noise_mse.pt'
# best
# pt_file = f'/home/zhyuan/Desktop/ESN/checkpoint/euler_human_like_esn_{leaky_rate[0]}_{n_train_samples}samples_2.pt'
pt_file = f'/home/zhyuan/Desktop/ESN/checkpoint/euler_human_like_esn_{leaky_rate[0]}_{n_train_samples}samples_4.pt'
# pt_file = f'/home/zhyuan/Desktop/ESN/checkpoint/euler_human_like_esn_{leaky_rate[0]}_{n_train_samples}samples_4_lstm.pt'
# pt_file = f'/home/zhyuan/Desktop/ESN/checkpoint/euler_human_like_esn_{leaky_rate[0]}_{n_train_samples}samples_4_0-1600.pt'
# 20Hz_matrix
# pt_file = f'/home/zhyuan/Desktop/ESN/checkpoint/euler_human_like_esn_{leaky_rate[0]}_{n_train_samples}samples_20Hz.pt'

# Manual seed initialisation
np.random.seed(1)
torch.manual_seed(1)

def resample(signal, new_length):
    original_length = signal.shape[1]
    scale_factor = new_length / original_length
    # Reshape the signal to (batch_size * n_feature, time_step)
    reshaped_signal = signal.permute(0, 2, 1).reshape(-1, original_length)
    # Resample the signal using linear interpolation
    resampled_signal = F.interpolate(reshaped_signal.unsqueeze(1), scale_factor=scale_factor, mode='linear')
    resampled_signal = resampled_signal.squeeze(1).reshape(signal.shape[0], signal.shape[2], new_length)
    resampled_signal = resampled_signal.permute(0, 2, 1)
    return resampled_signal


def threshold(tensor, threshold_value):
    tensor[tensor > threshold_value] = tensor.max()
    tensor[tensor <= threshold_value] = 0
    return tensor

def generate_rhythm(time_length, start_time, rhythm_pattern, time_interval):
    # Initialize the output tensor with zeros for both dimensions
    output = torch.zeros((time_length, 1), dtype=torch.float)

    # Prepare the rhythm pattern as a tensor
    pattern_length = len(rhythm_pattern)
    rhythm_pattern_tensor = torch.tensor([int(i) for i in rhythm_pattern])

    # Fill the first dimension based on rhythm pattern and rules
    num_peaks = 0
    for i in range(start_time, time_length, time_interval):
        if rhythm_pattern_tensor[num_peaks % pattern_length] == 1:
            output[i, 0] = 80
        elif rhythm_pattern_tensor[num_peaks % pattern_length] == 0:
            output[i, 0] = -80
        num_peaks += 1

    # # Fill the second dimension with regular peaks
    # for i in range(start_time, time_length, time_interval):
    #     output[i, 1] = 80

    return output


# def widen_pulse(tensor, pulse_value=80, widen_steps=20):
#     batch_size, seq_len, n_features = tensor.size()
#     widened_tensor = torch.zeros_like(tensor)
#
#     # A complete cycle of sine wave over 2*widen_steps
#     x_values = torch.linspace(0, 2 * torch.pi, 2 * widen_steps + 1)
#     sine_wave = torch.sin(0.5 * x_values) * pulse_value
#
#     for batch in range(batch_size):
#         for feature in range(n_features):
#             for time_step in range(seq_len):
#                 if tensor[batch, time_step, feature] == pulse_value:
#                     start_widen = max(0, time_step - widen_steps)
#                     end_widen = min(seq_len, time_step + widen_steps + 1)
#                     # Calculate correct starting index for the sine wave segment
#                     sine_start = max(0, widen_steps - time_step)
#                     sine_end = sine_start + (end_widen - start_widen)
#                     widened_tensor[batch, start_widen:end_widen, feature] = sine_wave[sine_start:sine_end]
#                 # if tensor[batch, time_step, feature] == -pulse_value:
#                 #     start_widen = max(0, time_step - widen_steps)
#                 #     end_widen = min(seq_len, time_step + widen_steps + 1)
#                 #     # Calculate correct starting index for the sine wave segment
#                 #     sine_start = max(0, widen_steps - time_step)
#                 #     sine_end = sine_start + (end_widen - start_widen)
#                 #     widened_tensor[batch, start_widen:end_widen, feature] = -sine_wave[sine_start:sine_end]
#
#     return widened_tensor

def widen_pulse(tensor, pulse_value=80, widen_steps=30):
    batch_size, seq_len, n_features = tensor.size()
    widened_tensor = torch.zeros_like(tensor)

    for batch in range(batch_size):
        for feature in range(n_features):
            for time_step in range(seq_len):
                if tensor[batch, time_step, feature] == pulse_value:
                    start_widen = max(0, time_step - widen_steps)
                    end_widen = min(seq_len, time_step + widen_steps + 1)
                    # widened_tensor[batch, start_widen:end_widen, feature] = pulse_value
                    x = torch.linspace(0, 2 * torch.pi, end_widen-start_widen)
                    widened_tensor[batch, start_widen:end_widen, feature] = 85 * torch.sin(0.5 * x)

    return widened_tensor


def widen_pulse_neg(tensor, pulse_value=80, widen_steps=20):
    batch_size, seq_len, n_features = tensor.size()
    widened_tensor = torch.zeros_like(tensor)

    # A complete cycle of sine wave over 2*widen_steps
    x_values = torch.linspace(0, 2 * torch.pi, 2 * widen_steps + 1)
    sine_wave = torch.sin(0.5 * x_values) * pulse_value

    for batch in range(batch_size):
        for feature in range(n_features):
            for time_step in range(seq_len):
                if tensor[batch, time_step, feature] == pulse_value:
                    start_widen = max(0, time_step - widen_steps)
                    end_widen = min(seq_len, time_step + widen_steps + 1)
                    # Calculate correct starting index for the sine wave segment
                    sine_start = max(0, widen_steps - time_step)
                    sine_end = sine_start + (end_widen - start_widen)
                    widened_tensor[batch, start_widen:end_widen, feature] = sine_wave[sine_start:sine_end]
                    # widened_tensor[batch, start_widen:end_widen, feature] = pulse_value / 2
                # if tensor[batch, time_step, feature] == -pulse_value:
                #     start_widen = max(0, time_step - widen_steps)
                #     end_widen = min(seq_len, time_step + widen_steps + 1)
                #     # Calculate correct starting index for the sine wave segment
                #     sine_start = max(0, widen_steps - time_step)
                #     sine_end = sine_start + (end_widen - start_widen)
                #     widened_tensor[batch, start_widen:end_widen, feature] = -sine_wave[sine_start:sine_end]
                #     # widened_tensor[batch, start_widen:end_widen, feature] = sine_wave[sine_start:sine_end] - pulse_value / 2
                #     # widened_tensor[batch, start_widen:end_widen, feature] = - pulse_value

    return widened_tensor

esn = etrs.EuESN_human_like(input_dim=input_dim, n_reservoir1=reservoir_size, n_Reservoir_long_term=reservoir_size, n_out=output_dim, connectivity=connectivity, spectral_radius=spectral_radius,
                 leaky_rate1=leaky_rate[0], leaky_rate2=leaky_rate[0], downsample_factor=40, prediction_horizon=int(shift/40), eval_state=True)

esn.to(device)
# end if

if __name__ == '__main__':
    # extractor = parallelTestModule.ParallelExtractor()
    # extractor.runInParallel(numProcesses=2, numThreads=4)

    if eval_state is False:
        print('start')
        T1 = time.time()
        train_dataset = TimeSeriesDataset(train_sample_length, n_train_samples, shift_time=shift, input_dim=input_dim, output_dim=output_dim, extra_dim=None, eval=False)
        trainloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)

        # For each batch
        for data in trainloader:
            # Inputs and outputs
            inputs, targets = data

            # Transform data to Variables
            inputs, targets = Variable(inputs), Variable(targets)

            inputs = resample(inputs, int(inputs.size(1) / 6))
            targets = resample(targets, int(targets.size(1) / 6))

            inputs, targets = inputs.to(device), targets.to(device)

            esn(inputs, targets, eval_state=eval_state)
        # end for

        pt_path = pt_file
        # pt_path = f'/home/zhyuan/Desktop/ESN/checkpoint/adapt_c_checkpoint_with_new_data/random_esn_{leaky_rate[0]}.pt'
        torch.save(esn, pt_path)
        print('training end')

    else:
        T1 = time.time()

        # test_dataset = TimeSeriesDataset(test_sample_length, n_test_samples, shift_time=shift, input_dim=input_dim,
        #                                  output_dim=output_dim, extra_dim=None, eval=True)
        # testloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        #
        # dataiter = iter(testloader)
        # test_u, test_y = dataiter.__next__()
        # test_u, test_y = Variable(test_u), Variable(test_y)
        #
        # test_u = resample(test_u, int(test_u.size(1) / 6))
        # test_y = resample(test_y, int(test_y.size(1) / 6))

        time_length = 12000
        start_time = 100

        # rhythm_pattern_lst = ['101001', '10101001', '101000', '10010', '1001001010', '10110010', '101010100100']
        # rhythm_pattern_lst = ['100']
        rhythm_pattern_lst = ['10', '100', '1000']
        # time_interval_lst = [int(1000 / 2 / 6), int(600 / 2 / 6), int(428.6 / 2 / 6)]
        # time_interval_lst = [int(428.6 / 2 / 6)]
        time_interval_lst = [int(200 / 4)]
        for rhythm_pattern in rhythm_pattern_lst:
            for time_interval in time_interval_lst:
                print(time_interval)
                test_u = generate_rhythm(time_length=time_length, start_time=start_time, rhythm_pattern=rhythm_pattern,
                                         time_interval=time_interval)
                test_y = generate_rhythm(time_length=time_length, start_time=start_time - 33, rhythm_pattern=rhythm_pattern,
                                         time_interval=time_interval)
                new_pattern = '1' + '0' * (len(rhythm_pattern) - 1)
                # new_pattern = '10'
                test_y_tactus = generate_rhythm(time_length=time_length, start_time=start_time - 33, rhythm_pattern=new_pattern,
                                         time_interval=time_interval)

                test_u = widen_pulse(test_u.unsqueeze(0), widen_steps=30)
                test_y = widen_pulse(test_y.unsqueeze(0), widen_steps=30)
                test_y_tactus = widen_pulse_neg(test_y_tactus.unsqueeze(0), widen_steps=30)

                # larger_tensor = torch.zeros_like(test_u[:, 0:3000, :])
                larger_tensor = torch.zeros_like(test_u[:, 0:500, :])
                test_u = torch.cat((test_u, larger_tensor), dim=1)
                test_y = torch.cat((test_y, larger_tensor), dim=1)
                test_y_tactus = torch.cat((test_y_tactus, larger_tensor), dim=1)

                test_u, test_y, test_y_tactus = test_u.to(device), test_y.to(device), test_y_tactus.to(device)

                peaks, _ = find_peaks(test_y_tactus.squeeze(0).squeeze(-1).detach().cpu().numpy())
                # print(peaks.type())
                # Define the threshold value
                threshold = 4000

                # Filter peaks that are greater than the threshold
                filtered_peaks = peaks[peaks > threshold]

                # Find the peak closest to the threshold
                if filtered_peaks.size > 0:
                    closest_peak = filtered_peaks[np.argmin(np.abs(filtered_peaks - threshold))]

                save_path = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/final_patterns_results'
                torch.save(closest_peak, f'{save_path}/tactus_start_pos({rhythm_pattern})_{time_interval}.pt')
                a = torch.load(f'{save_path}/tactus_start_pos({rhythm_pattern})_{time_interval}.pt')
                print(a)

                # exit()

                new_m = torch.load(pt_file, map_location=device)
                new_m = new_m.to(device)
                new_m.train_weight = train_weight_state
                # y_predicted, hidden_state, eps_c, norm_feature0, norm_feature1, target_fb, target_changed = new_m(complicated_test_u, complicated_test_y, eval_state=eval_state)
                # y_predicted, hidden_state, eps_c, norm_feature0, norm_feature1, target_fb, target_changed = new_m(test_u, test_y, eval_state=eval_state)
                y_tatum_out, y_out_tactus_out, y_complex_pred_out, y_long_term_out, motor_state = new_m(test_u, test_y, test_y_tactus, rhythm_pattern, eval_state=eval_state)

                # test_y = resample(test_y, 2000)
                # norm_predict = resample(norm_predict.unsqueeze(0).unsqueeze(-1), 2000)
                # norm_predict = norm_predict.unsqueeze(0).unsqueeze(-1)

                # y_predicted = esn(test_u)
                T2 = time.time()
                print('The testing costs %s seconds' % (T2 - T1))
                print(u"")


                # save_path = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results'
                # os.makedirs(save_path)

                save_fig = False
                blues = ['#115699', '#0E6DB3', '#5CAAD7', '#95C6DE']

                colors = ['#D4B4A1', '#80221E', '#80221E', '#AD7C59', '#B85C48', '#CABCAB']

                save_output = True
                if save_output:
                    torch.save(test_y, f'{save_path}/target_output({rhythm_pattern})_{time_interval}.pt')
                    torch.save(y_tatum_out, f'{save_path}/tatum_output({rhythm_pattern})_{time_interval}.pt')
                    torch.save(y_out_tactus_out, f'{save_path}/tactus_output({rhythm_pattern})_{time_interval}.pt')
                    torch.save(y_complex_pred_out, f'{save_path}/final_output({rhythm_pattern})_{time_interval}.pt')
                    torch.save(motor_state, f'{save_path}/motor_states({rhythm_pattern})_{time_interval}.pt')


                # torch.load(f'{save_path}/tatum_output({rhythm_pattern}).pt')

                for i in range(n_test_samples):
                    # p1, _ = find_peaks(test_y.detach().cpu()[i, :plot_length, 0].data)
                    # p2, _ = find_peaks(y_predicted_2.detach().cpu()[i, :plot_length, 0], height=0)
                    # print(p1+33)
                    # print(p2)

                    plt.figure(figsize=(20, 6))
                    plt.plot(test_y.detach().cpu()[i, :plot_length, 0].data, colors[3], label=f'{i}_feat0_tatum_reference')
                    # plt.plot(test_u.detach().cpu()[i, 33:plot_length, 0].data, colors[3], label=f'{i}_feat0_input')
                    # plt.plot(y_out_tactus_out.detach().cpu()[i, :plot_length, 0].data, colors[1], label=f'{i}_feat0_tactus_pred')
                    plt.plot(y_tatum_out.detach().cpu()[i, :plot_length, 0].data, colors[2], label=f'{i}_feat0_tatum_pred')
                    # plt.plot(y_complex_pred_out.detach().cpu()[i, :plot_length, 0].data, colors[2],
                    #          label=f'{i}_feat0_final_pred')
                    plt.plot(y_long_term_out.detach().cpu()[0, :plot_length, 0].data.numpy(), 'b', label=f'matrix_switch')

                    plt.legend()
                    plt.title(f'tatum_output({rhythm_pattern})')
                    if save_fig:
                        plt.savefig(f'{save_path}/fig_tatum_output({rhythm_pattern}).png')
                    plt.show()

                    plt.figure(figsize=(20, 6))
                    plt.plot(test_y.detach().cpu()[i, :plot_length, 0].data, blues[3], label=f'{i}_feat0_reference')
                    # plt.plot(test_u.detach().cpu()[i, 33:plot_length, 0].data, blues[2], label=f'{i}_feat0_reference')
                    # plt.plot(test_y_tactus.detach().cpu()[i, :plot_length, 0].data, colors[3], label=f'{i}_feat0_tactus_target')
                    plt.plot(y_out_tactus_out.detach().cpu()[i, :plot_length, 0].data, colors[2], label=f'{i}_feat0_tactus_pred')
                    # plt.plot(y_complex_pred_out.detach().cpu()[i, :plot_length, 0].data, colors[2], label=f'{i}_feat0_final_pred')
                    plt.legend()
                    plt.title(f'tactus_output({rhythm_pattern})')
                    if save_fig:
                        plt.savefig(f'{save_path}/fig_tactus_output({rhythm_pattern}.png')
                    plt.show()

                    p1, _ = find_peaks(y_out_tactus_out.detach().cpu()[i, :plot_length, 0].data, height=0)
                    # print(p1)
                    print(np.diff(p1) / time_interval)
                    print(np.mean(np.diff(p1) / time_interval))

                    plt.figure(figsize=(20, 6))
                    # plt.plot(test_y_tactus.detach().cpu()[i, :plot_length, 0].data, 'r', label=f'{i}_feat0_reference')
                    plt.plot(test_u.detach().cpu()[i, 33:plot_length, 0].data, colors[3], label=f'{i}_feat0_input')
                    # plt.plot(y_out_tactus_out.detach().cpu()[i, :plot_length, 0].data, colors[1], label=f'{i}_feat0_tactus_pred')
                    # plt.plot(y_tatum_out.detach().cpu()[i, :plot_length, 0].data, colors[1], label=f'{i}_feat0_tactus_pred')
                    plt.plot(y_complex_pred_out.detach().cpu()[i, :plot_length, 0].data, colors[2], label=f'{i}_feat0_final_pred')
                    plt.plot(y_long_term_out.detach().cpu()[0, :plot_length, 0].data.numpy(), 'b', label=f'matrix_switch')
                    plt.legend()
                    plt.title(f'motor_output({rhythm_pattern})')
                    if save_fig:
                        plt.savefig(f'{save_path}/fig_motor_output({rhythm_pattern}).png')
                    plt.show()

                # del test_y, y_tatum_out, y_out_tactus_out, y_complex_pred_out, motor_state
                # del y_tatum_out, y_out_tactus_out, y_complex_pred_out, y_long_term_out, motor_state
                del y_tatum_out, y_out_tactus_out, y_complex_pred_out, y_long_term_out, motor_state
                del new_m


                '''# neural activity visualization
                # n_neurons = 10
                # T = 1000  # length of the time series
                n_neurons = 1600
                sampling_rate = 166.67  # Hz
                neural_data = motor_state.T[:1600, :].detach().cpu().numpy()


                # # Ensure hidden_states is on CPU
                # hidden_states = motor_state[:1600, :].unsqueeze(0).detach().cpu()
                #
                # # Compute FFT along the time_steps dimension (dim=1)
                # fft_values = torch.fft.fft(hidden_states, dim=1)
                #
                # # Take the absolute value of the FFT results
                # fft_values = torch.abs(fft_values)
                #
                # # define pi_frequency
                # pi_frequency = 100 / 1.2
                #
                # f_s = 2 * pi_frequency
                #
                # batch_size, time_step, n_feature = hidden_states.shape
                # magnitude = torch.abs(fft_values)
                #
                # # bin
                # frequencies = np.linspace(0, pi_frequency, time_step // 2)
                # extended_frequencies = np.repeat(frequencies, n_feature)
                #
                # one_third = len(extended_frequencies) // 2
                #
                # for j in range(batch_size):
                #     concatenated_magnitude = magnitude[j, :time_step // 2].reshape(-1).numpy()
                #
                #     # frequency domain
                #     plt.figure(figsize=(20, 10))
                #     plt.plot(extended_frequencies[:one_third], concatenated_magnitude[:one_third], color='#0E6DB3')
                #     plt.title(f"Hidden states FFT Spectrum with Internal Noise({rhythm_pattern})")
                #     plt.xlabel("Frequency (Hz)")
                #     plt.ylabel("Magnitude")
                #     # neural_data = np.random.randn(n_neurons, time_steps)
                #     # plt.ylim(-0.2, 1000)
                #     if save_fig:
                #         plt.savefig(
                #             f'{save_path}/Hidden_states_FFT_Magnitude({rhythm_pattern}).png')
                #     plt.show()


                def bandpass_filter(data, lowcut, highcut, fs, order=5):
                    nyquist = 0.5 * fs
                    low = lowcut / nyquist
                    high = highcut / nyquist
                    b, a = butter(order, [low, high], btype='band')
                    y = lfilter(b, a, data)
                    return y



                # lowcut = 1  # Hz
                # highcut = 30  # Hz
                #
                # beta_band_data = np.zeros_like(neural_data)
                # for i in range(n_neurons):
                #     beta_band_data[i, :] = bandpass_filter(neural_data[i, :], lowcut, highcut, sampling_rate)
                #
                # beta_envelope = np.abs(hilbert(beta_band_data, axis=1))
                #
                # # Normalize  (Z-score)
                # # beta_envelope_normalized = (beta_envelope - np.mean(beta_envelope, axis=1, keepdims=True)) / np.std(
                # #     beta_envelope, axis=1, keepdims=True)
                # beta_envelope_normalized = beta_envelope
                #
                # # Combine
                # combined_activity = np.mean(beta_envelope_normalized, axis=0)
                #
                # # p2, _ = find_peaks(combined_activity, height=0)
                # # print(p2)
                # # print(np.diff(p2))
                # relative_change = np.diff(combined_activity[:]) / combined_activity[:-1] * 100
                #
                # plt.figure(figsize=(20, 6))
                # plt.plot(test_y.detach().cpu()[0, :plot_length, 0].data, 'g', label=f'feat0_reference')
                # plt.plot(y_complex_pred_out.detach().cpu()[0, :plot_length, 0].data.numpy(), colors[2], label=f'final_pred')
                # plt.plot(y_long_term_out.detach().cpu()[0, :plot_length, 0].data.numpy(), 'b', label=f'matrix_switch')
                # plt.plot(combined_activity * 40, label='Combined Neuronal Activity')
                # # plt.plot(relative_change / 10, label='Combined Neuronal Activity change rate')
                #
                #
                # plt.title(f'Combined Normalized Neural Beta ({lowcut}-{highcut} Hz) Activity Over Time({rhythm_pattern})')
                # plt.xlabel('Time (ms)')
                # plt.ylabel('Normalized Beta Activity')
                # plt.legend()
                # if save_fig:
                #     plt.savefig(
                #         f'{save_path}/Combined Normalized Neural Beta ({lowcut}-{highcut} Hz) Activity Over Time({rhythm_pattern}).png')
                # plt.show()

                # relative_change = relative_change.reshape(1, -1)  # Reshape to 2D
                #
                # # Plotting using matplotlib's imshow
                # plt.figure(figsize=(10, 2))
                # plt.imshow(relative_change, aspect='auto', cmap='coolwarm', vmin=-2, vmax=2)
                #
                # # Set axis labels
                # plt.xlabel('Time Step')
                # plt.ylabel('Relative Change')
                #
                # # Show color bar
                # plt.colorbar()
                #
                # # Show the plot
                # plt.show()


                # Define the frequency bands of interest (here we're using a single beta band)
                # frequency_bands = [(8, 12), (18, 22)]  # You can add more tuples for different bands
                # frequency_bands = [(i, i + 1) for i in range(2, 30)]  # 1 Hz intervals from 0 to 30 Hz
                frequency_bands = [(i, i + 2) for i in range(1, 30, 2)]
                # frequency_bands = [(18, 22)]
                neural_data = motor_state.T[:1600, :-2000].detach().cpu().numpy()
                time_steps = np.size(neural_data, -1)

                # Initialize a matrix to store the relative change in activity across all neurons
                relative_change_matrix = np.zeros((len(frequency_bands), time_steps-1))

                # Process each frequency band
                for idx, (lowcut, highcut) in enumerate(frequency_bands):
                    # Apply the bandpass filter and calculate the Hilbert transform
                    beta_band_data = np.zeros_like(neural_data)
                    for i in range(n_neurons):
                        beta_band_data[i, :] = bandpass_filter(neural_data[i, :], lowcut, highcut, sampling_rate)

                    # Calculate the Hilbert transform to get the envelope
                    beta_envelope = np.abs(hilbert(beta_band_data, axis=1))

                    # Normalize the envelope (Z-score)
                    # beta_envelope_normalized = (beta_envelope - np.mean(beta_envelope, axis=1, keepdims=True)) / np.std(
                    #     beta_envelope, axis=1, keepdims=True)
                    beta_envelope_normalized = beta_envelope

                    # Combine the normalized activities across neurons
                    combined_activity = np.mean(beta_envelope_normalized, axis=0)
                    # combined_activity = beta_envelope_normalized

                    # Calculate the relative change percentage compared to the previous time step
                    relative_change = np.diff(combined_activity[:]) / combined_activity[:-1] * 100

                    # Store the relative change for this frequency band
                    relative_change_matrix[idx, :] = relative_change

                # Plotting the heatmap for neural activity across time and frequency
                plt.figure(figsize=(20, 8))
                plt.imshow(relative_change_matrix, aspect='auto', cmap='viridis', origin='lower',
                           extent=[0, time_steps, 0, len(frequency_bands)], vmin=-2, vmax=2)
                # plt.imshow(relative_change, aspect='auto', cmap='coolwarm', vmin=-2, vmax=2)


                # Adding labels and title
                plt.colorbar(label='Combined Neural Activity')
                plt.xlabel('Time (ms)')
                plt.ylabel('Frequency Band Index')
                plt.yticks(ticks=np.arange(len(frequency_bands)), labels=[f'{low} Hz' for low, high in frequency_bands])
                # plt.xlim( 5000, 10000)
                plt.title('Neural Activities Over Time Across Different Frequencies')

                if save_fig:
                    plt.savefig(
                        f'{save_path}/Combined Normalized Neural Beta Spectrum.png')
                plt.show()'''