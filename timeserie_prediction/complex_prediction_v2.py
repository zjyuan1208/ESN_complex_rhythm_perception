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
import torch.nn as nn

import matplotlib.pyplot as plt
import torch.optim as optim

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
n_test_samples = 12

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
pt_file = f'/home/zhyuan/Desktop/ESN/checkpoint/euler_human_like_esn_{leaky_rate[0]}_{n_train_samples}samples_2.pt'
# pt_file = f'/home/zhyuan/Desktop/ESN/checkpoint/euler_human_like_esn_{leaky_rate[0]}_{n_train_samples}samples_3.pt'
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

esn = etrs.EuESN_human_like_v2(n_in_tatum=input_dim, n_in_tactus=input_dim, n_in_motor=input_dim, n_in_hc=input_dim, n_reservoir_tatum=4800,
                               n_reservoir_tactus=4800, n_reservoir_motor=4800, n_reservoir_hc=4800, n_out_tatum=output_dim,
                 n_out_tactus=output_dim, n_out_motor=output_dim, n_out_hc=output_dim, leaky_rate_tatum=0.03, leaky_rate_tactus=0.03, leaky_rate_motor=0.03,
                 leaky_rate_hc=0.03, eval_state=eval_state)

esn.to(device)
# end if

if __name__ == '__main__':
    # extractor = parallelTestModule.ParallelExtractor()
    # extractor.runInParallel(numProcesses=2, numThreads=4)

    if eval_state is False:
        # print('start')
        # T1 = time.time()
        # # esn = torch.load(pt_file, map_location=device).to(device)
        train_dataset = TimeSeriesDataset(train_sample_length, n_train_samples, shift_time=shift, input_dim=input_dim, output_dim=output_dim, extra_dim=None, eval=False)
        trainloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)
        #
        # # For each batch
        # for data in trainloader:
        #     # Inputs and outputs
        #     inputs, targets = data
        #
        #     # Transform data to Variables
        #     inputs, targets = Variable(inputs), Variable(targets)
        #
        #     inputs = resample(inputs, int(inputs.size(1) / 6))
        #     targets = resample(targets, int(targets.size(1) / 6))
        #
        #     inputs, targets = inputs.to(device), targets.to(device)
        #
        #     esn(inputs, targets, eval_state=eval_state)
        # # end for
        #
        # pt_path = pt_file
        # # pt_path = f'/home/zhyuan/Desktop/ESN/checkpoint/adapt_c_checkpoint_with_new_data/random_esn_{leaky_rate[0]}.pt'
        # torch.save(esn, pt_path)
        # print('training end')
        # criterion = nn.BCELoss()
        print('start')
        T1 = time.time()

        # optimizer_out_tatum = optim.Adam([esn.W_out_tatum], lr=0.01)
        # optimizer_out_tatum = optim.SGD([esn.W_out_tatum], lr=0.02, momentum=0.9)
        # Define the optimizer
        optimizer_out_tatum = torch.optim.Adam(esn.parameters(), lr=0.01)

        # Define the scheduler with the patience set to 3 or 5 epochs
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_out_tatum, mode='min',
                                                               factor=0.1, patience=5, verbose=True)
        criterion = nn.MSELoss()

        best_loss = float('inf')

        num_epochs = 2
        for epoch in range(num_epochs):
            # esn.train()
            for data in trainloader:
                # Inputs and outputs
                inputs, targets = data

                # Transform data to Variables and move to device
                inputs, targets = Variable(inputs), Variable(targets)
                inputs = resample(inputs, int(inputs.size(1) / 6))
                targets = resample(targets, int(targets.size(1) / 6))

                inputs = torch.tensor(inputs).to(device)
                targets = torch.tensor(targets).to(device)
                # outputs, _ = esn(inputs)



                # Training loop
                optimizer_out_tatum.zero_grad()
                outputs, _ = esn(inputs)
                loss = criterion(outputs, targets)

                # Backpropagation and optimization
                loss.backward()
                optimizer_out_tatum.step()

                # Update the learning rate based on loss
                scheduler.step(loss)

                print(
                    f"Epoch {epoch + 1}, Loss: {loss.item()}, Learning Rate: {optimizer_out_tatum.param_groups[0]['lr']}")

                # print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {epoch_loss / inputs.size(0):.4f}')

                # Save checkpoint if the current loss is the best we've seen so far
                if loss < best_loss:
                    best_loss = loss
                    torch.save(esn, pt_file)
                    print(f'Model checkpoint saved at epoch {epoch + 1} with loss {best_loss:.4f}')

    else:
        T1 = time.time()

        colors = ['#D4B4A1', '#80221E', '#80221E', '#AD7C59', '#B85C48', '#CABCAB']


        def plot_individual_predictions(model, dataset):
            # model.eval()  # Set the model to evaluation mode
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

            # all_hidden_states = []  # Initialize a list to store hidden states for all batches and time steps
            # with torch.no_grad():
            lst = [0, 1, 2, 6, 7, 8]
            for batch_index, data in enumerate(dataloader):
                inputs, targets = data
                inputs = resample(inputs, int(inputs.size(1) / 6))
                targets = resample(targets, int(targets.size(1) / 6))
                inputs, targets = inputs.cuda(), targets.cuda()
                # outputs = model(inputs)
                outputs, hidden_state, eps_c, norm_feature0, norm_feature1 = model(inputs, targets,
                                                                                   eval_state=eval_state)
                # path = f'/home/zhyuan/Desktop/ESN_v2/figures_compare/reservoir_1dim'
                # os.makedirs(path, exist_ok=False)
                # torch.save(targets, f'{path}/target.pt')
                # torch.save(outputs, f'{path}/wo_adapt_c_k_output.pt')

                for i in range(inputs.size(0)):  # Loop over each sample in the batch
                    for j in range(inputs.size(-1)):
                        actual = targets[i, :, j].detach().cpu().numpy()
                        predicted = outputs[i, :, j].detach().cpu().numpy()

                        p1, _ = find_peaks(actual.data)
                        # p2, _ = find_peaks(predicted.data, height=30)
                        p2, _ = find_peaks(predicted.data, height=15)
                        if i in lst:
                            print(i)
                            print(f"Actual Peaks: {p1 + 33}")
                            print(f"Predicted Peaks: {p2}")

                        # Plotting each sample in a separate figure
                        plt.figure(figsize=(8, 4))
                        plt.plot(actual, label=f'{i}_feat{j}_reference', color=colors[0])
                        plt.plot(predicted, label=f'{i}_feat{j}_prediction', color=colors[1])
                        plt.title(
                            f'Comparison of Actual and Predicted Values - Sample {i}_{j}dim')
                        plt.xlabel('Time Step')
                        plt.ylabel('Value')
                        plt.legend()
                        # save_path = f'/home/zhyuan/Desktop/ESN_v2/figures_compare/{args.model_type}_2dim'
                        # plt.savefig(f'{save_path}/fig_reservoir_sample{i}_{j}dim.pdf', dpi=300)
                        plt.show()


        val_dataset = TimeSeriesDataset(test_sample_length, n_test_samples,
                                        shift_time=shift, input_dim=input_dim,
                                        output_dim=output_dim, extra_dim=None, eval=True)
        model = torch.load(pt_file).to(device)
        # model.train_weight = train_weight_state
        # test_u = torch.zeros_like(test_u).cuda()
        # y_predicted, hidden_state, eps_c, norm_feature0, norm_feature1 = model(test_u, test_y, eval_state=eval_state)
        plot_individual_predictions(model, val_dataset)
        exit()

        time_length = 12000
        start_time = 100
        # rhythm_pattern = '100101000'
        # rhythm_pattern = '1001001010'
        # rhythm_pattern = '100101001010'
        # rhythm_pattern = '100101'
        # rhythm_pattern = '10010'
        # rhythm_pattern = '10101010'
        # rhythm_pattern = '10'
        # time_interval = 100
        # rhythm_pattern_lst = ['10', '100', '1000']
        # rhythm_pattern_lst = ['10110010', '1010', '10101', '10010', '101000']
        # rhythm_pattern_lst = ['101010100100', '1001001010']
        rhythm_pattern_lst = ['1001001010']
        time_interval_lst = [70]
        # time_interval_lst = [70, 75, 80, 85, 90, 95, 100]
        # time_interval_lst = [70, 80, 90, 100]
        # time_interval_lst = [int(x / 2) for x in time_interval_lst]
        for rhythm_pattern in rhythm_pattern_lst:
            for time_interval in time_interval_lst:
                print(time_interval)
                test_u = generate_rhythm(time_length=time_length, start_time=start_time, rhythm_pattern=rhythm_pattern,
                                         time_interval=time_interval)
                test_y = generate_rhythm(time_length=time_length, start_time=start_time - 33, rhythm_pattern=rhythm_pattern,
                                         time_interval=time_interval)
                new_pattern = '1' + '0' * (len(rhythm_pattern) - 1)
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

                save_path = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/other_pattern'
                # torch.save(closest_peak, f'{save_path}/tactus_start_pos({rhythm_pattern})_{time_interval}.pt')
                # a = torch.load(f'{save_path}/tactus_start_pos({rhythm_pattern})_{time_interval}.pt')
                # print(a)

                # exit()

                new_m = torch.load(pt_file, map_location=device)
                # new_m = new_m.to(device)
                new_m.train_weight = train_weight_state
                # y_predicted, hidden_state, eps_c, norm_feature0, norm_feature1, target_fb, target_changed = new_m(complicated_test_u, complicated_test_y, eval_state=eval_state)
                y_tatum_out, hidden_state, eps_c, norm_feature0, norm_feature1 = new_m(test_u, test_y, eval_state=eval_state)
                # y_tatum_out, y_out_tactus_out, y_complex_pred_out, y_long_term_out, motor_state = new_m(test_u, test_y, test_y_tactus, rhythm_pattern, eval_state=eval_state)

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

                save_output = False
                if save_output:
                    torch.save(test_y, f'{save_path}/target_output({rhythm_pattern})_{time_interval}.pt')
                    # torch.save(y_tatum_out, f'{save_path}/tatum_output({rhythm_pattern})_{time_interval}.pt')
                    # torch.save(y_out_tactus_out, f'{save_path}/tactus_output({rhythm_pattern})_{time_interval}.pt')
                    # torch.save(y_complex_pred_out, f'{save_path}/final_output({rhythm_pattern})_{time_interval}.pt')
                    # torch.save(motor_state, f'{save_path}/motor_states({rhythm_pattern})_{time_interval}.pt')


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
                    # plt.plot(y_long_term_out.detach().cpu()[0, :plot_length, 0].data.numpy(), 'b', label=f'matrix_switch')

                    plt.legend()
                    plt.title(f'tatum_output({rhythm_pattern})')
                    if save_fig:
                        plt.savefig(f'{save_path}/fig_tatum_output({rhythm_pattern}).png')
                    plt.show()

                #     plt.figure(figsize=(20, 6))
                #     plt.plot(test_y.detach().cpu()[i, :plot_length, 0].data, blues[3], label=f'{i}_feat0_reference')
                #     # plt.plot(test_u.detach().cpu()[i, 33:plot_length, 0].data, blues[2], label=f'{i}_feat0_reference')
                #     # plt.plot(test_y_tactus.detach().cpu()[i, :plot_length, 0].data, colors[3], label=f'{i}_feat0_tactus_target')
                #     plt.plot(y_out_tactus_out.detach().cpu()[i, :plot_length, 0].data * y_tatum_out.detach().cpu()[i, :plot_length, 0].data, colors[2], label=f'{i}_feat0_tactus_pred')
                #     # plt.plot(y_complex_pred_out.detach().cpu()[i, :plot_length, 0].data, colors[2], label=f'{i}_feat0_final_pred')
                #     plt.legend()
                #     plt.title(f'tactus_output({rhythm_pattern})')
                #     if save_fig:
                #         plt.savefig(f'{save_path}/fig_tactus_output({rhythm_pattern}.png')
                #     plt.show()
                #
                #     p1, _ = find_peaks(y_out_tactus_out.detach().cpu()[i, :plot_length, 0].data)
                #     print(p1)
                #     print(np.diff(p1) / time_interval)
                #
                #     plt.figure(figsize=(20, 6))
                #     # plt.plot(test_y_tactus.detach().cpu()[i, :plot_length, 0].data, 'r', label=f'{i}_feat0_reference')
                #     plt.plot(test_u.detach().cpu()[i, 33:plot_length, 0].data, colors[3], label=f'{i}_feat0_input')
                #     # plt.plot(y_out_tactus_out.detach().cpu()[i, :plot_length, 0].data, colors[1], label=f'{i}_feat0_tactus_pred')
                #     # plt.plot(y_tatum_out.detach().cpu()[i, :plot_length, 0].data, colors[1], label=f'{i}_feat0_tactus_pred')
                #     plt.plot(y_complex_pred_out.detach().cpu()[i, :plot_length, 0].data * 20, colors[2], label=f'{i}_feat0_final_pred')
                #     plt.plot(y_long_term_out.detach().cpu()[0, :plot_length, 0].data.numpy(), 'b', label=f'matrix_switch')
                #     plt.legend()
                #     plt.title(f'motor_output({rhythm_pattern})')
                #     if save_fig:
                #         plt.savefig(f'{save_path}/fig_motor_output({rhythm_pattern}).png')
                #     plt.show()
                #
                # del test_y, y_tatum_out, y_out_tactus_out, y_complex_pred_out, motor_state
                # del new_m


