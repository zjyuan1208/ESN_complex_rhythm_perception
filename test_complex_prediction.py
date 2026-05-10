import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
import torch.nn.init as init
import random
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.fft import fft


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


class EulerMatrixGenerator(nn.Module):
    def __init__(self, leaky_rate=0.03, n=40, c=None):
        super(EulerMatrixGenerator, self).__init__()
        setup_seed(1234)

        self.leaky_rate = leaky_rate
        self.n = n

        self.CN = 0.1 * 12
        # self.CN = 0.1 / 2
        self.c0 = 300
        self.crr = 0.8
        # self.crr = 0


        if c is None:
            self.c = self.c0 * torch.ones([n, n]).to(device)
            self.dc = -250 / n
            # self.dc = 0
            # self.dc = -10 / n
            for i in range(n):
                # self.c[:, i] = self.c[:, i] + self.dc * (i - 1)
                self.c[i, :] = self.c[i, :] + self.dc * (i - 1)
            self.c = self.c - self.crr * torch.rand([n, n]).to(device) * self.c
        else:
            self.c = c
        self.dc = 0

        self.dt = 1.0
        # self.dt = 0.01
        self.dx = self.dt / self.CN * torch.max(torch.max(self.c)) * math.sqrt(2)
        self.dy = self.dx


        self.k = 0.1
        self.k = self.k + 2.0 * torch.rand([n, n])
        self.dk = - 0.1 / n
        # k = k / 100
        self.dk = self.dk / 100

        self.k = torch.zeros([n, n])
        if torch.cuda.is_available():
            self.k = self.k.to(device)

        self.k = self.k * 0.0
        self.dk = self.dk * 0.0
        # self.kp = 0.0001
        # self.kp = 0.0001 * torch.ones(n).to(device)
        # self.kp = -0.4 * torch.ones(n).to(device)
        self.kp = 0.000005 * torch.ones(n).to(device)
        self.kp[1:3] = 0.1


        self.Nx1 = torch.zeros((n, n))
        self.Nxprime1 = torch.zeros((n, n))
        self.Ny1 = torch.zeros((n, n))
        self.Nyprime1 = torch.zeros((n, n))
        self.M1 = torch.zeros((n, n))
        self.Mprime1 = torch.zeros((n, n))
        self.Rx1 = torch.zeros((n, n))
        self.Rx2 = torch.zeros((n, n))
        self.Sx1 = torch.zeros((n, n))
        self.Sx2 = torch.zeros((n, n))
        self.Ry1 = torch.zeros((n, n))
        self.Sy1 = torch.zeros((n, n))
        if torch.cuda.is_available():
            self.Nx1 = self.Nx1.to(device)
            self.Nxprime1 = self.Nxprime1.to(device)
            self.Ny1 = self.Ny1.to(device)
            self.Nxprime1 = self.Nxprime1.to(device)
            self.M1 = self.M1.to(device)
            self.Mprime1 = self.Mprime1.to(device)
            self.Rx1 = self.Rx1.to(device)
            self.Rx2 = self.Rx2.to(device)
            self.Sx1 = self.Sx1.to(device)
            self.Sx2 = self.Sx2.to(device)
            self.Ry1 = self.Ry1.to(device)
            self.Sy1 = self.Sy1.to(device)

        self.M = torch.zeros((self.n * self.n, self.n * self.n))
        self.Mprime = torch.zeros((self.n * self.n, self.n * self.n))
        self.Nx = torch.zeros((self.n * self.n, self.n * self.n))
        self.Nxprime = torch.zeros((self.n * self.n, self.n * self.n))
        self.Ny = torch.zeros((self.n * self.n, self.n * self.n))
        self.Nyprime = torch.zeros((self.n * self.n, self.n * self.n))
        self.Rx = torch.zeros((self.n * self.n, self.n * self.n))
        self.Sx = torch.zeros((self.n * self.n, self.n * self.n))
        self.Ry = torch.zeros((self.n * self.n, self.n * self.n))
        self.Sy = torch.zeros((self.n * self.n, self.n * self.n))
        self.Minv = torch.zeros_like(self.M)
        self.Nxinv = torch.zeros_like(self.Nx)
        self.Nyinv = torch.zeros_like(self.Ny)
        self.A = torch.zeros((3 * self.n * self.n, 3 * self.n * self.n))
        self.W = torch.zeros_like(self.A)

        if torch.cuda.is_available():
            self.M = self.M.to(device)
            self.Mprime = self.Mprime.to(device)
            self.Nx = self.Nx.to(device)
            self.Nxprime = self.Nxprime.to(device)
            self.Ny = self.Ny.to(device)
            self.Nyprime = self.Nyprime.to(device)
            self.Rx = self.Rx.to(device)
            self.Sx = self.Sx.to(device)
            self.Ry = self.Ry.to(device)
            self.Sy = self.Sy.to(device)
            self.Minv = self.Minv.to(device)
            self.Nxinv = self.Nxinv.to(device)
            self.Nyinv = self.Nyinv.to(device)
            self.A = self.A.to(device)
            self.W = self.W.to(device)

        self.dkx = torch.zeros_like(self.c).to(device)
        self.dky = torch.zeros_like(self.c).to(device)


    def change_diagonal(self, matrix):
        diagonal = torch.diag(matrix)
        reciprocal = 1.0 / diagonal
        matrix.diagonal().copy_(reciprocal)
        return matrix

    def generate(self, n=40, eps_c=None, hidden_states=None, pos=None, neg=None):
        setup_seed(1234)

        if eps_c is not None:
            self.c = self.c * (1 + eps_c)

        self.k_x = 0
        self.k_x = self.k_x * torch.ones_like(self.c)
        # self.k_x[:, 2] -= 0.02
        # self.k_x[9, 2] -= 0.02
        self.dk_x = 0

        self.k_y = 0
        self.k_y = self.k_y * torch.ones_like(self.c)
        # self.k_y[:, 2] -= 0.02
        # self.k_y[:, 1] -= 0.02
        self.dk_y = 0

        # self.k_x = -0.1
        # self.k_x = self.k_x + 2.0 * torch.rand([n, n])
        #
        # self.k_y = -0.1
        # self.k_y = self.k_y + 2.0 * torch.rand([n, n])


        if pos is not None:
            if neg is not None:
                # self.dkx[int(pos / self.n), int(pos % self.n)] -= 0.02
                # self.dky[int(pos / self.n), int(pos % self.n)] -= 0.02
                # self.dkx[int(neg / self.n), int(neg % self.n)] += 0.02
                # self.dky[int(neg / self.n), int(neg % self.n)] += 0.02
                pos = torch.tensor(pos)
                neg = torch.tensor(neg)

                # Compute two-dimensional indices using integer division and modulus
                pos_i = pos // self.n
                pos_j = pos % self.n
                neg_i = neg // self.n
                neg_j = neg % self.n

                # Update the tensors element-wise using gathered indices
                self.dkx[pos_i, pos_j] += 0.05
                self.dky[pos_i, pos_j] += 0.05
                self.dkx[neg_i, neg_j] -= 0.025
                self.dky[neg_i, neg_j] -= 0.025
        if hidden_states is not None:
            hidden_states_size = (400, 4800)
            baseline_energy_size = 4800

            # Generate random hidden states and baseline energy for testing
            # hidden_states = torch.randn(hidden_states_size)
            # baseline_energy = torch.randn(baseline_energy_size)
            energy_list = []
            for i in range(10):
                save_path = f'/home/zhyuan/Desktop/ESN/timeserie_prediction/avg_states/avg_energy_tensor_{i}.pt'
                loaded_tensor = torch.load(save_path)
                # print(loaded_tensor.shape)

                # for i in range(batch_size):
                time_series_data = loaded_tensor[:1600]
                energy_list.append(time_series_data)

            energy = torch.stack(energy_list)
            baseline_energy = torch.mean(energy, dim=0)

            P = hidden_states[:, 0: 1600]
            ox = hidden_states[:, 1600: 3200]
            oy = hidden_states[:, 3200: 4800]

            # Apply FFT along the feature dimension
            freq_domain_data = torch.fft.fft(hidden_states.detach().cpu(), dim=0)
            energy = torch.abs(freq_domain_data) ** 2

            # Calculate the average energy for each feature
            average_energy = torch.mean(energy, dim=0).to(device)

            # Define indices for P, ox, and oy
            P_indices = torch.arange(1600)
            ox_indices = torch.arange(1600, 3200)
            oy_indices = torch.arange(3200, 4800)

            # Compare P's energy with baseline energy
            P_energy = average_energy[P_indices]
            baseline_P_energy = baseline_energy[P_indices]

            tau = 400
            dt = 6

            # Calculate the exponential factor for integration
            exponential_factor = torch.exp(-torch.arange(1600 - 1).float() * dt / tau)


            exponential_factor = exponential_factor.to(device)

            # Perform the integration using the trapezoidal rule
            accumulated_ox = 0.5 * dt * torch.sum((ox[:, 0:1599] ** 2 + ox[:, 1:1600] ** 2) * exponential_factor)
            accumulated_oy = 0.5 * dt * torch.sum((oy[:, 0:1599] ** 2 + oy[:, 1:1600] ** 2) * exponential_factor)

            # print("Accumulated ox:", accumulated_ox.item())
            # print("Accumulated oy:", accumulated_oy.item())
            average_baseline_threshold = torch.mean(baseline_P_energy)

            if accumulated_ox <= average_baseline_threshold and accumulated_oy <= average_baseline_threshold:
                self.dkx -= 0.0000001 * accumulated_ox
                self.dky -= 0.0000001 * accumulated_oy


            # Add positive value everywhere in dkx and dky
            self.dkx += torch.where(P_energy > average_baseline_threshold, 0.00001, 0).reshape(self.n, self.n)
            self.dky += torch.where(P_energy > average_baseline_threshold, 0.00001, 0).reshape(self.n, self.n)


        for i in range(n):
            self.M1[i, i] = 1 / self.dt - self.kp[i] / 2
            self.Mprime1[i, i] = 1 / self.dt + self.kp[i] / 2

        for i in range(1, self.n + 1):
            # if dk != 0:
            for ii in range(1, self.n + 1):
                self.Nx1[ii - 1, ii - 1] = 1 / self.dt + (self.k_x[ii - 1, i - 1] + self.dkx[ii - 1, i - 1] * (i - 1)) / 2
                self.Nxprime1[ii - 1, ii - 1] = 1 / self.dt - (self.k_x[ii - 1, i - 1] + self.dkx[ii - 1, i - 1] * (i - 1)) / 2
                self.Ny1[ii - 1, ii - 1] = 1 / self.dt + (self.k_y[ii - 1, i - 1] + self.dky[ii - 1, i - 1] * (i - 1)) / 2
                self.Nyprime1[ii - 1, ii - 1] = 1 / self.dt - (self.k_y[ii - 1, i - 1] + self.dky[ii - 1, i - 1] * (i - 1)) / 2

            self.M[(i - 1) * self.n:i * self.n, (i - 1) * self.n:i * self.n] = self.M1
            self.Mprime[(i - 1) * self.n:i * self.n, (i - 1) * self.n:i * self.n] = self.Mprime1
            self.Nx[(i - 1) * self.n:i * self.n, (i - 1) * self.n:i * self.n] = self.Nx1
            self.Nxprime[(i - 1) * self.n:i * self.n, (i - 1) * self.n:i * self.n] = self.Nxprime1
            self.Ny[(i - 1) * self.n:i * self.n, (i - 1) * self.n:i * self.n] = self.Ny1
            self.Nyprime[(i - 1) * self.n:i * self.n, (i - 1) * self.n:i * self.n] = self.Nyprime1

            # if dc != 0:
            for ii in range(1, self.n + 1):
                self.Rx1[ii - 1, ii - 1] = (self.c[ii - 1, i - 1] + self.dc * (i - 1)) / self.dx
                self.Rx2[ii - 1, ii - 1] = -(self.c[ii - 1, i - 1] + self.dc * (i - 1)) / self.dx
                self.Sx1[ii - 1, ii - 1] = -(self.c[ii - 1, i - 1] + self.dc * (i - 1)) / self.dx
                self.Sx2[ii - 1, ii - 1] = (self.c[ii - 1, i - 1] + self.dc * (i - 1)) / self.dx
                self.Sy1[ii - 1, ii - 1] = -(self.c[ii - 1, i - 1] + self.dc * (i - 1)) / self.dy
                if ii > 1:
                    self.Sy1[ii - 1, (ii - 2) % n] = (self.c[ii - 1, i - 1] + self.dc * (i - 1)) / self.dy
                self.Ry1[ii - 1, ii - 1] = (self.c[ii - 1, i - 1] + self.dc * (i - 1)) / self.dy
                if ii < n:
                    self.Ry1[ii - 1, ii % n] = -(self.c[ii % n, i - 1] + self.dc * (i - 1)) / self.dy
            self.Rx[(i - 1) * self.n:i * self.n, (i - 1) * self.n:i * self.n] = self.Rx1
            self.Sx[(i - 1) * self.n:i * self.n, (i - 1) * self.n:i * self.n] = self.Sx1
            if i < n:
                self.Rx[(i - 1) * self.n:i * self.n, (i % n) * n:((i % n) + 1) * n] = self.Rx2
                self.Sx[(i % n) * n:((i % n) + 1) * n, (i - 1) * self.n:i * self.n] = self.Sx2
            self.Ry[(i - 1) * self.n:i * self.n, (i - 1) * self.n:i * self.n] = self.Ry1
            self.Sy[(i - 1) * self.n:i * self.n, (i - 1) * self.n:i * self.n] = self.Sy1

        self.Minv = torch.inverse(self.M)
        self.Nxinv = torch.inverse(self.Nx)
        self.Nyinv = torch.inverse(self.Ny)

        self.A = torch.vstack([
            torch.hstack([self.Minv @ self.Mprime + self.Minv @ self.Rx @ self.Nxinv @ self.Sx + self.Minv @ self.Ry @ self.Nyinv @ self.Sy,
                          self.Minv @ self.Rx @ self.Nxinv @ self.Nxprime,
                          self.Minv @ self.Ry @ self.Nyinv @ self.Nyprime]),
            torch.hstack(
                [self.Nxinv @ self.Sx, self.Nxinv @ self.Nxprime, torch.zeros((n ** 2, n ** 2), dtype=torch.float).to(device)]),
            torch.hstack(
                [self.Nyinv @ self.Sy, torch.zeros((n ** 2, n ** 2), dtype=torch.float).to(device), self.Nyinv @ self.Nyprime])
        ])


        self.W = (self.A - (1 - self.leaky_rate) * torch.eye(n ** 2 * 3).to(device)) / self.leaky_rate

        # E = torch.linalg.eig(self.A).eigenvalues.cpu()
        #
        # plt.plot(np.real(E), np.imag(E), '.', markersize=1)
        # fi = np.linspace(0, 2 * np.pi, 1000)
        # plt.plot(np.sin(fi), np.cos(fi))
        # plt.axis('equal')
        # Mmax = np.abs(E).max()
        #
        # plt.axis(Mmax * np.array([-1.05, 1.05, -1.05, 1.05]))
        # plt.axis('square')
        # plt.xticks(np.arange(-1, 1.5, 0.5))
        # plt.yticks(np.arange(-1, 1.5, 0.5))
        # plt.text(0, 0, 'max = {:.3f}'.format(Mmax), ha='center')
        # plt.show()
        #
        # angles = torch.angle(E)
        # print(angles)

        # pi_frequency = 100 / 1.2  # Frequency corresponding to π (pi)
        #
        # frequencies = (angles / torch.tensor(torch.pi)) * pi_frequency
        # print("Frequency corresponding to the angle:", frequencies, "Hz")
        # non_zero_count = torch.nonzero(frequencies).size(0)
        # print(non_zero_count)
        #
        # # distribute = torch.histogram(frequencies, bins=100, min=-pi_frequency, max=pi_frequency)
        # # distribute = torch.histogram(frequencies, bins=100, range=(-pi_frequency, pi_frequency))
        # bins = 500
        #
        #
        # hist = torch.histc(frequencies, bins=bins, min=-pi_frequency / 10, max=pi_frequency / 10)
        #
        # # x = range(bins - int(pi_frequency/10))
        # x = torch.linspace(-pi_frequency / 10, pi_frequency / 10, bins)
        # plt.bar(x, hist, align='center')
        # plt.xlabel('Bins')
        # # plt.plot(distribute)
        # # plt.plot(distribute.bin_edges[:, -1], distribute.hist)
        # plt.show()
        exit()

        return self.A, self.W, self.c, self.k


class ESN(nn.Module):
    def __init__(self, input_size, reservoir_size, output_size, leaky_rate, spectral_radius=0.9):
        super(ESN, self).__init__()
        ### keep the internal leaky rate and tune the outer leaky rate will change the internal state frequency ###
        self.reservoir_size = reservoir_size
        self.input_size = input_size
        self.leaky_rate = leaky_rate

        # Input weights
        # self.W_in = torch.Tensor(reservoir_size, input_size).uniform_(-1, 1).to(device)
        # self.W_in = torch.ones([reservoir_size, input_size]).to(device)
        self.W_in = torch.nn.init.xavier_uniform_(torch.Tensor(reservoir_size, input_size).to(device))

        self.W_in[40:] = 0.0

        self.n = 40
        # self.A, self.W, self.c, self.k = EulerMatrixGenerator(leaky_rate=self.leaky_rate).generate(n=self.n)
        self.A, self.W, self.c, self.k = EulerMatrixGenerator(leaky_rate=self.leaky_rate).generate(n=self.n)

        self.fc = nn.Linear(reservoir_size, output_size)
        # init.xavier_uniform_(self.fc.weight)
        init.zeros_(self.fc.weight)
        self.sigmoid = nn.Sigmoid()
        self.state = torch.zeros(reservoir_size, dtype=torch.float32).to(device).to(device)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        outputs = torch.zeros(batch_size, seq_len, self.reservoir_size).to(device)
        for t in range(seq_len):
            u = x[:, t, :]
            noise = torch.randn_like(self.state) * 0.00001
            # self.state = torch.tanh(torch.matmul(self.W_in, u.T).squeeze(-1) + torch.matmul(self.W, self.state))
            self.state = (1 - self.leaky_rate) * self.state + self.leaky_rate * torch.tanh(
                # torch.matmul(self.W_in, u.T).squeeze(-1) + torch.matmul(self.W, self.state))
                torch.matmul(self.W_in, u.T).squeeze(-1) + torch.matmul(self.W, self.state) + noise)
            outputs[:, t, :] = self.state.view(batch_size, -1)
        fc_out = self.fc(outputs)
        # return self.sigmoid(fc_out)
        return fc_out, outputs

leaky = 0.3

class HashNetwork(nn.Module):
    def __init__(self):
        super(HashNetwork, self).__init__()
        self.esn = ESN(input_size=1, reservoir_size=4800, output_size=1, leaky_rate=leaky)
        # self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.esn(x)


# A, W, c, k = EulerMatrixGenerator(leaky_rate=leaky).generate(n=40)
# # W -= torch.eye(40 ** 2 * 3).to(device)
# # self.W = (self.A - (1 - self.leaky_rate) * torch.eye(n ** 2 * 3).to(device)) / self.leaky_rate
# AA = leaky * W + (1-leaky) * torch.eye(40 ** 2 * 3).to(device)
# E = torch.linalg.eig(AA.cpu()).eigenvalues.numpy()
#
# plt.plot(np.real(E), np.imag(E), '.', markersize=1)
# fi = np.linspace(0, 2 * np.pi, 1000)
# plt.plot(np.sin(fi), np.cos(fi))
# plt.axis('equal')
# Mmax = np.abs(E).max()
#
# plt.axis(Mmax * np.array([-1.05, 1.05, -1.05, 1.05]))
# plt.axis('square')
# plt.xticks(np.arange(-1, 1.5, 0.5))
# plt.yticks(np.arange(-1, 1.5, 0.5))
# plt.text(0, 0, 'max = {:.3f}'.format(Mmax), ha='center')
# plt.show()

# angles = torch.angle(torch.FloatTensor(E))
# # print(angles)
#
# pi_frequency = 100 / 1.2  # Frequency corresponding to π (pi)
#
# frequencies = (angles / torch.tensor(torch.pi)) * pi_frequency
# print("Frequency corresponding to the angle:", frequencies, "Hz")
# non_zero_count = torch.nonzero(frequencies).size(0)
# print(non_zero_count)
#
# # distribute = torch.histogram(frequencies, bins=100, min=-pi_frequency, max=pi_frequency)
# # distribute = torch.histogram(frequencies, bins=100, range=(-pi_frequency, pi_frequency))
# bins = 500
#
#
# hist = torch.histc(frequencies, bins=bins, min=-pi_frequency / 10, max=pi_frequency / 10)
#
# # x = range(bins - int(pi_frequency/10))
# x = torch.linspace(-pi_frequency / 10, pi_frequency / 10, bins)
# plt.bar(x, hist, align='center')
# plt.xlabel('Bins')
# # plt.plot(distribute)
# # plt.plot(distribute.bin_edges[:, -1], distribute.hist)
# plt.show()



rhythm_pattern = '10000000100010000000'
output_seq = torch.tensor([int(char) for char in rhythm_pattern], dtype=torch.float32).repeat(20, 1).view(1, -1, 1).to(
    device)
rhythm_pattern = '0000000'
input_seq = torch.tensor([int(char) for char in rhythm_pattern], dtype=torch.float32).repeat(20, 1).view(1, -1, 1).to(
    device)
# input_seq = torch.ones_like(output_seq).float().to(device)

# # Step 2: Design the network
print('sssskkkss')

network = HashNetwork().to(device)
#
# # Step 3: Train the network
# criterion = nn.BCELoss()
# # optimizer = optim.Adam(network.parameters(), lr=0.002, betas=(0.9, 0.999), eps=1e-8)
# optimizer = optim.Adam(network.parameters(), lr=0.002)
# # optimizer = optim.SGD(network.parameters(), lr=0.002, momentum=0.9, weight_decay=0.01)



### 20Hz motor reservoir ###
# # Assume network and input_seq are defined
# output, hidden_states = network(input_seq)
#
# # Ensure hidden_states is on CPU
# hidden_states = hidden_states.cpu()
#
# # Compute FFT along the time_steps dimension (dim=1)
# fft_values = torch.fft.fft(hidden_states, dim=1)
#
# # Take the absolute value of the FFT results
# fft_values = torch.abs(fft_values)

# # Select the first 1600 features
# selected_features = fft_values[:, :, :1600]
#
# # Average the FFT values across the batch dimension
# avg_fft_values = torch.mean(selected_features, dim=0)
#
# # Check the shape of avg_fft_values
# print("Shape of avg_fft_values:", avg_fft_values.shape)  # Should be [time_steps, 1600]
#
# # Reshape the first 1600 features into a 40x40 grid
# heatmap_data = avg_fft_values[:, :1600].reshape(-1, 40, 40).numpy()
#
# # Plot the heatmap
# plt.figure(figsize=(10, 8))
# plt.imshow(heatmap_data[0], aspect='auto', cmap='plasma')  # Assuming we only plot the first time step
# plt.colorbar(label='Magnitude of FFT')
# plt.title('Heatmap of FFT values for first 1600 features')
# plt.xlabel('Feature Index (reshaped)')
# plt.ylabel('Time Step')
# plt.show()

# 定义pi_frequency
### 20Hz motor reservoir ###
# Assume network and input_seq are defined
print('ssssss')
output, hidden_states = network(input_seq)

# Ensure hidden_states is on CPU
hidden_states = hidden_states.cpu()

# Compute FFT along the time_steps dimension (dim=1)
fft_values = torch.fft.fft(hidden_states, dim=1)

# Take the absolute value of the FFT results
fft_values = torch.abs(fft_values)

# define pi_frequency
pi_frequency = 100 / 1.2

f_s = 2 * pi_frequency


batch_size, time_step, n_feature = hidden_states.shape
magnitude = torch.abs(fft_values)

# bin
frequencies = np.linspace(0, pi_frequency, time_step//2)
extended_frequencies = np.repeat(frequencies, n_feature)

one_third = len(extended_frequencies) // 2

for i in range(batch_size):
    concatenated_magnitude = magnitude[i, :time_step//2].reshape(-1).numpy()


    # frequency domain
    plt.figure(figsize=(20, 10))
    plt.plot(extended_frequencies[:one_third], concatenated_magnitude[:one_third], color='#0E6DB3')
    plt.title(f"Hidden states FFT Spectrum with Internal Noise (After tuning k)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    # plt.ylim(-0.2, 1000)
    # plt.savefig(
    #     f'/home/zhyuan/Desktop/ESN/figure_complex_rhythm/Hidden_states_FFT_Magnitude (Before tuning k).png')
    plt.show()

# Select the first 1600 features
selected_features = fft_values[:, :, :1600]

# Average the FFT values across the batch dimension
avg_fft_values = torch.mean(selected_features, dim=0)

# Check the shape of avg_fft_values
print("Shape of avg_fft_values:", avg_fft_values.shape)  # Should be [time_steps, 1600]

# Reshape the first 1600 features into a 40x40 grid
heatmap_data = avg_fft_values[:, :1600].reshape(-1, 40, 40).numpy()

# Plot the heatmap
plt.figure(figsize=(10, 8))
plt.imshow(heatmap_data[0], aspect='auto', cmap='plasma')  # Assuming we only plot the first time step
plt.colorbar(label='Magnitude of FFT')
plt.title('Heatmap of FFT values for first 1600 features')
plt.xlabel('Feature Index (reshaped)')
plt.ylabel('Time Step')
plt.show()


'''# Training loop
num_epochs = 5000
for epoch in range(num_epochs):
    optimizer.zero_grad()
    output = network(input_seq)

    # Filter output and output_seq where input_seq is 1
    mask = input_seq == 1
    filtered_output = output[mask]
    filtered_output_seq = output_seq[input_seq == 1]

    # Compute Binary Cross Entropy (BCE)
    bce_loss_1 = F.binary_cross_entropy(filtered_output, filtered_output_seq)
    # loss = bce_loss

    # Filter output and output_seq where input_seq is 1
    mask = output_seq == 1
    filtered_output = output[mask]
    filtered_output_seq = output_seq[output_seq == 1]


    # Compute Binary Cross Entropy (BCE)
    bce_loss_2 = F.binary_cross_entropy(filtered_output, filtered_output_seq)


    loss = 0.5 * criterion(output, output_seq) + 1.5 * bce_loss_1 + 2 * bce_loss_1
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')

# Testing the network
with torch.no_grad():
    # test_input = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    #                             1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.float32).view(1, -1, 1).to(device)
    rhythm_pattern = '10001000100010001000'
    test_input = torch.tensor([int(char) for char in rhythm_pattern], dtype=torch.float32).repeat(6, 1).view(1, -1, 1).to( device)
    predicted_output = network(test_input)
    predicted_output = (predicted_output > 0.5).float()
    print(f"Predicted Output: {predicted_output.cpu().squeeze().numpy()}")

    # Predict the next time step value
    # next_input = torch.tensor([[1, 1, 1, 1, 1, 1, 1]], dtype=torch.float32).view(1, -1, 1).to(device)
    next_input = torch.tensor([[1, 0, 0, 0, 0, 0]], dtype=torch.float32).view(1, -1, 1).to(device)
    next_output = network(next_input)
    predicted_next_value = (next_output[0, -1, 0] > 0.5).float().item()
    print(f"Predicted next time step value: {predicted_next_value}")'''


