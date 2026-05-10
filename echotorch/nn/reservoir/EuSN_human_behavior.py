import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import numpy as np
# import torchaudio.functional as F
# import torchaudio
import tqdm
import torch.optim as optim
import scipy.signal
import copy
import math
import warnings
import random
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

# from echotorch.nn.linear.RRCell import RRCell


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


class SparseMatrixGenerator(nn.Module):
    def __init__(self, connectivity=1.0, spectral_radius=0.6, apply_spectral_radius=True,
                 scale=1.0, mean=0.0, std=1.0, minimum_edges=0):
        super(SparseMatrixGenerator, self).__init__()

        self.connectivity = connectivity,
        self.apply_spectral_radius = apply_spectral_radius,
        self.scale = scale,
        self.mean = mean,
        self.std = std,
        self.minimum_edges = minimum_edges
        self.spectral_radius_value = spectral_radius

    # Compute spectral radius of a square 2-D tensor
    def spectral_radius(self, m):
        """
        Compute spectral radius of a square 2-D tensor
        :param m: squared 2D tensor
        :return:
        """
        return torch.max(torch.abs(torch.linalg.eig(m)[0])).item()

    def generate(self, size, sparse=False, dtype=torch.float64):
        """
        Generate the matrix
        :param: Matrix size (row, column)
        :param: Data type to generate
        :return: Generated matrix
        """
        # Params
        # connectivity = self.get_parameter('connectivity')
        # mean = self.get_parameter('mean')
        # std = self.get_parameter('std')

        # Full connectivity if none
        if self.connectivity is None:
            w = torch.zeros(size, dtype=dtype)
            w = w.normal_(mean=self.mean[0], std=self.std[0])
        else:
            # Generate matrix with entries from norm
            w = torch.zeros(size, dtype=dtype)
            w = w.normal_(mean=self.mean[0], std=self.std[0])

            # Generate mask from bernoulli
            mask = torch.zeros(size, dtype=dtype)
            mask.bernoulli_(p=self.connectivity[0])

            # Add edges until minimum is ok
            while torch.sum(mask) < self.minimum_edges:
                # Random position at 1
                x = torch.randint(high=size[0], size=(1, 1))[0, 0].item()
                y = torch.randint(high=size[1], size=(1, 1))[0, 0].item()
                mask[x, y] = 1.0

            # Mask filtering
            w *= mask

        # Scale
        # w *= self.get_parameter('scale')

        # Set spectral radius
        # If two dim tensor, square matrix and spectral radius is available
        if w.ndimension() == 2 and w.size(0) == w.size(1) and self.apply_spectral_radius:
            # If current spectral radius is not zero
            if self.spectral_radius(w) > 0.0:
                w = (w / self.spectral_radius(w)) * self.spectral_radius_value
            else:
                warnings.warn("Spectral radius of W is zero (due to small size), spectral radius not changed")

        if sparse is True:
            return self.to_sparse(w)
        else:
            return w.float()

    # To sparse matrix
    @staticmethod
    def to_sparse(m):
        """
        To sparse matrix
        :param m:
        :return:
        """
        # Rows, columns and values
        rows = torch.LongTensor()
        columns = torch.LongTensor()
        values = torch.FloatTensor()

        # For each row
        for i in range(m.shape[0]):
            # For each column
            for j in range(m.shape[1]):
                if m[i, j] != 0.0:
                    rows = torch.cat((rows, torch.LongTensor([i])), dim=0)
                    columns = torch.cat((columns, torch.LongTensor([j])), dim=0)
                    values = torch.cat((values, torch.FloatTensor([m[i, j]])), dim=0)

        # Indices
        indices = torch.cat((rows.unsqueeze(0), columns.unsqueeze(0)), dim=0)

        return torch.sparse.FloatTensor(indices, values)


class EulerMatrixGenerator(nn.Module):
    def __init__(self, leaky_rate=0.03, n=40, c=None):
        super(EulerMatrixGenerator, self).__init__()
        setup_seed(1234)

        self.leaky_rate = leaky_rate
        self.n = n

        self.CN = 0.1
        self.c0 = 300
        self.crr = 0.8
        # self.crr = 0

        # #  Previous version of parameter, so I remove the changing of the parameter
        # self.cr = 100
        # self.c = self.c0 * torch.rand([n, n]) * self.cr
        # self.dc = -200 / n

        if c is None:
            self.c = self.c0 * torch.ones([n, n]).cuda()
            self.dc = -250 / n
            # self.dc = 0
            # self.dc = -10 / n
            for i in range(n):
                self.c[:, i] = self.c[:, i] + self.dc * (i - 1)
            self.c = self.c - self.crr * torch.rand([n, n]).cuda() * self.c
        else:
            self.c = c
        # self.dc = 0

        self.dt = 1.0
        # self.dt = 0.01
        self.dx = self.dt / self.CN * torch.max(torch.max(self.c)) * math.sqrt(2)
        self.dy = self.dx

        # k = 0.01 # original k = 0.1
        # k = k + 2.0 * torch.rand([n, n])
        # k = k / 10
        # dk = - 0.01 / n

        self.k = 0.1
        self.k = self.k + 2.0 * torch.rand([n, n])
        self.dk = - 0.1 / n
        # k = k / 100
        self.dk = self.dk / 100

        self.k = torch.zeros([n, n])
        if torch.cuda.is_available():
            self.k = self.k.cuda()

        self.k = self.k * 0.0
        self.dk = self.dk * 0.0
        self.kp = 0.0001

        # self.k_x = 0
        # self.k_x = self.k_x * torch.ones_like(self.c)
        # self.dk_x = 0
        #
        # self.k_y = 0
        # self.k_y = self.k_y * torch.ones_like(self.c)
        # self.dk_y = 0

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
            self.Nx1 = self.Nx1.cuda()
            self.Nxprime1 = self.Nxprime1.cuda()
            self.Ny1 = self.Ny1.cuda()
            self.Nxprime1 = self.Nxprime1.cuda()
            self.M1 = self.M1.cuda()
            self.Mprime1 = self.Mprime1.cuda()
            self.Rx1 = self.Rx1.cuda()
            self.Rx2 = self.Rx2.cuda()
            self.Sx1 = self.Sx1.cuda()
            self.Sx2 = self.Sx2.cuda()
            self.Ry1 = self.Ry1.cuda()
            self.Sy1 = self.Sy1.cuda()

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
            self.M = self.M.cuda()
            self.Mprime = self.Mprime.cuda()
            self.Nx = self.Nx.cuda()
            self.Nxprime = self.Nxprime.cuda()
            self.Ny = self.Ny.cuda()
            self.Nyprime = self.Nyprime.cuda()
            self.Rx = self.Rx.cuda()
            self.Sx = self.Sx.cuda()
            self.Ry = self.Ry.cuda()
            self.Sy = self.Sy.cuda()
            self.Minv = self.Minv.cuda()
            self.Nxinv = self.Nxinv.cuda()
            self.Nyinv = self.Nyinv.cuda()
            self.A = self.A.cuda()
            self.W = self.W.cuda()

        # self.A = torch.zeros([3*n*n, 3*n*n])
        self.dkx = torch.zeros_like(self.c).cuda()
        self.dky = torch.zeros_like(self.c).cuda()

        self.k_x = torch.zeros_like(self.dkx).cuda()
        self.k_y = torch.zeros_like(self.dky).cuda()

    def change_diagonal(self, matrix):
        diagonal = torch.diag(matrix)
        reciprocal = 1.0 / diagonal
        matrix.diagonal().copy_(reciprocal)
        return matrix

    def generate(self, n=40, global_update_k=0, eps_c=None, hidden_states=None, pos=None, neg=None):
        setup_seed(1234)
        # self.A = nn.init.sparse_(self.A, sparsity=0.1, std=0.01)
        # self.W = (self.A - (1 - self.leaky_rate) * torch.eye(n ** 2 * 3).cuda()) / self.leaky_rate

        if eps_c is not None:
            self.c = self.c * (1 + eps_c)
        if global_update_k == -1:
            self.k_x += 0.1
            self.k_y += 0.1
        elif global_update_k == 1:
            self.k_x -= 0.1
            self.k_y -= 0.1

        # self.k = 0.01
        # self.k = self.k + 0.2 * torch.rand([n, n])
        # self.dk = - 0.1 / n
        # # k = k / 100
        # self.dk = self.dk / 10000

        # self.k = 0.01
        # self.k = self.k - 0.2 * torch.rand([n, n])
        # self.dk = - 0.1 / n
        # self.dk = self.dk / 10000

        # self.k_x = 0
        # self.k_x = self.k_x * torch.ones_like(self.c)
        # self.dk_x = 0
        #
        # self.k_y = 0
        # self.k_y = self.k_y * torch.ones_like(self.c)
        # self.dk_y = 0


        # self.k_x = 0.01
        # self.k_x = self.k_x + 0.2 * torch.rand([n, n])
        # self.dk_x = - 0.1 / n
        # self.dk_x = self.dk / 100000
        #
        # self.k_y = 0.01
        # # self.k_y = self.k_y - 0.2 * torch.rand([n, n])
        # self.k_y = self.k_x
        # self.dk_y = - 0.1 / n
        # self.dk_y = self.dk_y / 100000

        # # best damping
        # self.k = -0.01
        # self.k = self.k - 0.2 * torch.rand([n, n])
        # self.dk = - 0.1 / n
        # self.dk = self.dk / 10000

        # self.k = -0.001
        # self.k = self.k - 0.002 * torch.rand([n, n])
        # self.dk = - 0.1 / n
        # # k = k / 100
        # self.dk = self.dk / 100000


        if pos is not None:
            if neg is not None:
                for l in range(len(pos)):
                    self.k_x[int(pos[l] / self.n), int(pos[l] % self.n)] -= 0.002
                    self.k_y[int(pos[l] / self.n), int(pos[l] % self.n)] -= 0.002
                    self.k_x[int(neg[l] / self.n), int(neg[l] % self.n)] += 0.002
                    self.k_y[int(neg[l] / self.n), int(neg[l] % self.n)] += 0.002
        if hidden_states is not None:
            hidden_states_size = (400, 4800)
            baseline_energy_size = 4800

            # Generate random hidden states and baseline energy for testing
            # hidden_states = torch.randn(hidden_states_size)
            # baseline_energy = torch.randn(baseline_energy_size)
            energy_list = []
            for i in range(10):
                save_path = f'/home/zhyuan/Desktop/ESN/timeserie_prediction/avg_states_1dim/avg_energy_{i}.pt'
                # save_path = f'/home/zhyuan/Desktop/ESN/timeserie_prediction/avg_states/avg_energy_tensor_{i}.pt'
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
            P_energy = torch.mean(torch.abs(freq_domain_data), dim=0)[:1600].cuda()

            P_indices = torch.arange(1600)
            baseline_P_energy = baseline_energy[P_indices].cuda()

            tau = 1000
            dt = 6

            # Calculate the exponential factor for integration
            exponential_factor = torch.exp(-torch.arange(1600 - 1).float() * dt / tau)

            exponential_factor = exponential_factor.cuda()

            # Perform the integration using the trapezoidal rule
            accumulated_ox = 0.5 * dt * torch.sum((ox[:, 0:1599] ** 2 + ox[:, 1:1600] ** 2) * exponential_factor)
            accumulated_oy = 0.5 * dt * torch.sum((oy[:, 0:1599] ** 2 + oy[:, 1:1600] ** 2) * exponential_factor)


            self.k_x += torch.where(P_energy <= baseline_P_energy, 0.000000003 * accumulated_ox, 0).reshape(self.n, self.n)
            self.k_y += torch.where(P_energy <= baseline_P_energy, 0.000000003 * accumulated_oy, 0).reshape(self.n, self.n)
            # self.k_x -= torch.where(P_energy >= baseline_P_energy, 0.0000003 * accumulated_ox, 0).reshape(self.n, self.n)
            # self.k_y -= torch.where(P_energy >= baseline_P_energy, 0.0000003 * accumulated_oy, 0).reshape(self.n, self.n)
            #
            ## Add positive value everywhere in kx and ky
            # average_baseline_threshold = torch.mean(baseline_P_energy)
            #
            # if torch.mean(P_energy) > average_baseline_threshold:
            #     self.k_x += torch.where(P_energy < baseline_P_energy, 0.0000003 * accumulated_ox, 0).reshape(self.n, self.n)
            #     self.k_y += torch.where(P_energy < baseline_P_energy, 0.0000003 * accumulated_oy, 0).reshape(self.n, self.n)
            #     self.k_x = self.k_x.reshape(self.n, self.n)
            #     self.k_y = self.k_y.reshape(self.n, self.n)


        # else:
        #     self.k_x = torch.zeros_like(self.k_x).cuda()
        #     self.k_y = torch.zeros_like(self.k_y).cuda()

        for i in range(n):
            self.M1[i, i] = 1 / self.dt - self.kp / 2
            self.Mprime1[i, i] = 1 / self.dt + self.kp / 2

        for i in range(1, self.n + 1):
            # if dk != 0:
            for ii in range(1, self.n + 1):
                self.Nx1[ii - 1, ii - 1] = 1 / self.dt + (
                            self.k_x[ii - 1, i - 1] + self.dkx[ii - 1, i - 1] * (i - 1)) / 2
                self.Nxprime1[ii - 1, ii - 1] = 1 / self.dt - (
                            self.k_x[ii - 1, i - 1] + self.dkx[ii - 1, i - 1] * (i - 1)) / 2
                self.Ny1[ii - 1, ii - 1] = 1 / self.dt + (
                            self.k_y[ii - 1, i - 1] + self.dky[ii - 1, i - 1] * (i - 1)) / 2
                self.Nyprime1[ii - 1, ii - 1] = 1 / self.dt - (
                            self.k_y[ii - 1, i - 1] + self.dky[ii - 1, i - 1] * (i - 1)) / 2
                # self.Nx1[ii - 1, ii - 1] = 1 / self.dt + (self.k_x[ii - 1, i - 1] + self.dk_x * (i - 1)) / 2
                # self.Nxprime1[ii - 1, ii - 1] = 1 / self.dt - (self.k_x[ii - 1, i - 1] + self.dk_x * (i - 1)) / 2
                # self.Ny1[ii - 1, ii - 1] = 1 / self.dt + (self.k_y[ii - 1, i - 1] + self.dk_y * (i - 1)) / 2
                # self.Nyprime1[ii - 1, ii - 1] = 1 / self.dt - (self.k_y[ii - 1, i - 1] + self.dk_y * (i - 1)) / 2
                # self.Nx1[ii - 1, ii - 1] = 1 / self.dt + (self.k[ii - 1, i - 1] + self.dk * (i - 1)) / 2
                # self.Nxprime1[ii - 1, ii - 1] = 1 / self.dt - (self.k[ii - 1, i - 1] + self.dk * (i - 1)) / 2
                # self.Ny1[ii - 1, ii - 1] = 1 / self.dt + (self.k[ii - 1, i - 1] + self.dk * (i - 1)) / 2
                # self.Nyprime1[ii - 1, ii - 1] = 1 / self.dt - (self.k[ii - 1, i - 1] + self.dk * (i - 1)) / 2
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

        # Minv = np.linalg.inv(M)
        # Nxinv = np.linalg.inv(Nx)
        # Nyinv = np.linalg.inv(Ny)

        # A = np.vstack([
        #     np.hstack([Minv @ Mprime + Minv @ Rx @ Nxinv @ Sx + Minv @ Ry @ Nyinv @ Sy, Minv @ Rx @ Nxinv @ Nxprime,
        #                Minv @ Ry @ Nyinv @ Nyprime]),
        #     np.hstack([Nxinv @ Sx, Nxinv @ Nxprime, np.zeros((n ** 2, n ** 2))]),
        #     np.hstack([Nyinv @ Sy, np.zeros((n ** 2, n ** 2)), Nyinv @ Nyprime])
        # ])
        self.Minv = torch.inverse(self.M)
        self.Nxinv = torch.inverse(self.Nx)
        self.Nyinv = torch.inverse(self.Ny)

        self.A = torch.vstack([
            torch.hstack([self.Minv @ self.Mprime + self.Minv @ self.Rx @ self.Nxinv @ self.Sx + self.Minv @ self.Ry @ self.Nyinv @ self.Sy,
                          self.Minv @ self.Rx @ self.Nxinv @ self.Nxprime,
                          self.Minv @ self.Ry @ self.Nyinv @ self.Nyprime]),
            torch.hstack(
                [self.Nxinv @ self.Sx, self.Nxinv @ self.Nxprime, torch.zeros((n ** 2, n ** 2), dtype=torch.float).cuda()]),
            torch.hstack(
                [self.Nyinv @ self.Sy, torch.zeros((n ** 2, n ** 2), dtype=torch.float).cuda(), self.Nyinv @ self.Nyprime])
        ])

        # self.A = torch.t(self.A)


        # A = torch.FloatTensor(A)
        self.W = (self.A - (1 - self.leaky_rate) * torch.eye(n ** 2 * 3).cuda()) / self.leaky_rate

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
        # exit()
        return self.A, self.W, self.c, self.k



def normalize(tensor):
    tensor_min = tensor.min(dim=1, keepdim=True)[0]
    tensor_max = tensor.max(dim=1, keepdim=True)[0]
    tensor_clamp = torch.clamp(tensor, tensor_min, tensor_max)
    tensor_norm = (tensor_clamp - tensor_min) / (tensor_max - tensor_min)
    return tensor_norm

def cosine_similarity_loss(predicted, target):
    predicted_normalized = F.normalize(predicted, dim=0)
    target_normalized = F.normalize(target, dim=0)
    similarity = torch.sum(predicted_normalized * target_normalized, dim=0)
    return -torch.mean(similarity)

def piecewise_function(x):
    # Create an output tensor to store the results
    output = torch.zeros_like(x)

    # Compute for x > 0
    mask_positive = x > 0
    output[mask_positive] = torch.min(torch.exp(x[mask_positive]), x[mask_positive] + 200)

    # Compute for x < 0
    mask_negative = x < 0
    output[mask_negative] = torch.exp(x[mask_negative])

    return output

def integral(y, dt, tau):
    """
    Compute the integral using the trapezoidal rule.
    y: The function values at sampled times.
    dt: Time step between samples.
    tau: Time constant.
    """

    # if torch.exp(y) >

    t = torch.arange(0, y.size(0), 1)
    # integrand = torch.exp(y.detach().cpu()) * torch.exp(-t / tau)
    integrand = piecewise_function(y.detach().cpu()) * torch.exp(-t / tau)

    # Using trapezoidal rule for integration
    integral_value = torch.log(torch.sum((integrand[:-1] + integrand[1:]) * 1 / 2.0))

    return integral_value

def activation_f(x):
    # return np.log(1 + np.exp(x))
    # return x**2*np.tanh(x)
    # return 1/(1 + np.exp(-x))*np.tanh(x)
    # return (1 - 1.5 / (2 + x ** 2))*torch.tanh(x)
    return torch.tanh(x)

def detect_non_empty_zero_regions(time_series):
    zero_regions = []
    in_zero_region = False
    start_idx = None

    for i, value in enumerate(time_series):
        if value < 1:
            if not in_zero_region:
                start_idx = i
                in_zero_region = True
        else:
            if in_zero_region:
                if start_idx != i - 1:  # Exclude zero regions with no beats
                    zero_regions.append((start_idx, i))
                in_zero_region = False

    return zero_regions


def generate_negative_sine_wave(length, frequency, amplitude):
    x = torch.linspace(0, 2 * torch.pi, length)
    return -amplitude * torch.sin(frequency * x)

def replace_zero_regions_with_sine_wave(time_series, zero_regions, frequency=1, amplitude=1):
    modified_series = time_series.clone()
    for start, end in zero_regions:
        if start > 0 and end < len(time_series) - 1:  # Ensure we have non-zero regions on both sides
            sine_wave = generate_negative_sine_wave(end - start, frequency, amplitude)
            modified_series[start:end] = sine_wave
    return modified_series


def connected_components_labeling_1d(binary_tensor):
    labeled_tensor = torch.zeros_like(binary_tensor)
    current_label = 1
    in_component = False

    for i in range(binary_tensor.size(0)):
        if binary_tensor[i] == 1:
            if not in_component:
                in_component = True
                current_label += 1
            labeled_tensor[i] = current_label
        else:
            in_component = False

    return labeled_tensor



def generate_reference_signal(interval, sequence_length):
    """
    Generates a binary signal with ones placed at specified intervals.

    Args:
    - interval (int): The interval between two consecutive ones.
    - sequence_length (int): The length of the output signal.

    Returns:
    - torch.Tensor: The generated binary signal of shape (sequence_length,).
    """
    # Initialize the signal tensor with zeros
    signal = torch.zeros(sequence_length, dtype=torch.int32)

    # Set ones at specified intervals
    signal[::interval + 1] = 1

    return signal

class EuSN_human_behavoir(nn.Module):
    def __init__(self, input_dim, n_reservoir1, n_reservoir2, n_out, connectivity=0.1, spectral_radius=0.6,
                 leaky_rate1=0.03, leaky_rate2=0.7, downsample_factor=40, prediction_horizon=5, mask_state=True, eval_state=True):
        super(EuSN_human_behavoir, self).__init__()

        self.input_dim = input_dim
        self.n_reservoir1 = n_reservoir1
        self.n_reservoir2 = n_reservoir2
        self.n_out = n_out
        self.connectivity = connectivity
        self.spectral_radius = spectral_radius
        self.leaky_rate1 = leaky_rate1
        self.leaky_rate2 = leaky_rate2
        self.downsample_factor = downsample_factor
        self.prediction_horizon = prediction_horizon
        self.output_learning_rate = 0.01
        self.momentum = 0.001
        self.shift_time = 200
        self.mask_state = mask_state
        self.eval_state = eval_state

        self.n = int(math.sqrt(int(self.n_reservoir1 / 3)))

        # random
        weight_generator = SparseMatrixGenerator(connectivity=self.connectivity, spectral_radius=self.spectral_radius,
                                                 apply_spectral_radius=True,
                                                 scale=1.0, mean=0.0, std=1.0, minimum_edges=0)

        self.w_weight_generator = EulerMatrixGenerator(leaky_rate=self.leaky_rate1)
        # self.w_weight_generator = SparseMatrixGenerator(connectivity=self.connectivity,
        #                                               spectral_radius=self.spectral_radius, apply_spectral_radius=True,
        #                                               scale=1.0, mean=0.0, std=0.000001, minimum_edges=0)

        # self.Win1 = weight_generator.generate((input_dim * 2, n_reservoir1))
        self.Win1 = weight_generator.generate((input_dim, n_reservoir1))
        nn.init.xavier_uniform_(self.Win1)

        self.Win2 = weight_generator.generate((1, n_reservoir1))
        nn.init.xavier_uniform_(self.Win2)

        self.W_fb = weight_generator.generate((input_dim, n_reservoir1))
        nn.init.xavier_uniform_(self.W_fb)



        self.epskx = torch.zeros([self.n * self.n, 1])
        self.epsky = torch.zeros([self.n * self.n, 1])
        self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n)
        _, self.W_res2, _, _ = self.w_weight_generator.generate(n=self.n, global_update_k=-1)

        self.b_res1 = torch.randn([n_reservoir1, 1])
        nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
        self.b_res1 = self.b_res1.squeeze(-1)

        self.output_layer_size = 100

        self.W_out = torch.randn(n_out, int(self.n_reservoir1/3))
        self.W_out_stick = torch.randn(n_out, int(self.n_reservoir1/3))
        # self.W_out_1 = torch.randn(self.output_layer_size, int(self.n_reservoir1/3))
        self.W_out_affect = torch.randn(1, int(self.n_reservoir1/3))
        nn.init.xavier_uniform_(self.W_out)
        nn.init.xavier_uniform_(self.W_out_stick)
        nn.init.xavier_uniform_(self.W_out_affect)
        # nn.init.xavier_uniform_(self.W_out_1)
        # nn.init.xavier_uniform_(self.W_out_2)

        self.Win1[:, 40:] = 0
        # self.Win2[:, 40:] = 0
        # self.Win1[:, :1600-40] = 0
        # self.Win1[:, 1600:] = 0

        if torch.cuda.is_available():
            self.Win1 = self.Win1.cuda()
            self.Win2 = self.Win2.cuda()
            self.W_fb = self.W_fb.cuda()
            self.W_res1 = self.W_res1.cuda()
            self.W_res2 = self.W_res2.cuda()
            self.b_res1 = self.b_res1.cuda()
            self.W_out = self.W_out.cuda()
            self.W_out_stick = self.W_out_stick.cuda()
            self.W_out_affect = self.W_out_affect.cuda()

        self.leaky_rate = leaky_rate1

    def change_diagonal(self, matrix):
        diagonal = torch.diag(matrix)
        reciprocal = 1.0 / diagonal
        matrix.diagonal().copy_(reciprocal)
        return matrix


    def smape_loss(self, output, target):

        nonzero_mask = target != 0
        target = target[nonzero_mask]
        output = output[nonzero_mask]

        numerator = torch.abs(output - target)
        denominator = torch.abs(output) + torch.abs(target)
        elementwise_smape = torch.div(numerator, denominator)

        nan_mask = torch.isnan(elementwise_smape)
        loss = elementwise_smape[~nan_mask].mean() * 200

        return loss

    def update_c(self, eps_c=0):
        self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n, eps_c=eps_c)

    def update_c_k(self, eps_c=0, global_update_k_state=0, hidden_states=None, pos=None, neg=None):
        self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n,
                                                                               global_update_k=global_update_k_state,
                                                                               eps_c=eps_c, hidden_states=hidden_states,
                                                                               pos=pos, neg=neg)

    # def update_k(self, eps_k=0):
    #     self.c *= 1 + eps_k
    #     self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n, eps_c=eps_c)

    def task_metalearn(self, input_data, target_data_0, target_data_1, update_time_step, update_lr, update_lr_2, update_state):
        """ Perform gradient descent for one task in the meta-batch. """
        num_updates = 10
        # update_lr = 0.1
        # update_lr_2 = 0.05
        loss = 0
        if update_state:
            for j in range(num_updates - 1):
                # output, output_affected = self.forward_meta(input_data, seq_len=update_time_step)
                #
                # loss_1 = nn.MSELoss()(output[:, 0], target_data_0[:, 0])
                # grads_1 = torch.autograd.grad(loss_1, self.W_out_stick, create_graph=True)
                # self.W_out_stick = torch.nn.Parameter(self.W_out_stick - update_lr * grads_1[0])
                #
                #
                # loss_2 = nn.MSELoss()(output_affected[:, 0], target_data_1[:, 0])
                # grads_2 = torch.autograd.grad(loss_2, self.W_out_affect, create_graph=True)
                # self.W_out_affect = torch.nn.Parameter(self.W_out_affect - update_lr_2 * grads_2[0])

                output = self.forward_meta(input_data, seq_len=update_time_step)

                loss_1 = nn.MSELoss()(output[:, 0], target_data_0[:, 0])
                grads_1 = torch.autograd.grad(loss_1, self.W_out_stick, create_graph=True)
                self.W_out_stick = torch.nn.Parameter(self.W_out_stick - update_lr * grads_1[0])

                output = self.forward_meta(input_data, seq_len=update_time_step)

                loss_2 = nn.MSELoss()(output[:, 0], target_data_1[:, 0])
                grads_2 = torch.autograd.grad(loss_2, self.W_out_stick, create_graph=True)
                self.W_out_stick = torch.nn.Parameter(self.W_out_stick - update_lr_2 * grads_2[0])
        return loss

    def task_metalearn_init(self, input_data, target_data_0, target_data_1, update_time_step, update_state):
        """ Perform gradient descent for one task in the meta-batch. """
        num_updates = 10
        update_lr = 0.1
        loss = 0
        if update_state:
            for j in range(num_updates - 1):
                # output, output_affected = self.forward_meta(input_data, seq_len=update_time_step)
                #
                # loss_1 = nn.MSELoss()(output[:, 0], target_data_0[:, 0])
                # grads_1 = torch.autograd.grad(loss_1, self.W_out_stick, create_graph=True)
                # self.W_out_stick = torch.nn.Parameter(self.W_out_stick - update_lr * grads_1[0])
                #
                #
                # loss_2 = nn.MSELoss()(output_affected[:, 0], target_data_1[:, 0])
                # grads_2 = torch.autograd.grad(loss_2, self.W_out_affect, create_graph=True)
                # self.W_out_affect = torch.nn.Parameter(self.W_out_affect - update_lr_2 * grads_2[0])

                output = self.forward_meta(input_data, seq_len=update_time_step)

                # loss_1 = nn.MSELoss()(output[:, 0], target_data_0[:, 0])
                loss_1 = nn.MSELoss()(output, target_data_0)
                grads_1 = torch.autograd.grad(loss_1, self.W_out_stick, create_graph=True)
                self.W_out_stick = torch.nn.Parameter(self.W_out_stick - update_lr * grads_1[0])

                # output = self.forward_meta(input_data, seq_len=update_time_step)
                #
                # loss_2 = nn.MSELoss()(output[:, 0], target_data_1[:, 0])
                # grads_2 = torch.autograd.grad(loss_2, self.W_out_stick, create_graph=True)
                # self.W_out_stick = torch.nn.Parameter(self.W_out_stick - update_lr_2 * grads_2[0])
        return loss




    def forward_meta(self, input_data, seq_len):
        # batch_size = input_data.size(0)
        # seq_len = input_data.size(1)
        # seq_len = 400

        # input_data = input_data.reshape(-1, self.input_dim)

        # self.Win1[:, 40:] = 0
        # self.Win2[:, 40:] = 0
        # self.Win2[:, :1600-40] = 0
        # self.Win2[:, 1600:] = 0

        # eval state
        # target_data = target_data.reshape(-1, self.input_dim)
        x1 = torch.zeros(seq_len, self.n_reservoir1)
        x_mask = torch.zeros(seq_len, self.n_reservoir1)
        if torch.cuda.is_available():
            x1 = x1.cuda()
            x_mask = x_mask.cuda()

        updata_state = False

        eps_c_sum = 0
        eps_c_lst = []

        # for t in range(int(seq_len)):
        #
        #
        #     u = input_data[t, :]
        #
        #     if t % seq_len == 0:
        #         x1[t, :] = self.leaky_rate1 * activation_f(u @ self.Win1 + self.b_res1)
        #     else:
        #         # self.b_res1 = torch.randn([self.n_reservoir1, 1])
        #         # nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
        #         # self.b_res1 = self.b_res1.squeeze(-1).cuda()
        #         x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * activation_f(u @ self.Win1 +
        #                                                                                          x1[t - 1,
        #                                                                                          :] @ self.W_res1 +
        #                                                                                          self.b_res1)

        # self.b_res2 = torch.randn([self.n_reservoir1, 1])
        # nn.init.sparse_(self.b_res2, sparsity=0.1, std=0.01)
        # self.b_res2 = self.b_res2.squeeze(-1).cuda()

        for t in range(seq_len):
            # u = input_data[t, :self.input_dim].detach()
            # mask = input_data[t, -1].detach()
            u = input_data[t, :].detach()
            # mask = input_mask[t, :].detach()

            if t == 0:
                x1[t, :] = self.leaky_rate1 * activation_f(u @ self.Win1 + self.b_res1)
                # x_mask[t, :] = self.leaky_rate1 * activation_f(mask.unsqueeze(0) @ self.Win2 + self.b_res1)
            else:
                # # Add some noise
                # self.b_res1 = torch.randn([self.n_reservoir1, 1])
                # nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
                # self.b_res1 = self.b_res1.squeeze(-1).cuda()

                x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * activation_f(
                    u @ self.Win1 + x1[t - 1, :] @ self.W_res1 + self.b_res1)

                # x_mask[t, :] = (1 - self.leaky_rate1) * x_mask[t - 1, :] + self.leaky_rate1 * activation_f(
                #     mask.unsqueeze(0) @ self.Win2 + x_mask[t - 1, :] @ self.W_res2 + self.b_res2)

        y_out_stick = x1[:, :int(self.n_reservoir1 / 3)] @ self.W_out_stick.t()
        # y_out_affect = x1[:, :int(self.n_reservoir1 / 3)] @ self.W_out_affect.t()
        # y_mask_out = x_mask[:, :int(self.n_reservoir1 / 3)] @ self.W_out_2.t()

        # y_out = y_out.reshape(seq_len, self.n_out)

        # return y_out, y_mask_out
        # return y_out_stick, y_out_affect
        return y_out_stick

    def forward(self, input_data, target_stick, target_affected, final_target, learning_rate_1, learning_rate_2, eval_state=False):
        batch_size = input_data.size(0)
        seq_len = input_data.size(1)

        # Calculate the new loss function
        dt = 6
        tau = 20000
        beta = math.exp(-dt / tau)
        alpha = 1.3
        gamma = 0.3

        # Initialize I1, I2, I3, I4 with zeros
        I1 = torch.zeros((batch_size, seq_len))
        I2 = torch.zeros((batch_size, seq_len))
        I3 = torch.zeros((batch_size, seq_len))
        I4 = torch.zeros((batch_size, seq_len))
        if torch.cuda.is_available():
            I1 = I1.cuda()
            I2 = I2.cuda()
            I3 = I3.cuda()
            I4 = I4.cuda()

        if eval_state is False:
            x1 = torch.zeros(batch_size, seq_len, self.n_reservoir1)
            # x_mask = torch.zeros(batch_size, seq_len, self.n_reservoir1)

            if torch.cuda.is_available():
                x1 = x1.cuda()
                # x_mask = x_mask.cuda()


            # layer1_size = (int(self.n_reservoir1 / 3), self.output_layer_size)
            layer1_size = (int(self.n_reservoir1 / 3), self.n_out)

            # Create two Linear layers
            w_out_layer1 = nn.Linear(in_features=layer1_size[0], out_features=self.n_out, bias=False)
            # w_out_layer2 = nn.Linear(in_features=layer1_size[0], out_features=1, bias=False)

            if torch.cuda.is_available():
                w_out_layer1 = w_out_layer1.cuda()
                # w_out_layer2 = w_out_layer2.cuda()
            optimizer_1 = optim.SGD(w_out_layer1.parameters(), lr=self.output_learning_rate, momentum=self.momentum)
            # optimizer_2 = optim.SGD(w_out_layer2.parameters(), lr=self.output_learning_rate, momentum=self.momentum)
            # criterion = nn.MSELoss()
            update_steps = 400
            self.W_out = w_out_layer1.weight
            # self.W_out_2 = w_out_layer2.weight
            # self.W_out_2 = w_out_layer2.weight

            criterion = nn.MSELoss()

            # self.output = RRCell(
            #     input_dim=int(self.n_reservoir1 / 3),
            #     output_dim=self.n_out,
            #     ridge_param=0.0,
            #     with_bias=False,
            #     learning_algo='inv',
            #     softmax_output=True,
            #     normalize_output=False
            # )
            with tqdm.tqdm(total=batch_size) as pbar:
                # eps_c = 0.5
                # self.A, self.W_res1 = self.update_c(A=self.A, eps_c=eps_c)

                for b in range(batch_size):
                    for t in range(seq_len):
                        # u = input_data[b,  t, :self.input_dim].detach()
                        # mask = input_data[b,  t, self.input_dim:].detach()
                        u = input_data[b, t, :].detach()
                        # mask = input_mask[b, t, :].detach()


                        if t == 0:
                            x1[b, t, :] = self.leaky_rate1 * activation_f(u @ self.Win1 + self.b_res1)
                            # x_mask[b, t, :] = self.leaky_rate1 * activation_f(mask @ self.Win2 + self.b_res1)
                        else:
                            # Add some noise
                            self.b_res1 = torch.randn([self.n_reservoir1, 1])
                            nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
                            self.b_res1 = self.b_res1.squeeze(-1).cuda()

                            self.b_res2 = torch.randn([self.n_reservoir1, 1])
                            nn.init.sparse_(self.b_res2, sparsity=0.1, std=0.01)
                            self.b_res2 = self.b_res2.squeeze(-1).cuda()

                            x1[b, t, :] = (1 - self.leaky_rate1) * x1[b, t - 1, :] + self.leaky_rate1 * activation_f(
                                u @ self.Win1 + x1[b, t - 1, :] @ self.W_res1 + self.b_res1)

                            # x_mask[b, t, :] = (1 - self.leaky_rate1) * x_mask[b, t - 1, :] + self.leaky_rate1 * activation_f(
                            #     mask @ self.Win2 + x_mask[b, t - 1, :] @ self.W_res2 + self.b_res2)


                    pbar.update(1)

                in_feature_basic = x1[:, :, :int(self.n_reservoir1 / 3)].detach()
                out_basic = w_out_layer1(in_feature_basic)
                loss_basic = criterion(out_basic, target_data)
                optimizer_1.zero_grad()
                loss_basic.backward()
                optimizer_1.step()

                # in_feature_mask = x_mask[:, :, :int(self.n_reservoir1 / 3)].detach()
                # out_mask = w_out_layer2(in_feature_mask)
                # loss_mask = criterion(out_mask, target_mask)
                # optimizer_2.zero_grad()
                # loss_mask.backward()
                # optimizer_2.step()
            # self.W_out = w_out_layer.weight

            # y_out = x1[:, :, 40:80] @ self.W_out.t()
            # y_out = torch.relu(x1[:, :, :int(self.n_reservoir1/3)] @ self.W_out.t())


            # in_feature = x1[:, :, :int(self.n_reservoir1 / 3)]
            # # y_out = x1[:, :, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
            # y_out = in_feature @ self.W_out_1.t()
            # # y_out = x1[:, :, :int(self.n_reservoir1 / 3)] @ self.output.w_out.t().cuda()
            # y_out = y_out.view(batch_size, seq_len, self.n_out)


            # in_feature = x_mask[:, :, :int(self.n_reservoir1 / 3)]
            # # y_out = x1[:, :, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
            # y_out_mask = in_feature @ self.W_out_2.t()
            # # y_out = x1[:, :, :int(self.n_reservoir1 / 3)] @ self.output.w_out.t().cuda()
            # y_out_mask = y_out_mask.view(batch_size, seq_len, self.n_out)

            # return y_out, x1.reshape(batch_size, seq_len, -1)
        else:
            # eval state
            # for i in range(len(target_data)):
            #     for j in range(target_data.size(-1)):
            #         # zero_regions = self.detect_non_empty_zero_regions(target_data[i, j])
            #         zero_regions = detect_non_empty_zero_regions(target_data[i, :, j])
            #         # target_data[i, j] = self.replace_zero_regions_with_sine_wave(time_series=target_data[i, j], zero_regions=zero_regions, frequency=0.5, amplitude=60)
            #         target_data[i, :,  j] = replace_zero_regions_with_sine_wave(time_series=target_data[i, :, j], zero_regions=zero_regions, frequency=0.5, amplitude=80)
            # for i in range(len(target_mask)):
            #     for j in range(target_mask.size(-1)):
            #         # zero_regions = self.detect_non_empty_zero_regions(target_data[i, j])
            #         zero_regions = detect_non_empty_zero_regions(target_mask[i, :, j])
            #         # target_data[i, j] = self.replace_zero_regions_with_sine_wave(time_series=target_data[i, j], zero_regions=zero_regions, frequency=0.5, amplitude=60)
            #         target_mask[i, :,  j] = replace_zero_regions_with_sine_wave(time_series=target_mask[i, :, j], zero_regions=zero_regions, frequency=0.5, amplitude=80)

            x1 = torch.zeros(batch_size, seq_len, self.n_reservoir1)
            x_mask = torch.zeros(batch_size, seq_len, self.n_reservoir1)
            if torch.cuda.is_available():
                x1 = x1.cuda()
                x_mask = x_mask.cuda()


            update_steps = 1000
            update_k_steps = 1000

            '''# Calculate the new loss function
            # dt = 6
            # tau = 20000
            # beta = math.exp(-dt / tau)
            beta = 1
            alpha = 1.3
            gamma = 0.3

            alpha_1 = 1
            alpha_2 = 1
            gamma = 0.3

            delta = 0

            y_predicted = torch.zeros_like(input_data.reshape(-1, self.input_dim))
            y_predicted_early = torch.zeros_like(input_data.reshape(-1, self.input_dim))
            y_predicted_late = torch.zeros_like(input_data.reshape(-1, self.input_dim))

            target_data_norm = torch.zeros_like(target_data)

            I1 = y_predicted_early[:, 0].clone()
            I2 = y_predicted_late[:, 0].clone()
            I3 = y_predicted_early[:, 1].clone()
            I4 = y_predicted_late[:, 1].clone()

            I2_diff = torch.zeros_like(I2)
            I4_diff = torch.zeros_like(I4)

            I1_max = 0
            I2_max = 0
            I3_max = 0
            I4_max = 0

            norm_1 = torch.zeros_like(I1)
            norm_2 = torch.zeros_like(I2)
            norm_3 = torch.zeros_like(I3)
            norm_4 = torch.zeros_like(I4)
            norm_1_target = torch.zeros_like(I1)
            norm_2_target = torch.zeros_like(I2)
            norm_3_target = torch.zeros_like(I3)
            norm_4_target = torch.zeros_like(I4)'''


            # eps_c = -0.1
            # self.update_c(eps_c=eps_c)

            updata_state = False
            update_k_state = False
            self.update_output = True
            increase_interval_state = True
            skip_peak_state = False
            input_continue_state = False
            increase_after_1st_stop_state = False
            complicated_skip_peak_state = False
            feedback_time = 0
            want_fb = True

            larger_count = 0
            skip_count = 0
            continue_count = 0
            increase_after_1st_stop_count = 0
            complicated_skip_peak_count = 0

            eps_c_sum = 0
            eps_c_lst = []

            target_data = target_stick

            y_out_tensor = torch.zeros_like(target_data[:, :, :self.input_dim])
            y_out_tensor_stick = torch.zeros_like(target_data[:, :, :self.input_dim])
            y_out_tensor_affect = torch.zeros_like(target_data[:, :, :self.input_dim])
            y_mask_out_tensor = torch.zeros_like(target_data[:, :, -1])
            stop_flag_lst = []
            stop_flag_lst.append(0)
            loss_lst = []
            # replaced_input = torch.zeros_like(input_data)
            replaced_input = input_data.clone().detach()
            # feedback_input = input_data.clone().detach()
            feedback_input = torch.zeros_like(input_data)
            # replaced_input = input_data
            after_stop_reference = input_data.clone().detach()
            target_sin = after_stop_reference.clone().detach()

            # target_stick_on_0 = torch.zeros_like(target_data).cuda()
            # target_affected_by_1 = torch.zeros_like(target_data).cuda()
            target_stick_on_0 = target_stick
            target_affected_by_1 = target_affected

            self.W_out_stick = nn.Parameter(self.W_out.detach())
            self.W_out_affect = nn.Parameter(self.W_out.detach())

            layer_stick = nn.Linear(int(self.n_reservoir1 / 3), 2, bias=False)
            layer_affected = nn.Linear(int(self.n_reservoir1 / 3), 2, bias=False)
            layer_stick.weight = self.W_out_stick
            layer_affected.weight = self.W_out_affect

            # w_out_combination_layer = nn.Linear(in_features=2, out_features=1, bias=False)
            # w_out_combination_layer.weight = torch.nn.Parameter(torch.tensor([0.5, 1.5]))

            if torch.cuda.is_available():
                layer_stick = layer_stick.cuda()
                layer_affected = layer_affected.cuda()
                # w_out_combination_layer = w_out_combination_layer.cuda()

            # all_parameters = list(layer_stick.parameters()) + list(layer_affected.parameters()) + list(
            #     w_out_combination_layer.parameters())
            #
            # # optimizer_combination = optim.SGD(all_parameters, lr=self.output_learning_rate, momentum=self.momentum)
            # optimizer_combination = optim.SGD(w_out_combination_layer.parameters(), lr=self.output_learning_rate, momentum=self.momentum)
            a1 = nn.Parameter(torch.tensor(1.0, requires_grad=True))
            a2 = nn.Parameter(torch.tensor(0.0, requires_grad=True))

            # Ensure both parameters are positive
            a1.data = torch.abs(a1.data)
            a2.data = torch.abs(a2.data)

            # # Define your outputs and target
            # output_stick = torch.randn((batch_size, output_size), requires_grad=False)
            # output_affected = torch.randn((batch_size, output_size), requires_grad=False)
            # target_output = torch.randn((batch_size, output_size), requires_grad=False)

            # Set up your loss function, e.g., Mean Squared Error (MSE)
            criterion = nn.MSELoss()

            # Set up your optimizer
            optimizer = optim.SGD([a1, a2], lr=0.01)




            for b in range(batch_size):
                t_flag = 0
                detect_last_peak = True
                for t in range(seq_len):
                    # u = input_data[b, t, :self.input_dim].detach()
                    # mask = input_data[b, t, -1].detach()
                    # u = input_data[b, t, :].detach()
                    u = replaced_input[b, t, :].detach()
                    # mask = input_mask[b, t, :].detach()

                    if t == 0:
                        x1[b, t, :] = self.leaky_rate1 * activation_f(u @ self.Win1 + self.b_res1)
                        # x_mask[b, t, :] = self.leaky_rate1 * activation_f(mask.unsqueeze(-1) @ self.Win2 + self.b_res1)
                    else:
                        # Add some noise
                        self.b_res1 = torch.randn([self.n_reservoir1, 1])
                        nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
                        self.b_res1 = self.b_res1.squeeze(-1).cuda()

                        # self.b_res2 = torch.randn([self.n_reservoir1, 1])
                        # nn.init.sparse_(self.b_res2, sparsity=0.1, std=0.01)
                        # self.b_res2 = self.b_res2.squeeze(-1).cuda()

                        x1[b, t, :] = (1 - self.leaky_rate1) * x1[b, t - 1, :] + self.leaky_rate1 * activation_f(
                            u @ self.Win1 + x1[b, t - 1, :] @ self.W_res1 + self.b_res1)

                        # x_mask[b, t, :] = (1 - self.leaky_rate1) * x_mask[b, t - 1,
                        #                                            :] + self.leaky_rate1 * activation_f(
                        #     mask.unsqueeze(-1) @ self.Win2 + x_mask[b, t - 1, :] @ self.W_res2 + self.b_res2)



                        # if target_mask[b, t, :] > 20 and update_k_state:
                        #     if t_flag == 0:
                        #         # self.update_c_k(global_update_k_state=1)
                        #         x1[b, t, :] = (1 - self.leaky_rate1) * x1[b, t - 1, :] + self.leaky_rate1 * activation_f(
                        #             u @ self.Win1 + x1[b, t - 1, :] @ self.W_res2 + self.b_res1)
                        #         t_flag += 1
                        #     elif t_flag >= 70:
                        #         # self.update_c_k(global_update_k_state=-1)
                        #         t_flag = 0
                        #         x1[b, t, :] = (1 - self.leaky_rate1) * x1[b, t - 1,
                        #                                                :] + self.leaky_rate1 * activation_f(
                        #             u @ self.Win1 + x1[b, t - 1, :] @ self.W_res1 + self.b_res1)
                        #     else:
                        #         t_flag += 1
                        #         x1[b, t, :] = (1 - self.leaky_rate1) * x1[b, t - 1,
                        #                                                :] + self.leaky_rate1 * activation_f(
                        #             u @ self.Win1 + x1[b, t - 1, :] @ self.W_res2 + self.b_res1)
                    # ref_stop_time = 1000
                    # if t > ref_stop_time:    # replace it with 30s in human experiments data
                    #     # 1 find the last pick in the reference (feature 0) (DONE!)
                    #     # 2 set a flag to determine stick on feature 0's reference or interact with feature 1
                    #     # 3* calculate the MSE between feature 0's reference and feature 0's output
                    #     # 3* calculate the MSE between feature 1's output and feature 0's output
                    #     # 4 set two optimizers to get two sets of output weights for 3
                    #     # 5 add a second layer to combine the output from the two sets of output weights and
                    #     # optimize all the output weight by the target output (from .txt files)
                    #
                    #     reference_0_interval = 140
                    #     # # Step 1: Find indices of 1s
                    #     # indices_of_ones = (target_data[b, :, 0] == 1).nonzero(as_tuple=True)[0]
                    #     #
                    #     # # Step 2: Calculate intervals between the 1s
                    #     # reference_0_interval = torch.diff(indices_of_ones)[1]
                    #     #
                    #     # # Step 1: Identify the positions of ones
                    #     # ones_positions = (target_data[b, :, 0] == 1).nonzero().squeeze()
                    #     #
                    #     # # Step 2: Filter positions to ensure they are earlier than 3000
                    #     # valid_positions = ones_positions[ones_positions < 3000]
                    #     #
                    #     # # If there are no valid positions, handle this scenario (e.g., return None or an appropriate value)
                    #     # if len(valid_positions) == 0:
                    #     #     closest_position = None
                    #     # else:
                    #     #     # Step 3: Find the closest position to 3000
                    #     #     closest_position = valid_positions[torch.argmin(3000 - valid_positions)]
                    #     closest_position = ref_stop_time
                    #
                    #     if want_fb:
                    #         if y_out_tensor[b, t, 0] >= 0:
                    #             if t <= ref_stop_time:
                    #                 feedback_input[t + 33, 0] = y_out_tensor[self.last_peak_prediction, 0] / 10
                    #             else:
                    #                 feedback_input[t + 33, 0] = y_out_tensor[self.last_peak_prediction, 0]
                    #             feedback_time += 1
                    #
                    #     if t > ref_stop_time:
                    #         # train to stick on the feature 0's reference
                    #         reference_0_continuation = generate_reference_signal(reference_0_interval, seq_len - ref_stop_time)
                    #         target_stick_on_0[b, :closest_position, 0] = target_data[b, :closest_position, 0]
                    #         target_stick_on_0[b, closest_position:, 0] = reference_0_continuation
                    #
                    #         # train to stick on the feature 0's reference
                    #         target_affected_by_1[b, :closest_position, 0] = target_data[b, :closest_position, 0]
                    #         target_affected_by_1[b, t, 0] = y_out_tensor[b, t, 1]

                    if want_fb:
                        if y_out_tensor[b, t-1, 0] > 0:
                            if t + 32 < seq_len-40:
                                if t > 30000/6:
                                    #     replaced_input[b, t + 33, 0] = y_out_tensor[b, t, 0] / 20
                                    # else:
                                    replaced_input[b, t + 32, 0] = y_out_tensor[b, t-1, 0] * 2

                    in_feature = x1[b, t, :int(self.n_reservoir1 / 3)].clone()
                    y_out_tensor_stick[b, t, :] = in_feature @ self.W_out_stick.t()
                    # y_out_tensor_affect[b, t, :] = in_feature @ self.W_out_affect.t()

                    # y_out_tensor[b, t, 0] = a1 * y_out_tensor_stick[b, t, 0].unsqueeze(0) + a2 * y_out_tensor_affect[b, t, 0].unsqueeze(0)
                    y_out_tensor[b, t, 0] = y_out_tensor_stick[b, t, 0].unsqueeze(0)

                    tau = t/seq_len
                    # lr1 = 0.001 * np.exp(-1 * tau)
                    # lr2 = 0.0001 * np.exp(-1 * tau)
                    lr1 = learning_rate_1 * np.exp(-1 * tau)
                    lr2 = learning_rate_2 * np.exp(-1 * tau)




                    if t % update_steps == 0 and t / update_steps != 0:
                        if t < 30000/6:
                            self.task_metalearn_init(replaced_input[b, t - update_steps:t],
                                                target_data_0=target_stick_on_0[b, t - update_steps:t],
                                                target_data_1=target_affected_by_1[b, t - update_steps:t],
                                                update_time_step=update_steps, update_state=self.update_output)
                        else:
                            self.task_metalearn(replaced_input[b, t - update_steps:t],
                                                target_data_0=target_stick_on_0[b, t - update_steps:t],
                                                target_data_1=target_affected_by_1[b, t - update_steps:t],
                                                update_time_step=update_steps, update_lr=lr1, update_lr_2=lr2,
                                                update_state=self.update_output)

                        # if t > 30000/6:
                        #     # Training loop
                        #     num_epochs = 3
                        #     output_stick = y_out_tensor_stick[b, t-update_steps:t, 0]
                        #     output_affect = y_out_tensor_affect[b, t-update_steps:t, 0]
                        #     for epoch in range(num_epochs):
                        #         # Calculate the final_output using the weighted sum
                        #         final_output = a1 * output_stick + a2 * output_affect
                        #
                        #         # Calculate the loss
                        #         loss = criterion(final_output, final_target[b, t-update_steps:t])
                        #
                        #         # Zero gradients, backward pass, and optimization step
                        #         optimizer.zero_grad()
                        #         loss.backward(retain_graph=True)
                        #         optimizer.step()
                        #
                        #         # Normalize the parameters to satisfy the constraint a1 + a2 = 1
                        #         with torch.no_grad():
                        #             total = a1 + a2
                        #             a1.div_(total)
                        #             a2.div_(total)
                        #             print(a1, a2)

                        # num_updates = 10
                        # update_lr = 0.1
                        # for j in range(num_updates - 1):
                        #     output_stick = y_out_tensor_stick[b, t-update_steps:t, 0]
                        #     output_affect = y_out_tensor_affect[b, t-update_steps:t, 0]
                        #
                        #     y_out_final = w_out_combination_layer(torch.cat([output_stick.unsqueeze(0), output_affect.unsqueeze(0)], dim=0).t()).squeeze(-1)
                        #
                        #     loss_1 = nn.MSELoss()(y_out_final, target_data[b, t-update_steps:t, 0])
                        #     w_out_combination_layer.zero_grad()
                        #     grads_1 = torch.autograd.grad(loss_1, w_out_combination_layer.weight, create_graph=True)
                        #     # Apply layer normalization to the gradients
                        #     # normalized_grads = torch.nn.functional.layer_norm(grads_1[0].unsqueeze(0),
                        #     #                                                   normalized_shape=(1,)).squeeze(0)
                        #     normalized_weight = torch.nn.functional.layer_norm(w_out_combination_layer.weight,
                        #                                                        normalized_shape=w_out_combination_layer.weight.shape)
                        #     w_out_combination_layer.weight = torch.nn.Parameter(
                        #         normalized_weight - update_lr * grads_1[0])
                        #     # w_out_combination_layer.weight = torch.nn.Parameter(w_out_combination_layer.weight - update_lr * grads_1[0])
                        #
                        #
                        # self.task_metalearn(replaced_input[b, t-update_steps:t],
                        #                     target_data_0=target_stick_on_0[b, t-update_steps:t],
                        #                     target_data_1=target_affected_by_1[b, t-update_steps:t],
                        #                     update_time_step=update_steps, update_state=self.update_output)


                        # out_combined = y_out_tensor[b, t-update_steps:t, :]
                        # loss_basic = nn.MSELoss()(out_combined, target_data[b, t-update_steps:t, :])
                        # optimizer_combination.zero_grad()
                        # loss_basic.backward()
                        # optimizer_combination.step()





                    '''if updata_state:
                        y_predicted[t] = x1[t, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
                        # y_predicted[t] = torch.clamp(x1[t, :int(self.n_reservoir1 / 3)] @ self.W_out.t(), min=0)
                        # y_predicted[t] = torch.clamp(tensor, min=0)
                        y_predicted_early[t] = y_predicted[t]
                        y_predicted_late[t] = y_predicted[t]

                        if t > update_steps:
                            # norm
                            norm_1_target[t] = integral(y=target_data[t - update_steps:t, 0], dt=dt, tau=tau)
                            norm_2_target[t] = integral(y=target_data[t - update_steps:t, 1], dt=dt, tau=tau)
                            target_data_norm[t, 0] = (target_data[t, 0] - torch.mean(target_data[t - update_steps:t, 0]) * (
                                        1 + delta)) / norm_1_target[t]
                            target_data_norm[t, 1] = (target_data[t, 1] - torch.mean(target_data[t - update_steps:t, 1]) * (
                                        1 + delta)) / norm_2_target[t]

                            if I1[t - 1] > I1_max:
                                I1_max = beta * I1_max + dt * I1[t - 1]
                            else:
                                I1_max = beta * I1_max
                                # p_max_1 = torch.argmax(F.softmax(y_predicted[t - update_steps:t, 0]))
                                # norm_1 = y_predicted[t - update_steps:t, 0][p_max_1] / 10
                                norm_1[t] = integral(y=y_predicted[t - update_steps:t, 0], dt=dt, tau=tau)
                                # print(norm_1[t])
                                y_predicted_early[t, 0] = (y_predicted[t, 0] - torch.mean(
                                    y_predicted[t - update_steps:t, 0]) * (1 + delta)) / norm_1[t]

                            if I2[t - 1] > I2_max:
                                I2_max = beta * I2_max + dt * I2[t - 1]
                            else:
                                I2_max = beta * I2_max
                                # p_max_2 = torch.argmax(F.softmax(y_predicted[t - update_steps:t, 0]))
                                # norm_2 = y_predicted[t - update_steps:t, 0][p_max_2]
                                norm_2[t] = integral(y=y_predicted[t - update_steps:t, 0], dt=dt, tau=tau)
                                y_predicted_late[t, 0] = (y_predicted[t, 0] - torch.mean(y_predicted[t - update_steps:t, 0]) * (
                                            1 + delta)) / norm_2[t]

                            if I3[t - 1] > I3_max:
                                I3_max = beta * I3_max + dt * I3[t - 1]
                            else:
                                I3_max = beta * I3_max
                                # p_max_3 = torch.argmax(F.softmax(y_predicted[t - update_steps:t, 1]))
                                # norm_3 = y_predicted[t - update_steps:t, 1][p_max_3] / 10
                                norm_3[t] = integral(y=y_predicted[t - update_steps:t, 1], dt=dt, tau=tau)
                                y_predicted_early[t, 1] = (y_predicted[t, 1] - torch.mean(
                                    y_predicted[t - update_steps:t, 1]) * (1 + delta)) / norm_3[t]

                            if I4[t - 1] > I4_max:
                                I4_max = beta * I4_max + dt * I4[t - 1]
                            else:
                                I4_max = beta * I4_max
                                # p_max_4 = torch.argmax(F.softmax(y_predicted[t - update_steps:t, 1]))
                                # norm_4 = y_predicted[t - update_steps:t, 1][p_max_4]
                                norm_4[t] = integral(y=y_predicted[t - update_steps:t, 1], dt=dt, tau=tau)
                                y_predicted_late[t, 1] = (y_predicted[t, 1] - torch.mean(y_predicted[t - update_steps:t, 1]) * (
                                            1 + delta)) / norm_4[t]

                        I1[t] = gamma * max(
                            beta * I1[t - 1] + dt * max(y_predicted_early[t, 0], 0) - alpha_1 * target_data_norm[t, 0], 0)
                        I2[t] = gamma * max(
                            beta * I2[t - 1] + dt * max(target_data_norm[t, 0], 0) - alpha_2 * y_predicted_late[t, 0], 0)
                        I3[t] = gamma * max(
                            beta * I3[t - 1] + dt * max(y_predicted_early[t, 1], 0) - alpha_1 * target_data_norm[t, 1], 0)
                        I4[t] = gamma * max(
                            beta * I4[t - 1] + dt * max(target_data_norm[t, 1], 0) - alpha_2 * y_predicted_late[t, 1], 0)

                        diff_target_I2 = target_data_norm[t, 0] - target_data_norm[t - 1, 0]
                        diff_prediction_I2 = y_predicted_late[t, 0] - y_predicted_late[t - 1, 0]
                        if target_data_norm[t, 0] > 0:
                            if target_data_norm[t, 0] > max(y_predicted_late[t, 0], 2):
                                if diff_target_I2 < 0:
                                    if diff_prediction_I2 > 0:
                                        I2_diff[t] = I2_diff[t - 1] + 1

                        diff_target_I4 = target_data_norm[t, 1] - target_data_norm[t - 1, 1]
                        diff_prediction_I4 = y_predicted_late[t, 1] - y_predicted_late[t - 1, 1]
                        if target_data_norm[t, 1] > 0:
                            if target_data_norm[t, 1] > max(y_predicted_late[t, 1], 2):
                                if diff_target_I4 < 0:
                                    if diff_prediction_I4 > 0:
                                        I4_diff[t] = I4_diff[t - 1] + 1

                        if t % update_steps == 0 and t / update_steps != 0:
                            # Best version till now
                            eps_early = 0.1
                            eps_late = 1
                            I_early = -eps_early * (torch.sum(torch.tensor(I1)[t - update_steps:t]) + torch.sum(
                                    torch.tensor(I3)[t - update_steps:t]))
                            I_late = eps_late * (torch.sum(torch.tensor(I2_diff)[t - update_steps:t]) + torch.sum(
                                    torch.tensor(I4_diff)[t - update_steps:t]))

                            print(I_early)
                            print(I_late)


                            if I_early + I_late > 50:
                                if torch.abs(torch.tensor(eps_c_sum)) < 0.1:
                                    eps_c = 0.02
                                    eps_c_sum += eps_c
                                    self.update_c(eps_c=eps_c)
                            elif I_early + I_late < -100:
                                if torch.abs(torch.tensor(eps_c_sum)) < 0.1:
                                    eps_c = -0.02
                                    eps_c_sum += eps_c
                                    self.update_c(eps_c=eps_c)
                            else:
                                eps_c = 0
                                eps_c_sum += eps_c


                            # if I_late > 5 and I_early > -40:
                            #     if torch.abs(torch.tensor(eps_c_sum)) < 0.1:
                            #         eps_c = 0.01
                            #         eps_c_sum += eps_c
                            #         self.update_c(eps_c=eps_c)
                            # elif I_early < -50 and I_late < 20:
                            #     if torch.abs(torch.tensor(eps_c_sum)) < 0.1:
                            #         eps_c = -0.01
                            #         eps_c_sum += eps_c
                            #         self.update_c(eps_c=eps_c)
                            # else:
                            #     eps_c = 0
                            #     eps_c_sum += eps_c

                        eps_c_lst.append(eps_c_sum * 100)'''


            # ind_point = 3005
            # x1 = x1.reshape(batch_size, seq_len, -1, 4800)
            # import matplotlib.pyplot as plt
            #
            # # x1 = x1.detach().cpu()
            # # plt.plot(y_target.detach().cpu()[i, :plot_length, 0].data, 'r', label=f'{i}_feat1_ori')
            # # plt.plot(test_u.detach().cpu()[i, :plot_length, 0].data, 'r', label=f'{i}_feat1_ori')
            # plt.plot(x1.detach().cpu().data[0, :, 0, ind_point], 'b', label=f'{ind_point}_value')
            # plt.legend()
            # # plt.title(f'example_{i}_feature0_mse')
            # plt.show()
            #
            #
            # ind_point = 3080
            # x1 = x1.reshape(batch_size, seq_len, -1, 4800)
            # import matplotlib.pyplot as plt
            #
            # # x1 = x1.detach().cpu()
            # # plt.plot(y_target.detach().cpu()[i, :plot_length, 0].data, 'r', label=f'{i}_feat1_ori')
            # # plt.plot(test_u.detach().cpu()[i, :plot_length, 0].data, 'r', label=f'{i}_feat1_ori')
            # plt.plot(x1.detach().cpu().data[0, :, 0, ind_point], 'b', label=f'{ind_point}_value')
            # plt.legend()
            # # plt.title(f'example_{i}_feature0_mse')
            # plt.show()
            #
            # exit()

            # y_out = torch.relu(x1[:, :int(self.n_reservoir1/3)] @ self.W_out.t())
            # y_out = x1[:, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
            # self.W_out = self.W_out.detach()
            # self.W_out[:, :40] = 0
            # y_out = x1[:, :int(self.n_reservoir1 / 3)] @ self.W_out.t()

            # y_out = y_out.reshape(batch_size, seq_len, self.n_out)
            y_out = y_out_tensor.reshape(batch_size, seq_len, self.n_out)

            # y_mask_out = y_mask_out_tensor.reshape(batch_size, seq_len, 1)

            # return y_out, x1.reshape(batch_size, seq_len, -1), torch.tensor(eps_c_lst), y_predicted_early, y_predicted_late, feedback_input, replaced_input, y_mask_out
            # return y_out, x1.reshape(batch_size, seq_len, -1), torch.tensor(eps_c_lst), y_predicted_early, y_predicted_late, input_data
            # return y_out_tensor_affect
            return y_out_tensor, replaced_input