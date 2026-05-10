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
import itertools
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from math import gcd
from functools import reduce
# from echotorch.nn.linear.RRCell import RRCell

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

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
    def __init__(self, leaky_rate=0.03, n=40, CN = 0.1, c=None):
        super(EulerMatrixGenerator, self).__init__()
        setup_seed(1234)

        self.leaky_rate = leaky_rate
        self.n = n

        self.CN = CN
        self.c0 = 300
        self.crr = 0.8


        if c is None:
            self.c = self.c0 * torch.ones([n, n]).to(device)
            self.dc = -250 / n
            # self.dc = 0
            # self.dc = -10 / n
            for i in range(n):
                self.c[:, i] = self.c[:, i] + self.dc * (i - 1)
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
        self.kp = 0.0001
        # self.kp = -0.1

        self.Nx1 = torch.zeros((n, n)).to(device)
        self.Nxprime1 = torch.zeros((n, n)).to(device)
        self.Ny1 = torch.zeros((n, n)).to(device)
        self.Nyprime1 = torch.zeros((n, n)).to(device)
        self.M1 = torch.zeros((n, n)).to(device)
        self.Mprime1 = torch.zeros((n, n)).to(device)
        self.Rx1 = torch.zeros((n, n)).to(device)
        self.Rx2 = torch.zeros((n, n)).to(device)
        self.Sx1 = torch.zeros((n, n)).to(device)
        self.Sx2 = torch.zeros((n, n)).to(device)
        self.Ry1 = torch.zeros((n, n)).to(device)
        self.Sy1 = torch.zeros((n, n)).to(device)

        self.M = torch.zeros((self.n * self.n, self.n * self.n)).to(device)
        self.Mprime = torch.zeros((self.n * self.n, self.n * self.n)).to(device)
        self.Nx = torch.zeros((self.n * self.n, self.n * self.n)).to(device)
        self.Nxprime = torch.zeros((self.n * self.n, self.n * self.n)).to(device)
        self.Ny = torch.zeros((self.n * self.n, self.n * self.n)).to(device)
        self.Nyprime = torch.zeros((self.n * self.n, self.n * self.n)).to(device)
        self.Rx = torch.zeros((self.n * self.n, self.n * self.n)).to(device)
        self.Sx = torch.zeros((self.n * self.n, self.n * self.n)).to(device)
        self.Ry = torch.zeros((self.n * self.n, self.n * self.n)).to(device)
        self.Sy = torch.zeros((self.n * self.n, self.n * self.n)).to(device)
        self.Minv = torch.zeros_like(self.M).to(device)
        self.Nxinv = torch.zeros_like(self.Nx).to(device)
        self.Nyinv = torch.zeros_like(self.Ny).to(device)
        self.A = torch.zeros((3 * self.n * self.n, 3 * self.n * self.n)).to(device)
        self.W = torch.zeros_like(self.A).to(device)


        self.dkx = torch.zeros_like(self.c).to(device)
        self.dky = torch.zeros_like(self.c).to(device)


    def change_diagonal(self, matrix):
        diagonal = torch.diag(matrix)
        reciprocal = 1.0 / diagonal
        matrix.diagonal().copy_(reciprocal)
        return matrix

    def generate(self, n=40, eps_c=None, eps_k=None, hidden_states=None, pos=None, neg=None):
        setup_seed(1234)

        if eps_c is not None:
            self.c = self.c * (1 + eps_c)

        # self.k_x = 0
        # self.k_x = self.k_x * torch.ones_like(self.c)
        self.k_x = torch.zeros_like(self.c)
        self.dk_x = 0

        # self.k_y = 0
        # self.k_y = self.k_y * torch.ones_like(self.c)
        self.k_y = torch.zeros_like(self.c)
        self.dk_y = 0

        if eps_k is not None:
            self.k_x = eps_k
            self.k_y = eps_k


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
            self.M1[i, i] = 1 / self.dt - self.kp / 2
            self.Mprime1[i, i] = 1 / self.dt + self.kp / 2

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

        return self.A, self.W, self.c, self.k

class EulerMatrixGenerator_1(nn.Module):
    def __init__(self, leaky_rate=0.03, n=40, c=None):
        super(EulerMatrixGenerator_1, self).__init__()
        setup_seed(1234)

        self.leaky_rate = leaky_rate
        self.n = n

        self.CN = 0.1 * 12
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
        # self.kp = 0.1
        self.kp = -0.4 * torch.ones(n).to(device)
        # self.kp = 0.000005 * torch.ones(n).to(device)
        # self.kp[1:3] = 0.1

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

    def generate(self, n=40, eps_c=None, eps_k=None):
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


        for i in range(n):
            self.M1[i, i] = 1 / self.dt - self.kp[i] / 2
            self.Mprime1[i, i] = 1 / self.dt + self.kp[i] / 2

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
            torch.hstack([
                             self.Minv @ self.Mprime + self.Minv @ self.Rx @ self.Nxinv @ self.Sx + self.Minv @ self.Ry @ self.Nyinv @ self.Sy,
                             self.Minv @ self.Rx @ self.Nxinv @ self.Nxprime,
                             self.Minv @ self.Ry @ self.Nyinv @ self.Nyprime]),
            torch.hstack(
                [self.Nxinv @ self.Sx, self.Nxinv @ self.Nxprime,
                 torch.zeros((n ** 2, n ** 2), dtype=torch.float).to(device)]),
            torch.hstack(
                [self.Nyinv @ self.Sy, torch.zeros((n ** 2, n ** 2), dtype=torch.float).to(device),
                 self.Nyinv @ self.Nyprime])
        ])

        self.W = (self.A - (1 - self.leaky_rate) * torch.eye(n ** 2 * 3).to(device)) / self.leaky_rate

        return self.A, self.W, self.c, self.k

class EulerMatrixGenerator_2(nn.Module):
    def __init__(self, leaky_rate=0.03, n=40, c=None):
        super(EulerMatrixGenerator_2, self).__init__()
        setup_seed(1234)

        self.leaky_rate = leaky_rate
        self.n = n

        self.CN = 0.1 * 12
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
        # self.kp = 0.1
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

    def generate(self, n=40, eps_c=None, eps_k=None):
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


        for i in range(n):
            self.M1[i, i] = 1 / self.dt - self.kp[i] / 2
            self.Mprime1[i, i] = 1 / self.dt + self.kp[i] / 2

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
            torch.hstack([
                             self.Minv @ self.Mprime + self.Minv @ self.Rx @ self.Nxinv @ self.Sx + self.Minv @ self.Ry @ self.Nyinv @ self.Sy,
                             self.Minv @ self.Rx @ self.Nxinv @ self.Nxprime,
                             self.Minv @ self.Ry @ self.Nyinv @ self.Nyprime]),
            torch.hstack(
                [self.Nxinv @ self.Sx, self.Nxinv @ self.Nxprime,
                 torch.zeros((n ** 2, n ** 2), dtype=torch.float).to(device)]),
            torch.hstack(
                [self.Nyinv @ self.Sy, torch.zeros((n ** 2, n ** 2), dtype=torch.float).to(device),
                 self.Nyinv @ self.Nyprime])
        ])

        self.W = (self.A - (1 - self.leaky_rate) * torch.eye(n ** 2 * 3).to(device)) / self.leaky_rate

        return self.A, self.W, self.c, self.k

class EulerMatrixGenerator_3(nn.Module):
    def __init__(self, leaky_rate=0.03, n=40, c=None):
        super(EulerMatrixGenerator_3, self).__init__()
        setup_seed(1234)

        self.leaky_rate = leaky_rate
        self.n = n

        self.CN = 0.1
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
        # self.kp = 0.01 * torch.ones(n).to(device)
        self.kp = -0.4 * torch.ones(n).to(device)
        # self.kp = 0.000001 * torch.ones(n).to(device)
        # self.kp[1:5] = -0.7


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

        return self.A, self.W, self.c, self.k

class EulerMatrixGenerator_4(nn.Module):
    def __init__(self, leaky_rate=0.03, n=40, c=None):
        super(EulerMatrixGenerator_4, self).__init__()
        setup_seed(1234)

        self.leaky_rate = leaky_rate
        self.n = n

        # self.CN = 0.1 / 4
        self.CN = 0.1 / 2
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
        self.kp = 0.0001 * torch.ones(n).to(device)
        # self.kp = -0.4 * torch.ones(n).to(device)
        # self.kp = 0.000001 * torch.ones(n).to(device)
        # self.kp[1:5] = -0.7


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

        return self.A, self.W, self.c, self.k


def detect_non_empty_zero_regions(time_series):
    zero_regions = []
    in_zero_region = False
    start_idx = None

    for i, value in enumerate(time_series):
        if value < 10:
            if not in_zero_region:
                start_idx = i
                in_zero_region = True
        else:
            if in_zero_region:
                if start_idx != i - 10:  # Exclude zero regions with no beats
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
            # modified_series[start:end] = -30
    return modified_series


def threshold(tensor, threshold_value):
    # tensor[tensor > threshold_value] = tensor.max()
    tensor[tensor > threshold_value] = 1
    tensor[tensor <= threshold_value] = 0
    return tensor

def generate_periodical_signals(length=5000, pulse_interval=140):
    # Generate a periodic signal with a pulse of 1 every pulse_interval steps
    original_signal = np.zeros(length)
    original_signal[::pulse_interval] = 1

    # Skip a pulse every two beats
    skip_signal = original_signal.copy()
    skip_signal[2 * pulse_interval::3 * pulse_interval] = 0


    return original_signal, skip_signal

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


def activation_f(x):

    return torch.tanh(x)

def calculate_mse(output1, output2):
    return torch.mean((output1 - output2)**2, dim=0)

class ESN_long_term(nn.Module):
    def __init__(self, input_size, reservoir_size, output_size, sparsity=0.1, spectral_radius=0.9):
        super(ESN_long_term, self).__init__()
        self.reservoir_size = reservoir_size
        self.input_size = input_size

        # Input weights
        self.W_in = torch.ones([reservoir_size, input_size]).to(device)
        self.n = 40
        self.A, self.W, self.c, self.k = EulerMatrixGenerator(leaky_rate=0.02).generate(n=self.n)

        # self.fc = nn.Linear(int(reservoir_size/3), output_size)
        self.fc = nn.Linear(reservoir_size, output_size)
        # init.xavier_uniform_(self.fc.weight)
        init.zeros_(self.fc.weight)
        self.sigmoid = nn.Sigmoid()
        self.state = torch.zeros(reservoir_size, dtype=torch.float32).to(device).to(device)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        outputs = torch.zeros(batch_size, seq_len, self.reservoir_size).to(device)
        # self.W_in[40:] = 0

        for t in range(seq_len):
            u = x[:, t, :]
            # self.state = torch.tanh(torch.matmul(self.W_in, u.T).squeeze(-1) + torch.matmul(self.W, self.state))
            self.state = (1 - 1) * self.state + 1 * torch.tanh(torch.matmul(self.W_in, u.T).squeeze(-1) + torch.matmul(self.W, self.state))
            # (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * activation_f(u @ self.Win1
            #                                                                                                       +
            #                                                                                                      x1[t - 1,
            #                                                                                                      :] @ self.W_res1 +
            #                                                                                                      self.b_res1)
            outputs[:, t, :] = self.state.view(batch_size, -1)
        # fc_out = self.fc(outputs[:, :, :1600])
        fc_out = self.fc(outputs)
        return self.sigmoid(fc_out)

# class HashNetwork(nn.Module):
#     def __init__(self, input_size, hidden_size, output_size):
#         super(HashNetwork, self).__init__()
#         self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
#         self.fc = nn.Linear(hidden_size, output_size)
#         self.sigmoid = nn.Sigmoid()
#
#     def forward(self, x):
#         lstm_out, _ = self.lstm(x)
#         linear_out = self.fc(lstm_out)
#         output = self.sigmoid(linear_out)
#         return output

class HashNetwork(nn.Module):
    def __init__(self):
        super(HashNetwork, self).__init__()
        self.esn = ESN_long_term(input_size=1, reservoir_size=4800, output_size=1)
        # self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.esn(x)

class ESN_tactus(nn.Module):
    def __init__(self, input_size, reservoir_size, output_size, leaky_rate=0.03):
        super(ESN_tactus, self).__init__()
        self.reservoir_size = reservoir_size
        self.input_size = input_size
        self.leaky_rate = leaky_rate

        # Input weights
        self.W_in = torch.rand([reservoir_size, input_size]).to(device)
        # nn.init.xavier_uniform_(self.W_in)

        self.n = 40
        # self.A, self.W, self.c, self.k = EulerMatrixGenerator_4(leaky_rate=self.leaky_rate).generate(n=self.n)
        self.A, self.W, self.c, self.k = EulerMatrixGenerator(leaky_rate=self.leaky_rate).generate(n=self.n)
        # pretrained_model = torch.load(f'/home/zhyuan/Desktop/ESN/checkpoint/for_first_journal/euler_esn_0.03_woadapt_wotranspose_5000samples_noise_1dim.pt')
        # self.W_in = pretrained_model.Win1

        self.fc = nn.Linear(int(reservoir_size/3 - 160), output_size, bias=False)
        # self.fc = nn.Linear(int(reservoir_size/3), output_size, bias=False)
        self.state = torch.zeros(reservoir_size, dtype=torch.float32).to(device)

        # pt_file = f'/home/zhyuan/Desktop/ESN/checkpoint/adapt_c_checkpoint_with_new_data/euler_esn_0.03_woadapt_wotranspose_5000samples_noise_1dim.pt'
        # para = torch.load(pt_file)
        # self.W = para.W_res1
        # self.W_in= para.Win1.T
        # self.W_in[40:] = 0
        # self.fc.weight = nn.Parameter(para.W_out[:, 160:])



    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        outputs = torch.zeros(batch_size, seq_len, self.reservoir_size).to(device)
        # self.W_in[40:] = 0

        for t in range(seq_len):
            u = x[:, t, :]
            # self.state = torch.tanh(torch.matmul(self.W_in, u.T).squeeze(-1) + torch.matmul(self.W, self.state))
            # self.state = (1 - self.leaky_rate) * self.state + self.leaky_rate * torch.tanh(torch.matmul(u, self.W_in.T).squeeze(-1) + torch.matmul(self.state, self.W))
            self.state = (1 - self.leaky_rate) * self.state + self.leaky_rate * torch.tanh(torch.matmul(self.W_in, u).squeeze(-1) + torch.matmul(self.state, self.W))
            # (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * activation_f(u @ self.Win1 + x1[t - 1, :] @ self.W_res1 +
            #                                                                                                      self.b_res1)
            outputs[:, t, :] = self.state.view(batch_size, -1)
        # fc_out = outputs[:, :, 0:1600] @ self.W_out.t()[160:]
        fc_out = self.fc(outputs[:, :, 160:1600])
        return fc_out

class Tactus_perceptor(nn.Module):
    def __init__(self):
        super(Tactus_perceptor, self).__init__()
        self.esn = ESN_tactus(input_size=1, reservoir_size=4800, output_size=1)
        # self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.esn(x)


class ESN_complex(nn.Module):
    def __init__(self, input_size, reservoir_size, output_size, leaky_rate=0.03):
        super(ESN_complex, self).__init__()
        self.reservoir_size = reservoir_size
        self.input_size = input_size
        self.leaky_rate = leaky_rate

        # Input weights
        self.W_in = torch.rand([reservoir_size, input_size]).to(device)
        nn.init.xavier_uniform_(self.W_in)
        self.W_in[40:] = 0

        self.n = 40
        # self.A, self.W, self.c, self.k = EulerMatrixGenerator(leaky_rate=self.leaky_rate).generate(n=self.n)
        self.A, self.W, self.c, self.k = EulerMatrixGenerator(leaky_rate=0.03).generate(n=self.n)

        self.fc = nn.Linear(int(reservoir_size/3), output_size)
        # self.fc = nn.Linear(reservoir_size, output_size)
        # init.xavier_uniform_(self.fc.weight)
        init.zeros_(self.fc.weight)
        self.sigmoid = nn.Sigmoid()
        self.state = torch.zeros(reservoir_size, dtype=torch.float32).to(device).to(device)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        outputs = torch.zeros(batch_size, seq_len, self.reservoir_size).to(device)
        # self.W_in[40:] = 0

        noise = torch.randn_like(self.state) * 0.00001
        # noise = torch.randn_like(self.state) * 0
        # # self.state = torch.tanh(torch.matmul(self.W_in, u.T).squeeze(-1) + torch.matmul(self.W, self.state))
        # self.state = (1 - self.leaky_rate) * self.state + self.leaky_rate * torch.tanh(
        #     # torch.matmul(self.W_in, u.T).squeeze(-1) + torch.matmul(self.W, self.state))
        #     torch.matmul(self.W_in, u.T).squeeze(-1) + torch.matmul(self.W, self.state) + noise)

        for t in range(seq_len):
            u = x[:, t, :]
            # self.state = torch.tanh(torch.matmul(self.W_in, u.T).squeeze(-1) + torch.matmul(self.W, self.state))
            self.state = (1 - self.leaky_rate) * self.state + self.leaky_rate * torch.tanh(torch.matmul(self.W_in, u.T).squeeze(-1)
                                                                                           + torch.matmul(self.W, self.state) + noise)
            outputs[:, t, :] = self.state.view(batch_size, -1)
        fc_out = self.fc(outputs[:, :, :1600])
        # fc_out = self.fc(outputs)
        return fc_out, self.state

class complex_rhythm_perceptor(nn.Module):
    def __init__(self):
        super(complex_rhythm_perceptor, self).__init__()
        self.esn = ESN_complex(input_size=1, reservoir_size=4800, output_size=1, leaky_rate=0.03)
        # self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.esn(x)

def find_min_repeated_pattern(binary_series):
    n = len(binary_series)
    # Concatenate the series with itself and remove the first and last characters
    doubled_series = (binary_series + binary_series)[1:-1]

    # Find the position where the original series occurs first
    pos = doubled_series.find(binary_series)

    # The smallest repeating pattern is from the start of the string to this position
    if pos != -1:
        return binary_series[:pos + 1]
    else:
        return binary_series  # If no repetition is found, return the whole series


def match_peaks_with_tolerance(y_peaks_indices, target_peaks_indices, tolerance=5):
    """
    Match peaks in y_peaks_indices with peaks in target_peaks_indices within a certain tolerance.
    Each peak in target_peaks_indices can only be matched with one peak in y_peaks_indices.
    Returns a tensor where 1 indicates a matching peak within tolerance, 0 otherwise.
    """
    matched_peaks = torch.zeros_like(y_peaks_indices, dtype=torch.int32)
    used_y_peaks = torch.zeros_like(y_peaks_indices, dtype=torch.bool)  # To track used peaks in y_peaks_indices

    for target_idx in target_peaks_indices:
        # Calculate the absolute difference between this target peak and all y peaks
        differences = torch.abs(y_peaks_indices - target_idx)

        # Find the index of the closest peak in y_peaks_indices within the tolerance
        within_tolerance = torch.where(differences <= tolerance)[0]

        if within_tolerance.numel() > 0:  # If there are any peaks within the tolerance
            # Select the closest unused peak
            closest_peak_idx = within_tolerance[differences[within_tolerance].argmin()]

            if not used_y_peaks[closest_peak_idx]:  # Check if this peak has already been used
                matched_peaks[closest_peak_idx] = 1
                used_y_peaks[closest_peak_idx] = True  # Mark this peak as used

    return matched_peaks


def convert_to_binary_format(y_tatum_tensor, target_data, threshold=0.5, tolerance=5):
    """
    Convert each feature in y_tatum_tensor to binary format based on peak detection
    using scipy's find_peaks, with a tolerance for matching peaks between y_tatum_tensor and target_data.
    Returns a binary tensor where each element corresponds to whether a peak was matched.
    """
    binary_tensor_list = []

    for feature_idx in range(y_tatum_tensor.shape[1]):
        # Detect peaks in y_tatum_tensor and target_data for this feature using find_peaks
        y_peaks_indices, _ = find_peaks(y_tatum_tensor[:, feature_idx].detach().cpu().numpy(), height=threshold)
        target_peaks_indices, _ = find_peaks(target_data[:, feature_idx].detach().cpu().numpy(), height=threshold)

        # Convert the peak indices to tensors
        y_peaks_indices = torch.tensor(y_peaks_indices)
        target_peaks_indices = torch.tensor(target_peaks_indices)

        # Match peaks with tolerance
        matched_peaks = match_peaks_with_tolerance(y_peaks_indices, target_peaks_indices, tolerance)

        # Store the matched peaks for this feature
        binary_tensor_list.append(matched_peaks)

    # Concatenate the results for all features
    binary_tensor = torch.cat(binary_tensor_list)

    return binary_tensor

def modify_weights(module):
    with torch.no_grad():
        module.fc.weight[400:] = 0

def binary_tensor_to_string(binary_tensor):
    """
    Convert the binary tensor to a binary string.
    """
    # Convert the list of integers to a string
    binary_string = ''.join(map(str, binary_tensor.tolist()))

    return binary_string


def filter_peaks(peaks, min_distance=30):
    """
    Filters peaks to ensure that consecutive peaks are at least `min_distance` time steps apart.

    Args:
    - peaks (np.array): Array of peak indices.
    - min_distance (int): Minimum number of time steps between consecutive peaks.

    Returns:
    - np.array: Filtered array of peak indices.
    """
    if len(peaks) == 0:
        return peaks

    filtered_peaks = [peaks[0]]  # Start with the first peak

    # Iterate over the rest of the peaks
    for peak in peaks[1:]:
        if peak - filtered_peaks[-1] >= min_distance:
            filtered_peaks.append(peak)

    return np.array(filtered_peaks)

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

    return output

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
                    widened_tensor[batch, start_widen:end_widen, feature] = 80 * torch.sin(0.5 * x)

    return widened_tensor


def find_tatum_ibi(input, tolerance=10):
    # Step 1: Find IBIs from the peaks
    ibis = np.diff(find_peaks(input.squeeze().detach().cpu().numpy())[0])

    # Step 2: Round each IBI to the nearest multiple of the tolerance
    # rounded_ibis = [round(interval / tolerance) * tolerance for interval in ibis]

    # Step 3: Calculate the GCD on the rounded data directly
    result = reduce(gcd, ibis[:10])

    return result

def find_best_factor(pattern):
    # Extend the pattern by adding an extra '1' at the end
    pattern_length = len(pattern)
    factors = find_factors(pattern_length)  # Use the modified pattern length
    pattern += '1'


    # Remove the factor `1` from the factors list
    factors = [f for f in factors if f != 1]

    best_factor = None
    max_aligned_ones = 0

    # Check each factor to see how well it aligns '1's
    for factor in factors:
        # Generate the repeated pattern with a '1' followed by `factor - 1` '0's
        unit_pattern = '1' + '0' * (factor - 1)
        repeated_pattern = (unit_pattern * (pattern_length // factor))[:pattern_length]
        # print(repeated_pattern)

        # Count how many '1's are aligned with the original pattern
        aligned_ones = sum(1 for i in range(pattern_length) if pattern[i] == '1' and repeated_pattern[i] == '1')

        # Update the best factor if this one has more aligned '1's
        if aligned_ones > max_aligned_ones:
            max_aligned_ones = aligned_ones
            best_factor = factor

    return best_factor, max_aligned_ones


def find_factors(n):
    factors = []
    for i in range(1, int(n ** 0.5) + 1):
        if n % i == 0:
            factors.append(i)
            if i != n // i:
                factors.append(n // i)
    return sorted(factors)

def generate_tatum_and_tactus(input, pattern):
    smallest_time_unit = find_tatum_ibi(input)
    time_length = 12000
    start_time = 100
    tatum_target = generate_rhythm(time_length=time_length, start_time=start_time - 33, rhythm_pattern='1',
                             time_interval=smallest_time_unit)
    tatum_target = widen_pulse(tatum_target.unsqueeze(0), widen_steps=30)

    best_factor, _ = find_best_factor(pattern)

    target_factor_lst = [best_factor, int(len(pattern)/2), int(len(pattern))]
    # target_factor_lst = [3]

    tactus_target_lst = []
    for i in range(len(target_factor_lst)):
        pattern_tactus = '1' + '0' * (int(target_factor_lst[i]) - 1)
        tactus_target = generate_rhythm(time_length=time_length, start_time=start_time - 33, rhythm_pattern=pattern_tactus,
                                       time_interval=int(smallest_time_unit))
        tactus_target = widen_pulse(tactus_target.unsqueeze(0), widen_steps=30)
        tactus_target_lst.append(tactus_target.to(device))

    return tatum_target.to(device), tactus_target_lst

# pattern = '1011001010'
# best_factor, aligned_ones = find_best_factor(pattern)
# print(f"Best factor: {best_factor} with {aligned_ones} aligned '1's")

class EuESN_human_like(nn.Module):
    def __init__(self, input_dim, n_reservoir1, n_Reservoir_long_term, n_out, connectivity=0.1, spectral_radius=0.6,
                 leaky_rate1=0.03, leaky_rate2=0.7, downsample_factor=40, prediction_horizon=5, mask_state=True, eval_state=True):
        super(EuESN_human_like, self).__init__()

        self.input_dim = input_dim
        self.n_reservoir1 = n_reservoir1
        self.n_Reservoir_long_term = n_Reservoir_long_term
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

        self.w_weight_generator = EulerMatrixGenerator()

        self.Win1 = weight_generator.generate((input_dim, n_reservoir1))
        nn.init.xavier_uniform_(self.Win1)

        self.W_fb = weight_generator.generate((input_dim, n_reservoir1))
        nn.init.xavier_uniform_(self.W_fb)

        self.Win2 = weight_generator.generate((1, n_reservoir1))
        nn.init.xavier_uniform_(self.Win2)



        self.epskx = torch.zeros([self.n * self.n, 1])
        self.epsky = torch.zeros([self.n * self.n, 1])
        self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n)
        self.A_2, self.W_res2, self.c_2, self.k_2 = self.w_weight_generator.generate(n=self.n)

        self.b_res1 = torch.randn([n_reservoir1, 1])
        nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
        self.b_res1 = self.b_res1.squeeze(-1)

        self.b_res2 = torch.randn([n_reservoir1, 1])
        nn.init.sparse_(self.b_res2, sparsity=0.1, std=0.01)
        self.b_res2 = self.b_res2.squeeze(-1)

        self.W_out = torch.randn(n_out, int(self.n_reservoir1/3))
        nn.init.xavier_uniform_(self.W_out)

        self.W_out_2 = torch.randn(1, int(self.n_reservoir1/3))
        nn.init.xavier_uniform_(self.W_out_2)
        self.W_out_2.requires_grad_(True)


        # if torch.cuda.is_available():
        self.Win1 = self.Win1.to(device)
        self.W_res1 = self.W_res1.to(device)
        self.b_res1 = self.b_res1.to(device)
        self.W_out = self.W_out.to(device)

        self.Win2 = self.Win2.to(device)
        self.W_res2 = self.W_res2.to(device)
        self.b_res2 = self.b_res2.to(device)
        self.W_out_2 = self.W_out_2.to(device)

        self.W_fb = self.W_fb.to(device)

        self.leaky_rate = leaky_rate1

        # self.Reservoir_long_term = HashNetwork(1, 100, 1)
        self.Reservoir_long_term = HashNetwork()
        self.tactus_predictor = Tactus_perceptor()
        self.complex_rhythm_predictor = complex_rhythm_perceptor()


    def divide_no_nan(seld, a, b):
        """
        Auxiliary funtion to handle divide by 0
        """
        div = a / b
        div[div != div] = 0.0
        div[div == float('inf')] = 0.0
        return div

    def smape_loss(self, y_hat, y, mask=None):
        # if mask is None:
        #     mask = torch.ones(y_hat.size()).to(device)
        # delta_y = torch.abs((y - y_hat))
        # scale = torch.abs(y) + torch.abs(y_hat)
        # smape = self.divide_no_nan(delta_y, scale)
        # smape = smape * mask
        # smape = 2 * torch.mean(smape, dim=-1)
        # Create mask based on y values
        mask = (y_hat > 0).float().to(device)  # Mask is 1 where y > 0, else 0

        # Calculate SMAPE components
        delta_y = torch.abs(y - y_hat)
        scale = torch.abs(y) + torch.abs(y_hat)
        smape = self.divide_no_nan(delta_y, scale)

        # Apply mask
        smape = smape * mask

        # Compute the mean SMAPE loss only over the unmasked elements
        smape = 2 * torch.sum(smape, dim=-1) / torch.sum(mask, dim=-1)

        return smape


    def get_top_k_positions(self, hidden_states, original_output, target_output, k):
        # Reduce memory footprint by focusing on necessary parts
        # Assume hidden_states is already on the appropriate device and dtype
        num_neurons = 400  # Work only on the first 1600 states
        hidden_states_part = hidden_states[:, :num_neurons]  # Slice out only the part of interest

        # Calculate the baseline output for the first 1600 neurons
        baseline_output = hidden_states_part @ self.W_out_2[:, :num_neurons].t()
        baseline_mse = self.smape_loss(baseline_output, target_output)
        # baseline_mse = nn.MSELoss()(baseline_output, target_output)

        # Prepare the masks for the first 1600 neurons only
        masks = torch.eye(num_neurons, device=hidden_states.device, dtype=hidden_states.dtype) * -1 + 1

        # Apply masks to the selected hidden states part
        masked_hidden_states = hidden_states_part.unsqueeze(0) * masks.unsqueeze(1)  # Broadcasting the mask

        # Compute all masked outputs at once for the first 1600 neurons
        masked_outputs = masked_hidden_states @ self.W_out_2[:, :num_neurons].t()
        masked_mse = self.smape_loss(masked_outputs.squeeze(-1), target_output.unsqueeze(0).repeat(num_neurons, 1))
        # masked_mse = nn.MSELoss()(masked_outputs.squeeze(-1), target_output.unsqueeze(0).repeat(num_neurons, 1))

        # Calculate the differences in MSE from the baseline
        mse_differences = masked_mse - torch.mean(baseline_mse)
        # mse_differences = masked_mse - baseline_mse

        # Get the top k indices for increase and decrease in MSE
        top_k_increase = torch.argsort(mse_differences, descending=True)[:k]
        top_k_decrease = torch.argsort(mse_differences)[:k]

        del masked_hidden_states, masks, hidden_states_part, baseline_output, masked_outputs  # Delete large tensors
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # Clear CUDA cache if applicable

        return top_k_increase.tolist(), top_k_decrease.tolist()


    def task_metalearn_tatum_layer(self, input, target_data, update_time_step, update_state):
        """ Perform gradient descent for one task in the meta-batch. """
        # best version
        # num_updates = 40
        # update_lr = 0.1
        num_updates = 10
        update_lr = 0.1
        loss = 0
        if update_state:
            for j in range(num_updates - 1):
                output = self.forward_meta_tatum_layer(input, target_data, seq_len=update_time_step)
                # loss = self.smape_loss(output, target_data)
                loss = nn.MSELoss()(output, target_data)
                grads = torch.autograd.grad(loss, self.W_out, create_graph=True)
                self.W_out = torch.nn.Parameter(self.W_out - update_lr * grads[0])
        return loss

    def task_metalearn_tactus_layer(self, input, target_data, update_time_step, update_state, smape=False):
        """ Perform gradient descent for one task in the meta-batch. """
        # best version
        num_updates = 10
        update_lr = 0.05
        # num_updates = 10
        # update_lr = 0.05
        loss = 0
        if update_state:
            for j in range(num_updates - 1):

                output = self.forward_meta_tactus_layer(input, target_data, seq_len=update_time_step)
                if smape:
                    loss = self.smape_loss(output, target_data)
                    print(loss)
                else:
                    loss = nn.MSELoss()(output, target_data)


                grads = torch.autograd.grad(loss, self.tactus_predictor.esn.fc.weight, create_graph=True)
                self.tactus_predictor.esn.fc.weight = torch.nn.Parameter(self.tactus_predictor.esn.fc.weight - update_lr * grads[0])
                # self.Win2[:, :1600] = torch.nn.Parameter(self.Win2[:, :1600] - 0.002 * grads[0])
        return loss

    # def task_metalearn_tactus_layer(self, input, target_data, update_time_step, update_state, smape=False):
    #     """
    #     Perform gradient descent for one task in the meta-batch, using an optimizer.
    #     """
    #     epochs = 100  # Number of training epochs
    #     learning_rate = 0.05  # Learning rate for the optimizer
    #
    #     # Define the optimizer for the 'fc.weight' parameter of the model
    #     # optimizer = optim.SGD([self.tactus_predictor.esn.fc.weight], lr=learning_rate)
    #     optimizer = optim.Adam([self.tactus_predictor.esn.fc.weight], lr=learning_rate)
    #     loss_fn = nn.SmoothL1Loss() if smape else nn.MSELoss()
    #
    #     if update_state:
    #         for epoch in range(epochs):
    #             # Forward pass
    #             output = self.forward_meta_tactus_layer(input.detach(), target_data.detach(), seq_len=update_time_step)
    #
    #             # Calculate loss
    #             if smape:
    #                 loss = self.smape_loss(output, target_data)
    #             else:
    #                 loss = loss_fn(output, target_data)
    #
    #             # Zero the gradients before the backward pass
    #             optimizer.zero_grad()
    #
    #             # Backward pass
    #             loss.backward()
    #
    #             # Update the weights using the optimizer (no in-place operations)
    #             optimizer.step()
    #
    #             # Optional: print loss every 10 epochs for monitoring
    #             if epoch % 10 == 0:
    #                 print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss.item()}")
    #
    #     return loss


    def task_metalearn_complex_prediction_layer(self, input, target_data, update_time_step, update_state, smape=False):
        """ Perform gradient descent for one task in the meta-batch. """
        # best version
        # num_updates = 40
        # update_lr = 0.1
        num_updates = 10
        update_lr = 0.1
        loss = 0
        if update_state:
            for j in range(num_updates - 1):

                output = self.forward_meta_complex_prediction_layer(input, target_data, seq_len=update_time_step)
                if smape:
                    loss = self.smape_loss(output, target_data)
                    print(loss)
                else:
                    loss = nn.MSELoss()(output, target_data)


                grads = torch.autograd.grad(loss, self.complex_rhythm_predictor.esn.fc.weight, create_graph=True)
                self.complex_rhythm_predictor.esn.fc.weight = \
                    torch.nn.Parameter(self.complex_rhythm_predictor.esn.fc.weight - update_lr * grads[0])
        return loss


    def update_c(self, eps_c=0):
        self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n, eps_c=eps_c)

    def update_c_k(self, eps_c=0, hidden_states=None, pos=None, neg=None):
        # self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n, eps_c=eps_c, hidden_states=hidden_states, pos=pos, neg=neg)
        _, self.W_res2, _, _ = self.w_weight_generator.generate(n=self.n, eps_c=eps_c, hidden_states=hidden_states, pos=pos, neg=neg)


    def forward_meta_tatum_layer(self, input_data, target_data, seq_len):
        self.Win1[:, 40:] = 0

        # eval state
        target_data = target_data.reshape(-1, self.input_dim)
        x1 = torch.zeros(seq_len, self.n_reservoir1)
        if torch.cuda.is_available():
            x1 = x1.to(device)

        updata_state = False

        eps_c_sum = 0
        eps_c_lst = []

        for t in range(int(seq_len)):


            u = input_data[t, :]

            if t % seq_len == 0:
                x1[t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1 + self.b_res1)
            else:
                # self.b_res1 = torch.randn([self.n_reservoir1, 1])
                # nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
                # self.b_res1 = self.b_res1.squeeze(-1).to(device)
                x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * torch.tanh(u @ self.Win1 +
                                                                                                 x1[t - 1,
                                                                                                 :] @ self.W_res1 +
                                                                                                 self.b_res1)

        y_out = x1[:, :int(self.n_reservoir1 / 3)] @ self.W_out.t()

        # y_out = y_out.reshape(seq_len, self.n_out)

        return y_out

    def forward_meta_tactus_layer(self, input_data, target_data, seq_len):
        y_out = self.tactus_predictor(input_data.unsqueeze(0))

        return y_out

    def forward_meta_complex_prediction_layer(self, input_data, target_data, seq_len):
        y_out, _ = self.complex_rhythm_predictor(input_data.unsqueeze(0))

        return y_out

    def forward(self, input_data, target_data=None, target_tactus=None, rhythm_pattern=None, eval_state=False):
        batch_size = input_data.size(0)
        seq_len = input_data.size(1)

        input_data = input_data.reshape(-1, self.input_dim)

        self.Win1[:, 40:] = 0
        self.Win2[:, 40:] = 0



        if eval_state is False:
            x1 = torch.zeros(batch_size, seq_len, self.n_reservoir1)

            if torch.cuda.is_available():
                x1 = x1.to(device)
                input_data = input_data.to(device)

            w_out_layer = nn.Linear(in_features=int(self.n_reservoir1 / 3), out_features=self.n_out, bias=False)
            w_out_layer.weight = torch.nn.Parameter(self.W_out.detach().cpu())
            if torch.cuda.is_available():
                w_out_layer = w_out_layer.to(device)
            optimizer = optim.SGD(w_out_layer.parameters(), lr=self.output_learning_rate, momentum=self.momentum)
            # criterion = nn.MSELoss()
            update_steps = 40
            self.W_out = w_out_layer.weight


            with tqdm.tqdm(total=batch_size) as pbar:
                eps_c_lst = []


                for b in range(batch_size):
                    for t in range(seq_len):
                        u = input_data[b * seq_len + t, :].detach()

                        if t == 0:
                            # x1[b, t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1 + self.b_res1)
                            x1[b, t, :] = self.leaky_rate1 * activation_f(u @ self.Win1 + self.b_res1)
                        else:
                            # Add some noise
                            self.b_res1 = torch.randn([self.n_reservoir1, 1])
                            nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
                            self.b_res1 = self.b_res1.squeeze(-1).to(device)

                            # x1[b, t, :] = (1 - self.leaky_rate1) * x1[b, t - 1, :] + self.leaky_rate1 * torch.tanh(
                            #     u @ self.Win1 + x1[b, t - 1, :] @ self.W_res1 + self.b_res1)
                            x1[b, t, :] = (1 - self.leaky_rate1) * x1[b, t - 1, :] + self.leaky_rate1 * activation_f(
                                u @ self.Win1 + x1[b, t - 1, :] @ self.W_res1 + self.b_res1)


                            torch.cuda.empty_cache()


                    pbar.update(1)

                    criterion = nn.MSELoss()

                for i in range(batch_size):
                    out = w_out_layer(x1[i, :, :int(self.n_reservoir1 / 3)].detach())
                    loss = criterion(out, target_data[i])
                    # loss = self.smape_loss(out, target_data[i]) + self.smape_loss_inverse(out, target_data[i])
                    # print(self.smape_loss(out, target_data[i]))
                    # print(self.smape_loss_inverse(out, target_data[i]))
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

            y_out = x1[:, :, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
            y_out = y_out.view(batch_size, seq_len, self.n_out)

            return y_out, x1.reshape(batch_size, seq_len, -1)
        else:
            tatum_target, tactus_target = generate_tatum_and_tactus(input=input_data, pattern=rhythm_pattern)

            # eval state
            target_sin = target_tactus.detach().clone()
            for i in range(len(target_sin)):
                for j in range(target_sin.size(-1)):
                    # zero_regions = self.detect_non_empty_zero_regions(target_data[i, j])
                    zero_regions = detect_non_empty_zero_regions(target_sin[i, :, j])
                    # target_data[i, j] = self.replace_zero_regions_with_sine_wave(time_series=target_data[i, j], zero_regions=zero_regions, frequency=0.5, amplitude=60)
                    target_sin[i, :,  j] = replace_zero_regions_with_sine_wave(time_series=target_sin[i, :, j], zero_regions=zero_regions, frequency=0.5, amplitude=80)
            target_sin = target_sin.reshape(-1, self.input_dim)
            target_data = target_data.reshape(-1, self.input_dim)
            target_tactus = target_tactus.reshape(-1, self.input_dim)
            x_tatum_pred_state = torch.zeros(batch_size * seq_len, self.n_reservoir1).to(device)
            x_long_term_pred_state = torch.zeros(batch_size * seq_len, self.n_reservoir1).to(device)
            x_tactus_pred_state = torch.zeros(batch_size * seq_len, self.n_reservoir1).to(device)
            motor_state = torch.zeros(batch_size * seq_len, self.n_reservoir1).to(device)


            update_steps = 1000
            update_tactus_steps = 400


            updata_state = False
            self.update_output = True
            feedback_time = 0
            want_fb = False


            eps_c_sum = 0
            eps_c_lst = []

            y_tatum_tensor = torch.zeros_like(target_data)
            y_out_tactus_tensor = torch.zeros_like(target_data)
            y_complex_pred_tensor = torch.zeros_like(target_data)
            y_complex_pred_tensor_2 = torch.zeros_like(target_data)
            y_long_term_tensor = torch.zeros_like(target_data[:, 0])
            stop_flag_lst = []
            stop_flag_lst.append(0)
            replaced_input = input_data.clone().detach()
            feedback_input = torch.zeros_like(input_data)

            # _, self.W_res2, _, _ = self.w_weight_generator.generate(n=self.n, eps_c=-0.1)

            pattern_lst = []
            last_peak = 0

            pattern_start = False
            predicted_state = 1.0
            predicted_state_lst = []
            last_peak_flag = []
            matrix_state = 1
            flag = True

            # self.tactus_predictor.esn.W_in = self.Win1.t()
            # self.tactus_predictor.esn.fc.weight = nn.Parameter(self.W_out.clone().detach())


            for t in range(int(batch_size * seq_len)):


                u = input_data[t, :]

                if t % seq_len == 0:
                    # print(f'sample {t/seq_len} is done!')
                    self.update_output = True

                    feedback_time = 0
                    x_tatum_pred_state[t, :] = self.leaky_rate1 * activation_f(u @ self.Win1 + self.b_res1)
                    y_tatum_tensor[t, :] = x_tatum_pred_state[t, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
                    x_long_term_pred_state[t, :] = self.leaky_rate1 * activation_f(y_tatum_tensor[t].unsqueeze(0)[:, 0] @ self.Win2 + self.b_res2)

                    # # Step 1: Prepare the data
                    # # tatum_pattern = '1001'
                    # # output_seq = torch.tensor([int(char) for char in tatum_pattern], dtype=torch.float32).repeat(20, 1).view(1, -1, 1).to(device)
                    # output_seq = torch.tensor([int(char) for char in rhythm_pattern], dtype=torch.float32).repeat(20, 1).view(1, -1, 1).to(device)
                    # input_seq = torch.ones_like(output_seq).float().to(device)
                    #
                    # # Step 2: Design the network
                    # network = self.Reservoir_long_term.to(device)
                    #
                    # # Step 3: Train the network
                    # criterion = nn.BCELoss()
                    # optimizer = optim.Adam(network.parameters(), lr=0.002)
                    #
                    # # Training loop
                    # num_epochs = 2000
                    # for epoch in range(num_epochs):
                    #     optimizer.zero_grad()
                    #     output = network(input_seq)
                    #     loss = criterion(output, output_seq)
                    #     loss.backward()
                    #     optimizer.step()
                    #
                    #     if (epoch + 1) % 100 == 0:
                    #         print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')

                else:
                    # self.b_res1 = torch.randn([self.n_reservoir1, 1])
                    # nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
                    # self.b_res1 = self.b_res1.squeeze(-1).to(device)
                    # self.b_res2 = torch.randn([self.n_reservoir1, 1])
                    # nn.init.sparse_(self.b_res2, sparsity=0.1, std=0.01)
                    # self.b_res2 = self.b_res2.squeeze(-1).to(device)

                    if self.update_output:
                        x_tatum_pred_state[t, :] = (1 - self.leaky_rate1) * x_tatum_pred_state[t - 1, :] + self.leaky_rate1 * activation_f(u @ self.Win1
                                                                                                      +
                                                                                                     x_tatum_pred_state[t - 1,
                                                                                                     :] @ self.W_res1 +
                                                                                                     self.b_res1)
                    else:

                        x_tatum_pred_state[t, :] = (1 - self.leaky_rate1) * x_tatum_pred_state[t - 1, :] + self.leaky_rate1 * activation_f(replaced_input[t, :] @ self.Win1 +
                                                                                                         x_tatum_pred_state[t - 1,
                                                                                                         :] @ self.W_res1 +
                                                                                                         self.b_res1)

                    if want_fb:
                        # if t > 12000:
                        #     input_data[t + 32, 0] = y_complex_pred_tensor[self.last_peak_prediction + feedback_time - 1, 0] * 3
                        #     feedback_time += 1
                        # Constants
                        amplitude = 85
                        length = 59
                        cooldown_period = 60
                        last_detection = -cooldown_period  # Initialize to ensure first detection works

                        if t > 12000:
                            if t + 33 + length+1 < 15000:
                                if y_complex_pred_tensor[12000 + feedback_time - 1, 0] > 20:
                                    # input_data[t + 40, 0] = y_complex_pred_tensor[12000 + feedback_time - 1, 0] * 2
                                    x_values = torch.linspace(0, 2 * torch.pi, length + 1)
                                    sine_wave = torch.sin(0.5 * x_values) * amplitude
                                    input_data[t + 33:t + 33 + length+1, 0] = sine_wave

                            # current_value = y_complex_pred_tensor[10000 + feedback_time - 1, 0]
                            #
                            # # Check for the peak condition
                            # if current_value > 10 and t - last_detection >= cooldown_period:
                            #     # Replace the next 60 time steps with a half-phase sine wave
                            #     x_values = torch.linspace(0, 2 * torch.pi, length + 1)
                            #     sine_wave = torch.sin(0.5 * x_values) * amplitude
                            #     if t + 32 + length < 15000:
                            #         input_data[t + 32:t + 32 + length+1, 0] = sine_wave
                            #
                            #     # Update the last detection time to enforce the cooldown period
                            #     last_detection = t

                            feedback_time += 1

                            # if feedback_time == 0:
                            #     if y_tatum_tensor[self.last_peak_prediction, 0] >= 0:
                            #         feedback_input[t+32, 0] = y_tatum_tensor[self.last_peak_prediction-1, 0]
                            #     feedback_time += 1
                            # else:
                            #     if y_tatum_tensor[self.last_peak_prediction+feedback_time, 0] >= 0:
                            #         if self.last_peak_prediction+feedback_time <= feedback_input.size(0)-100:
                            #             feedback_input[t+32, 0] = y_tatum_tensor[self.last_peak_prediction+feedback_time-1, 0]
                            #     feedback_time += 1

                    ### metronome prediction ###
                    if t % update_steps == 0 and t / update_steps != 0:
                        # if t <= 4000:
                        if t <= 1000:
                            self.task_metalearn_tatum_layer(input_data[t-update_steps:t],
                                                            input_data[t-update_steps+33:t+33],
                                                            # tatum_target[0][t - update_steps:t, :],
                                                            update_time_step=update_steps, update_state=self.update_output)


                    y_tatum_tensor[t, :] = x_tatum_pred_state[t, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
                    # y_tatum_tensor = torch.clamp(y_tatum_tensor, min=0)


                    ### tactus prediction ###
                    y_tactus = self.tactus_predictor(torch.tensor([y_tatum_tensor[t, 0] + input_data[t]], dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(device))
                    # y_tactus = self.tactus_predictor(torch.tensor([input_data[t]], dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(device))
                    # y_tactus = self.tactus_predictor(torch.tensor([y_tatum_tensor[t, 0] * 4 + input_data[t]], dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(device))

                    y_out_tactus_tensor[t, :] = y_tactus

                    if t % update_tactus_steps == 0 and t / update_tactus_steps != 0:
                        if t >= 2000 and t <= 3000:
                            self.task_metalearn_tactus_layer(y_tatum_tensor[t - update_steps:t] + input_data[t - update_steps:t],
                                                            # input_data[t - update_steps+33:t+33],
                                                            # tactus_target[0][0, t - update_steps:t, :] + 0.1 * input_data[t - update_steps + 33:t + 33],
                                                            tactus_target[0][0, t - update_steps:t, :],
                                                            update_time_step=update_steps, update_state=self.update_output)
                            # self.task_metalearn_tactus_layer(y_tatum_tensor[t - update_steps:t] * 4 + input_data[t - update_steps:t],
                            # # # self.task_metalearn_tactus_layer(y_tatum_tensor[t - update_steps:t] + input_data[t - update_steps:t],
                            #                                 input_data[t - update_steps+33:t+33]/5,
                            #                                 update_time_step=update_steps, update_state=self.update_output)
                            # peaks_in_tatum, _ = find_peaks(y_tatum_tensor[t - update_tactus_steps:t].squeeze(1).detach().cpu().numpy())
                            # target_tactus_current_step = torch.zeros_like(y_tatum_tensor[t - update_tactus_steps:t]).to(device)
                            # for peak in peaks_in_tatum:
                            #     widen_steps = 30
                            #     start_widen = max(0, peak - widen_steps)
                            #     end_widen = min(update_tactus_steps, peak + widen_steps + 1)
                            #     # widened_tensor[batch, start_widen:end_widen, feature] = pulse_value
                            #     x = torch.linspace(0, 2 * torch.pi, end_widen - start_widen)
                            #     target_tactus_current_step[start_widen:end_widen, 0] = 40 * torch.sin(0.5 * x)
                            # self.task_metalearn_tactus_layer(y_tatum_tensor[t, 0] + input_data[t - update_tactus_steps:t]/2,
                            #                                 # y_tatum_tensor[t - update_steps:t],
                            #                                 target_tactus_current_step,
                            #                                 update_time_step=update_tactus_steps, update_state=self.update_output)


                    ### the final complex pattern prediction ###
                    y_final, motor_state[t, :] = self.complex_rhythm_predictor(torch.tensor([y_tatum_tensor[t, 0] * 2 + y_out_tactus_tensor[t, 0]], dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(device))
                    # y_final, motor_state[t, :] = self.complex_rhythm_predictor(torch.tensor([y_tatum_tensor[t, 0] * 4 + y_out_tactus_tensor[t, 0] * 20], dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(device))
                    y_complex_pred_tensor[t, :] = y_final

                    if t % update_steps == 0 and t / update_steps != 0:
                        if t >= 2000 and t <= 4000:
                            self.task_metalearn_complex_prediction_layer(y_tatum_tensor[t - update_steps:t] * 2 + y_out_tactus_tensor[t - update_steps:t],
                            # self.task_metalearn_complex_prediction_layer(y_tatum_tensor[t - update_steps:t] * 4 + y_out_tactus_tensor[t - update_steps:t] * 20,
                                                                        input_data[t - update_steps + 33:t+33],
                                                                        update_time_step=update_steps, update_state=self.update_output)


                    ###  higher level cognition (long term prediction) ###
                    # need to add auto alignment of pattern (have no idea now)
                    if matrix_state == 1:
                        y_long_term_tensor[t] = 10
                    else:
                        y_long_term_tensor[t] = -10


                    if t > 4000:

                        # if target_tactus[t, 0] > 0:
                        #     pattern_start = True
                        #     if flag:
                        #         pattern_current = torch.tensor([1], dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(device)
                        #         next_output = self.Reservoir_long_term(pattern_current)
                        #         flag = False

                        if t == 4001:
                            # learn the pattern
                            # Find all peaks in target_tactus
                            target_peaks, _ = find_peaks(target_tactus[:, 0].cpu())

                            # Filter peaks that are larger than t
                            peaks_after_t = target_peaks[target_peaks > 2500]

                            if len(peaks_after_t) >= 2:
                                # Define the interval between the first two peaks after t
                                interval = peaks_after_t[:2]

                                # # Find all peaks in y_tatum_tensor
                                # all_peaks_tatum, _ = find_peaks(y_tatum_tensor[:, 0].detach().cpu().numpy())

                                # Initialize an empty list to store the indices of the peaks
                                all_peaks_tatum = []

                                # Loop through the tensor, starting from index 2 to avoid out-of-range issues
                                for t in range(2, len(y_tatum_tensor)):
                                    # Check if the current value is a peak by comparing differences
                                    if (y_tatum_tensor[t - 1, 0] - y_tatum_tensor[t - 2, 0] > 0) and (
                                            y_tatum_tensor[t, 0] - y_tatum_tensor[t - 1, 0] < 0):
                                        # if y_tatum_tensor[t - 1, 0] > 5:
                                        # If both conditions are satisfied, it's a peak, so store the index (t-1)
                                        all_peaks_tatum.append(t - 1)

                                # Convert the peaks list to a numpy array, similar to what find_peaks returns
                                all_peaks_tatum = np.array(all_peaks_tatum)

                                # Filter peaks in y_tatum_tensor that lie within the interval
                                peaks_in_interval_tatum = all_peaks_tatum[(all_peaks_tatum >= interval[0]-20) & (all_peaks_tatum <= interval[1]-20)]

                                filtered_peaks = []
                                i = 0
                                while i < len(peaks_in_interval_tatum):
                                    filtered_peaks.append(peaks_in_interval_tatum[i])
                                    j = i + 1
                                    # Skip over elements while the distance is less than 30
                                    while j < len(peaks_in_interval_tatum) and peaks_in_interval_tatum[j] - \
                                            peaks_in_interval_tatum[i] < 30:
                                        j += 1
                                    i = j  # Move to the next valid element
                                peaks_in_interval_tatum = filtered_peaks

                                # Find all peaks in y_tatum_tensor
                                all_peaks_target, _ = find_peaks(target_data[:, 0].cpu())

                                # Filter peaks in y_tatum_tensor that lie within the interval
                                peaks_in_interval_target = all_peaks_target[(all_peaks_target >= interval[0]) & (all_peaks_target <= interval[1]-20)]
                                # peaks_in_interval_tatum = filter_peaks(peaks_in_interval_tatum, min_distance=50)

                                tatum_pattern = ['0'] * len(peaks_in_interval_tatum)

                                # Track the peaks that have already been chosen
                                chosen_peaks = set()

                                # Loop through each peak in peaks_in_interval_target
                                for target_peak in peaks_in_interval_target:
                                    # Find the closest peak in peaks_in_interval_tatum
                                    closest_peak = None
                                    closest_distance = float('inf')

                                    for i, tatum_peak in enumerate(peaks_in_interval_tatum):
                                        if i not in chosen_peaks:
                                            distance = abs(target_peak - tatum_peak)
                                            if distance < closest_distance:
                                                closest_distance = distance
                                                closest_peak = i

                                    # Mark the closest peak as chosen and set corresponding bit in tatum_pattern
                                    if closest_peak is not None:
                                        tatum_pattern[closest_peak] = '1'
                                        chosen_peaks.add(closest_peak)

                                # Return the binary string
                                tatum_pattern = ''.join(tatum_pattern)
                                print(tatum_pattern)


                                # Step 1: Prepare the data
                                # output_seq = torch.tensor([int(char) for char in tatum_pattern], dtype=torch.float32).repeat(20, 1).view(1, -1, 1).to(device)
                                output_seq = torch.tensor([int(char) for char in tatum_pattern],
                                                          dtype=torch.float32).repeat(40, 1).view(1, -1, 1).to(device)
                                input_seq = torch.ones_like(output_seq).float().to(device)

                                # Step 2: Design the network
                                network = self.Reservoir_long_term.to(device)

                                # Step 3: Train the network
                                criterion = nn.BCELoss()
                                optimizer = optim.Adam(network.parameters(), lr=0.005)

                                # Training loop
                                num_epochs = 1000
                                for epoch in range(num_epochs):
                                    optimizer.zero_grad()
                                    output = network(input_seq)
                                    loss = criterion(output, output_seq)
                                    loss.backward()
                                    optimizer.step()

                                    if (epoch + 1) % 100 == 0:
                                        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')


                        target_peaks_after_t = target_peaks[target_peaks > 4000]
                        # if target_tactus[t, 0] > 0:
                        if t == target_peaks_after_t[0] - 10:
                            pattern_start = True
                            if flag:
                                peaks_in_tatum, _ = find_peaks(y_tatum_tensor[:, 0].detach().cpu().numpy(), height=5)
                                filtered_peaks = np.array([peak for peak in peaks_in_tatum if peak < target_peaks_after_t[0]])
                                closest_peak = peaks_in_tatum[np.abs(filtered_peaks - target_peaks_after_t[0]).argmin()]
                                print(closest_peak)
                                # if closest_peak - target_peaks_after_t[0] > -50 and closest_peak - target_peaks_after_t[0] <= 0:
                                pattern_current = torch.tensor([1], dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(device)
                                next_output = self.Reservoir_long_term(pattern_current)
                                predicted_state_lst.append(next_output)
                                last_peak_flag.append(t + 30)
                                flag = False

                        if pattern_start:
                            if y_tatum_tensor[t-1, 0] - y_tatum_tensor[t-2, 0] > 0 and y_tatum_tensor[t, 0] - y_tatum_tensor[t-1, 0] < 0:
                                # if y_tatum_tensor[t-1, 0] > 5:
                                # Predict the next time step value
                                # if t - last_peak > 30:
                                if t - last_peak > 1:
                                    # print(t)
                                    pattern_current = torch.tensor([1], dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(device)
                                    next_output = self.Reservoir_long_term(pattern_current)
                                    predicted_next_value = (next_output[0, -1, 0] > 0.5).float().item()
                                    # print(f"Predicted next time step value: {predicted_next_value}")
                                    predicted_state_lst.append(predicted_next_value)
                                    # Overwrite to get the prediction of the complex rhythm ###
                                    # if predicted_next_value == 0.0:
                                    #     y_complex_pred_tensor[t-50:t+50] = 0
                                    # else:
                                    #     y_complex_pred_tensor[t-30:t+30] = y_complex_pred_tensor[t - 30:t+30]

                                    last_peak_flag.append(t + 30)
                                    last_peak = t - 1

                        if t in last_peak_flag:
                            index_of_t = last_peak_flag.index(t)
                            state = predicted_state_lst[index_of_t]
                            print(t, state)
                            if state == 0.0:
                                self.complex_rhythm_predictor.esn.W = EulerMatrixGenerator_3(leaky_rate=0.03).generate()[1]
                                # self.complex_rhythm_predictor.esn.W = torch.zeros_like(self.complex_rhythm_predictor.esn.W).to(device)
                                matrix_state = -1
                            else:
                                self.complex_rhythm_predictor.esn.W = EulerMatrixGenerator(leaky_rate=0.03).generate(eps_k=None)[1]
                                matrix_state = 1
                                    # if predicted_state == 0.0:
                                    #     self.complex_rhythm_predictor.esn.W = EulerMatrixGenerator_1(leaky_rate=0.03).generate()[1]
                                    #     # self.complex_rhythm_predictor.esn.W = torch.zeros_like(self.complex_rhythm_predictor.esn.W).to(device)
                                    #     matrix_state = -1
                                    #
                                    # else:
                                    #     self.complex_rhythm_predictor.esn.W = EulerMatrixGenerator_2(leaky_rate=0.03).generate(eps_k=None)[1]
                                    #     matrix_state = 1

                            # if t == last_peak_flag + 50:
                            #     if predicted_state == 1.0:
                            #         self.complex_rhythm_predictor.esn.W = EulerMatrixGenerator_3(leaky_rate=0.03).generate()[1]
                            #         matrix_state = -1


                                ### Overwrite to get the prediction of the complex rhythm ###

                                # if predicted_next_value == 0.0:
                                #     y_long_term_tensor[t-30:t+30] = 0
                                # else:
                                #     y_long_term_tensor[t-30:t] = y_tatum_tensor[t - 30:t, 0]
                                # last_peak = t-1'''



            # # Assuming x_states_lst is already defined
            # x_states = torch.stack(x_states_lst).cpu().numpy()
            # time_steps = x_states.shape[0]  # Corrected to use shape attribute for numpy array
            # zero_padding_factor = 2
            # Select one hidden unit for analysis.
            # index_lst = [3, 33, 45, 60, 164, 165, 166, 205]
            # for i in range(len(index_lst)):
            #     hidden_unit_index = index_lst[i]
            #     hidden_state_series = x_states[:, hidden_unit_index]
            #
            #     # Plot the time series of hidden state
            #     plt.plot(hidden_state_series)
            #     plt.xlabel('Time')
            #     plt.ylabel('Hidden State Value')
            #     plt.title(f'Time Series of Hidden State {index_lst[i]}')
            #     plt.show()
            #
            #     # Zero-padding
            #     padded_length = time_steps * zero_padding_factor
            #     padded_hidden_state_series = np.zeros(padded_length)
            #     padded_hidden_state_series[:time_steps] = hidden_state_series
            #
            #     # Compute FFT
            #     fft_values = fft(padded_hidden_state_series)
            #     fft_magnitude = np.abs(fft_values)
            #     frequencies = fftfreq(padded_length, d=1.0)  # Sampling interval d=1.0
            #
            #     # Plot the frequency spectrum
            #     plt.plot(frequencies[:padded_length // 2], fft_magnitude[:padded_length // 2])
            #     plt.xlabel('Frequency')
            #     plt.ylabel('Magnitude')
            #     plt.title(f'Frequency Spectrum of Hidden State {index_lst[i]}')
            #     plt.show()

            y_tatum_out = y_tatum_tensor.reshape(batch_size, seq_len, self.n_out)
            y_long_term_out = y_long_term_tensor.reshape(batch_size, seq_len, 1)
            y_out_tactus_out = y_out_tactus_tensor.reshape(batch_size, seq_len, 1)
            y_complex_pred_out = y_complex_pred_tensor.reshape(batch_size, seq_len, 1)
            y_complex_pred_out_2 = y_complex_pred_tensor_2.reshape(batch_size, seq_len, 1)

            # return y_out, x_tatum_pred_state.reshape(batch_size, seq_len, -1), torch.tensor(eps_c_lst), y_predicted_early, y_predicted_late, feedback_input, replaced_input
            return y_tatum_out, y_out_tactus_out, y_complex_pred_out, y_long_term_out, motor_state
