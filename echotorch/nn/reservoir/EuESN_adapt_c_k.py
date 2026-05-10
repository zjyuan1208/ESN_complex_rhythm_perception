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
import matplotlib.pyplot as plt
from echotorch.nn.linear.RRCell import RRCell
from scipy.signal import find_peaks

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
        self.dc = 0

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

    def change_diagonal(self, matrix):
        diagonal = torch.diag(matrix)
        reciprocal = 1.0 / diagonal
        matrix.diagonal().copy_(reciprocal)
        return matrix

    def generate(self, n=40, eps_c=None, hidden_states=None, pos=None, neg=None):
        setup_seed(1234)
        # self.A = nn.init.sparse_(self.A, sparsity=0.1, std=0.01)
        # self.W = (self.A - (1 - self.leaky_rate) * torch.eye(n ** 2 * 3).cuda()) / self.leaky_rate

        if eps_c is not None:
            # self.c = self.c * (1 + eps_c)
            self.CN = self.CN * (1 - eps_c)
            self.dx = self.dt / self.CN * torch.max(torch.max(self.c)) * math.sqrt(2)
            self.dy = self.dx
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

        # # Small number to be added to the edge of the matrix
        # eps_dk = 1
        #
        # # Step 1: Create a matrix filled with eps_dk of the same size as k
        # edge_matrix = torch.full_like(self.k, eps_dk)
        #
        # # Step 2: Create an inner matrix to subtract from the edge_matrix
        # inner_matrix = torch.full((self.k.size(0) - 2, self.k.size(1) - 2), eps_dk)
        #
        # # Place the inner matrix into the center of edge_matrix
        # edge_matrix[1:-1, 1:-1] = edge_matrix[1:-1, 1:-1] - inner_matrix
        #
        # # Step 3: Add the resulting edge_matrix to k
        # self.k += edge_matrix
        if pos is not None:
            if neg is not None:
                for l in range(len(pos)):
                    self.k_x[int(pos[l] / self.n), int(pos[l] % self.n)] -= 0.002
                    self.k_y[int(pos[l] / self.n), int(pos[l] % self.n)] -= 0.002
                    self.k_x[int(neg[l] / self.n), int(neg[l] % self.n)] += 0.002
                    self.k_y[int(neg[l] / self.n), int(neg[l] % self.n)] += 0.002
        else:
            self.k_x = torch.zeros_like(self.c).cuda()
            self.k_y = torch.zeros_like(self.c).cuda()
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


            # self.dkx -= torch.where(P_energy >= baseline_P_energy, 0.00000003 * accumulated_ox, 0).reshape(self.n, self.n)
            self.k_x -= torch.where(P_energy >= baseline_P_energy, 0.0000003 * accumulated_ox, 0).reshape(self.n, self.n)
            # self.dky -= torch.where(P_energy >= baseline_P_energy, 0.00000003 * accumulated_oy, 0).reshape(self.n, self.n)
            self.k_y -= torch.where(P_energy >= baseline_P_energy, 0.0000003 * accumulated_oy, 0).reshape(self.n, self.n)
            # self.dkx -= torch.where(P_energy >= baseline_P_energy, 0.001, 0).reshape(self.n, self.n)
            # self.dky -= torch.where(P_energy >= baseline_P_energy, 0.001, 0).reshape(self.n, self.n)

            # Add positive value everywhere in dkx and dky
            average_baseline_threshold = torch.mean(baseline_P_energy)

            if torch.mean(P_energy) > average_baseline_threshold:
                self.k_x += torch.where(P_energy < baseline_P_energy, 0.0000003 * accumulated_ox, 0).reshape(self.n, self.n)
                self.k_y += torch.where(P_energy < baseline_P_energy, 0.0000003 * accumulated_oy, 0).reshape(self.n, self.n)
                self.k_x = self.k_x.reshape(self.n, self.n)
                self.k_y = self.k_y.reshape(self.n, self.n)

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

def calculate_mse(output1, output2):
    return torch.mean((output1 - output2)**2, dim=0)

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

class EuESN_adapt_c_k(nn.Module):
    def __init__(self, input_dim, n_reservoir1, n_reservoir2, n_out, connectivity=0.1, spectral_radius=0.6,
                 leaky_rate1=0.03, leaky_rate2=0.7, downsample_factor=40, prediction_horizon=5, mask_state=True, eval_state=True):
        super(EuESN_adapt_c_k, self).__init__()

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

        self.w_weight_generator = EulerMatrixGenerator()
        # self.w_weight_generator = SparseMatrixGenerator(connectivity=self.connectivity,
        #                                               spectral_radius=self.spectral_radius, apply_spectral_radius=True,
        #                                               scale=1.0, mean=0.0, std=0.000001, minimum_edges=0)

        # self.Win1 = weight_generator.generate((input_dim * 2, n_reservoir1))
        self.Win1 = weight_generator.generate((input_dim, n_reservoir1))
        nn.init.xavier_uniform_(self.Win1)

        self.W_fb = weight_generator.generate((input_dim, n_reservoir1))
        nn.init.xavier_uniform_(self.W_fb)



        self.epskx = torch.zeros([self.n * self.n, 1])
        self.epsky = torch.zeros([self.n * self.n, 1])
        self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n)

        self.b_res1 = torch.randn([n_reservoir1, 1])
        nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
        self.b_res1 = self.b_res1.squeeze(-1)

        self.W_out = torch.randn(n_out, int(self.n_reservoir1/3))
        nn.init.xavier_uniform_(self.W_out)

        if torch.cuda.is_available():
            self.Win1 = self.Win1.cuda()
            self.W_fb = self.W_fb.cuda()
            self.W_res1 = self.W_res1.cuda()
            self.b_res1 = self.b_res1.cuda()
            self.W_out = self.W_out.cuda()

        self.leaky_rate = leaky_rate1

    def change_diagonal(self, matrix):
        diagonal = torch.diag(matrix)
        reciprocal = 1.0 / diagonal
        matrix.diagonal().copy_(reciprocal)
        return matrix

    def task_metalearn(self, input, target_data, update_time_step, update_state):
        """ Perform gradient descent for one task in the meta-batch. """
        num_updates = 25
        update_lr = 0.05
        loss = 0
        if update_state:
            for j in range(num_updates - 1):
                output = self.forward_meta(input, target_data, seq_len=update_time_step)
                # loss = self.smape_loss(output, target_data)
                loss = nn.MSELoss()(output, target_data)
                grads = torch.autograd.grad(loss, self.W_out, create_graph=True)
                self.W_out = torch.nn.Parameter(self.W_out - update_lr * grads[0])
        return loss


    def update_c(self, eps_c=0):
        self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n, eps_c=eps_c)

    # def update_k(self, eps_k=0):
    #     self.c *= 1 + eps_k
    #     self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n, eps_c=eps_c)

    def update_c_k(self, eps_c=0, hidden_states=None, pos=None, neg=None):
        self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n, eps_c=eps_c, hidden_states=hidden_states, pos=pos, neg=neg)

    # def update_k(self, eps_k=0):
    #     self.c *= 1 + eps_k
    #     self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n, eps_c=eps_c)

    def forward_meta(self, input_data, target_data, seq_len):
        # batch_size = input_data.size(0)
        # seq_len = input_data.size(1)
        # seq_len = 400

        # input_data = input_data.reshape(-1, self.input_dim)

        self.Win1[:, 40:] = 0

        # eval state
        target_data = target_data.reshape(-1, self.input_dim)
        x1 = torch.zeros(seq_len, self.n_reservoir1)
        if torch.cuda.is_available():
            x1 = x1.cuda()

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
                # self.b_res1 = self.b_res1.squeeze(-1).cuda()
                x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * torch.tanh(u @ self.Win1 +
                                                                                                 x1[t - 1,
                                                                                                 :] @ self.W_res1 +
                                                                                                 self.b_res1)

        y_out = x1[:, :int(self.n_reservoir1 / 3)] @ self.W_out.t()

        # y_out = y_out.reshape(seq_len, self.n_out)

        return y_out

    def get_top_k_positions(self, hidden_states, original_output, target_output, k):
        # Calculate the baseline MSE
        baseline_mse = calculate_mse(original_output, target_output)

        # Initialize a list to store neuron importance scores
        mse_differences = []
        mask = torch.ones(1, hidden_states.shape[1]).cuda()

        for neuron_index in range(int(hidden_states.shape[1]/3)):
            # print(neuron_index)
            # Create a mask tensor with all ones

            # Set the mask value for the current neuron to 0
            mask[0, neuron_index] = 0

            # Create a tensor with masked input series
            masked_inputs = hidden_states * mask

            # Get the output with the masked neurons
            masked_outputs = masked_inputs[:, 0:1600] @ self.W_out.t()

            # Calculate MSE between original output and masked outputs
            mask_mse = calculate_mse(masked_outputs, target_output)

            # Calculate the difference in MSE from the baseline
            mse_difference = mask_mse - baseline_mse
            mse_differences.append(torch.sum(mse_difference))

        mse_differences = torch.stack(mse_differences).view(1600)
        # Get the indices of the top k increasing and top k decreasing neurons
        torch.cuda.empty_cache()
        top_k_increase = torch.argsort(mse_differences, descending=True)[:k]
        top_k_decrease = torch.argsort(mse_differences)[:k]
        # print(torch.max(mse_difference))

        # Convert the tensors to lists if needed
        top_k_increase_indices = top_k_increase.tolist()
        top_k_decrease_indices = top_k_decrease.tolist()

        return top_k_increase_indices, top_k_decrease_indices


    def forward(self, input_data, target_data=None, eval_state=False):
        batch_size = input_data.size(0)
        seq_len = input_data.size(1)

        input_data = input_data.reshape(-1, self.input_dim)

        self.Win1[:, 40:] = 0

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

            if torch.cuda.is_available():
                x1 = x1.cuda()
                input_data = input_data.cuda()

            # W_out is trained
            # w_out_layer = nn.Linear(in_features=self.n, out_features=self.n_out, bias=False)


            w_out_layer = nn.Linear(in_features=int(self.n_reservoir1 / 3), out_features=self.n_out, bias=False)
            w_out_layer.weight = torch.nn.Parameter(self.W_out.detach().cpu())
            if torch.cuda.is_available():
                w_out_layer = w_out_layer.cuda()
            optimizer = optim.SGD(w_out_layer.parameters(), lr=self.output_learning_rate, momentum=self.momentum)
            criterion = nn.MSELoss()
            update_c_steps = 40
            self.W_out = w_out_layer.weight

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
                eps_c_lst = []

                for b in range(batch_size):
                    for t in range(seq_len):
                        u = input_data[b * seq_len + t, :].detach()
                        # if t == 0:
                        if t == 0:
                            x1[b, t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1 + self.b_res1)
                            # x1[b, t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1)
                        else:
                            # add some noise
                            self.b_res1 = torch.randn([self.n_reservoir1, 1])
                            nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
                            self.b_res1 = self.b_res1.squeeze(-1).cuda()

                            x1[b, t, :] = (1 - self.leaky_rate1) * x1[b, t - 1, :] + self.leaky_rate1 * torch.tanh(
                                u @ self.Win1 + x1[b, t - 1, :] @ self.W_res1 + self.b_res1)


                            # y_predicted = x1[b, t-1, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
                            # diff_pre = (y_predicted - target_data[b, t-1, :]) @ self.W_fb
                            # x1[b, t, :] = (1 - self.leaky_rate1) * x1[b, t - 1, :] + self.leaky_rate1 * torch.tanh(
                            #     u @ self.Win1 + diff_pre.detach() + x1[b, t - 1, :] @ self.W_res1 + self.b_res1)


                            # if y_predicted[0] > 10 or y_predicted[1] > 10:
                            #     x1[b, t, :] = (1 - self.leaky_rate1) * x1[b, t - 1, :] + self.leaky_rate1 * torch.tanh(
                            #         u @ self.Win1 + y_predicted.detach() + x1[b, t - 1, :] @ self.W_res1 + self.b_res1)
                            # else:
                            #     x1[b, t, :] = (1 - self.leaky_rate1) * x1[b, t - 1, :] + self.leaky_rate1 * torch.tanh(
                            #         u @ self.Win1 + x1[b, t - 1, :] @ self.W_res1 + self.b_res1)

                            torch.cuda.empty_cache()



                        #     y_predicted = x1[b, t, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
                        #     y_predicted_bias = y_predicted
                        #
                        #     I1[b, t] = gamma * max(beta * I1[b, t - 1] + dt * max(y_predicted_bias[0] - alpha * target_data[b, t, 0], 0), 0)
                        #     I2[b, t] = gamma * max(beta * I2[b, t - 1] + dt * max(target_data[b, t, 0] - alpha * y_predicted_bias[0], 0), 0)
                        #     I3[b, t] = gamma * max(beta * I3[b, t - 1] + dt * max(y_predicted_bias[1] - alpha * target_data[b, t, 1], 0), 0)
                        #     I4[b, t] = gamma * max(beta * I4[b, t - 1] + dt * max(target_data[b, t, 1] - alpha * y_predicted_bias[1], 0), 0)
                        #
                        # if t % update_c_steps == 0 and t / update_c_steps != 0:
                        #     # 0714 version
                        #     '''eps_early = 0.0001
                        #     eps_late = 0.000000001
                        #     I_early = -eps_early * (torch.sum(torch.tensor(I1)[b, t-update_c_steps:t]) + torch.sum(torch.tensor(I3)[b, t-update_c_steps:t]))
                        #     I_late = eps_late * (torch.sum(torch.tensor(I2)[b, t-update_c_steps:t]) + torch.sum(torch.tensor(I4)[b, t-update_c_steps:t]))
                        #
                        #
                        #     # threshold = 0.09
                        #     threshold = 0.0005
                        #     eps_c = 0
                        #
                        #     if I_early < -threshold or I_late > threshold:
                        #         if I_early + I_late < 0:
                        #             eps_c = max(I_early + I_late, -0.0002)
                        #         else:
                        #             eps_c = min(I_early + I_late, 0.0002)
                        #
                        #         self.A, self.W_res1 = self.update_c(A=self.A, eps_c=eps_c)'''
                        #     eps_early = 0.001
                        #     eps_late = 0.01
                        #     # eps_early = -1.0
                        #     # eps_late = 1.0
                        #     I_early = -eps_early * (torch.sum(torch.tensor(I1)[b, t - update_c_steps:t]) + torch.sum(
                        #         torch.tensor(I3)[b, t - update_c_steps:t]))
                        #     I_late = eps_late * (torch.sum(torch.tensor(I2)[b, t - update_c_steps:t]) + torch.sum(
                        #         torch.tensor(I4)[b, t - update_c_steps:t]))
                        #     print('I_early=', I_early)
                        #     print('I_late=', I_late)
                        #
                        #     threshold_up = 10
                        #     threshold_down = 9
                        #     # threshold = 0.005
                        #     eps_c = 0
                        #
                        #     if I_early < -threshold_down or I_late > threshold_up:
                        #         # eps_c = I_early + I_late
                        #         if I_early + I_late < 0:
                        #             eps_c = max(I_early + I_late, -0.005)
                        #         else:
                        #             eps_c = min(I_early + I_late, 0.01)
                        #
                        #         # print(eps_c)
                        #
                        #         self.A, self.W_res1 = self.update_c(A=self.A, eps_c=eps_c)

                    pbar.update(1)
                    #
                    # out = w_out_layer(x1[b, :, :int(self.n_reservoir1 / 3)].detach())
                    # loss = criterion(out, target_data[b])
                    # optimizer.zero_grad()
                    # loss.backward()
                    # optimizer.step()
                    # w_out_layer = nn.Linear(in_features=int(self.n_reservoir1 / 3), out_features=self.n_out, bias=False)
                    # if torch.cuda.is_available():
                    #     w_out_layer = w_out_layer.cuda()
                    #
                    # optimizer = optim.SGD(w_out_layer.parameters(), lr=self.output_learning_rate, momentum=self.momentum)
                    # criterion = nn.MSELoss()

                    # self.W_out = w_out_layer.weight
                for i in range(batch_size):
                    # out = w_out_layer(x1[i, :, 40:80].detach())
                    out = w_out_layer(x1[i, :, :int(self.n_reservoir1 / 3)].detach())
                    # # threshold
                    # target_data[i] = torch.where(target_data[i] > 80, torch.tensor(80).cuda(), torch.tensor(0).cuda())
                    # target_data[i] = target_data[i] / 5
                    # target_data[i][target_data[i] == 0] = -100
                    # minus = target_data[i] - out
                    # minus[target_data[i] != 0] = 0
                    # loss = criterion(target_data[i] - torch.abs(out), torch.zeros_like(out).cuda())
                    loss = criterion(out, target_data[i])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    # self.output(x1[i, :, :int(self.n_reservoir1 / 3)].detach(), target_data[i])
            # self.W_out = w_out_layer.weight

            # y_out = x1[:, :, 40:80] @ self.W_out.t()
            # y_out = torch.relu(x1[:, :, :int(self.n_reservoir1/3)] @ self.W_out.t())
            y_out = x1[:, :, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
            # y_out = x1[:, :, :int(self.n_reservoir1 / 3)] @ self.output.w_out.t().cuda()
            y_out = y_out.view(batch_size, seq_len, self.n_out)

            return y_out, x1.reshape(batch_size, seq_len, -1)
        else:
            # eval state
            target_ori = target_data.clone()
            # for i in range(len(target_ori)):
            #     for j in range(target_ori.size(-1)):
            #         # zero_regions = self.detect_non_empty_zero_regions(target_data[i, j])
            #         zero_regions = detect_non_empty_zero_regions(target_ori[i, :, j])
            #         # target_data[i, j] = self.replace_zero_regions_with_sine_wave(time_series=target_data[i, j], zero_regions=zero_regions, frequency=0.5, amplitude=60)
            #         target_ori[i, :,  j] = replace_zero_regions_with_sine_wave(time_series=target_ori[i, :, j], zero_regions=zero_regions, frequency=0.5, amplitude=80)
            target_ori = target_ori.reshape(-1, self.input_dim)
            x1 = torch.zeros(batch_size * seq_len, self.n_reservoir1)
            if torch.cuda.is_available():
                x1 = x1.cuda()


            # Calculate the new loss function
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

            target_data = target_data.reshape(-1, self.input_dim)

            target_data_norm = torch.zeros_like(target_data)

            I1 = y_predicted_early[:, 0].clone()
            I2 = y_predicted_late[:, 0].clone()
            # I3 = y_predicted_early[:, 1].clone()
            # I4 = y_predicted_late[:, 1].clone()

            I1_diff = torch.zeros_like(I1)
            I2_diff = torch.zeros_like(I2)
            # I4_diff = torch.zeros_like(I4)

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
            norm_4_target = torch.zeros_like(I4)


            # eps_c = 0.05
            # self.update_c(eps_c=eps_c)


            update_c_state = False
            update_k_state = False
            update_c_steps = 400
            update_k_steps = 400

            update_steps = 1000

            eps_c_sum = 0
            eps_c_lst = []

            buffer = self.W_out.clone()

            for t in range(int(batch_size * seq_len)):

                u = input_data[t, :]

                if t % seq_len == 0:
                    x1[t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1 + self.b_res1)

                    # self.W_out = torch.nn.Parameter(buffer)

                    if update_k_state:
                        self.update_c_k(hidden_states=None, pos=None, neg=None)
                    if update_c_state:
                        print(eps_c_sum)
                        self.update_c(eps_c=-eps_c_sum)
                        eps_c_sum = 0
                        print(f'sample {t / seq_len} is finished')
                else:
                    # self.b_res1 = torch.randn([self.n_reservoir1, 1])
                    # nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
                    # self.b_res1 = self.b_res1.squeeze(-1).cuda()
                    x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * torch.tanh(u @ self.Win1 +
                                                                                                     x1[t - 1,
                                                                                                     :] @ self.W_res1 +
                                                                                                     self.b_res1)
                    if update_k_state:
                        if t % update_k_steps == 0 and t / update_k_steps != 0:
                            # self.update_c_k(hidden_states=x1[t-update_c_steps:t, :])
                            top_k_increase, top_k_decrease = self.get_top_k_positions(hidden_states=x1[t-update_k_steps:t, :], original_output=input_data[t-update_k_steps:t],
                                                     target_output=target_ori[t-update_k_steps:t], k=40)
                            # print(top_k_increase)
                            # print(top_k_decrease)
                            self.update_c_k(hidden_states=None, pos=top_k_decrease, neg=top_k_increase)

                    # y_predicted = x1[t - 1, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
                    # diff_pre = (y_predicted - target_data[t - 1, :]) @ self.W_fb
                    # x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * torch.tanh(
                    #     u @ self.Win1 + diff_pre.detach() + x1[t - 1, :] @ self.W_res1 + self.b_res1)

                    # y_predicted = x1[t, :int(self.n_reservoir1 / 3)] @ self.W_out.t() @ self.W_fb
                    # # if y_predicted[t]:
                    # x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * torch.tanh(u @ self.Win1 + y_predicted.detach() +
                    #                                                                                  x1[t - 1,
                    #                                                                                  :] @ self.W_res1 +
                    #                                                                                  self.b_res1)


                    if update_c_state:
                        y_predicted[t] = x1[t, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
                        # y_predicted[t] = torch.clamp(x1[t, :int(self.n_reservoir1 / 3)] @ self.W_out.t(), min=0)
                        # y_predicted[t] = torch.clamp(tensor, min=0)
                        y_predicted_early[t] = y_predicted[t]
                        y_predicted_late[t] = y_predicted[t]

                        if t > update_c_steps:
                            # norm
                            # target_data = target_data.squeeze(0).squeeze(-1)
                            norm_1_target[t] = integral(y=target_data[t - update_c_steps:t], dt=dt, tau=tau)
                            # norm_2_target[t] = integral(y=target_data[t - update_c_steps:t, 1], dt=dt, tau=tau)
                            target_data_norm[t] = (target_data[t] - torch.mean(target_data[t - update_c_steps:t]) * (
                                        1 + delta)) / norm_1_target[t]
                            # target_data_norm[t, 1] = (target_data[t, 1] - torch.mean(target_data[t - update_c_steps:t, 1]) * (
                            #             1 + delta)) / norm_2_target[t]

                            # if I1[t - 1] > I1_max:
                            #     I1_max = beta * I1_max + dt * I1[t - 1]
                            # else:
                            #     I1_max = beta * I1_max
                            #     # p_max_1 = torch.argmax(F.softmax(y_predicted[t - update_c_steps:t, 0]))
                            #     # norm_1 = y_predicted[t - update_c_steps:t, 0][p_max_1] / 10
                            #     norm_1[t] = integral(y=y_predicted[t - update_c_steps:t, 0], dt=dt, tau=tau)
                            #     # print(norm_1[t])
                            #     y_predicted_early[t, 0] = (y_predicted[t, 0] - torch.mean(
                            #         y_predicted[t - update_c_steps:t, 0]) * (1 + delta)) / norm_1[t]
                            #
                            # if I2[t - 1] > I2_max:
                            #     I2_max = beta * I2_max + dt * I2[t - 1]
                            # else:
                            #     I2_max = beta * I2_max
                            #     # p_max_2 = torch.argmax(F.softmax(y_predicted[t - update_c_steps:t, 0]))
                            #     # norm_2 = y_predicted[t - update_c_steps:t, 0][p_max_2]
                            #     norm_2[t] = integral(y=y_predicted[t - update_c_steps:t, 0], dt=dt, tau=tau)
                            #     y_predicted_late[t, 0] = (y_predicted[t, 0] - torch.mean(y_predicted[t - update_c_steps:t, 0]) * (
                            #                 1 + delta)) / norm_2[t]
                            #
                            # if I3[t - 1] > I3_max:
                            #     I3_max = beta * I3_max + dt * I3[t - 1]
                            # else:
                            #     I3_max = beta * I3_max
                            #     # p_max_3 = torch.argmax(F.softmax(y_predicted[t - update_c_steps:t, 1]))
                            #     # norm_3 = y_predicted[t - update_c_steps:t, 1][p_max_3] / 10
                            #     norm_3[t] = integral(y=y_predicted[t - update_c_steps:t, 1], dt=dt, tau=tau)
                            #     y_predicted_early[t, 1] = (y_predicted[t, 1] - torch.mean(
                            #         y_predicted[t - update_c_steps:t, 1]) * (1 + delta)) / norm_3[t]
                            #
                            # if I4[t - 1] > I4_max:
                            #     I4_max = beta * I4_max + dt * I4[t - 1]
                            # else:
                            #     I4_max = beta * I4_max
                            #     # p_max_4 = torch.argmax(F.softmax(y_predicted[t - update_c_steps:t, 1]))
                            #     # norm_4 = y_predicted[t - update_c_steps:t, 1][p_max_4]
                            #     norm_4[t] = integral(y=y_predicted[t - update_c_steps:t, 1], dt=dt, tau=tau)
                            #     y_predicted_late[t, 1] = (y_predicted[t, 1] - torch.mean(y_predicted[t - update_c_steps:t, 1]) * (
                            #                 1 + delta)) / norm_4[t]


                        # I1[t] = gamma * max(
                        #     beta * I1[t - 1] + dt * max(y_predicted_early[t, 0], 0) - alpha_1 * target_data_norm[t, 0], 0)
                        # I2[t] = gamma * max(
                        #     beta * I2[t - 1] + dt * max(target_data_norm[t, 0], 0) - alpha_2 * y_predicted_late[t, 0], 0)
                        # I3[t] = gamma * max(
                        #     beta * I3[t - 1] + dt * max(y_predicted_early[t, 1], 0) - alpha_1 * target_data_norm[t, 1], 0)
                        # I4[t] = gamma * max(
                        #     beta * I4[t - 1] + dt * max(target_data_norm[t, 1], 0) - alpha_2 * y_predicted_late[t, 1], 0)

                            # too early
                            diff_target_I1 = target_data_norm[t] - target_data_norm[t - 1]
                            diff_prediction_I1 = y_predicted_early[t, 0] - y_predicted_early[t - 1, 0]
                            if y_predicted_early[t, 0] > 1:
                                # if target_data_norm[t, 0] > max(y_predicted_early[t, 0], 2):
                                if diff_target_I1 > 0:
                                    if diff_prediction_I1 < 0:
                                        I1_diff[t] = I1_diff[t - 1] + 1

                            # too late
                            diff_target_I2 = target_data_norm[t] - target_data_norm[t - 1]
                            diff_prediction_I2 = y_predicted_late[t, 0] - y_predicted_late[t - 1, 0]
                            if y_predicted_late[t, 0] > 1:
                                # if target_data_norm[t, 0] > max(y_predicted_late[t, 0], 2):
                                if diff_target_I2 < 0:
                                    if diff_prediction_I2 > 0:
                                        I2_diff[t] = I2_diff[t - 1] + 1

                        # diff_target_I4 = target_data_norm[t, 1] - target_data_norm[t - 1, 1]
                        # diff_prediction_I4 = y_predicted_late[t, 1] - y_predicted_late[t - 1, 1]
                        # if target_data_norm[t, 1] > 0:
                        #     if target_data_norm[t, 1] > max(y_predicted_late[t, 1], 2):
                        #         if diff_target_I4 < 0:
                        #             if diff_prediction_I4 > 0:
                        #                 I4_diff[t] = I4_diff[t - 1] + 1

                        if t % update_c_steps == 0 and t / update_c_steps != 0:
                            eps_early = 1
                            eps_late = 1
                            # I_early = -eps_early * (torch.sum(torch.tensor(I1)[t - update_c_steps:t]) + torch.sum(
                            #         torch.tensor(I3)[t - update_c_steps:t]))
                            # I_late = eps_late * (torch.sum(torch.tensor(I2_diff)[t - update_c_steps:t]) + torch.sum(
                            #         torch.tensor(I4_diff)[t - update_c_steps:t]))

                            I_early = -eps_early * torch.sum(torch.tensor(I1_diff)[t - update_c_steps:t])
                            I_late = eps_late * torch.sum(torch.tensor(I2_diff)[t - update_c_steps:t])

                            # print(I_early)
                            # print(I_late)


                            if I_early + I_late > 100:
                                if torch.abs(torch.tensor(eps_c_sum)) < 0.1:
                                    eps_c = 0.02
                                    eps_c_sum -= eps_c
                                    self.update_c(eps_c=eps_c)
                            elif I_early + I_late < -100:
                                if torch.abs(torch.tensor(eps_c_sum)) < 0.1:
                                    eps_c = -0.02
                                    eps_c_sum -= eps_c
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

                        eps_c_lst.append(eps_c_sum * 100)

                    # if t % update_steps == 0 and t / update_steps != 0:
                    #     self.task_metalearn(input_data[t-update_steps:t],
                    #                         target_data[t-update_steps:t],
                    #                         update_time_step=update_steps, update_state=True)

            # x1 = x1.reshape(batch_size, seq_len, -1, 4800)
            # closest_ibi = float('inf')  # Initialize to infinity for comparison
            # closest_ibi_2 = float('inf')  # Initialize to infinity for comparison
            # closest_ibi_3 = float('inf')  # Initialize to infinity for comparison
            # closest_index = -1  # To store the index of the closest ibi
            # closest_index_2 = -1  # To store the index of the closest ibi
            # closest_index_3 = -1  # To store the index of the closest ibi
            #
            # for i in range(1600):
            #     # Find peaks in the signal of the ith node
            #     p, _ = find_peaks(x1.detach().cpu().data[0, :, 0, i].detach().cpu().numpy())
            #
            #     # Calculate ibi by taking the mean of differences in peak locations, scaled by 60
            #     ibi = np.mean(np.diff(p) / 40)
            #
            #     # Check if this ibi is closer to 2 than the current closest_ibi
            #     if abs(ibi - 1) < abs(closest_ibi - 1):
            #         closest_ibi = ibi
            #         closest_index = i
            #     if abs(ibi - 2) < abs(closest_ibi_2 - 2):
            #         closest_ibi_2 = ibi
            #         closest_index_2 = i
            #     if abs(ibi - 3) < abs(closest_ibi_3 - 3):
            #         closest_ibi_3 = ibi
            #         closest_index_3 = i
            #
            # print(f"Closest ibi to 1 is {closest_ibi} at index {closest_index}")
            # print(f"Closest ibi to 2 is {closest_ibi_2} at index {closest_index_2}")
            # print(f"Closest ibi to 3 is {closest_ibi_3} at index {closest_index_3}")

            # ind_point_lst = [40, 84, 300, 600, 1200, 3005]
            # x1 = x1.reshape(batch_size, seq_len, -1, 4800)
            # import matplotlib.pyplot as plt
            # for i in range(len(ind_point_lst)):
            #     plt.figure(figsize=(20, 6))
            #
            #     # x1 = x1.detach().cpu()
            #     # plt.plot(y_target.detach().cpu()[i, :plot_length, 0].data, 'r', label=f'{i}_feat1_ori')
            #     # plt.plot(test_u.detach().cpu()[i, :plot_length, 0].data, 'r', label=f'{i}_feat1_ori')
            #     plt.plot(x1.detach().cpu().data[0, :, 0, ind_point_lst[i]], 'b', label=f'{ind_point_lst[i]}_value')
            #     plt.legend()
            #     # plt.title(f'example_{i}_feature0_mse')
            #     plt.show()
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
            # ind_point = 300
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

            # exit()

            # y_out = torch.relu(x1[:, :int(self.n_reservoir1/3)] @ self.W_out.t())
            # y_out = x1[:, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
            # self.W_out = self.W_out.detach()
            # self.W_out[:, :40] = 0
            # y_out = x1[:, 160:int(self.n_reservoir1 / 3)] @ self.W_out.t()[160:, :]
            y_out = x1[:, 721] * 1000
            # y_out = x1[:, :int(self.n_reservoir1 / 3)] @ self.output.w_out.t().cuda()
            # y_out = x1 @ self.W_out.t()

            y_out = y_out.reshape(batch_size, seq_len, self.n_out)

            return y_out, x1.reshape(batch_size, seq_len, -1), torch.tensor(eps_c_lst), y_predicted_early, y_predicted_late


