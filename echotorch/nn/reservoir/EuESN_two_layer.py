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
            self.c = self.c * (1 + eps_c)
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
                    self.k_x[int(neg[l] / self.n), int(neg[l] % self.n)] += 0.1
                    self.k_y[int(neg[l] / self.n), int(neg[l] % self.n)] += 0.1
        else:
            self.k_x = torch.zeros_like(self.dkx).cuda()
            self.k_y = torch.zeros_like(self.dky).cuda()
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
    # return (1 - 1.9 / (2 + x ** 2))*torch.tanh(x)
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

def generate_periodical_signals(length=5000, pulse_interval=140, peak_shape=None):
    # Generate a periodic signal with a pulse of 1 every pulse_interval steps
    original_signal = np.zeros(length)
    original_signal[::pulse_interval] = peak_shape.max().cpu()

    # Skip a pulse every two beats
    skip_signal = original_signal.copy()
    skip_signal[2 * pulse_interval::3 * pulse_interval] = 0

    if peak_shape is None:
        result_tensor = skip_signal.copy()
        for i in range(len(skip_signal)):
            if skip_signal[i] != 0:
                result_tensor[i - 21: i + 41] = skip_signal[i]
    else:
        ind, _ = find_peaks(peak_shape.cpu())
        # ind = 21

        result_tensor = skip_signal.copy()
        for i in range(len(skip_signal)):
            if skip_signal[i] != 0:
                if i - ind[0] > 0:
                    if i + (len(peak_shape) - ind[0]) < 4700:
                        # result_tensor[i - 21: i + 41] = peak_shape.cpu()
                        # result_tensor[i - 21: i] = peak_shape[:21].cpu()
                        result_tensor[i - ind[0]: i + (len(peak_shape) - ind[0])] = peak_shape.cpu()

    skip_signal = result_tensor

    return original_signal, skip_signal

def threshold_binary(tensor, threshold):
    """
    Apply thresholding to a tensor, replacing values below the threshold with 0
    and others with 1.

    Parameters:
    - tensor (torch.Tensor): Input tensor.
    - threshold (float): Threshold value.

    Returns:
    - torch.Tensor: Processed tensor.
    """
    # Create a binary mask based on the threshold
    mask = tensor >= threshold

    # Apply the thresholding
    tensor_binary = torch.zeros_like(tensor)
    tensor_binary[mask] = 1

    return tensor_binary

def output_layer_activation_f(x):
    return torch.tanh(x)
    # return (1 - 1.9 / (2 + x ** 2)) * torch.tanh(x)


class CubeActivation(nn.Module):
    def forward(self, x):
        # return x**3
        # return (1 - 1.9 / (2 + x ** 2))*torch.tanh(x)
        return torch.tanh(x)

class EuESN_two_layer_output(nn.Module):
    def __init__(self, input_dim, n_reservoir1, n_reservoir2, n_out, connectivity=0.1, spectral_radius=0.6,
                 leaky_rate1=0.03, leaky_rate2=0.7, downsample_factor=40, prediction_horizon=5, mask_state=True, eval_state=True):
        super(EuESN_two_layer_output, self).__init__()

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
        # self.output_learning_rate = 0.001
        # self.momentum = 0.0001
        self.output_learning_rate = 0.0001
        self.momentum = 0.0001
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

        # self.Win1[:, self.n ** 2:] = 0
        # rows = self.Win1.size(0)
        # cols = int(self.Win1.size(1) / 3)
        #
        # # Set the density of non-zero values (e.g., 10%)
        # non_zero_percentage = 0.1
        #
        # # Calculate the number of non-zero elements
        # num_non_zero_elements = int(non_zero_percentage * rows * cols)
        #
        # # Generate a random matrix with non-zero values using PyTorch
        # mask = torch.zeros([rows, cols])
        # non_zero_positions = torch.tensor(np.random.choice(rows * cols, num_non_zero_elements, replace=False))
        # mask.view(-1)[non_zero_positions] = 1.0
        #
        # mask = torch.concatenate([mask, torch.zeros([rows, int(cols * 2)])], dim=1)
        #
        # self.Win1 = self.Win1 * mask


        self.W_fb = weight_generator.generate((input_dim, n_reservoir1))
        nn.init.xavier_uniform_(self.W_fb)



        self.epskx = torch.zeros([self.n * self.n, 1])
        self.epsky = torch.zeros([self.n * self.n, 1])
        self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n)

        self.b_res1 = torch.randn([n_reservoir1, 1])
        nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
        self.b_res1 = self.b_res1.squeeze(-1)

        self.output_layer_size = 100

        # self.W_out_1 = torch.randn(n_out, int(self.n_reservoir1/3))
        self.W_out_1 = torch.randn(self.output_layer_size, int(self.n_reservoir1/3))
        self.W_out_2 = torch.randn(n_out, self.output_layer_size)
        nn.init.xavier_uniform_(self.W_out_1)
        nn.init.xavier_uniform_(self.W_out_2)

        if torch.cuda.is_available():
            self.Win1 = self.Win1.cuda()
            self.W_fb = self.W_fb.cuda()
            self.W_res1 = self.W_res1.cuda()
            self.b_res1 = self.b_res1.cuda()
            self.W_out_1 = self.W_out_1.cuda()
            self.W_out_2 = self.W_out_2.cuda()

        self.leaky_rate = leaky_rate1

    def change_diagonal(self, matrix):
        diagonal = torch.diag(matrix)
        reciprocal = 1.0 / diagonal
        matrix.diagonal().copy_(reciprocal)
        return matrix


    def smape_loss(self, output, target, default_error=200.0):

        threshold_value = 20.0

        output = threshold_binary(output, threshold_value)
        target = threshold_binary(target, threshold_value)

        nonzero_mask = output != 0

        has_true = nonzero_mask.any().item()
        if has_true:
            target = target[nonzero_mask]
            output = output[nonzero_mask]

            numerator = torch.abs(output - target)
            denominator = torch.abs(output) + torch.abs(target)
            elementwise_smape = torch.div(numerator, denominator)

            nan_mask = torch.isnan(elementwise_smape)
            loss = elementwise_smape[~nan_mask].mean() * 200
        else:
            loss = default_error


        return loss


    def task_metalearn(self, input, target_data, update_time_step, update_state):
        """ Perform gradient descent for one task in the meta-batch. """
        # num_updates = 20
        # update_lr = 0.1
        num_updates = 50
        update_lr = 0.01
        loss = 0
        if update_state:
            for j in range(num_updates - 1):
                output = self.forward_meta(input, target_data, seq_len=update_time_step)
                loss = nn.MSELoss()(output, target_data)
                grads_1 = torch.autograd.grad(loss, self.W_out_1, create_graph=True)
                grads_2 = torch.autograd.grad(loss, self.W_out_2, create_graph=True)
                self.W_out_1 = torch.nn.Parameter(self.W_out_1 - update_lr * grads_1[0])
                self.W_out_2 = torch.nn.Parameter(self.W_out_2 - update_lr * grads_2[0])
        return loss


    def update_c(self, eps_c=0):
        self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n, eps_c=eps_c)

    def update_c_k(self, eps_c=0, hidden_states=None, pos=None, neg=None):
        self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n, eps_c=eps_c, hidden_states=hidden_states, pos=pos, neg=neg)

    # def update_k(self, eps_k=0):
    #     self.c *= 1 + eps_k
    #     self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n, eps_c=eps_c)
    def get_top_k_positions(self, hidden_states, original_output, target_output, k):
        # Calculate the baseline MSE
        # baseline_smape = self.smape_loss(original_output, target_output)
        baseline_smape = nn.MSELoss()(original_output, target_output)

        # Initialize a list to store neuron importance scores
        smape_differences = []
        mask = torch.ones(1, hidden_states.shape[1]).cuda()

        for neuron_index in range(int(hidden_states.shape[1]/3)):
            # print(neuron_index)
            # Create a mask tensor with all ones

            # Set the mask value for the current neuron to 0
            mask[0, neuron_index] = 0

            # Create a tensor with masked input series
            masked_inputs = hidden_states * mask

            # Get the output with the masked neurons
            masked_outputs = output_layer_activation_f(masked_inputs[:, 0:1600] @ self.W_out_1.t()) @ self.W_out_2.t()

            # Calculate MSE between original output and masked outputs
            # mask_smape = self.smape_loss(masked_outputs, target_output, default_error=torch.tensor(baseline_smape).cuda())
            mask_smape = nn.MSELoss()(masked_outputs, target_output)

            # Calculate the difference in MSE from the baseline
            smape_difference = mask_smape - baseline_smape
            smape_differences.append(smape_difference)

        smape_differences = torch.stack(smape_differences).view(1600)
        # Get the indices of the top k increasing and top k decreasing neurons
        torch.cuda.empty_cache()
        top_k_increase = torch.argsort(smape_differences, descending=True)[:k]
        top_k_decrease = torch.argsort(smape_differences)[:k]
        # print(torch.max(smape_difference))

        # Convert the tensors to lists if needed
        top_k_increase_indices = top_k_increase.tolist()
        top_k_decrease_indices = top_k_decrease.tolist()

        return top_k_increase_indices, top_k_decrease_indices

    def forward_meta(self, input_data, target_data, seq_len):
        # batch_size = input_data.size(0)
        # seq_len = input_data.size(1)
        # seq_len = 400

        # input_data = input_data.reshape(-1, self.input_dim)

        self.Win1[:, 40:] = 0

        # eval state
        target_data = target_data.reshape(-1, self.n_out)
        x1 = torch.zeros(seq_len, self.n_reservoir1)
        if torch.cuda.is_available():
            x1 = x1.cuda()

        updata_state = False

        eps_c_sum = 0
        eps_c_lst = []

        for t in range(int(seq_len)):


            u = input_data[t, :]

            if t % seq_len == 0:
                x1[t, :] = self.leaky_rate1 * activation_f(u @ self.Win1 + self.b_res1)
            else:
                # self.b_res1 = torch.randn([self.n_reservoir1, 1])
                # nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
                # self.b_res1 = self.b_res1.squeeze(-1).cuda()
                x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * activation_f(u @ self.Win1 +
                                                                                                 x1[t - 1,
                                                                                                 :] @ self.W_res1 +
                                                                                                 self.b_res1)

        y_out = output_layer_activation_f(x1[:, :int(self.n_reservoir1 / 3)] @ self.W_out_1.t())  @ self.W_out_2.t()

        # y_out = y_out.reshape(seq_len, self.n_out)

        return y_out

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


            # layer1_size = (int(self.n_reservoir1 / 3), self.output_layer_size)
            layer1_size = (int(self.n_reservoir1 / 3), self.n_out)
            layer2_size = (self.output_layer_size, self.n_out)

            # Create two Linear layers
            # w_out_layer1 = nn.Linear(in_features=layer1_size[0], out_features=self.n_out, bias=False)
            w_out_layer1 = nn.Linear(in_features=layer1_size[0], out_features=layer1_size[1], bias=False)
            w_out_layer2 = nn.Linear(in_features=layer2_size[0], out_features=layer2_size[1], bias=True)

            # Assign weights to the layers
            w_out_layer1.weight = torch.nn.Parameter(self.W_out_1.detach().cpu())
            w_out_layer2.weight = torch.nn.Parameter(self.W_out_2.detach().cpu())
            cube_activation = CubeActivation()
            w_out_layer = nn.Sequential(w_out_layer1, cube_activation, w_out_layer2)
            # w_out_layer = w_out_layer1


            # w_out_layer = nn.Linear(in_features=int(self.n_reservoir1 / 3), out_features=self.n_out, bias=False)
            # w_out_layer.weight = torch.nn.Parameter(self.W_out.detach().cpu())
            if torch.cuda.is_available():
                w_out_layer = w_out_layer.cuda()
            # optimizer = optim.SGD(w_out_layer.parameters(), lr=self.output_learning_rate, momentum=self.momentum, weight_decay=1e-5)
            optimizer = optim.SGD(w_out_layer.parameters(), lr=self.output_learning_rate, momentum=self.momentum)
            # criterion = nn.MSELoss()
            update_steps = 400
            self.W_out_1 = w_out_layer1.weight
            self.W_out_2 = w_out_layer2.weight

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

                        if t == 0:
                            x1[b, t, :] = self.leaky_rate1 * activation_f(u @ self.Win1 + self.b_res1)
                        else:
                            # Add some noise
                            self.b_res1 = torch.randn([self.n_reservoir1, 1])
                            nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
                            self.b_res1 = self.b_res1.squeeze(-1).cuda()

                            x1[b, t, :] = (1 - self.leaky_rate1) * x1[b, t - 1, :] + self.leaky_rate1 * activation_f(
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

                        # if t % update_steps == 0 and t / update_steps != 0:
                        #     # update k during training
                        #     self.update_c_k(hidden_states=x1[b, t-update_steps:t])


                        #     y_predicted = x1[b, t, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
                        #     y_predicted_bias = y_predicted
                        #
                        #     I1[b, t] = gamma * max(beta * I1[b, t - 1] + dt * max(y_predicted_bias[0] - alpha * target_data[b, t, 0], 0), 0)
                        #     I2[b, t] = gamma * max(beta * I2[b, t - 1] + dt * max(target_data[b, t, 0] - alpha * y_predicted_bias[0], 0), 0)
                        #     I3[b, t] = gamma * max(beta * I3[b, t - 1] + dt * max(y_predicted_bias[1] - alpha * target_data[b, t, 1], 0), 0)
                        #     I4[b, t] = gamma * max(beta * I4[b, t - 1] + dt * max(target_data[b, t, 1] - alpha * y_predicted_bias[1], 0), 0)
                        #
                        # if t % update_steps == 0 and t / update_steps != 0:
                        #     # 0714 version
                        #     '''eps_early = 0.0001
                        #     eps_late = 0.000000001
                        #     I_early = -eps_early * (torch.sum(torch.tensor(I1)[b, t-update_steps:t]) + torch.sum(torch.tensor(I3)[b, t-update_steps:t]))
                        #     I_late = eps_late * (torch.sum(torch.tensor(I2)[b, t-update_steps:t]) + torch.sum(torch.tensor(I4)[b, t-update_steps:t]))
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
                        #     I_early = -eps_early * (torch.sum(torch.tensor(I1)[b, t - update_steps:t]) + torch.sum(
                        #         torch.tensor(I3)[b, t - update_steps:t]))
                        #     I_late = eps_late * (torch.sum(torch.tensor(I2)[b, t - update_steps:t]) + torch.sum(
                        #         torch.tensor(I4)[b, t - update_steps:t]))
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
                    criterion = nn.MSELoss()

                    # self.W_out = w_out_layer.weight
                for i in range(batch_size):
                    # out = w_out_layer(x1[i, :, 40:80].detach())
                    # x = x1[i, :, :int(self.n_reservoir1 / 3)].detach().half()
                    x = x1[i, :, :int(self.n_reservoir1 / 3)].detach()
                    torch.cuda.empty_cache()

                    # out = w_out_layer(x)
                    in_feature = x
                    # in_feature = torch.cat((x.unsqueeze(1), x_squared.unsqueeze(1), nonlinear.reshape(-1, 1)), dim=0).t()
                    # out = w_out_layer(in_feature) + input_data.reshape(batch_size, -1, self.input_dim)[i, :, :]
                    out = w_out_layer(in_feature)
                    # # threshold
                    # target_data[i] = torch.where(target_data[i] > 80, torch.tensor(80).cuda(), torch.tensor(0).cuda())
                    # target_data[i] = target_data[i] / 5
                    # target_data[i][target_data[i] == 0] = -100
                    # minus = target_data[i] - out
                    # minus[target_data[i] != 0] = 0
                    # loss = criterion(target_data[i] - torch.abs(out), torch.zeros_like(out).cuda())
                    loss = criterion(out, target_data[i])
                    # loss = self.smape_loss(out, target_data[i]) + self.smape_loss_inverse(out, target_data[i])
                    # print(self.smape_loss(out, target_data[i]))
                    # print(self.smape_loss_inverse(out, target_data[i]))
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    # torch.nn.utils.clip_grad_norm_(self.W_out_1, max_norm=1.0)
                    # torch.nn.utils.clip_grad_norm_(self.W_out_2, max_norm=1.0)

                    for param in self.W_out_1:
                        assert torch.isnan(param).sum() == 0, "NaN in parameters!"

                    # self.output(x1[i, :, :int(self.n_reservoir1 / 3)].detach(), target_data[i])
            # self.W_out = w_out_layer.weight

            # y_out = x1[:, :, 40:80] @ self.W_out.t()
            # y_out = torch.relu(x1[:, :, :int(self.n_reservoir1/3)] @ self.W_out.t())

            x = x1[:, :, :int(self.n_reservoir1 / 3)]
            torch.cuda.empty_cache()

            in_feature = x
            # y_out = x1[:, :, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
            y_out = output_layer_activation_f(in_feature @ self.W_out_1.t()) @ self.W_out_2.t()
            # y_out = x1[:, :, :int(self.n_reservoir1 / 3)] @ self.output.w_out.t().cuda()
            y_out = y_out.view(batch_size, seq_len, self.n_out)

            return y_out, x1.reshape(batch_size, seq_len, -1)
        else:
            # eval state
            input_shift = target_data.reshape(-1, self.n_out)
            for i in range(len(target_data)):
                for j in range(target_data.size(-1)):
                    if j == 1:
                        # zero_regions = self.detect_non_empty_zero_regions(target_data[i, j])
                        zero_regions = detect_non_empty_zero_regions(target_data[i, :, j])
                        # target_data[i, j] = self.replace_zero_regions_with_sine_wave(time_series=target_data[i, j], zero_regions=zero_regions, frequency=0.5, amplitude=60)
                        target_data[i, :,  j] = replace_zero_regions_with_sine_wave(time_series=target_data[i, :, j], zero_regions=zero_regions, frequency=0.5, amplitude=80)
            target_data = target_data.reshape(-1, self.n_out)
            x1 = torch.zeros(batch_size * seq_len, self.n_reservoir1)
            if torch.cuda.is_available():
                x1 = x1.cuda()


            update_steps = 1000
            update_k_steps = 1000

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
            norm_4_target = torch.zeros_like(I4)


            # eps_c = 0.1
            # self.update_c(eps_c=eps_c)

            updata_state = False
            update_k_state = False
            self.update_output = True
            increase_interval_state = False
            skip_peak_state = False
            input_continue_state = False
            increase_after_1st_stop_state = False
            complicated_skip_peak_state = False
            feedback_time = 0
            want_fb = False

            larger_count = 0
            skip_count = 0
            continue_count = 0
            increase_after_1st_stop_count = 0
            complicated_skip_peak_count = 0

            eps_c_sum = 0
            eps_c_lst = []

            y_out_tensor = torch.zeros_like(target_data)
            stop_flag_lst = []
            stop_flag_lst.append(0)
            loss_lst = []
            # replaced_input = torch.zeros_like(input_data)
            replaced_input = input_data.clone().detach()
            complicated_rhythm_target = input_data.clone().detach()
            # feedback_input = input_data.clone().detach()
            feedback_input = torch.zeros_like(input_data)
            # replaced_input = input_data
            after_stop_reference = input_data.clone().detach()
            target_sin = after_stop_reference.clone().detach()

            for t in range(int(batch_size * seq_len)):


                u = input_data[t, :]

                if t % seq_len == 0:
                    self.update_output = True
                    larger_count = 0
                    skip_count = 0
                    continue_count = 0
                    increase_after_1st_stop_count = 0
                    complicated_skip_peak_count = 0

                    feedback_time = 0
                    x1[t, :] = self.leaky_rate1 * activation_f(u @ self.Win1 + self.b_res1)
                    if updata_state:
                        print(eps_c_sum)
                        self.update_c(eps_c=-eps_c_sum)
                        eps_c_sum = 0
                    print(f'sample {t / seq_len} is finished')
                else:
                    # self.b_res1 = torch.randn([self.n_reservoir1, 1])
                    # nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
                    # self.b_res1 = self.b_res1.squeeze(-1).cuda()
                    # self.W_out = torch.nn.Parameter(torch.rand_like(self.W_out)).cuda()
                    if self.update_output is False:
                        x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * activation_f(u @ self.Win1
                                                                                                      +
                                                                                                     x1[t - 1,
                                                                                                     :] @ self.W_res1 +
                                                                                                     self.b_res1)
                    else:
                        # x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * torch.tanh(u @ self.Win1
                        #                                                                                  +
                        #                                                                                  x1[t - 1,
                        #                                                                                  :] @ self.W_res1 +
                        #                                                                                  self.b_res1)

                        #### increase intervals continously ####
                        if larger_count == 0:
                            self.larger_state = True
                        else:
                            self.larger_state = False
                        if increase_interval_state and self.larger_state is True:
                            # Extract input_data[:, 1] after the first channel stops
                            input_data_subset = replaced_input.view(batch_size, seq_len, -1)[int(t/seq_len), int(self.last_peak_prediction%seq_len):, 1]

                            # Calculate peaks in the subset of input_data[:, 1]
                            input_peaks, _ = find_peaks(input_data_subset.detach().cpu().numpy(), height=0)
                            input_peaks = torch.tensor(input_peaks)
                            input_intervals = torch.diff(input_peaks)

                            binary_tensor = torch.where(input_data_subset >= 70, torch.tensor(1).cuda(), torch.tensor(0).cuda())

                            labeled_tensor = connected_components_labeling_1d(binary_tensor)

                            unique_labels = torch.unique(labeled_tensor)
                            nonzero_segments = []

                            for label in unique_labels[1:]:
                                indices = torch.nonzero(labeled_tensor == label, as_tuple=False)
                                nonzero_segments.append(indices)

                            peak_tensor = input_data_subset[nonzero_segments[0]].squeeze(-1)

                            input_interval = input_intervals[0]
                            # num_intervals = len(input_intervals)
                            num_intervals = int((seq_len - t % seq_len) / input_interval - 4)

                            rhythm_sequence = torch.zeros(input_interval * num_intervals)

                            increasing_intervals = torch.arange(1, num_intervals) * input_interval
                            for i in range(num_intervals-1):
                                # increasing_intervals[i] += i * (20 + i * 20)
                                # increasing_intervals[i] += i * (10 + i * 10)
                                increase_amount = int(input_interval * 0.05)
                                increasing_intervals[i] += i * (increase_amount + i * increase_amount)

                            all_peaks, _ = find_peaks(input_data.view(batch_size, seq_len, -1)[int(t / seq_len), :,
                                                      1].detach().cpu().numpy(), height=10)
                            all_peaks = torch.tensor(all_peaks)
                            nearest_peak = all_peaks[
                                torch.where(all_peaks - int(t % seq_len) > 0, all_peaks - int(t % seq_len),
                                            10000).abs().argmin()]

                            index, _ = find_peaks(peak_tensor.detach().cpu().numpy())

                            for i, interval in enumerate(increasing_intervals):
                                start_idx = interval - index
                                end_idx = interval + len(peak_tensor) - index

                                if end_idx <= len(rhythm_sequence):
                                    rhythm_sequence[start_idx:end_idx] = peak_tensor

                            replaced_input[int(t/seq_len) * seq_len + input_interval + nearest_peak: int(t/seq_len) * seq_len + input_interval + nearest_peak +len(rhythm_sequence), 1] = rhythm_sequence
                            larger_count = 1



                        #### skip one every two beats ####
                        if skip_count == 0:
                            self.skip_state = True
                        else:
                            self.skip_state = False
                        if skip_peak_state and self.skip_state is True:
                            # Extract input_data[:, 1] after the first channel stops
                            input_data_subset = replaced_input.view(batch_size, seq_len, -1)[int(t/seq_len), int(self.last_peak_prediction%seq_len):, 1]

                            # Calculate peaks in the subset of input_data[:, 1]
                            input_peaks, _ = find_peaks(input_data_subset.detach().cpu().numpy(), height=10)
                            input_peaks = torch.tensor(input_peaks)
                            input_intervals = torch.diff(input_peaks)

                            binary_tensor = torch.where(input_data_subset >= 70, torch.tensor(1).cuda(), torch.tensor(0).cuda())

                            labeled_tensor = connected_components_labeling_1d(binary_tensor)

                            unique_labels = torch.unique(labeled_tensor)
                            nonzero_segments = []

                            for label in unique_labels[1:]:
                                indices = torch.nonzero(labeled_tensor == label, as_tuple=False)
                                nonzero_segments.append(indices)

                            peak_tensor = input_data_subset[nonzero_segments[0]].squeeze(-1)

                            input_interval = input_intervals[0]
                            # num_intervals = len(input_intervals)
                            num_intervals = int((seq_len - t % seq_len) / input_interval - 3)

                            rhythm_sequence = torch.zeros(input_interval * num_intervals)

                            increasing_intervals = torch.arange(1, num_intervals) * input_interval

                            all_peaks, _ = find_peaks(input_data.view(batch_size, seq_len, -1)[int(t / seq_len), :,
                                                      1].detach().cpu().numpy(), height=10)
                            all_peaks = torch.tensor(all_peaks)
                            nearest_peak = all_peaks[
                                torch.where(all_peaks - int(t % seq_len) > 0, all_peaks - int(t % seq_len),
                                            10000).abs().argmin()]
                            index, _ = find_peaks(peak_tensor.detach().cpu().numpy())

                            for i, interval in enumerate(increasing_intervals):
                                start_idx = interval - index
                                end_idx = interval + len(peak_tensor) - index

                                if end_idx <= len(rhythm_sequence):
                                    rhythm_sequence[start_idx:end_idx] = peak_tensor

                            replaced_input[int(t/seq_len) * seq_len + input_interval + nearest_peak: int(t/seq_len) * seq_len
                                                                                                     + input_interval + nearest_peak
                                                                                                     +len(rhythm_sequence), 1] \
                                = rhythm_sequence


                            # for the first channel
                            # Extract input_data[:, 1] after the first channel stops
                            input_data_subset_0 = replaced_input.view(batch_size, seq_len, -1)[int(t / seq_len), :, 0]

                            # Calculate peaks in the subset of input_data[:, 0]
                            input_peaks_0, _ = find_peaks(input_data_subset_0.detach().cpu().numpy(), height=10)
                            input_peaks_0 = torch.tensor(input_peaks_0)
                            input_intervals_0 = torch.diff(input_peaks_0)

                            binary_tensor_0 = torch.where(input_data_subset_0 >= 70, torch.tensor(1).cuda(),
                                                        torch.tensor(0).cuda())

                            labeled_tensor_0 = connected_components_labeling_1d(binary_tensor_0)

                            unique_labels = torch.unique(labeled_tensor_0)
                            nonzero_segments = []

                            for label in unique_labels[1:]:
                                indices = torch.nonzero(labeled_tensor_0 == label, as_tuple=False)
                                nonzero_segments.append(indices)

                            peak_tensor = input_data_subset_0[nonzero_segments[0]].squeeze(-1)

                            input_interval = input_intervals_0[0]
                            # num_intervals = len(input_intervals)
                            num_intervals = int((seq_len - t % seq_len) / input_interval - 3)

                            rhythm_sequence = torch.zeros(input_interval * num_intervals)

                            increasing_intervals = torch.arange(1, num_intervals) * input_interval

                            nearest_peak = input_peaks_0[-1]

                            # Double the value of every two elements
                            for i in range(len(increasing_intervals)):
                                if i % 3 == 0:
                                    increasing_intervals[i] *= 2

                            for i, interval in enumerate(increasing_intervals):
                                index, _ = find_peaks(peak_tensor.detach().cpu())
                                start_idx = interval - index
                                end_idx = interval + len(peak_tensor) - index

                                if end_idx <= len(rhythm_sequence):
                                    rhythm_sequence[start_idx:end_idx] = peak_tensor



                            replaced_input[int(t / seq_len) * seq_len + nearest_peak: int(
                                t / seq_len) * seq_len + nearest_peak + len(rhythm_sequence),
                            0] = rhythm_sequence

                            skip_count = 1

                        #### input stop_____feedback_____input again ####
                        if continue_count == 0:
                            self.skip_continue_state = True
                        else:
                            self.skip_continue_state = False
                        if input_continue_state and self.skip_continue_state is True:
                            # for the first channel
                            # Extract input_data[:, 1] after the first channel stops
                            input_data_subset_0 = replaced_input.view(batch_size, seq_len, -1)[int(t / seq_len), :, 0]

                            # Calculate peaks in the subset of input_data[:, 0]
                            input_peaks_0, _ = find_peaks(input_data_subset_0.detach().cpu().numpy(), height=0)
                            input_peaks_0 = torch.tensor(input_peaks_0)
                            input_intervals_0 = torch.diff(input_peaks_0)

                            binary_tensor_0 = torch.where(input_data_subset_0 >= 70, torch.tensor(1).cuda(),
                                                        torch.tensor(0).cuda())

                            labeled_tensor_0 = connected_components_labeling_1d(binary_tensor_0)

                            unique_labels = torch.unique(labeled_tensor_0)
                            nonzero_segments = []

                            for label in unique_labels[1:]:
                                indices = torch.nonzero(labeled_tensor_0 == label, as_tuple=False)
                                nonzero_segments.append(indices)

                            peak_tensor = input_data_subset_0[nonzero_segments[0]].squeeze(-1)

                            input_interval = input_intervals_0[0]
                            # num_intervals = len(input_intervals)
                            num_intervals = int((seq_len - t % seq_len) / input_interval - 8)

                            rhythm_sequence = torch.zeros(input_interval * num_intervals)

                            increasing_intervals = torch.arange(1, num_intervals) * input_interval
                            index, _ = find_peaks(peak_tensor.detach().cpu().numpy())


                            for i, interval in enumerate(increasing_intervals):
                                start_idx = interval - index
                                end_idx = interval + len(peak_tensor) - index

                                if end_idx <= len(rhythm_sequence):
                                    rhythm_sequence[start_idx:end_idx] = peak_tensor

                            nearest_peak = input_peaks_0[-1] + input_interval * 8 - index

                            replaced_input[int(t / seq_len) * seq_len + nearest_peak: int(
                                t / seq_len) * seq_len + nearest_peak + len(rhythm_sequence),
                            0] = rhythm_sequence

                            # for the second channel
                            input_data_subset = replaced_input.view(batch_size, seq_len, -1)[int(t / seq_len),
                                                int(self.last_peak_prediction % seq_len):, 1]

                            # Calculate peaks in the subset of input_data[:, 1]
                            input_peaks, _ = find_peaks(input_data_subset.detach().cpu().numpy(), height=0)
                            input_peaks = torch.tensor(input_peaks)
                            input_intervals = torch.diff(input_peaks)

                            binary_tensor = torch.where(input_data_subset >= 70, torch.tensor(1).cuda(),
                                                        torch.tensor(0).cuda())

                            labeled_tensor = connected_components_labeling_1d(binary_tensor)

                            unique_labels = torch.unique(labeled_tensor)
                            nonzero_segments = []

                            for label in unique_labels[1:]:
                                indices = torch.nonzero(labeled_tensor == label, as_tuple=False)
                                nonzero_segments.append(indices)

                            peak_tensor = input_data_subset[nonzero_segments[0]].squeeze(-1)

                            input_interval = input_intervals[0]
                            # num_intervals = len(input_intervals)
                            num_intervals = int((seq_len - t % seq_len) / input_interval - 3)

                            rhythm_sequence = torch.zeros(input_interval * num_intervals)

                            increasing_intervals = torch.arange(1, num_intervals) * input_interval

                            all_peaks, _ = find_peaks(input_data.view(batch_size, seq_len, -1)[int(t / seq_len), :,
                                                      1].detach().cpu().numpy(), height=10)
                            all_peaks = torch.tensor(all_peaks)
                            nearest_peak = all_peaks[
                                torch.where(all_peaks - int(t % seq_len) > 0, all_peaks - int(t % seq_len),
                                            10000).abs().argmin()]

                            for i, interval in enumerate(increasing_intervals):
                                index, _ = find_peaks(peak_tensor.detach().cpu().numpy())
                                start_idx = interval - index
                                end_idx = interval + len(peak_tensor) - index

                                if end_idx <= len(rhythm_sequence):
                                    rhythm_sequence[start_idx:end_idx] = peak_tensor

                            replaced_input[int(t / seq_len) * seq_len + input_interval + nearest_peak: int(
                                t / seq_len) * seq_len + input_interval + nearest_peak + len(rhythm_sequence),
                            1] = rhythm_sequence



                            continue_count = 1


                        #### increase intervals continously (with meta learning after first channel stopping) ####
                        if increase_after_1st_stop_count == 0:
                            self.increase_after_1st_stop_state = True
                        else:
                            self.increase_after_1st_stop_state = False
                        if increase_after_1st_stop_state and self.increase_after_1st_stop_state is True:
                            # Extract input_data[:, 1] after the second channel stops
                            input_data_subset = replaced_input.view(batch_size, seq_len, -1)[int(t / seq_len),
                                                int(self.last_peak_prediction % seq_len):, 1]

                            # Calculate peaks in the subset of input_data[:, 1]
                            input_peaks, _ = find_peaks(input_data_subset.detach().cpu().numpy(), height=0)
                            input_peaks = torch.tensor(input_peaks)
                            input_intervals = torch.diff(input_peaks)

                            binary_tensor = torch.where(input_data_subset >= 70, torch.tensor(1).cuda(),
                                                        torch.tensor(0).cuda())

                            labeled_tensor = connected_components_labeling_1d(binary_tensor)

                            unique_labels = torch.unique(labeled_tensor)
                            nonzero_segments = []

                            for label in unique_labels[1:]:
                                indices = torch.nonzero(labeled_tensor == label, as_tuple=False)
                                nonzero_segments.append(indices)

                            peak_tensor = input_data_subset[nonzero_segments[0]].squeeze(-1)

                            input_interval = input_intervals[0]
                            num_intervals = int((seq_len - self.last_peak_prediction % seq_len) / input_interval - 5)

                            rhythm_sequence = torch.zeros(input_interval * num_intervals)

                            increasing_intervals = torch.arange(1, num_intervals) * input_interval
                            for i in range(num_intervals - 1):
                                # increasing_intervals[i] += i * (20 + i * 20)
                                # increasing_intervals[i] += i * (10 + i * 10)
                                increase_amount = int(input_interval * 0.02)
                                increasing_intervals[i] += i * (increase_amount + i * increase_amount)

                            all_peaks, _ = find_peaks(input_data.view(batch_size, seq_len, -1)[int(t / seq_len), :,
                                                      1].detach().cpu().numpy(), height=10)
                            all_peaks = torch.tensor(all_peaks)
                            nearest_peak = all_peaks[
                                torch.where(all_peaks - int(t % seq_len) > 0, all_peaks - int(t % seq_len),
                                            10000).abs().argmin()]

                            index, _ = find_peaks(peak_tensor.detach().cpu().numpy())

                            for i, interval in enumerate(increasing_intervals):
                                start_idx = interval - index
                                end_idx = interval + len(peak_tensor) - index

                                if end_idx <= len(rhythm_sequence):
                                    rhythm_sequence[start_idx:end_idx] = peak_tensor

                            replaced_input[int(t / seq_len) * seq_len + input_interval + nearest_peak: int(
                                t / seq_len) * seq_len + input_interval + nearest_peak + len(rhythm_sequence),
                            1] = rhythm_sequence

                            after_stop_reference[int(t / seq_len) * seq_len + nearest_peak: int(
                                t / seq_len) * seq_len + nearest_peak + len(rhythm_sequence),
                            1] = rhythm_sequence


                            ori = False
                            if ori:
                                # for the first channel
                                # Extract input_data[:, 1] after the first channel stops
                                input_data_subset_0 = replaced_input.view(batch_size, seq_len, -1)[int(t / seq_len), :,
                                                      0]

                                # Calculate peaks in the subset of input_data[:, 0]
                                input_peaks_0, _ = find_peaks(input_data_subset_0.detach().cpu().numpy(), height=10)
                                input_peaks_0 = torch.tensor(input_peaks_0)
                                input_intervals_0 = torch.diff(input_peaks_0)

                                binary_tensor_0 = torch.where(input_data_subset_0 >= 70, torch.tensor(1).cuda(),
                                                              torch.tensor(0).cuda())

                                labeled_tensor_0 = connected_components_labeling_1d(binary_tensor_0)

                                unique_labels = torch.unique(labeled_tensor_0)
                                nonzero_segments = []

                                for label in unique_labels[1:]:
                                    indices = torch.nonzero(labeled_tensor_0 == label, as_tuple=False)
                                    nonzero_segments.append(indices)

                                peak_tensor = input_data_subset_0[nonzero_segments[0]].squeeze(-1)

                                input_interval = input_intervals_0[0]

                                keep_ori_reference = True
                                if keep_ori_reference:
                                    num_intervals = int((seq_len - t % seq_len) / input_interval - 3)

                                    rhythm_sequence = torch.zeros(input_interval * num_intervals)

                                    increasing_intervals = torch.arange(1, num_intervals) * input_interval

                                    nearest_peak = input_peaks_0[-1]

                                    # # Double the value of every two elements
                                    # for i in range(len(increasing_intervals)):
                                    #     if i % 3 == 0:
                                    #         increasing_intervals[i] *= 2

                                    for i, interval in enumerate(increasing_intervals):
                                        index, _ = find_peaks(peak_tensor.detach().cpu())
                                        start_idx = interval - index
                                        end_idx = interval + len(peak_tensor) - index

                                        if end_idx <= len(rhythm_sequence):
                                            rhythm_sequence[start_idx:end_idx] = peak_tensor

                            after_stop_reference[int(t / seq_len) * seq_len + nearest_peak: int(
                                t / seq_len) * seq_len + nearest_peak + len(rhythm_sequence),
                            0] = rhythm_sequence
                            # after_stop_reference[:, 1] = replaced_input[:, 1]


                            target_sin = copy.deepcopy(after_stop_reference).reshape(batch_size, -1, self.input_dim)
                            # for i in range(len(target_sin)):
                            #     for j in range(target_sin.size(-1)):
                            #         zero_regions = detect_non_empty_zero_regions(target_sin[i, :, j])
                            #         target_sin[i, :, j] = replace_zero_regions_with_sine_wave(
                            #             time_series=target_sin[i, :, j], zero_regions=zero_regions, frequency=0.5,
                            #             amplitude=80)
                            target_sin = target_sin.reshape(-1, self.input_dim)

                            increase_after_1st_stop_count = 1




                        #### For complicated signal ####
                        if complicated_skip_peak_count == 0:
                            self.complicated_rhythm_state = True
                        else:
                            self.complicated_rhythm_state = False

                        if complicated_skip_peak_state and self.complicated_rhythm_state is True:
                            # for b in range(batch_size):
                            b = int(t/seq_len)
                            input_data_subset_0 = input_data.view(batch_size, seq_len, -1)[b, :, 0]

                            # Calculate peaks in the subset of input_data[:, 0]
                            input_peaks_0, _ = find_peaks(input_data_subset_0.detach().cpu().numpy(), height=10)
                            input_peaks_0 = torch.tensor(input_peaks_0)

                            start_point = input_peaks_0[0]
                            interval_between_peaks = torch.diff(input_peaks_0)

                            binary_tensor = torch.where(input_data_subset_0 >= 10, torch.tensor(1).cuda(),
                                                        torch.tensor(0).cuda())

                            labeled_tensor = connected_components_labeling_1d(binary_tensor)

                            unique_labels = torch.unique(labeled_tensor)
                            nonzero_segments = []

                            for label in unique_labels[1:]:
                                indices = torch.nonzero(labeled_tensor == label, as_tuple=False)
                                nonzero_segments.append(indices)

                            peak_tensor = input_data_subset_0[nonzero_segments[0]].squeeze(-1)

                            # ori_signal, skip_signal = generate_periodical_signals(length=update_steps-start_point, pulse_interval=interval_between_peaks[0])
                            ori_signal, skip_signal = generate_periodical_signals(length=seq_len-start_point,
                                                                                  pulse_interval=interval_between_peaks[0],
                                                                                  peak_shape=peak_tensor)
                            skip_signal = torch.FloatTensor(skip_signal)

                            # test_data = torch.tensor(skip_signal, dtype=torch.float32).view(1, -1,
                            #                                                                 1)  # Add batch dimension and adjust length
                            skip_signal = torch.cat((torch.zeros([start_point]), skip_signal), dim=0)
                            # complicated_rhythm_target[int(t / seq_len), :, 0] = skip_signal
                            replaced_input = replaced_input.view(batch_size, seq_len, -1)
                            replaced_input[b, :, 0] = skip_signal
                            replaced_input = replaced_input.reshape(-1, self.input_dim)


                            # target data
                            target_data_subset_0 = target_data.view(batch_size, seq_len, -1)[b, :, 0]

                            # Calculate peaks in the subset of input_data[:, 0]
                            target_peaks_0, _ = find_peaks(target_data_subset_0.detach().cpu().numpy(), height=10)
                            target_peaks_0 = torch.tensor(input_peaks_0)

                            start_point = input_peaks_0[0]
                            interval_between_peaks = torch.diff(target_peaks_0)

                            # ori_signal, skip_signal = generate_periodical_signals(length=update_steps-start_point, pulse_interval=interval_between_peaks[0])
                            ori_signal, skip_signal = generate_periodical_signals(length=seq_len - start_point,
                                                                                  pulse_interval=
                                                                                  interval_between_peaks[0],peak_shape=peak_tensor)
                            skip_signal = torch.FloatTensor(skip_signal)

                            # test_data = torch.tensor(skip_signal, dtype=torch.float32).view(1, -1,
                            #                                                                 1)  # Add batch dimension and adjust length
                            skip_signal = torch.cat((torch.zeros([start_point]), skip_signal), dim=0)

                            # complicated_rhythm_target[int(t / seq_len), :, 0] = skip_signal
                            target_data = target_data.view(batch_size, seq_len, -1)
                            target_data[b, :, 0] = skip_signal
                            target_data = target_data.reshape(-1, self.input_dim)

                            target_data = target_data.reshape(batch_size, -1, self.input_dim)
                            for i in range(len(target_data)):
                                for j in range(target_data.size(-1)):
                                    # zero_regions = self.detect_non_empty_zero_regions(target_data[i, j])
                                    zero_regions = detect_non_empty_zero_regions(target_data[i, :, j])
                                    # target_data[i, j] = self.replace_zero_regions_with_sine_wave(time_series=target_data[i, j], zero_regions=zero_regions, frequency=0.5, amplitude=60)
                                    target_data[i, :,  j] = replace_zero_regions_with_sine_wave(time_series=target_data[i, :, j], zero_regions=zero_regions, frequency=0.5, amplitude=80)
                            target_data = target_data.reshape(-1, self.input_dim)

                            complicated_skip_peak_count = 1

                        if want_fb:
                            if feedback_time == 0:
                                if y_out_tensor[self.last_peak_prediction, 0] >= 0:
                                    feedback_input[t + 33, 0] = y_out_tensor[self.last_peak_prediction, 0]
                                feedback_time += 1
                            else:
                                if y_out_tensor[self.last_peak_prediction + feedback_time, 0] >= 0:
                                    if self.last_peak_prediction + feedback_time <= feedback_input.size(0) - 100:
                                        feedback_input[t + 33, 0] = y_out_tensor[
                                                                        self.last_peak_prediction + feedback_time, 0]
                                feedback_time += 1

                        x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * activation_f(replaced_input[t, :] @ self.Win1 +
                                                                                                         feedback_input[t, :] @ self.Win1 +
                                                                                                         x1[t - 1,
                                                                                                         :] @ self.W_res1 +
                                                                                                         self.b_res1)

                    x = x1[t, :int(self.n_reservoir1 / 3)]
                    torch.cuda.empty_cache()

                    in_feature = x

                    # y_out = x1[:, :, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
                    y_out_tensor[t, :] = output_layer_activation_f(in_feature @ self.W_out_1.t()) @ self.W_out_2.t()

                    # if t > 601 and t % update_steps == 0 and t / update_steps != 0:
                    if t % update_steps == 0 and t / update_steps != 0:
                        if increase_after_1st_stop_state:
                            self.task_metalearn(replaced_input[t - update_steps:t],
                                                target_sin[t - update_steps+33:t+33],
                                                update_time_step=update_steps, update_state=True)
                            # self.task_metalearn(replaced_input[t - 600:t],
                            #                     target_data[t - 600+33:t+33],
                            #                     update_time_step=600, update_state=True)
                        else:
                            self.task_metalearn(replaced_input[t-update_steps:t],
                                                target_data[t-update_steps:t],
                                                update_time_step=update_steps, update_state=self.update_output)
                            # self.task_metalearn(replaced_input[t-600:t],
                            #                     target_data[t-600:t],
                            #                     update_time_step=600, update_state=self.update_output)

                        # top_k_increase, top_k_decrease = self.get_top_k_positions(
                        #     hidden_states=x1[t - update_steps:t, :], original_output=input_data[t - update_steps:t],
                        #     target_output=target_data[t - update_steps:t], k=40)
                        # # print(top_k_increase)
                        # # print(top_k_decrease)
                        # self.update_c_k(hidden_states=None, pos=top_k_decrease, neg=top_k_increase)



                    # x = x1[t, :int(self.n_reservoir1 / 3)]
                    # torch.cuda.empty_cache()
                    #
                    # in_feature = x
                    #
                    # # y_out = x1[:, :, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
                    # y_out_tensor[t, :] = output_layer_activation_f(in_feature @ self.W_out_1.t()) @ self.W_out_2.t()

                    # if t % seq_len > 2400 and self.update_output:
                    #     prediction_peaks, _ = find_peaks(y_out_tensor[t - 3*update_steps:t+10, 0].detach().cpu().numpy(), height=0)
                    #     target_peaks, _ = find_peaks(input_shift[t - 3*update_steps:t+30, 0].detach().cpu().numpy(), height=0)
                    #     target_peaks = torch.tensor(target_peaks)
                    #     input_intervals = torch.diff(target_peaks)
                    #
                    #     # Calculate the last peak in prediction and its closest peak in input signal
                    #     if len(prediction_peaks) > 0 and len(target_peaks) > 0:
                    #         last_peak_prediction = prediction_peaks[-1]
                    #         closest_peak_input = torch.argmin(torch.abs(target_peaks - last_peak_prediction))
                    #
                    #         # Compare distances
                    #         if torch.abs(last_peak_prediction - target_peaks[closest_peak_input]) >= input_intervals[0]-3:
                    #             self.last_peak_prediction = t - 3 * update_steps + last_peak_prediction
                    #             self.interval = input_intervals
                    #             # target_data[t, 0] = torch.where(y_out_tensor[t - 3*update_steps:t+10, 0][last_peak_prediction]>0,
                    #             #                                 y_out_tensor[t - 3*update_steps:t+10, 0][last_peak_prediction].detach()*2, 0.0)
                    #             self.update_output = False

                    if updata_state:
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

                        eps_c_lst.append(eps_c_sum * 100)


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
            # plt.plot(loss_lst)
            # plt.xlabel('Epoch')
            # plt.ylabel('Loss')
            # plt.title('Loss Trend')
            # plt.show()
            #
            # from scipy.signal import find_peaks
            # peaks, _ = find_peaks(loss_lst)
            # print("Indices of Peaks:", peaks)
            # exit()

            return y_out, x1.reshape(batch_size, seq_len, -1), torch.tensor(eps_c_lst), y_predicted_early, y_predicted_late, feedback_input, replaced_input
            # return y_out, x1.reshape(batch_size, seq_len, -1), torch.tensor(eps_c_lst), y_predicted_early, y_predicted_late, input_data
            # return y_out