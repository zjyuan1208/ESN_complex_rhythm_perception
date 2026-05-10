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
import time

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

        self.k_x = 0
        self.k_x = self.k_x * torch.ones_like(self.c)
        self.dk_x = 0

        self.k_y = 0
        self.k_y = self.k_y * torch.ones_like(self.c)
        self.dk_y = 0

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

        self.k_x = 0
        self.k_x = self.k_x * torch.ones_like(self.c)
        self.dk_x = 0

        self.k_y = 0
        self.k_y = self.k_y * torch.ones_like(self.c)
        self.dk_y = 0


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
                    self.k_x[int(pos[l] / self.n), int(pos[l] % self.n)] -= 0.02
                    self.k_y[int(pos[l] / self.n), int(pos[l] % self.n)] -= 0.02
                    self.k_x[int(neg[l] / self.n), int(neg[l] % self.n)] += 0.02
                    self.k_y[int(neg[l] / self.n), int(neg[l] % self.n)] += 0.02
        # else:
        #     self.dkx = torch.zeros_like(self.dkx).cuda()
        #     self.dky = torch.zeros_like(self.dky).cuda()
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

        else:
            self.k_x = torch.zeros_like(self.k_x).cuda()
            self.k_y = torch.zeros_like(self.k_y).cuda()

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



class SOM(nn.Module):
    def __init__(self, m, n, weight, niter, alpha, sigma, lr):
        super(SOM, self).__init__()

        self.m = m
        self.n = n
        self.weights = weight
        self.n_iter = niter
        self.pdist = nn.PairwiseDistance(p=2)
        self.locations = torch.LongTensor(np.array(list(self.neuron_locations())))
        self.learning_rate_op = lr

        if torch.cuda.is_available():
            self.locations = self.locations.cuda()
            self.weights = self.weights.cuda()

        if alpha is None:
            self.alpha = 0.3
        else:
            self.alpha = float(alpha)
        if sigma is None:
            self.sigma = max(self.m, self.n) / 2.0
        else:
            self.sigma = float(sigma)

    def neuron_locations(self):
        for i in range(self.m):
            for j in range(self.n):
                yield np.array([i, j])


    def forward(self, x):
        # Winc = []
        # new_weights = self.weights

        for t in range(len(x)):
            for it in range(self.n_iter):
                # dists = self.pdist(torch.stack([x[t, :] for i in range(self.m * self.n)]), new_weights)
                dists = self.pdist(torch.stack([x[t, :] for i in range(self.m * self.n)]), self.weights)
                _, bmu_index = torch.min(dists, 0)
                bmu_loc = self.locations[bmu_index, :]
                bmu_loc = bmu_loc.squeeze()

                alpha_op = self.alpha * self.learning_rate_op
                sigma_op = self.sigma * self.learning_rate_op

                bmu_distance_squares = torch.sum(
                    torch.pow(self.locations.float() - torch.stack([bmu_loc for i in range(self.m * self.n)]).float(), 2), 1)

                neighbourhood_func = torch.exp(torch.neg(torch.div(bmu_distance_squares, sigma_op ** 2)))

                self.learning_rate_op = alpha_op * neighbourhood_func
                if torch.cuda.is_available():
                    self.learning_rate_op = self.learning_rate_op.cuda()

                learning_rate_multiplier = torch.stack(
                    [self.learning_rate_op[i:i + 1].repeat(self.weights.size(-1)) for i in range(self.m * self.n)])
                delta = torch.mul(learning_rate_multiplier, (torch.stack([x[t, :] for i in range(self.m * self.n)]) - self.weights))
                # new_weights = torch.add(new_weights, delta)
                self.weights = torch.nn.Parameter(torch.add(self.weights, delta).to('cuda'))

        # Winc.append(new_weights - self.weights)
        # self.weights = new_weights

        return self.weights


class Reservoir(nn.Module):
    def __init__(self, input_dim, n_reservoir, output_dim):
        super(Reservoir, self).__init__()
        self.input_dim = input_dim
        self.n_reservoir = n_reservoir
        self.output_dim = output_dim
        self.n = int(math.sqrt(int(n_reservoir/3)))
        self.connectivity = 0.1
        self.spectral_radius = 0.6

        self.win_weight_generator = SparseMatrixGenerator(connectivity=self.connectivity, spectral_radius=self.spectral_radius,
                                                 apply_spectral_radius=True,
                                                 scale=1.0, mean=0.0, std=1.0, minimum_edges=0)

        self.w_weight_generator = EulerMatrixGenerator()

        self.A, self.W_res, self.c, self.k = self.w_weight_generator.generate(n=self.n)

        # Define reservoir parameters and layers
        # self.Win = nn.Parameter(torch.randn(input_dim, n_reservoir), requires_grad=False)
        # nn.init.xavier_uniform_(self.Win)
        self.Win = self.win_weight_generator.generate((input_dim, n_reservoir)).cuda()
        nn.init.xavier_uniform_(self.Win)
        self.Win[:, 40:] = 0
        # self.W_res = nn.Parameter(torch.randn(n_reservoir, n_reservoir))
        # self.b_res = nn.Parameter(torch.randn(n_reservoir))

        # self.b_res = torch.zeros([n_reservoir, 1])
        self.b_res = torch.randn([n_reservoir, 1])
        nn.init.sparse_(self.b_res, sparsity=0.1, std=0.01)
        self.b_res = self.b_res.squeeze(-1).cuda()


        # Initialize reservoir state
        self.reservoir_state = torch.zeros(1, n_reservoir).cuda()

    def forward(self, x, feedback_state=None):
        # batch_size = x.size(0)
        # x = x.unsqueeze(0)
        # time_steps = x.size(0)
        reservoir_outputs = []

        # Iterate over each time step
        # for t in range(time_steps):
        # Current input
        # t = 0
        # input_t = x[t, :]
        input_t = x

        # Reservoir computation (update reservoir state)
        if feedback_state is not None:
            current_state = torch.tanh(input_t @ self.Win + feedback_state + self.reservoir_state @ self.W_res + self.b_res)
        else:
            current_state = torch.tanh(input_t.unsqueeze(0) @ self.Win + self.reservoir_state @ self.W_res + self.b_res)

        # Update reservoir state
        self.reservoir_state = current_state.clone().detach()

        # Collect reservoir output for this time step
        reservoir_outputs.append(current_state)

        # Stack outputs along the time dimension and return
        reservoir_outputs = torch.cat(reservoir_outputs, dim=1)
        return reservoir_outputs


class StackEuESN(nn.Module):
    def __init__(self, input_dim, n_reservoir1, n_reservoir2, output_dim):
        super(StackEuESN, self).__init__()
        self.input_dim = input_dim
        self.n_reservoir1 = n_reservoir1
        self.n_reservoir2 = n_reservoir2
        self.output_dim = output_dim

        self.output_learning_rate = 0.01
        self.momentum = 0.001

        # Define first reservoir parameters and layers
        self.reservoir1 = Reservoir(input_dim, n_reservoir1, output_dim)

        # self.Wfb = nn.Parameter(torch.randn(n_reservoir1, n_reservoir2))
        # Add another reservoir layer
        self.reservoir2 = Reservoir(1, n_reservoir2, 1)

        # self.Wout_basic = nn.Parameter(torch.randn(int(n_reservoir1 / 3), output_dim).t())
        # self.Wout_mask = nn.Parameter(torch.randn(int(n_reservoir1 / 3), 1).t())
        self.Wout_basic = torch.randn(output_dim, int(n_reservoir1 / 3))
        nn.init.xavier_uniform_(self.Wout_basic)

        self.Wout_mask = torch.randn(1, int(n_reservoir1 / 3))
        nn.init.xavier_uniform_(self.Wout_mask)


        # Training parameters
        output_learning_rate = 0.001
        momentum = 0.001

        self.w_out_layer_basic = nn.Linear(in_features=int(self.n_reservoir1 / 3), out_features=self.output_dim, bias=False)
        # self.w_out_layer_basic.weight = torch.nn.Parameter(self.Wout_basic.detach().cpu())
        if torch.cuda.is_available():
            self.w_out_layer = self.w_out_layer_basic.cuda()

        # feedback_layer = nn.Linear(in_features=int(self.n_reservoir1 / 3), out_features=40, bias=False)
        # feedback_layer.weight = torch.nn.Parameter(self.Wfb.detach().cpu())
        # if torch.cuda.is_available():
        #     feedback_layer = feedback_layer.cuda()
        self.w_out_layer_mask = nn.Linear(in_features=int(self.n_reservoir1 / 3), out_features=1, bias=False)
        # self.w_out_layer_mask.weight = torch.nn.Parameter(self.Wout_mask.detach().cpu())
        if torch.cuda.is_available():
            self.w_out_layer_mask = self.w_out_layer_mask.cuda()



        self.Wout_basic = self.w_out_layer_basic.weight
        # self.Wfb = feedback_layer.weight
        self.Wout_mask = self.w_out_layer_mask.weight

        self.w_out_layer = nn.Linear(in_features=int(self.n_reservoir1), out_features=self.output_dim, bias=False)
        self.feedback_layer = nn.Linear(in_features=int(self.n_reservoir1), out_features=40, bias=False)
        # w_out_layer.weight = torch.nn.Parameter(self.Wout.detach().cpu())
        if torch.cuda.is_available():
            self.w_out_layer = self.w_out_layer.cuda()
            self.feedback_layer = self.feedback_layer.cuda()
        self.Wout = self.w_out_layer.weight
        self.Wfb = self.feedback_layer.weight
        padding_size = self.n_reservoir1 - self.Wfb.t().size(1)

        # Create a tensor of zeros with the padding size
        padding_tensor = torch.zeros(self.Wfb.t().size(0), padding_size).cuda()

        # Concatenate the prediction tensor with the padding tensor along the second dimension (dim=1)
        self.Wfb = nn.Parameter(torch.cat((self.Wfb.t(), padding_tensor), dim=1).t())



    def forward(self, input_data, target_data, eval_state):
        batch_size = input_data.size(0)
        time_steps = input_data.size(1)
        output_reservoirs_basic = []
        output_reservoirs_mask = []

        output_reservoir1_buffer = torch.zeros([batch_size, time_steps, self.n_reservoir1]).cuda()
        output_reservoir2_buffer = torch.zeros([batch_size, time_steps, self.n_reservoir2]).cuda()

        # Initialize feedback state
        self.feedback_state = torch.zeros(self.n_reservoir2).cuda()

        output_learning_rate = 0.01
        momentum = 0.001

        criterion = nn.MSELoss()
        w_out_layer_basic = nn.Linear(in_features=int(self.n_reservoir1 / 3), out_features=self.output_dim,
                                      bias=False)
        w_out_layer_basic.weight = torch.nn.Parameter(self.Wout_basic.detach().cpu())
        if torch.cuda.is_available():
            w_out_layer_basic = w_out_layer_basic.cuda()

        # feedback_layer = nn.Linear(in_features=int(self.n_reservoir1 / 3), out_features=40, bias=False)
        # feedback_layer.weight = torch.nn.Parameter(self.Wfb.detach().cpu())
        # if torch.cuda.is_available():
        #     feedback_layer = feedback_layer.cuda()
        w_out_layer_mask = nn.Linear(in_features=int(self.n_reservoir1 / 3), out_features=1, bias=False)
        w_out_layer_mask.weight = torch.nn.Parameter(self.Wout_mask.detach().cpu())
        if torch.cuda.is_available():
            w_out_layer_mask = w_out_layer_mask.cuda()

        optimizer_basic = optim.SGD(w_out_layer_basic.parameters(), lr=output_learning_rate, momentum=momentum)
        optimizer_mask = optim.SGD(w_out_layer_mask.parameters(), lr=output_learning_rate, momentum=momentum)

        self.Wout_basic = w_out_layer_basic.weight
        self.Wout_mask = w_out_layer_mask.weight




        if eval_state is False:

            # optimizer_fb = optim.SGD(self.reservoir2.parameters(), lr=output_learning_rate, momentum=momentum)
            with tqdm.tqdm(total=batch_size) as pbar:
                # Iterate over each time step and batch for training
                for i in range(batch_size):
                    for t in range(time_steps):
                        # Get input for this time step
                        input_t_basic = input_data[i, t, :2]

                        # Pass input through the first reservoir
                        # output_reservoir_basic = self.reservoir1(input_t_basic, self.feedback_state)
                        output_reservoir_basic = self.reservoir1(input_t_basic)

                        # SOM_linear = SOM(m=self.reservoir2.Win.size(0), n=40, niter=100,
                        #                  weight=self.reservoir2.Win[:, :40], alpha=None, sigma=None, lr=self.output_learning_rate)
                        # self.reservoir2.Win = SOM_linear(output_reservoir1)

                        # # Pass the output of the first reservoir to the second reservoir
                        # input_t_mask = input_data[i, t, -1]
                        #
                        # output_reservoir_mask = self.reservoir2(input_t_mask)
                        #
                        # # output_reservoir1_buffer[i, t] = output_reservoir_basic
                        # # output_reservoir2_buffer[i, t] = output_reservoir_mask

                        # Feed back output from the second reservoir to the first reservoir
                        # self.feedback_state = output_reservoir2 @ self.Wfb.t()  # Assuming direct feedback

                        # Collect output from first reservoir for this time step
                        output_reservoirs_basic.append(output_reservoir_basic[:, :int(self.n_reservoir1 / 3)])
                        # output_reservoirs_mask.append(output_reservoir_mask[:, :int(self.n_reservoir2 / 3)])

                    pbar.update(1)

            # Stack outputs along the time dimension and return
            output_basic = torch.cat(output_reservoirs_basic, dim=0)
            # output_mask = torch.cat(output_reservoirs_mask, dim=0)
            output_basic = output_basic.view(batch_size, time_steps, -1)

            # for i in range(batch_size):

            torch.autograd.set_detect_anomaly(True)

            # target_fb = output_reservoir1_buffer[i]
            # target_fb = target_fb @ self.reservoir2.Win.t()
            # prediction_fb = feedback_layer(output_reservoir2_buffer[i].detach())
            # target_fb = target_fb[33:, :]
            # prediction_fb = prediction_fb[:-33, :]
            #
            # loss_fb = criterion(prediction_fb, target_fb.detach())
            # optimizer_fb.zero_grad()
            # loss_fb.backward(retain_graph=True)
            # optimizer_fb.step()

            # # Train the first reservoir based on target_data
            # target_basic = target_data[:, :, :2]  # Assuming target_data has the same shape as input_data
            # prediction_basic = output_basic.view(batch_size, time_steps, -1).detach() @ self.Wout_basic.t()
            # loss = criterion(prediction_basic, target_basic)
            # optimizer_basic.zero_grad()
            # loss.backward(retain_graph=True)
            # optimizer_basic.step()
            # torch.cuda.empty_cache()
            for i in range(batch_size):
                x = output_basic[i].detach()
                torch.cuda.empty_cache()

                in_feature = x
                out = w_out_layer_basic(in_feature)
                loss = criterion(out, target_data[i])
                optimizer_basic.zero_grad()
                loss.backward()
                optimizer_basic.step()
                # torch.nn.utils.clip_grad_norm_(self.W_out_1, max_norm=1.0)
                # torch.nn.utils.clip_grad_norm_(self.W_out_2, max_norm=1.0)

            # # Train the second reservoir based on target_data
            # target_mask = target_data[:, :, -1]   # Assuming target_data has the same shape as input_data
            # prediction_mask = self.w_out_layer_mask(output_mask.view(batch_size, time_steps, -1).detach())
            # loss = criterion(prediction_mask, target_mask.unsqueeze(-1))
            # self.optimizer_mask.zero_grad()
            # loss.backward(retain_graph=True)
            # self.optimizer_mask.step()
            # torch.cuda.empty_cache()
            # return prediction_basic, prediction_mask

            x = output_basic
            torch.cuda.empty_cache()

            in_feature = x
            # y_out = x1[:, :, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
            y_out = in_feature @ self.Wout_basic.t()
            # y_out = x1[:, :, :int(self.n_reservoir1 / 3)] @ self.output.w_out.t().cuda()
            prediction_basic = y_out.view(batch_size, time_steps, -1)

            return prediction_basic

        else:
            for i in range(batch_size):
                for t in range(time_steps):
                    # Get input for this time step
                    input_t_basic = input_data[i, t, :2]

                    # Pass input through the first reservoir
                    # output_reservoir1 = self.reservoir1(input_t, self.feedback_state)
                    output_reservoir_basic = self.reservoir1(input_t_basic)

                    # # Pass the output of the first reservoir to the second reservoir
                    # # output_reservoir2 = self.reservoir2(output_reservoir1)
                    # input_t_mask = input_data[i, t, -1]
                    #
                    # output_reservoir_mask = self.reservoir2(input_t_mask)
                    #
                    # # Feed back output from the second reservoir to the first reservoir
                    # # self.feedback_state = output_reservoir2 @ self.Wfb.t()  # Assuming direct feedback

                    # Collect output from first reservoir for this time step
                    # output_reservoirs.append(output_reservoir1)
                    output_reservoirs_basic.append(output_reservoir_basic[:, :int(self.n_reservoir1 / 3)])
                    # output_reservoirs_mask.append(output_reservoir_mask[:, :int(self.n_reservoir2 / 3)])

            # output = torch.cat(output_reservoirs, dim=0)
            output_basic = torch.cat(output_reservoirs_basic, dim=0)
            # output_mask = torch.cat(output_reservoirs_mask, dim=0)
            # prediction = output.view(batch_size, time_steps, -1).detach() @ self.Wout.t()
            # prediction_basic = self.w_out_layer_basic(output_basic.view(batch_size, time_steps, -1).detach())
            # prediction_mask = self.w_out_layer_mask(output_mask.view(batch_size, time_steps, -1).detach())
            prediction_basic = output_basic.view(batch_size, time_steps, -1).detach() @ self.Wout_basic.t()
            # prediction_mask = output_mask.view(batch_size, time_steps, -1).detach() @ self.Wout_mask.t()

        # return prediction_basic - prediction_mask
        return prediction_basic


# class StackEuESN_back(nn.Module):
#     def __init__(self, input_dim, n_reservoir1, n_reservoir2, n_out, connectivity=0.1, spectral_radius=0.6,
#                  leaky_rate1=0.03, leaky_rate2=0.7, downsample_factor=40, prediction_horizon=5, mask_state=True):
#         super(StackEuESN_back, self).__init__()
#
#         self.input_dim = input_dim
#         self.n_reservoir1 = n_reservoir1
#         self.n_reservoir2 = n_reservoir2
#         self.n_out = n_out
#         self.connectivity = connectivity
#         self.spectral_radius = spectral_radius
#         self.leaky_rate1 = leaky_rate1
#         self.leaky_rate2 = leaky_rate2
#         self.downsample_factor = downsample_factor
#         self.prediction_horizon = prediction_horizon
#         self.output_learning_rate = 0.01
#         self.momentum = 0.001
#         self.shift_time = 200
#         self.mask_state = mask_state
#
#         # random
#         weight_generator = SparseMatrixGenerator(connectivity=self.connectivity, spectral_radius=self.spectral_radius, apply_spectral_radius=True,
#                                                 scale=1.0, mean=0.0, std=1.0, minimum_edges=0)
#
#         bias_weight_generator = SparseMatrixGenerator(connectivity=self.connectivity, spectral_radius=self.spectral_radius, apply_spectral_radius=True,
#                                                  scale=1.0, mean=0.0, std=0.000001, minimum_edges=0)
#
#         self.Win1 = nn.Parameter(weight_generator.generate((input_dim, n_reservoir1)), requires_grad=False)
#
#
#         self.Win2 = nn.Parameter(weight_generator.generate((n_reservoir1, n_reservoir2)), requires_grad=False)
#
#         self.W_res1 = nn.Parameter(weight_generator.generate((n_reservoir1, n_reservoir1)), requires_grad=False)
#         self.W_res2 = nn.Parameter(weight_generator.generate((n_reservoir2, n_reservoir2)), requires_grad=False)
#
#         self.b_res = nn.Parameter(bias_weight_generator.generate((n_reservoir1), sparse=False), requires_grad=False)
#         self.b_res2 = nn.Parameter(bias_weight_generator.generate((n_reservoir2), sparse=False), requires_grad=False)
#
#         self.W_fb = nn.Parameter(weight_generator.generate((n_reservoir2, n_reservoir1)), requires_grad=False)
#         self.W_out = nn.Parameter(torch.randn(n_reservoir2, n_out) * 0.01, requires_grad=False)
#
#         self.reset_parameters()
#
#     def reset_parameters(self):
#         nn.init.xavier_uniform_(self.Win1)
#         nn.init.xavier_uniform_(self.Win2)
#
#         self.W_res1 *= self.spectral_radius / torch.max(torch.abs(torch.linalg.eig(self.W_res1)[0]))
#         self.W_res2 *= self.spectral_radius / torch.max(torch.abs(torch.linalg.eig(self.W_res2)[0]))
#
#     def mask(self, m):
#         tmp_mask = torch.zeros_like(m)
#         mask = torch.ones(m.size(1))
#         for l in range(m.size(1)):
#             if len(torch.nonzero(m[:, l], as_tuple=False)) == 0:
#                 mask[l] = 0
#         return mask
#
#     def forward(self, input_data, target_data=None, eval_state=False):
#         batch_size = input_data.size(0)
#         seq_len = input_data.size(1)
#         input_data = input_data.reshape(-1, self.input_dim)
#
#         # signal butter
#         sos = scipy.signal.butter(4, 1/self.downsample_factor, fs=1, btype='low', analog=False, output='sos')
#
#         if eval_state is False:
#
#             x1 = torch.zeros(batch_size * seq_len, self.n_reservoir1)
#             # x2 = torch.zeros(batch_size * seq_len // self.downsample_factor, self.n_reservoir2)
#             if torch.cuda.is_available():
#                 x1 = x1.cuda()
#
#             x1_lp_lst = []
#             x2_lst = []
#             # x2_lst.append(torch.zeros([self.n_reservoir2]).cuda())
#
#             for t in range(int(batch_size * seq_len)):
#
#                 zi_1 = scipy.signal.sosfilt_zi(sos)
#                 zi_1 = torch.tensor(zi_1)
#                 if torch.cuda.is_available():
#                     zi_1 = zi_1.cuda()
#                 if t % seq_len == 0:
#                     zf_down = zi_1.reshape(2, 2, -1) * x1[0, :]
#                     zf_up = zi_1.reshape(2, 2, -1) * x1[0, :]
#                     zf_down = zf_down.detach().cpu().numpy()
#                     zf_up = zf_up.detach().cpu().numpy()
#
#
#                 self.learning_rate_op = 1.0 - int(t / seq_len) / batch_size
#
#
#                 u = input_data[t, :]
#
#                 if t % seq_len == 0:
#                     # x1[t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1 + self.b_res)
#                     x1[t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1 + torch.rand_like(self.b_res))
#                 else:
#                     # x1[t, :] = (1 - self.leaky_rate1) * x1[t-1, :] + self.leaky_rate1 * F.tanh(u @ self.Win1 +
#                     #                                                                      x1[t-1, :] @ self.W_res1 +
#                     #                                                                      self.b_res)
#                     x1[t, :] = (1 - self.leaky_rate1) * x1[t-1, :] + self.leaky_rate1 * F.tanh(u @ self.Win1 +
#                                                                                          x1[t-1, :] @ self.W_res1 +
#                                                                                          torch.rand_like(self.b_res))
#                 if t % self.downsample_factor == self.downsample_factor - 1:
#                     x1_lp, zf_down = scipy.signal.sosfilt(sos, x1[t - self.downsample_factor + 1:t, :].detach().cpu().numpy(),
#                                                           axis=0, zi=zf_down)
#                     x1_lp = torch.FloatTensor(x1_lp)
#                     if torch.cuda.is_available():
#                         x1_lp = x1_lp.cuda()
#
#
#                     x1_lp_lst.append(x1_lp[-1, :])
#
#                     # x2_lst.append(x2_ele)
#
#             x1_lp = torch.stack(x1_lp_lst)
#
#             # training W_fb
#             # replaced by another loss function
#             w_fb_layer = nn.Linear(in_features=self.n_reservoir2, out_features=self.n_reservoir1, bias=False)
#             optimizer = optim.SGD(w_fb_layer.parameters(), lr=0.01, momentum=0.001)
#
#             x2 = torch.stack(x2_lst)
#             x2 = torch.FloatTensor(x2.detach().cpu().numpy()).cuda()
#
#             if torch.cuda.is_available():
#                 w_fb_layer = w_fb_layer.cuda()
#
#             # error = y_pred - target
#             x1_lp = x1_lp.reshape(batch_size, int(seq_len / self.downsample_factor), -1)
#             predict_output = x1_lp[:, int(self.shift_time / 40):, :]
#             z = torch.zeros([x1_lp.size(0), int(self.shift_time / 40), x1_lp.size(2)])
#             if torch.cuda.is_available():
#                 z = z.cuda()
#             predict_output = torch.cat([predict_output, z], dim=1)
#
#             criterion = nn.MSELoss()
#
#             if torch.cuda.is_available():
#                 criterion.cuda()
#             for i in range(batch_size):
#                 y_pred = w_fb_layer(x2.reshape(batch_size, int(seq_len / self.downsample_factor), -1)[i])
#                 loss = criterion(y_pred, predict_output[i])
#                 optimizer.zero_grad()
#                 loss.backward(retain_graph=True)
#                 optimizer.step()
#
#             self.W_fb = w_fb_layer.weight
#
#
#             # W_out is trained
#             w_out_layer = nn.Linear(in_features=self.n_reservoir1, out_features=self.n_out, bias=False)
#             if torch.cuda.is_available():
#                 w_out_layer = w_out_layer.cuda()
#
#             x1 = torch.zeros(batch_size * seq_len, self.n_reservoir1)
#             x2 = torch.zeros(batch_size * seq_len // self.downsample_factor, self.n_reservoir2)
#             x2_fb_up = torch.zeros(batch_size * seq_len + self.downsample_factor, self.n_reservoir1)
#             if torch.cuda.is_available():
#                 x1 = x1.cuda()
#                 x2 = x2.cuda()
#                 x2_fb_up = x2_fb_up.cuda()
#             for t in range(int(batch_size * seq_len)):
#                 zi_1 = scipy.signal.sosfilt_zi(sos)
#                 zi_1 = torch.tensor(zi_1)
#                 if torch.cuda.is_available():
#                     zi_1 = zi_1.cuda()
#                 if t % seq_len == 0:
#                     zf_down = zi_1.reshape(2, 2, -1) * x1[0, :]
#                     zf_up = zi_1.reshape(2, 2, -1) * x1[0, :]
#                     zf_down = zf_down.detach().cpu().numpy()
#                     zf_up = zf_up.detach().cpu().numpy()
#
#                 u = input_data[t, :]
#
#                 if t % seq_len == 0:
#                     # x1[t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1 + self.b_res)
#                     x1[t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1 + torch.rand_like(self.b_res))
#                 else:
#                     # x1[t, :] = (1 - self.leaky_rate1) * x1[t-1, :] + self.leaky_rate1 * F.tanh(u @ self.Win1 + x2_fb_up[t-1, :] + x1[t-1, :] @ self.W_res1 + self.b_res)
#                     x1[t, :] = (1 - self.leaky_rate1) * x1[t-1, :] + self.leaky_rate1 * F.tanh(u @ self.Win1 + x2_fb_up[t-1, :] + x1[t-1, :] @ self.W_res1 + torch.rand_like(self.b_res))
#
#                 if t % self.downsample_factor == self.downsample_factor - 1:
#
#                     x1_lp, zf_down = scipy.signal.sosfilt(sos, x1[t - self.downsample_factor + 1:t, :].detach().cpu().numpy(), axis=0, zi=zf_down)
#                     x1_lp = torch.FloatTensor(x1_lp)
#                     if torch.cuda.is_available():
#                         x1_lp = x1_lp.cuda()
#
#                     t2 = int(t / self.downsample_factor)
#
#                     if t2 % (seq_len / self.downsample_factor) == 0:
#                         # x2[t2, :] = self.leaky_rate2 * F.tanh(x1_lp[-1, :] @ self.Win2 + self.b_res2)
#                         x2[t2, :] = self.leaky_rate2 * F.tanh(x1_lp[-1, :] @ self.Win2 + torch.rand_like(self.b_res2))
#                     else:
#                         # x2[t2, :] = (1 - self.leaky_rate2) * x2[t2 - 1, :] + self.leaky_rate2 * F.tanh(x1_lp[-1, :] @ self.Win2 + x2[t2 - 1, :] @ self.W_res2 + self.b_res2)
#                         x2[t2, :] = (1 - self.leaky_rate2) * x2[t2 - 1, :] + self.leaky_rate2 * F.tanh(x1_lp[-1, :] @ self.Win2 + x2[t2 - 1, :] @ self.W_res2 + torch.rand_like(self.b_res2))
#
#                     x2_fb = x2 @ self.W_fb.t()
#
#                     x2_fb_up[t + 1:t + self.downsample_factor + 1, :] = x2_fb[t2, :].expand([self.downsample_factor, self.n_reservoir1])
#                     # smooth
#                     x2_fb_up_numpy, zf_up = scipy.signal.sosfilt(sos, x2_fb_up[t + 1:t + self.downsample_factor + 1, :].detach().cpu().numpy(), axis=0, zi=zf_up)
#                     x2_fb_up[t + 1:t + self.downsample_factor + 1, :] = torch.FloatTensor(x2_fb_up_numpy)
#
#             optimizer = optim.SGD(w_out_layer.parameters(), lr=self.output_learning_rate, momentum=self.momentum)
#
#             criterion = nn.MSELoss()
#             for i in range(batch_size):
#                 out = w_out_layer(x1.reshape(batch_size, seq_len, -1)[i].detach().cpu().cuda())
#                 loss = criterion(out, target_data[i])
#                 optimizer.zero_grad()
#                 loss.backward(retain_graph=True)
#                 optimizer.step()
#
#             self.W_out = w_out_layer.weight
#             y_out = x1 @ self.W_out.t()
#             y_out = y_out.reshape(batch_size, seq_len, self.n_out)
#         else:
#             # eval state
#             x1 = torch.zeros(batch_size * seq_len, self.n_reservoir1)
#             x2 = torch.zeros(batch_size * seq_len // self.downsample_factor, self.n_reservoir2)
#             x2_fb_up = torch.zeros(batch_size * seq_len + self.downsample_factor, self.n_reservoir1)
#             if torch.cuda.is_available():
#                 x1 = x1.cuda()
#                 x2 = x2.cuda()
#                 x2_fb_up = x2_fb_up.cuda()
#
#
#             for t in range(int(batch_size * seq_len)):
#                 zi_1 = scipy.signal.sosfilt_zi(sos)
#                 zi_1 = torch.tensor(zi_1)
#                 if torch.cuda.is_available():
#                     zi_1 = zi_1.cuda()
#                 if t % seq_len == 0:
#                     zf_down = zi_1.reshape(2, 2, -1) * x1[0, :]
#                     zf_up = zi_1.reshape(2, 2, -1) * x1[0, :]
#                     zf_down = zf_down.detach().cpu().numpy()
#                     zf_up = zf_up.detach().cpu().numpy()
#
#                 u = input_data[t, :]
#
#                 if t % seq_len == 0:
#                     x1[t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1 + self.b_res)
#                 else:
#                     x1[t, :] = (1 - self.leaky_rate1) * x1[t-1, :] + self.leaky_rate1 * F.tanh(u @ self.Win1 + x2_fb_up[t-1, :] + x1[t-1, :] @ self.W_res1 + self.b_res)
#
#                 if t % self.downsample_factor == self.downsample_factor - 1:
#
#                     x1_lp, zf_down = scipy.signal.sosfilt(sos, x1[t-self.downsample_factor+1:t+1, :].detach().cpu().numpy(), axis=0, zi=zf_down)
#                     x1_lp = torch.FloatTensor(x1_lp)
#                     if torch.cuda.is_available():
#                         x1_lp = x1_lp.cuda()
#
#                     t2 = int(t / self.downsample_factor)
#
#                     if t2 % (seq_len / self.downsample_factor) == 0:
#                         x2[t2, :] = self.leaky_rate2 * F.tanh(x1_lp[-1, :] @ self.Win2 + self.b_res2)
#                     else:
#                         x2[t2, :] = (1 - self.leaky_rate2) * x2[t2 - 1, :] + self.leaky_rate2 * F.tanh(x1_lp[-1, :] @ self.Win2 + x2[t2 - 1, :] @ self.W_res2 + self.b_res2)
#
#                     x2_fb = x2 @ self.W_fb.t()
#
#                     x2_fb_up[t + 1:t + self.downsample_factor + 1, :] = x2_fb[t2, :].expand([self.downsample_factor, self.n_reservoir1])
#                     # x2_fb_up[t - self.downsample_factor + 1:t+1, :] = x2_fb[t2, :].expand([self.downsample_factor, self.n_reservoir1])
#                     # smooth
#                     x2_fb_up_numpy, zf_up = scipy.signal.sosfilt(sos, x2_fb_up[t + 1:t + self.downsample_factor + 1, :].detach().cpu().numpy(), axis=0, zi=zf_up)
#                     x2_fb_up[t + 1:t + self.downsample_factor + 1, :] = torch.FloatTensor(x2_fb_up_numpy)
#                     # x2_fb_up_numpy, zf_up = scipy.signal.sosfilt(sos, x2_fb_up[t - self.downsample_factor + 1:t+1, :].detach().cpu().numpy(), axis=0, zi=zf_up)
#                     # x2_fb_up[t - self.downsample_factor + 1:t+1, :] = torch.FloatTensor(x2_fb_up_numpy)
#
#
#             # W_out is trained
#
#             y_out = x1 @ self.W_out.t()
#
#             y_out = y_out.reshape(batch_size, seq_len, self.n_out)
#
#         return y_out
