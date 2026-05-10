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

        self.dkx = torch.zeros_like(self.dkx).cuda()
        self.dky = torch.zeros_like(self.dky).cuda()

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

class EuESN_pure(nn.Module):
    def __init__(self, input_dim, n_reservoir1, n_reservoir2, n_out, connectivity=0.1, spectral_radius=0.6,
                 leaky_rate1=0.03, leaky_rate2=0.7, downsample_factor=40, prediction_horizon=5, mask_state=True, eval_state=True):
        super(EuESN_pure, self).__init__()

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


    def forward(self, input_data, target_data=None, eval_state=False):
        batch_size = input_data.size(0)
        seq_len = input_data.size(1)

        input_data = input_data.reshape(-1, self.input_dim)

        self.Win1[:, 40:] = 0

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
            update_steps = 40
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
            target_data = target_data.reshape(-1, self.input_dim)
            x1 = torch.zeros(batch_size * seq_len, self.n_reservoir1)
            if torch.cuda.is_available():
                x1 = x1.cuda()


            for t in range(int(batch_size * seq_len)):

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
            y_out = x1[:, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
            # y_out = x1[:, :int(self.n_reservoir1 / 3)] @ self.output.w_out.t().cuda()
            # y_out = x1 @ self.W_out.t()

            y_out = y_out.reshape(batch_size, seq_len, self.n_out)

            return y_out, x1.reshape(batch_size, seq_len, -1)


