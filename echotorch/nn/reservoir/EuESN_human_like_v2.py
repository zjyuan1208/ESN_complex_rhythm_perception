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

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")


# def setup_seed(seed):
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)
#     np.random.seed(seed)
#     random.seed(seed)
#     torch.backends.cudnn.deterministic = True
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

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
    def __init__(self, leaky_rate=0.03, n=40, CN=0.1, kp=0.1):
        super(EulerMatrixGenerator, self).__init__()
        # setup_seed(1234)

        self.leaky_rate = leaky_rate
        self.n = n

        self.CN = CN
        # self.CN = 0.1 * 12
        self.c0 = 300
        self.crr = 0.8
        # self.crr = 0

        self.c = self.c0 * torch.ones([n, n]).to(device)
        self.dc = -250 / n
        # self.dc = 0
        # self.dc = -10 / n
        for i in range(n):
            # self.c[:, i] = self.c[:, i] + self.dc * (i - 1)
            self.c[i, :] = self.c[i, :] + self.dc * (i - 1)
        self.c = self.c - self.crr * torch.rand([n, n]).to(device) * self.c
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
        # self.kp = 0.000005 * torch.ones(n).to(device)
        self.kp = kp * torch.ones(n).to(device)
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
        # setup_seed(1234)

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

class EuESN_human_like_v2(nn.Module):
    def __init__(self, n_in_tatum, n_in_tactus, n_in_motor, n_in_hc, n_reservoir_tatum, n_reservoir_tactus, n_reservoir_motor, n_reservoir_hc, n_out_tatum,
                 n_out_tactus, n_out_motor, n_out_hc, leaky_rate_tatum=0.03, leaky_rate_tactus=0.03, leaky_rate_motor=0.03,
                 leaky_rate_hc=0.03, eval_state=True):
        super(EuESN_human_like_v2, self).__init__()

        self.n_in_tatum = n_in_tatum
        self.n_in_tactus = n_in_tactus
        self.n_in_motor = n_in_motor
        self.n_in_hc = n_in_hc
        self.n_reservoir_tatum = n_reservoir_tatum
        self.n_reservoir_tactus = n_reservoir_tactus
        self.n_reservoir_motor = n_reservoir_motor
        self.n_reservoir_hc = n_reservoir_hc
        self.n_out_tatum = n_out_tatum
        self.n_out_tactus = n_out_tactus
        self.n_out_motor = n_out_motor
        self.n_out_hc = n_out_hc
        self.leaky_rate_tatum = leaky_rate_tatum
        self.leaky_rate_tactus = leaky_rate_tactus
        self.leaky_rate_motor = leaky_rate_motor
        self.leaky_rate_hc = leaky_rate_hc
        self.shift_time = 200
        self.eval_state = eval_state

        self.n = int(math.sqrt(int(self.n_reservoir_motor / 3)))


        self.w_weight_generator = EulerMatrixGenerator()


        weight_generator = SparseMatrixGenerator(connectivity=0.1, spectral_radius=0.6,
                                                 apply_spectral_radius=True,
                                                 scale=1.0, mean=0.0, std=1.0, minimum_edges=0)
        self.W_in_tatum = weight_generator.generate((self.n_reservoir_tatum, self.n_in_tatum))
        nn.init.xavier_uniform_(self.W_in_tatum)

        self.W_in_tactus = weight_generator.generate((self.n_reservoir_tactus, self.n_in_tactus))
        nn.init.xavier_uniform_(self.W_in_tactus)

        self.W_in_motor = weight_generator.generate((self.n_reservoir_motor, self.n_in_motor))
        nn.init.xavier_uniform_(self.W_in_motor)

        self.W_in_hc = weight_generator.generate((self.n_reservoir_hc, self.n_in_hc))
        nn.init.xavier_uniform_(self.W_in_hc)


        # self.W_in_tatum = torch.empty(self.n_reservoir_tatum, self.n_in_tatum)
        # nn.init.kaiming_uniform_(self.W_in_tatum, a=0, mode='fan_in', nonlinearity='linear')
        #
        # self.W_in_tactus = torch.empty(self.n_reservoir_tactus, self.n_in_tactus)
        # # nn.init.kaiming_uniform_(self.W_in_tactus, a=0, mode='fan_in', nonlinearity='linear')
        #
        # self.W_in_motor = torch.empty(self.n_reservoir_motor, self.n_in_motor)
        # # nn.init.kaiming_uniform_(self.W_in_motor, a=0, mode='fan_in', nonlinearity='linear')
        #
        # self.W_in_hc = torch.empty(self.n_reservoir_hc, self.n_in_hc)
        # nn.init.kaiming_uniform_(self.W_in_hc, a=0, mode='fan_in', nonlinearity='linear')

        # leaky_rate = 0.03, n = 40, CN = 0.1, kp = 0.1
        # self.A, self.W, self.c, self.k
        _, self.W_tatum, _, _ = EulerMatrixGenerator(leaky_rate=self.leaky_rate_tatum).generate()
        _, self.W_tactus, _, _ = EulerMatrixGenerator(leaky_rate=self.leaky_rate_tactus, CN=0.1*6).generate()
        _, self.W_motor, _, _ = EulerMatrixGenerator(leaky_rate=self.leaky_rate_motor, CN=0.1*12, kp=0.000005).generate()
        _, self.W_hc, _, _ = EulerMatrixGenerator(leaky_rate=self.leaky_rate_hc).generate()

        self.W_out_tatum = nn.Parameter(torch.empty(self.n_out_tatum, int(self.n_reservoir_tatum / 3)))
        nn.init.xavier_uniform_(self.W_out_tatum)

        self.W_out_tactus = nn.Parameter(torch.empty(self.n_out_tactus, int(self.n_reservoir_tactus/3)))
        nn.init.xavier_uniform_(self.W_out_tactus)

        self.W_out_motor = nn.Parameter(torch.empty(self.n_out_motor, int(self.n_reservoir_motor/3)))
        nn.init.xavier_uniform_(self.W_out_motor)

        self.W_out_hc = nn.Parameter(torch.empty(self.n_out_hc, self.n_reservoir_hc))
        nn.init.xavier_uniform_(self.W_out_hc)

        self.noise_tatum = torch.randn(self.n_reservoir_tatum).to(device)
        self.noise_tactus = torch.randn(self.n_reservoir_tactus).to(device)
        self.noise_motor = torch.randn(self.n_reservoir_motor).to(device)
        self.noise_hc = torch.randn(self.n_reservoir_hc).to(device)

        self.W_in_tatum = self.W_in_tatum.to(device)
        self.W_in_tactus = self.W_in_tactus.to(device)
        self.W_in_motor = self.W_in_motor.to(device)
        self.W_in_hc = self.W_in_hc.to(device)

        # self.W_out_tatum = self.W_out_tatum.to(device)
        # self.W_out_tactus = self.W_out_tactus.to(device)
        # self.W_out_motor = self.W_out_motor.to(device)
        # self.W_out_hc = self.W_out_hc.to(device)

        self.W_tatum = self.W_tatum.to(device)
        self.W_tactus = self.W_tactus.to(device)
        self.W_motor = self.W_motor.to(device)
        self.W_hc = self.W_hc.to(device)

        self.optimizer_out_tatum = optim.Adam([self.W_out_tatum], lr=0.003)
        self.optimizer_out_tactus = optim.Adam([self.W_out_tactus], lr=0.003)
        self.optimizer_out_motor = optim.Adam([self.W_out_motor], lr=0.003)
        self.optimizer_out_hc = optim.Adam([self.W_out_hc], lr=0.003)

        self.criterion = nn.MSELoss()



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


    def forward_meta(self, input_data, target_data, seq_len):
        # batch_size = input_data.size(0)
        # seq_len = input_data.size(1)
        # seq_len = 400

        # input_data = input_data.reshape(-1, self.input_dim)

        self.Win1[:, 40:] = 0

        # eval state
        target_data = target_data.reshape(-1, self.input_dim)
        x1 = torch.zeros(seq_len, self.n_reservoir1).to(device)

        updata_state = False

        eps_c_sum = 0
        eps_c_lst = []

        for t in range(int(seq_len)):


            u = input_data[t, :]

            if t % seq_len == 0:
                x1[t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1 + self.b_res1)
            else:
                x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * torch.tanh(u @ self.Win1 +
                                                                                                 x1[t - 1,
                                                                                                 :] @ self.W_res1 +
                                                                                                 self.b_res1)

        y_out = x1[:, :int(self.n_reservoir1 / 3)] @ self.W_out.t()

        # y_out = y_out.reshape(seq_len, self.n_out)

        return y_out


    def forward(self, input_data, target_data=None, eval_state=False):
        batch_size = input_data.size(0)
        seq_len = input_data.size(1)

        input_data = input_data.reshape(-1, self.n_in_tatum)  # Replacing self.input_dim with self.n_in_tatum

        # Zero out specific sections of Win (if needed in your implementation)
        self.W_in_tatum[40:, :] = 0
        # self.W_in_tatum[0:40, :] = self.W_in_tatum[0:40, :] * 30

        # Initialize evaluation state
        if eval_state is False:
            # Initialize state tensor for reservoir
            x_tatum = torch.zeros(batch_size, seq_len, self.n_reservoir_tatum)

            x_tatum = x_tatum.to(device)
            input_data = input_data.to(device)

            # Progress bar for tracking batch progress
            with tqdm.tqdm(total=batch_size) as pbar:
                # Loop through each batch
                for b in range(batch_size):
                    for t in range(seq_len):
                        u = input_data[b * seq_len + t, :].detach()
                        if t == 0:
                            x_tatum[b, t, :] = self.leaky_rate_tatum * torch.tanh(u @ self.W_in_tatum.T + self.noise_tatum)
                        else:
                            self.noise_tatum = torch.randn([self.n_reservoir_tatum]).to(device)
                            x_tatum[b, t, :] = (1 - self.leaky_rate_tatum) * x_tatum[b, t - 1, :] + self.leaky_rate_tatum * torch.tanh(
                                u @ self.W_in_tatum.T + x_tatum[b, t - 1, :] @ self.W_tatum + self.noise_tatum)


                            torch.cuda.empty_cache()

                    pbar.update(1)

                # Loop through the batch
                y_tatum_out = []

                for b in range(batch_size):
                    # Compute the output for the current batch element
                    out_tatum = torch.matmul(x_tatum[b, :, :int(self.n_reservoir_tatum / 3)].detach(), self.W_out_tatum.T)

                    # Append the current output to the list
                    y_tatum_out.append(out_tatum)

                    # # Calculate loss with the target data
                    # loss = self.criterion(out_tatum, target_data[b])
                    #
                    # # Perform backward pass and optimization step
                    # optimizer_out_tatum.zero_grad()
                    # loss.backward()
                    # optimizer_out_tatum.step()

                # Stack the collected outputs into a final tensor
                y_tatum_out = torch.stack(y_tatum_out, dim=0)


            return y_tatum_out, x_tatum.reshape(batch_size, seq_len, -1)
        else:
            # eval state
            target_ori = target_data.clone()
            # for i in range(len(target_ori)):
            #     for j in range(target_ori.size(-1)):
            #         # zero_regions = self.detect_non_empty_zero_regions(target_data[i, j])
            #         zero_regions = detect_non_empty_zero_regions(target_ori[i, :, j])
            #         # target_data[i, j] = self.replace_zero_regions_with_sine_wave(time_series=target_data[i, j], zero_regions=zero_regions, frequency=0.5, amplitude=60)
            #         target_ori[i, :,  j] = replace_zero_regions_with_sine_wave(time_series=target_ori[i, :, j], zero_regions=zero_regions, frequency=0.5, amplitude=80)
            target_ori = target_ori.reshape(-1, self.n_in_tatum)
            x_tatum = torch.zeros(batch_size, seq_len, self.n_reservoir_tatum)

            x_tatum = x_tatum.to(device)
            input_data = input_data.to(device)

            self.W_in_tatum[40:, :] = 0
            # self.W_in_tatum[0:40, :] = self.W_in_tatum[0:40, :] * 30

            for b in range(batch_size):
                for t in range(seq_len):
                    u = input_data[b * seq_len + t, :].detach()
                    if t == 0:
                        # Initial state update
                        x_tatum[b, t, :] = self.leaky_rate_tatum * torch.tanh(u @ self.W_in_tatum.T + self.noise_tatum)
                    else:
                        # Reservoir state update using leaky integration
                        self.noise_tatum = torch.randn([self.n_reservoir_tatum]).to(device)
                        x_tatum[b, t, :] = (1 - self.leaky_rate_tatum) * x_tatum[b, t - 1, :] + self.leaky_rate_tatum * torch.tanh(
                            u @ self.W_in_tatum.T + x_tatum[b, t - 1, :] @ self.W_tatum + self.noise_tatum)

            y_tatum_out = []

            for b in range(batch_size):
                # Compute the output for the current batch element
                out_tatum = torch.matmul(x_tatum[b, :, :int(self.n_reservoir_tatum / 3)].detach(), self.W_out_tatum.T)

                # Append the current output to the list
                y_tatum_out.append(out_tatum)

            # Stack the collected outputs into a final tensor
            y_tatum_out = torch.stack(y_tatum_out, dim=0)

            # # Calculate the new loss function
            # # dt = 6
            # # tau = 20000
            # # beta = math.exp(-dt / tau)
            # beta = 1
            # alpha = 1.3
            # gamma = 0.3
            #
            # alpha_1 = 1
            # alpha_2 = 1
            # gamma = 0.3
            #
            # delta = 0
            #
            # y_predicted = torch.zeros_like(input_data.reshape(-1, self.input_dim))
            # y_predicted_early = torch.zeros_like(input_data.reshape(-1, self.input_dim))
            # y_predicted_late = torch.zeros_like(input_data.reshape(-1, self.input_dim))
            #
            # target_data = target_data.reshape(-1, self.input_dim)
            #
            # target_data_norm = torch.zeros_like(target_data)
            #
            # I1 = y_predicted_early[:, 0].clone()
            # I2 = y_predicted_late[:, 0].clone()
            # # I3 = y_predicted_early[:, 1].clone()
            # # I4 = y_predicted_late[:, 1].clone()
            #
            # I1_diff = torch.zeros_like(I1)
            # I2_diff = torch.zeros_like(I2)
            # # I4_diff = torch.zeros_like(I4)
            #
            # I1_max = 0
            # I2_max = 0
            # I3_max = 0
            # I4_max = 0
            #
            # norm_1 = torch.zeros_like(I1)
            # norm_2 = torch.zeros_like(I2)
            # norm_1_target = torch.zeros_like(I1)
            # norm_2_target = torch.zeros_like(I2)
            #
            #
            # # eps_c = 0.05
            # # self.update_c(eps_c=eps_c)
            #
            #
            # update_c_state = False
            # update_k_state = False
            # update_c_steps = 400
            # update_k_steps = 400
            #
            # update_steps = 1000
            #
            # eps_c_sum = 0
            # eps_c_lst = []
            #
            # buffer = self.W_out.clone()

            # for t in range(int(batch_size * seq_len)):
            #
            #     u = input_data[t, :]
            #
            #     if t % seq_len == 0:
            #         x1[t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1 + self.b_res1)
            #
            #         # self.W_out = torch.nn.Parameter(buffer)
            #
            #         if update_k_state:
            #             self.update_c_k(hidden_states=None, pos=None, neg=None)
            #         if update_c_state:
            #             print(eps_c_sum)
            #             self.update_c(eps_c=-eps_c_sum)
            #             eps_c_sum = 0
            #             print(f'sample {t / seq_len} is finished')
            #     else:
            #         # self.b_res1 = torch.randn([self.n_reservoir1, 1])
            #         # nn.init.sparse_(self.b_res1, sparsity=0.1, std=0.01)
            #         # self.b_res1 = self.b_res1.squeeze(-1).cuda()
            #         x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * torch.tanh(u @ self.Win1 +
            #                                                                                          x1[t - 1,
            #                                                                                          :] @ self.W_res1 +
            #                                                                                          self.b_res1)
            #         if update_k_state:
            #             if t % update_k_steps == 0 and t / update_k_steps != 0:
            #                 # self.update_c_k(hidden_states=x1[t-update_c_steps:t, :])
            #                 top_k_increase, top_k_decrease = self.get_top_k_positions(hidden_states=x1[t-update_k_steps:t, :], original_output=input_data[t-update_k_steps:t],
            #                                          target_output=target_ori[t-update_k_steps:t], k=40)
            #                 # print(top_k_increase)
            #                 # print(top_k_decrease)
            #                 self.update_c_k(hidden_states=None, pos=top_k_decrease, neg=top_k_increase)
            #
            #         # y_predicted = x1[t - 1, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
            #         # diff_pre = (y_predicted - target_data[t - 1, :]) @ self.W_fb
            #         # x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * torch.tanh(
            #         #     u @ self.Win1 + diff_pre.detach() + x1[t - 1, :] @ self.W_res1 + self.b_res1)
            #
            #         # y_predicted = x1[t, :int(self.n_reservoir1 / 3)] @ self.W_out.t() @ self.W_fb
            #         # # if y_predicted[t]:
            #         # x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * torch.tanh(u @ self.Win1 + y_predicted.detach() +
            #         #                                                                                  x1[t - 1,
            #         #                                                                                  :] @ self.W_res1 +
            #         #                                                                                  self.b_res1)
            #
            #
            #         if update_c_state:
            #             y_predicted[t] = x1[t, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
            #             # y_predicted[t] = torch.clamp(x1[t, :int(self.n_reservoir1 / 3)] @ self.W_out.t(), min=0)
            #             # y_predicted[t] = torch.clamp(tensor, min=0)
            #             y_predicted_early[t] = y_predicted[t]
            #             y_predicted_late[t] = y_predicted[t]
            #
            #             if t > update_c_steps:
            #                 # norm
            #                 # target_data = target_data.squeeze(0).squeeze(-1)
            #                 norm_1_target[t] = integral(y=target_data[t - update_c_steps:t], dt=dt, tau=tau)
            #                 # norm_2_target[t] = integral(y=target_data[t - update_c_steps:t, 1], dt=dt, tau=tau)
            #                 target_data_norm[t] = (target_data[t] - torch.mean(target_data[t - update_c_steps:t]) * (
            #                             1 + delta)) / norm_1_target[t]
            #                 # target_data_norm[t, 1] = (target_data[t, 1] - torch.mean(target_data[t - update_c_steps:t, 1]) * (
            #                 #             1 + delta)) / norm_2_target[t]
            #
            #                 # if I1[t - 1] > I1_max:
            #                 #     I1_max = beta * I1_max + dt * I1[t - 1]
            #                 # else:
            #                 #     I1_max = beta * I1_max
            #                 #     # p_max_1 = torch.argmax(F.softmax(y_predicted[t - update_c_steps:t, 0]))
            #                 #     # norm_1 = y_predicted[t - update_c_steps:t, 0][p_max_1] / 10
            #                 #     norm_1[t] = integral(y=y_predicted[t - update_c_steps:t, 0], dt=dt, tau=tau)
            #                 #     # print(norm_1[t])
            #                 #     y_predicted_early[t, 0] = (y_predicted[t, 0] - torch.mean(
            #                 #         y_predicted[t - update_c_steps:t, 0]) * (1 + delta)) / norm_1[t]
            #                 #
            #                 # if I2[t - 1] > I2_max:
            #                 #     I2_max = beta * I2_max + dt * I2[t - 1]
            #                 # else:
            #                 #     I2_max = beta * I2_max
            #                 #     # p_max_2 = torch.argmax(F.softmax(y_predicted[t - update_c_steps:t, 0]))
            #                 #     # norm_2 = y_predicted[t - update_c_steps:t, 0][p_max_2]
            #                 #     norm_2[t] = integral(y=y_predicted[t - update_c_steps:t, 0], dt=dt, tau=tau)
            #                 #     y_predicted_late[t, 0] = (y_predicted[t, 0] - torch.mean(y_predicted[t - update_c_steps:t, 0]) * (
            #                 #                 1 + delta)) / norm_2[t]
            #                 #
            #                 # if I3[t - 1] > I3_max:
            #                 #     I3_max = beta * I3_max + dt * I3[t - 1]
            #                 # else:
            #                 #     I3_max = beta * I3_max
            #                 #     # p_max_3 = torch.argmax(F.softmax(y_predicted[t - update_c_steps:t, 1]))
            #                 #     # norm_3 = y_predicted[t - update_c_steps:t, 1][p_max_3] / 10
            #                 #     norm_3[t] = integral(y=y_predicted[t - update_c_steps:t, 1], dt=dt, tau=tau)
            #                 #     y_predicted_early[t, 1] = (y_predicted[t, 1] - torch.mean(
            #                 #         y_predicted[t - update_c_steps:t, 1]) * (1 + delta)) / norm_3[t]
            #                 #
            #                 # if I4[t - 1] > I4_max:
            #                 #     I4_max = beta * I4_max + dt * I4[t - 1]
            #                 # else:
            #                 #     I4_max = beta * I4_max
            #                 #     # p_max_4 = torch.argmax(F.softmax(y_predicted[t - update_c_steps:t, 1]))
            #                 #     # norm_4 = y_predicted[t - update_c_steps:t, 1][p_max_4]
            #                 #     norm_4[t] = integral(y=y_predicted[t - update_c_steps:t, 1], dt=dt, tau=tau)
            #                 #     y_predicted_late[t, 1] = (y_predicted[t, 1] - torch.mean(y_predicted[t - update_c_steps:t, 1]) * (
            #                 #                 1 + delta)) / norm_4[t]
            #
            #
            #             # I1[t] = gamma * max(
            #             #     beta * I1[t - 1] + dt * max(y_predicted_early[t, 0], 0) - alpha_1 * target_data_norm[t, 0], 0)
            #             # I2[t] = gamma * max(
            #             #     beta * I2[t - 1] + dt * max(target_data_norm[t, 0], 0) - alpha_2 * y_predicted_late[t, 0], 0)
            #             # I3[t] = gamma * max(
            #             #     beta * I3[t - 1] + dt * max(y_predicted_early[t, 1], 0) - alpha_1 * target_data_norm[t, 1], 0)
            #             # I4[t] = gamma * max(
            #             #     beta * I4[t - 1] + dt * max(target_data_norm[t, 1], 0) - alpha_2 * y_predicted_late[t, 1], 0)
            #
            #                 # too early
            #                 diff_target_I1 = target_data_norm[t] - target_data_norm[t - 1]
            #                 diff_prediction_I1 = y_predicted_early[t, 0] - y_predicted_early[t - 1, 0]
            #                 if y_predicted_early[t, 0] > 1:
            #                     # if target_data_norm[t, 0] > max(y_predicted_early[t, 0], 2):
            #                     if diff_target_I1 > 0:
            #                         if diff_prediction_I1 < 0:
            #                             I1_diff[t] = I1_diff[t - 1] + 1
            #
            #                 # too late
            #                 diff_target_I2 = target_data_norm[t] - target_data_norm[t - 1]
            #                 diff_prediction_I2 = y_predicted_late[t, 0] - y_predicted_late[t - 1, 0]
            #                 if y_predicted_late[t, 0] > 1:
            #                     # if target_data_norm[t, 0] > max(y_predicted_late[t, 0], 2):
            #                     if diff_target_I2 < 0:
            #                         if diff_prediction_I2 > 0:
            #                             I2_diff[t] = I2_diff[t - 1] + 1
            #
            #             # diff_target_I4 = target_data_norm[t, 1] - target_data_norm[t - 1, 1]
            #             # diff_prediction_I4 = y_predicted_late[t, 1] - y_predicted_late[t - 1, 1]
            #             # if target_data_norm[t, 1] > 0:
            #             #     if target_data_norm[t, 1] > max(y_predicted_late[t, 1], 2):
            #             #         if diff_target_I4 < 0:
            #             #             if diff_prediction_I4 > 0:
            #             #                 I4_diff[t] = I4_diff[t - 1] + 1
            #
            #             if t % update_c_steps == 0 and t / update_c_steps != 0:
            #                 eps_early = 1
            #                 eps_late = 1
            #                 # I_early = -eps_early * (torch.sum(torch.tensor(I1)[t - update_c_steps:t]) + torch.sum(
            #                 #         torch.tensor(I3)[t - update_c_steps:t]))
            #                 # I_late = eps_late * (torch.sum(torch.tensor(I2_diff)[t - update_c_steps:t]) + torch.sum(
            #                 #         torch.tensor(I4_diff)[t - update_c_steps:t]))
            #
            #                 I_early = -eps_early * torch.sum(torch.tensor(I1_diff)[t - update_c_steps:t])
            #                 I_late = eps_late * torch.sum(torch.tensor(I2_diff)[t - update_c_steps:t])
            #
            #                 # print(I_early)
            #                 # print(I_late)
            #
            #
            #                 if I_early + I_late > 100:
            #                     if torch.abs(torch.tensor(eps_c_sum)) < 0.1:
            #                         eps_c = 0.02
            #                         eps_c_sum -= eps_c
            #                         self.update_c(eps_c=eps_c)
            #                 elif I_early + I_late < -100:
            #                     if torch.abs(torch.tensor(eps_c_sum)) < 0.1:
            #                         eps_c = -0.02
            #                         eps_c_sum -= eps_c
            #                         self.update_c(eps_c=eps_c)
            #                 else:
            #                     eps_c = 0
            #                     eps_c_sum += eps_c
            #
            #
            #                 # if I_late > 5 and I_early > -40:
            #                 #     if torch.abs(torch.tensor(eps_c_sum)) < 0.1:
            #                 #         eps_c = 0.01
            #                 #         eps_c_sum += eps_c
            #                 #         self.update_c(eps_c=eps_c)
            #                 # elif I_early < -50 and I_late < 20:
            #                 #     if torch.abs(torch.tensor(eps_c_sum)) < 0.1:
            #                 #         eps_c = -0.01
            #                 #         eps_c_sum += eps_c
            #                 #         self.update_c(eps_c=eps_c)
            #                 # else:
            #                 #     eps_c = 0
            #                 #     eps_c_sum += eps_c
            #
            #             eps_c_lst.append(eps_c_sum * 100)
            #
            #         # if t % update_steps == 0 and t / update_steps != 0:
            #         #     self.task_metalearn(input_data[t-update_steps:t],
            #         #                         target_data[t-update_steps:t],
            #         #                         update_time_step=update_steps, update_state=True)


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
            # # y_out = x1[:, :int(self.n_reservoir1 / 3)] @ self.output.w_out.t().cuda()
            # # y_out = x1 @ self.W_out.t()
            #
            # y_out = y_out.reshape(batch_size, seq_len, self.n_out)

            return y_tatum_out, y_tatum_out, y_tatum_out, y_tatum_out, y_tatum_out


