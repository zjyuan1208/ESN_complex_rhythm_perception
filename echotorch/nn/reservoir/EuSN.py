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
    def __init__(self, leaky_rate=0.3):
        super(EulerMatrixGenerator, self).__init__()

        self.leaky_rate = leaky_rate

    def generate(self):
        CN = 0.2
        n = 40
        c0 = 300
        cr = 200
        c = c0 - cr * torch.rand([n, n])
        dc = -100 / n

        ctest = c0 - cr + dc * (n - 1)

        dt = 1.0
        dx = dt / CN * torch.max(torch.max(c)) * math.sqrt(2)
        dy = dx

        k = 0.1
        k = k + 2.0 * torch.rand([n, n])
        k = k / 10
        dk = 1.0 / n

        Nx1 = np.zeros((n, n))
        Nxprime1 = np.zeros((n, n))
        Ny1 = np.zeros((n, n))
        Nyprime1 = np.zeros((n, n))
        M1 = np.zeros((n, n))
        Mprime1 = np.zeros((n, n))
        Rx1 = np.zeros((n, n))
        Rx2 = np.zeros((n, n))
        Sx1 = np.zeros((n, n))
        Sx2 = np.zeros((n, n))
        Ry1 = np.zeros((n, n))
        Sy1 = np.zeros((n, n))

        for i in range(n):
            M1[i, i] = 1 / dt
            Mprime1[i, i] = 1 / dt
            Nx1[i, i] = 1 / dt + k[i, i] / 2
            Nxprime1[i, i] = 1 / dt - k[i, i] / 2
            Ny1[i, i] = 1 / dt + k[i, i] / 2
            Nyprime1[i, i] = 1 / dt - k[i, i] / 2
            Rx1[i, i] = c[i, i] / dx
            Rx2[i, i] = -c[i, i] / dx
            Sx1[i, i] = -c[i, i] / dx
            Sx2[i, i] = c[i, i] / dx
            Sy1[i, i] = -c[i, i] / dy
            if i > 0:
                Sy1[i, (i - 1) % n] = c[i, i] / dy
            Ry1[i, i] = c[i, i] / dy
            if i < n - 1:
                Ry1[i, i % n + 1] = -c[i, i] / dy

        M = np.zeros((n * n, n * n))
        Mprime = np.zeros((n * n, n * n))
        Nx = np.zeros((n * n, n * n))
        Nxprime = np.zeros((n * n, n * n))
        Ny = np.zeros((n * n, n * n))
        Nyprime = np.zeros((n * n, n * n))
        Rx = np.zeros((n * n, n * n))
        Sx = np.zeros((n * n, n * n))
        Ry = np.zeros((n * n, n * n))
        Sy = np.zeros((n * n, n * n))

        for i in range(1, n + 1):
            if dk != 0:
                for ii in range(1, n + 1):
                    Nx1[ii - 1, ii - 1] = 1 / dt + (k[ii - 1, ii - 1] + dk * (i - 1)) / 2
                    Nxprime1[ii - 1, ii - 1] = 1 / dt - (k[ii - 1, ii - 1] + dk * (i - 1)) / 2
                    Ny1[ii - 1, ii - 1] = 1 / dt + (k[ii - 1, ii - 1] + dk * (i - 1)) / 2
                    Nyprime1[ii - 1, ii - 1] = 1 / dt - (k[ii - 1, ii - 1] + dk * (i - 1)) / 2
            M[(i - 1) * n:i * n, (i - 1) * n:i * n] = M1
            Mprime[(i - 1) * n:i * n, (i - 1) * n:i * n] = Mprime1
            Nx[(i - 1) * n:i * n, (i - 1) * n:i * n] = Nx1
            Nxprime[(i - 1) * n:i * n, (i - 1) * n:i * n] = Nxprime1
            Ny[(i - 1) * n:i * n, (i - 1) * n:i * n] = Ny1
            Nyprime[(i - 1) * n:i * n, (i - 1) * n:i * n] = Nyprime1

            if dc != 0:
                for ii in range(1, n + 1):
                    Rx1[ii - 1, ii - 1] = (c[ii - 1, ii - 1] + dc * (i - 1)) / dx
                    Rx2[ii - 1, ii - 1] = -(c[ii - 1, ii - 1] + dc * (i - 1)) / dx
                    Sx1[ii - 1, ii - 1] = -(c[ii - 1, ii - 1] + dc * (i - 1)) / dx
                    Sx2[ii - 1, ii - 1] = (c[ii - 1, ii - 1] + dc * (i - 1)) / dx
                    Sy1[ii - 1, ii - 1] = -(c[ii - 1, ii - 1] + dc * (i - 1)) / dy
                    if ii > 1:
                        Sy1[ii - 1, (ii - 2) % n] = (c[ii - 1, ii - 1] + dc * (i - 1)) / dy
                    Ry1[ii - 1, ii - 1] = (c[ii - 1, ii - 1] + dc * (i - 1)) / dy
                    if ii < n:
                        Ry1[ii - 1, ii % n] = -(c[ii - 1, ii - 1] + dc * (i - 1)) / dy
            Rx[(i - 1) * n:i * n, (i - 1) * n:i * n] = Rx1
            Sx[(i - 1) * n:i * n, (i - 1) * n:i * n] = Sx1
            if i < n:
                Rx[(i - 1) * n:i * n, i * n:(i + 1) * n] = Rx2
                Sx[i * n:(i + 1) * n, (i - 1) * n:i * n] = Sx2
            Ry[(i - 1) * n:i * n, (i - 1) * n:i * n] = Ry1
            Sy[(i - 1) * n:i * n, (i - 1) * n:i * n] = Sy1

        Minv = np.linalg.inv(M)
        Nxinv = np.linalg.inv(Nx)
        Nyinv = np.linalg.inv(Ny)

        A = np.vstack([
            np.hstack([Minv @ Mprime + Minv @ Rx @ Nxinv @ Sx + Minv @ Ry @ Nyinv @ Sy, Minv @ Rx @ Nxinv @ Nxprime,
                       Minv @ Ry @ Nyinv @ Nyprime]),
            np.hstack([Nxinv @ Sx, Nxinv @ Nxprime, np.zeros((n ** 2, n ** 2))]),
            np.hstack([Nyinv @ Sy, np.zeros((n ** 2, n ** 2)), Nyinv @ Nyprime])
        ])
        A = torch.FloatTensor(A)
        W = (A - (1 - self.leaky_rate) * torch.eye(n ** 2 * 3)) / self.leaky_rate
        return torch.FloatTensor(W)


# class EuSN(nn.Module):
#     def __init__(self, ):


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
                    torch.pow(self.locations.float() - torch.stack([bmu_loc for i in range(self.m * self.n)]).float(),
                              2), 1)

                neighbourhood_func = torch.exp(torch.neg(torch.div(bmu_distance_squares, sigma_op ** 2)))

                self.learning_rate_op = alpha_op * neighbourhood_func
                if torch.cuda.is_available():
                    self.learning_rate_op = self.learning_rate_op.cuda()

                learning_rate_multiplier = torch.stack(
                    [self.learning_rate_op[i:i + 1].repeat(self.weights.size(-1)) for i in range(self.m * self.n)])
                delta = torch.mul(learning_rate_multiplier,
                                  (torch.stack([x[t, :] for i in range(self.m * self.n)]) - self.weights))
                # new_weights = torch.add(new_weights, delta)
                self.weights = torch.nn.Parameter(torch.add(self.weights, delta).to('cuda'))

        # Winc.append(new_weights - self.weights)
        # self.weights = new_weights

        return self.weights


class EuSN(nn.Module):
    def __init__(self, input_dim, n_reservoir1, n_reservoir2, n_out, connectivity=0.1, spectral_radius=0.6,
                 leaky_rate1=0.03, leaky_rate2=0.7, downsample_factor=40, prediction_horizon=5, mask_state=True):
        super(EuSN, self).__init__()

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

        # # random
        # weight_generator = SparseMatrixGenerator(connectivity=self.connectivity, spectral_radius=self.spectral_radius, apply_spectral_radius=True,
        #                                         scale=1.0, mean=0.0, std=1.0, minimum_edges=0)
        #
        # bias_weight_generator = SparseMatrixGenerator(connectivity=self.connectivity, spectral_radius=self.spectral_radius, apply_spectral_radius=True,
        #                                          scale=1.0, mean=0.0, std=0.000001, minimum_edges=0)
        #
        # self.Win1 = nn.Parameter(weight_generator.generate((input_dim, n_reservoir1)), requires_grad=False)
        #
        #
        # self.Win2 = nn.Parameter(weight_generator.generate((n_reservoir1, n_reservoir2)), requires_grad=False)
        #
        # self.W_res1 = nn.Parameter(weight_generator.generate((n_reservoir1, n_reservoir1)), requires_grad=False)
        # self.W_res2 = nn.Parameter(weight_generator.generate((n_reservoir2, n_reservoir2)), requires_grad=False)
        #
        # self.b_res1 = nn.Parameter(bias_weight_generator.generate((n_reservoir1), sparse=False), requires_grad=False)
        # self.b_res2 = nn.Parameter(bias_weight_generator.generate((n_reservoir2), sparse=False), requires_grad=False)
        #
        # self.W_fb = nn.Parameter(weight_generator.generate((prediction_horizon, n_reservoir1)), requires_grad=False)
        # self.W_out = nn.Parameter(torch.randn(n_reservoir2, n_out) * 0.01, requires_grad=False)
        #
        # self.output_size = self.n_reservoir1 / 3

        # Euler
        self.output_size = int(math.sqrt(int(self.n_reservoir1 / 3)))

        weight_generator = SparseMatrixGenerator(connectivity=self.connectivity, spectral_radius=self.spectral_radius,
                                                 apply_spectral_radius=True, scale=1.0, mean=0.0, std=1.0,
                                                 minimum_edges=0)
        euler_weight_generator = EulerMatrixGenerator()
        bias_weight_generator = SparseMatrixGenerator(connectivity=self.connectivity,
                                                      spectral_radius=self.spectral_radius, apply_spectral_radius=True,
                                                      scale=1.0, mean=0.0, std=0.000001, minimum_edges=0)

        self.Win1 = nn.Parameter(weight_generator.generate((input_dim, self.output_size)), requires_grad=False)

        self.Win2 = nn.Parameter(weight_generator.generate((self.output_size, self.output_size)), requires_grad=False)

        self.W_res1 = nn.Parameter(euler_weight_generator.generate(), requires_grad=False)
        self.W_res2 = nn.Parameter(euler_weight_generator.generate(), requires_grad=False)

        self.b_res1 = nn.Parameter(bias_weight_generator.generate((n_reservoir1), sparse=False), requires_grad=False)
        self.b_res2 = nn.Parameter(bias_weight_generator.generate((n_reservoir2), sparse=False), requires_grad=False)

        self.W_fb = nn.Parameter(weight_generator.generate((self.output_size, self.output_size)), requires_grad=False)
        self.W_out = nn.Parameter(torch.randn(self.output_size, n_out) * 0.01, requires_grad=False)


        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.Win1)
        nn.init.xavier_uniform_(self.Win2)

        self.W_res1 *= self.spectral_radius / torch.max(torch.abs(torch.linalg.eig(self.W_res1)[0]))
        self.W_res2 *= self.spectral_radius / torch.max(torch.abs(torch.linalg.eig(self.W_res2)[0]))

    def mask(self, m):
        tmp_mask = torch.zeros_like(m)
        mask = torch.ones(m.size(1))
        for l in range(m.size(1)):
            if len(torch.nonzero(m[:, l], as_tuple=False)) == 0:
                mask[l] = 0
        return mask

    def forward(self, input_data, target_data=None, eval_state=False):
        batch_size = input_data.size(0)
        seq_len = input_data.size(1)
        input_data = input_data.reshape(-1, self.input_dim)

        # signal butter
        sos = scipy.signal.butter(4, 1 / self.downsample_factor, fs=1, btype='low', analog=False, output='sos')

        if eval_state is False:

            x1 = torch.zeros(batch_size * seq_len, self.output_size)
            # x2 = torch.zeros(batch_size * seq_len // self.downsample_factor, self.n_reservoir2)
            if torch.cuda.is_available():
                x1 = x1.cuda()

            x1_lp_lst = []
            x2_lst = []
            # x2_lst.append(torch.zeros([self.n_reservoir2]).cuda())

            for t in range(int(batch_size * seq_len)):

                zi_1 = scipy.signal.sosfilt_zi(sos)
                zi_1 = torch.tensor(zi_1)
                if torch.cuda.is_available():
                    zi_1 = zi_1.cuda()
                if t % seq_len == 0:
                    zf_down = zi_1.reshape(2, 2, -1) * x1[0, :]
                    zf_up = zi_1.reshape(2, 2, -1) * x1[0, :]
                    zf_down = zf_down.detach().cpu().numpy()
                    zf_up = zf_up.detach().cpu().numpy()

                self.learning_rate_op = 1.0 - int(t / seq_len) / batch_size

                u = input_data[t, :]

                if t % seq_len == 0:
                    # x1[t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1 + self.b_res1)
                    a = self.leaky_rate1 * F.tanh(u @ self.Win1 + torch.rand_like(self.b_res1))
                    x1[t, :] = a[40:80]
                else:
                    # x1[t, :] = (1 - self.leaky_rate1) * x1[t-1, :] + self.leaky_rate1 * F.tanh(u @ self.Win1 +
                    #                                                                      x1[t-1, :] @ self.W_res1 +
                    #                                                                      self.b_res1)
                    a = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * F.tanh(u @ self.Win1
                                                                                          + x1[t - 1, :] @ self.W_res1
                                                                                          + torch.rand_like(self.b_res1))
                    x1[t, :] = a[40:80]

                if t % self.downsample_factor == self.downsample_factor - 1:
                    x1_lp, zf_down = scipy.signal.sosfilt(sos, x1[t - self.downsample_factor + 1:t, :].detach().cpu().numpy(),
                                                          axis=0, zi=zf_down)
                    x1_lp = torch.FloatTensor(x1_lp)
                    if torch.cuda.is_available():
                        x1_lp = x1_lp.cuda()

                    x1_lp_lst.append(x1_lp[-1, :])
                    # train Win2 by the SOM
                    SOM_layer = SOM(m=1, n=self.output_size, weight=self.Win2, niter=10, alpha=0.3, sigma=0.5,
                                    lr=self.learning_rate_op)

                    self.Win2 = SOM_layer(x1_lp[-1, :].unsqueeze(0))
                    self.Win2 = torch.nn.Parameter(
                        torch.where(torch.isnan(self.Win2), torch.full_like(self.Win2, 0), self.Win2))

                    if len(x2_lst) % (seq_len / self.downsample_factor) == 0:
                        # x2_ele = self.leaky_rate2 * F.tanh(x1_lp[-1, :] @ self.Win2 + self.b_res2)
                        x2_ele = self.leaky_rate2 * F.tanh(x1_lp[-1, :] @ self.Win2 + torch.rand_like(self.b_res2))
                    else:
                        # x2_ele = (1 - self.leaky_rate2) * x2_lst[-1] + self.leaky_rate2 * F.tanh(x1_lp[-1, :] @ self.Win2 + x2_lst[-1] @ self.W_res2 + self.b_res2)
                        x2_ele = (1 - self.leaky_rate2) * x2_lst[-1] + self.leaky_rate2 * F.tanh(
                            x1_lp[-1, :] @ self.Win2 + x2_lst[-1] @ self.W_res2 + torch.rand_like(self.b_res2))

                    x2_lst.append(x2_ele[40:80])

            x1_lp = torch.stack(x1_lp_lst)

            # training W_fb
            # replaced by another loss function
            w_fb_layer = nn.Linear(in_features=self.output_size, out_features=self.output_size, bias=False)
            optimizer = optim.SGD(w_fb_layer.parameters(), lr=0.01, momentum=0.001)

            x2 = torch.stack(x2_lst)
            x2 = torch.FloatTensor(x2.detach().cpu().numpy()).cuda()

            if torch.cuda.is_available():
                w_fb_layer = w_fb_layer.cuda()

            # error = y_pred - target
            x1_lp = x1_lp.reshape(batch_size, int(seq_len / self.downsample_factor), -1)
            predict_output = x1_lp[:, int(self.shift_time / 40):, :]
            z = torch.zeros([x1_lp.size(0), int(self.shift_time / 40), x1_lp.size(2)])
            if torch.cuda.is_available():
                z = z.cuda()
            predict_output = torch.cat([predict_output, z], dim=1)

            criterion = nn.MSELoss()

            if torch.cuda.is_available():
                criterion.cuda()
            for i in range(batch_size):
                y_pred = w_fb_layer(x2.reshape(batch_size, int(seq_len / self.downsample_factor), -1)[i])
                loss = criterion(y_pred, predict_output[i])
                optimizer.zero_grad()
                loss.backward(retain_graph=True)
                optimizer.step()

            self.W_fb = w_fb_layer.weight

            # W_out is trained
            w_out_layer = nn.Linear(in_features=self.output_size, out_features=self.n_out, bias=False)
            if torch.cuda.is_available():
                w_out_layer = w_out_layer.cuda()

            x1 = torch.zeros(batch_size * seq_len, self.output_size)
            x2 = torch.zeros(batch_size * seq_len // self.downsample_factor, self.output_size)
            x2_fb_up = torch.zeros(batch_size * seq_len + self.downsample_factor, self.output_size)
            if torch.cuda.is_available():
                x1 = x1.cuda()
                x2 = x2.cuda()
                x2_fb_up = x2_fb_up.cuda()
            for t in range(int(batch_size * seq_len)):
                zi_1 = scipy.signal.sosfilt_zi(sos)
                zi_1 = torch.tensor(zi_1)
                if torch.cuda.is_available():
                    zi_1 = zi_1.cuda()
                if t % seq_len == 0:
                    zf_down = zi_1.reshape(2, 2, -1) * x1[0, :]
                    zf_up = zi_1.reshape(2, 2, -1) * x1[0, :]
                    zf_down = zf_down.detach().cpu().numpy()
                    zf_up = zf_up.detach().cpu().numpy()

                u = input_data[t, :]

                if t % seq_len == 0:
                    # x1[t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1 + self.b_res1)
                    a = self.leaky_rate1 * F.tanh(u @ self.Win1 + torch.rand_like(self.b_res1))
                    x1[t, :] = a[40:80]
                else:
                    # x1[t, :] = (1 - self.leaky_rate1) * x1[t-1, :] + self.leaky_rate1 * F.tanh(u @ self.Win1 + x2_fb_up[t-1, :] + x1[t-1, :] @ self.W_res1 + self.b_res1)
                    a = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * F.tanh(
                        u @ self.Win1 + x2_fb_up[t - 1, :] + x1[t - 1, :] @ self.W_res1 + torch.rand_like(self.b_res1))
                    x1[t, :] = a[40:80]

                if t % self.downsample_factor == self.downsample_factor - 1:

                    x1_lp, zf_down = scipy.signal.sosfilt(sos, x1[t - self.downsample_factor + 1:t, :].detach().cpu().numpy(), axis=0, zi=zf_down)
                    x1_lp = torch.FloatTensor(x1_lp)
                    if torch.cuda.is_available():
                        x1_lp = x1_lp.cuda()

                    t2 = int(t / self.downsample_factor)

                    if t2 % (seq_len / self.downsample_factor) == 0:
                        # x2[t2, :] = self.leaky_rate2 * F.tanh(x1_lp[-1, :] @ self.Win2 + self.b_res2)
                        a = self.leaky_rate2 * F.tanh(x1_lp[-1, :] @ self.Win2 + torch.rand_like(self.b_res2))
                        x2[t2, :] = a[40:80]
                    else:
                        # x2[t2, :] = (1 - self.leaky_rate2) * x2[t2 - 1, :] + self.leaky_rate2 * F.tanh(x1_lp[-1, :] @ self.Win2 + x2[t2 - 1, :] @ self.W_res2 + self.b_res2)
                        a = (1 - self.leaky_rate2) * x2[t2 - 1, :] + self.leaky_rate2 * F.tanh(
                            x1_lp[-1, :] @ self.Win2 + x2[t2 - 1, :] @ self.W_res2 + torch.rand_like(self.b_res2))
                        x2[t2, :] = a[40:80]


                    x2_fb = x2 @ self.W_fb.t()

                    x2_fb_up[t + 1:t + self.downsample_factor + 1, :] = x2_fb[t2, :].expand([self.downsample_factor, self.n_reservoir1])
                    # smooth
                    x2_fb_up_numpy, zf_up = scipy.signal.sosfilt(sos, x2_fb_up[t + 1:t + self.downsample_factor + 1, :].detach().cpu().numpy(), axis=0, zi=zf_up)
                    x2_fb_up[t + 1:t + self.downsample_factor + 1, :] = torch.FloatTensor(x2_fb_up_numpy)

            optimizer = optim.SGD(w_out_layer.parameters(), lr=self.output_learning_rate, momentum=self.momentum)

            criterion = nn.MSELoss()
            for i in range(batch_size):
                out = w_out_layer(x1.reshape(batch_size, seq_len, -1)[i].detach().cpu().cuda())
                loss = criterion(out, target_data[i])
                optimizer.zero_grad()
                loss.backward(retain_graph=True)
                optimizer.step()

            self.W_out = w_out_layer.weight
            y_out = x1 @ self.W_out.t()
            y_out = y_out.reshape(batch_size, seq_len, self.n_out)
        else:
            # eval state
            x1 = torch.zeros(batch_size * seq_len, self.n_reservoir1)
            x2 = torch.zeros(batch_size * seq_len // self.downsample_factor, self.n_reservoir2)
            x2_fb_up = torch.zeros(batch_size * seq_len + self.downsample_factor, self.n_reservoir1)
            if torch.cuda.is_available():
                x1 = x1.cuda()
                x2 = x2.cuda()
                x2_fb_up = x2_fb_up.cuda()

            for t in range(int(batch_size * seq_len)):
                zi_1 = scipy.signal.sosfilt_zi(sos)
                zi_1 = torch.tensor(zi_1)
                if torch.cuda.is_available():
                    zi_1 = zi_1.cuda()
                if t % seq_len == 0:
                    zf_down = zi_1.reshape(2, 2, -1) * x1[0, :]
                    zf_up = zi_1.reshape(2, 2, -1) * x1[0, :]
                    zf_down = zf_down.detach().cpu().numpy()
                    zf_up = zf_up.detach().cpu().numpy()

                u = input_data[t, :]

                if t % seq_len == 0:
                    x1[t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1 + self.b_res1)
                else:
                    x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * F.tanh(
                        u @ self.Win1 + x2_fb_up[t - 1, :] + x1[t - 1, :] @ self.W_res1 + self.b_res1)

                if t % self.downsample_factor == self.downsample_factor - 1:

                    x1_lp, zf_down = scipy.signal.sosfilt(sos, x1[t - self.downsample_factor + 1:t + 1,
                                                               :].detach().cpu().numpy(), axis=0, zi=zf_down)
                    x1_lp = torch.FloatTensor(x1_lp)
                    if torch.cuda.is_available():
                        x1_lp = x1_lp.cuda()

                    t2 = int(t / self.downsample_factor)

                    if t2 % (seq_len / self.downsample_factor) == 0:
                        x2[t2, :] = self.leaky_rate2 * F.tanh(x1_lp[-1, :] @ self.Win2 + self.b_res2)
                    else:
                        x2[t2, :] = (1 - self.leaky_rate2) * x2[t2 - 1, :] + self.leaky_rate2 * F.tanh(
                            x1_lp[-1, :] @ self.Win2 + x2[t2 - 1, :] @ self.W_res2 + self.b_res2)

                    x2_fb = x2 @ self.W_fb.t()

                    x2_fb_up[t + 1:t + self.downsample_factor + 1, :] = x2_fb[t2, :].expand(
                        [self.downsample_factor, self.n_reservoir1])
                    # x2_fb_up[t - self.downsample_factor + 1:t+1, :] = x2_fb[t2, :].expand([self.downsample_factor, self.n_reservoir1])
                    # smooth
                    x2_fb_up_numpy, zf_up = scipy.signal.sosfilt(sos, x2_fb_up[t + 1:t + self.downsample_factor + 1,
                                                                      :].detach().cpu().numpy(), axis=0, zi=zf_up)
                    x2_fb_up[t + 1:t + self.downsample_factor + 1, :] = torch.FloatTensor(x2_fb_up_numpy)
                    # x2_fb_up_numpy, zf_up = scipy.signal.sosfilt(sos, x2_fb_up[t - self.downsample_factor + 1:t+1, :].detach().cpu().numpy(), axis=0, zi=zf_up)
                    # x2_fb_up[t - self.downsample_factor + 1:t+1, :] = torch.FloatTensor(x2_fb_up_numpy)

            # W_out is trained

            y_out = x1 @ self.W_out.t()

            y_out = y_out.reshape(batch_size, seq_len, self.n_out)

        return y_out
