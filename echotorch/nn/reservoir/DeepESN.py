import os

import torch
import torch.nn as nn
import numpy as np
import echotorch.utils.matrix_generation as mg
# from echotorch.nn.linear.RRCell import RRCell
# from echotorch.nn.linear.IncRRCell import IncRRCell
from ..Node import Node
from .LiESNCell import LiESNCell
import torch.optim as optim
from torch.multiprocessing import Pool
# import torchaudio.functional as F
import math


from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
warnings.filterwarnings("ignore", category=UserWarning)


# Deep ESN
class DeepESN(Node):
    """
    Deep ESN as defined in Gallicchio, C., Micheli, A., & Pedrelli, L. (2017).
    """

    # Constructor
    def __init__(self, n_layers, input_dim, hidden_dim, output_dim, w_generator, win_generator, wbias_generator,
                 leak_rate, alpha, sigma, shift_time, input_scaling=1.0, nonlin_func=torch.tanh, learning_algo='inv', ridge_param=0.0, train_weight=False,
                 with_bias=True, with_mask=True, softmax_output=False, normalize_output=False, washout=0, create_rnn=True,
                 create_output=True, niter=10, eval=False, debug=Node.NO_DEBUG, test_case=None,
                 dtype=torch.float32):
        """
        Constructor
        :param n_layers: Number of layers to create
        :param input_dim: Input dimension size
        :param hidden_dim: Size of the reservoirs (all layer have the same size)
        :param output_dim: Output dimension size
        :param w_generator: Generator for the reservoir-to-reservoir matrices
        :param win_generator: Generator for the input-to-reservoir matrices (inputs for first layer, inputs for other from previous layer).
        :param wbias_generator: Generator for the internal biaises
        :param input_scaling: Input scaling (first layer)
        :param nonlin_func: Activation function (all layers)
        :param learning_algo: Learning algorithm (output layer) as 'inv' or 'pinv'
        :param ridge_param: Regularization parameter (output layer)
        :param with_bias: Add a bias to the output layer
        :param softmax_output: Add a softmax layer after the output layer ?
        :param washout: Washout period (ignore timesteps at the beginning of each sample)
        :param create_rnn: Create the RNN layers ?
        :param create_output: Create the output layer ?
        :param input_type: Input variant (IF: input-to-first, IA: input-to-all, GE: grouped-ESNs)
        :param output_type: Output flavour (AO: all-to-outputs, LO: last-to-outputs)
        :param debug: Debug mode
        :param test_case: Test case to call for test
        :param dtype: Data type
        """
        super(DeepESN, self).__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            debug=debug,
            test_case=test_case,
            dtype=dtype
        )

        # Properties
        self._n_layers = n_layers
        self._hidden_dim = hidden_dim
        self._with_bias = with_bias
        self._w_generator = w_generator
        self._win_generator = win_generator
        self._wbias_generator = wbias_generator
        self._washout = washout
        self._dtype = dtype
        self._input_scaling = input_scaling
        self._nonlin_func = nonlin_func
        self.train_weight = train_weight
        self.eval_state = eval
        self.with_mask = with_mask

        # List of reservoirs
        self._reservoirs = list()
        self.leak_rate_lst = leak_rate

        # For SOM
        self.pdist = nn.PairwiseDistance(p=2)
        # self.m = self._hidden_dim
        self.m = 1
        # self.n = self._hidden_dim
        self.n = hidden_dim
        self.weights = torch.randn(self.m * self.n, self._hidden_dim)
        self.dim = self.weights.size(-1)
        # self.weights_ = torch.randn(self._hidden_dim*self._hidden_dim, self._hidden_dim)
        self.locations = torch.LongTensor(np.array(list(self.neuron_locations())))
        if alpha is None:
            self.alpha = 0.3
        else:
            self.alpha = float(alpha)
        if sigma is None:
            self.sigma = max(self.m, self.n) / 2.0
        else:
            self.sigma = float(sigma)
        self.n_iter = niter
        self.learning_rate_op = 0.001
        self.shift_time = shift_time


        # For output
        self.output_learning_rate = 0.01
        self.momentum = 0.001

        # Create each layer
        if create_rnn:
            for layer_i in range(self._n_layers):
                if layer_i == 0:
                    # Generate matrices
                    w, w_in, w_bias = self._generate_matrices(
                        self._get_hyperparam_value(w_generator, layer_i),
                        self._get_hyperparam_value(win_generator, layer_i),
                        self._get_hyperparam_value(wbias_generator, layer_i),
                        layer_i == 0
                    )

                    '''A = w.detach().cpu().numpy()
                    E = np.linalg.eigvals(w)
                    import matplotlib.pyplot as plt

                    plt.figure()
                    plt.imshow(A != 0, origin='lower', extent=(0, A.shape[1], 0, A.shape[0]), aspect='auto')
                    plt.axis('square')

                    plt.figure()
                    plt.imshow(A, origin='lower', extent=(0, A.shape[1], 0, A.shape[0]), aspect='auto')
                    plt.axis('square')
                    plt.show()

                    plt.figure()
                    plt.plot(np.real(E), np.imag(E), '.', markersize=18)
                    # plt.hold(True)
                    fi = np.linspace(0, 2*np.pi, 1000)
                    plt.plot(np.sin(fi), np.cos(fi))
                    plt.axis('equal')
                    # plt.hold(False)
                    plt.show()

                    plt.figure()
                    Mmax = np.abs(E).max()

                    plt.axis(Mmax * np.array([-1.05, 1.05, -1.05, 1.05]))
                    plt.axis('square')
                    plt.xticks(np.arange(-1, 1.5, 0.5))
                    plt.yticks(np.arange(-1, 1.5, 0.5))
                    plt.text(0, 0, 'max = {:.3f}'.format(Mmax), ha='center')
                    plt.show()

                    # np.savetxt("A.txt", A)
                    exit()'''

                    layer_input_dim = w_in.size(1)

                    # Recurrent layer
                    esn_cell = LiESNCell(
                        input_dim=layer_input_dim,
                        output_dim=hidden_dim,
                        w=w,
                        w_in=w_in,
                        w_bias=w_bias,
                        leaky_rate=self._get_hyperparam_value(self.leak_rate_lst[layer_i], layer_i),
                        input_scaling=self._get_hyperparam_value(input_scaling, layer_i),
                        nonlin_func=self._get_hyperparam_value(nonlin_func, layer_i),
                        washout=washout,
                        debug=debug,
                        test_case=test_case,
                        dtype=dtype
                    )
                    if torch.cuda.is_available():
                        esn_cell = esn_cell.cuda()

                    # Add
                    self._reservoirs.append(esn_cell)
                elif layer_i == 1:
                    w, _, w_bias = self._generate_matrices(
                        self._get_hyperparam_value(w_generator, layer_i),
                        self._get_hyperparam_value(win_generator, layer_i),
                        self._get_hyperparam_value(wbias_generator, layer_i),
                        layer_i == 0
                    )
                    if torch.cuda.is_available():
                        w = w.cuda()
                        w_bias = w_bias.cuda()

                    # Apply mask on the input weight
                    if self.with_mask is True:
                        w_in_layer1 = self._reservoirs[0].w_in
                        mask = self.mask(w_in_layer1.t())
                        mask = torch.tensor(mask)
                        index = torch.nonzero(mask, as_tuple=False)

                        tmp_weight = torch.zeros([self.m * self.n, len(index)])
                        for m in range(self.m * self.n):
                            for n in range(len(index)):
                                # print(n)
                                tmp = tmp_weight[m][n]
                                self.weights[m][index[n]] = tmp
                        self.weights = tmp_weight
                    else:
                        w_in = self.weights

                    # Input dim
                    layer_input_dim = w_in.size(1)

                    if torch.cuda.is_available():
                        w = w.cuda()
                        w_in = w_in.cuda()
                        w_bias = w_bias.cuda()

                    # Recurrent layer
                    esn_cell = LiESNCell(
                        input_dim=layer_input_dim,
                        output_dim=hidden_dim,
                        w=w,
                        w_in=w_in,
                        w_bias=w_bias,
                        leaky_rate=self._get_hyperparam_value(self.leak_rate_lst[layer_i], layer_i),
                        input_scaling=self._get_hyperparam_value(input_scaling, layer_i),
                        nonlin_func=self._get_hyperparam_value(nonlin_func, layer_i),
                        washout=washout,
                        debug=debug,
                        test_case=test_case,
                        dtype=dtype
                    )
                    if torch.cuda.is_available():
                        esn_cell.cuda()

                    # Add
                    self._reservoirs.append(esn_cell)
                else:
                    self._reservoirs.append(self._reservoirs[0])

            # end for
        # end if

        # Output layer
        if create_output:
            # self._output = RRCell(
            #     input_dim=hidden_dim * n_layers,
            #     output_dim=output_dim,
            #     ridge_param=ridge_param,
            #     with_bias=with_bias,
            #     learning_algo=learning_algo,
            #     softmax_output=softmax_output,
            #     normalize_output=normalize_output,
            #     debug=debug,
            #     test_case=test_case,
            #     dtype=dtype
            # )

            # self._output = IncRRCell(
            #     input_dim=hidden_dim,
            #     output_dim=output_dim,
            #     conceptors=None,
            #     ridge_param=ridge_param,
            #     with_bias=with_bias,
            #     learning_algo=learning_algo,
            #     softmax_output=softmax_output,
            #     debug=debug,
            #     test_case=test_case,
            #     dtype=dtype
            # )

            # self._output = nn.Linear(in_features=self._hidden_dim * 2, out_features=output_dim)
            self._output = nn.Linear(in_features=int(math.sqrt(int(self._hidden_dim/3))), out_features=output_dim)
            # self._output = nn.Linear(in_features=self._hidden_dim, out_features=output_dim)

            self.add_trainable(self._output)
        # end if
    # end __init__


    # Append a layer
    def append_layer(self, esn_cell):
        """
        Append a layer
        :param esn_cell: The ESNCell object to append to the stack
        """
        self._reservoirs.append(esn_cell)
        self._n_layers += 1
    # end append_layer

    # region PRIVATE

    # Get hyperparameter value
    def _get_hyperparam_value(self, hyperparam, layer_i):
        """
        Get hyperparameter value
        :param hyperparam: Hyperparameter (a value or a list)
        :param layer_i: Which layer (integer)
        :return: Hyperparameter value for this layer
        """
        if type(hyperparam) == list or type(hyperparam) == np.ndarray or type(hyperparam) == torch.tensor:
            return hyperparam[layer_i]
        else:
            return hyperparam
        # end if
    # end _get_hyperparam_value

    # Generate matrices
    def _generate_matrices(self, w_generator, win_generator, wbias_generator, first_layer=False):
        """
        Generate matrices
        :param w_generator: W matrix generator
        :param win_generator: Win matrix generator
        :param wbias_generator: Wbias matrix generator
        :return: W, Win, Wbias
        """
        # Generate W matrix
        if isinstance(w_generator, mg.MatrixGenerator):
            w = w_generator.generate(size=(self._hidden_dim, self._hidden_dim), dtype=self._dtype)
        elif callable(w_generator):
            w = w_generator(size=(self._hidden_dim, self._hidden_dim), dtype=self._dtype)
        else:
            w = w_generator
        # end if

        # Input matrix size
        if first_layer:
            win_size = (self._hidden_dim, self._input_dim)
        else:
            win_size = (self._hidden_dim, self._hidden_dim)
        # end if

        # Generate Win matrix
        if isinstance(win_generator, mg.MatrixGenerator):
            w_in = win_generator.generate(size=win_size, dtype=self._dtype)
        elif callable(win_generator):
            w_in = win_generator(size=win_size, dtype=self._dtype)
        else:
            w_in = win_generator
        # end if

        # Generate Wbias matrix
        if isinstance(wbias_generator, mg.MatrixGenerator):
            w_bias = wbias_generator.generate(size=self._hidden_dim, dtype=self._dtype)
        elif callable(wbias_generator):
            w_bias = wbias_generator(size=self._hidden_dim, dtype=self._dtype)
        else:
            w_bias = wbias_generator
        # end if

        return w, w_in, w_bias
    # end _generate_matrices

    # endregion PRIVATE

    # region OVERRIDE

    def mask(self, w_in_layer1):
        tmp_mask = torch.zeros_like(w_in_layer1)
        mask = torch.ones(w_in_layer1.size(1))
        for l in range(w_in_layer1.size(1)):
            if len(torch.nonzero(w_in_layer1[:, l], as_tuple=False)) == 0:
                mask[l] = 0
        return mask

    def hebbian_train_layer(self, input):
        eps0 = 2e-2  # learning rate
        Nep = 200
        # Ns = 20000
        # Ns = 100 * 20000
        N = 100
        M = np.zeros((0, N))
        Num = 1000  # size of the minibatch
        mu = 0.0
        sigma = 1.0
        hid = 100
        synapses = np.random.normal(mu, sigma, (hid, N))
        prec = 1e-30
        delta = 0.4  # Strength of the anti-hebbian learning
        p = 2.0  # Lebesgue norm of the weights
        k = 2  # ranking parameter, must be integer that is bigger or equal than 2

        X = input
        M = X.view(X.size(0) * X.size(1), -1).numpy()
        Ns = X.size(0) * X.size(1)

        for nep in range(Nep):
            eps = eps0 * (1 - nep / Nep)
            M = M[np.random.permutation(Ns), :]
            for i in range(Ns // Num):
                inputs = np.transpose(M[i * Num:(i + 1) * Num, :])
                sig = np.sign(synapses)
                tot_input = np.dot(sig * np.absolute(synapses) ** (p - 1), inputs)

                y = np.argsort(tot_input, axis=0)
                yl = np.zeros((hid, Num))
                yl[y[hid - 1, :], np.arange(Num)] = 1.0
                yl[y[hid - k], np.arange(Num)] = -delta

                xx = np.sum(np.multiply(yl, tot_input), 1)
                ds = np.dot(yl, np.transpose(inputs)) - np.multiply(np.tile(xx.reshape(xx.shape[0], 1), (1, N)),
                                                                    synapses)

                nc = np.amax(np.absolute(ds))
                if nc < prec:
                    nc = prec
                synapses += eps * np.true_divide(ds, nc)

        return synapses

    def neuron_locations(self):
        for i in range(self.m):
            for j in range(self.n):
                yield np.array([i, j])

    def som_train_layer(self, x, it):
        # Winc = []
        # for l in range(len(x[0])):
        # dists = self.pdist(torch.stack([x[l, :] for i in range(self.m * self.n)]), self.weights)
        dists = self.pdist(torch.stack([x for i in range(self._hidden_dim)]), self.weights)
        _, bmu_index = torch.min(dists, 0)
        bmu_loc = self.locations[bmu_index, :]
        bmu_loc = bmu_loc.squeeze()

        # learning_rate_op = 1.0 - it / self.n_iter
        learning_rate_op = self.alpha
        alpha_op = self.alpha * learning_rate_op
        sigma_op = self.sigma * learning_rate_op

        bmu_distance_squares = torch.sum(
            torch.pow(self.locations.float() - torch.stack([bmu_loc for i in range(self.m * self.n)]).float(), 2),
            1)

        neighbourhood_func = torch.exp(torch.neg(torch.div(bmu_distance_squares, sigma_op ** 2)))

        learning_rate_op = alpha_op * neighbourhood_func

        learning_rate_multiplier = torch.stack(
            [learning_rate_op[i:i + 1].repeat(self.dim) for i in range(self.m * self.n)])
        # [learning_rate_op[i:i + 1].repeat(self.dim) for i in range(self._hidden_dim)])
        delta = torch.mul(learning_rate_multiplier,
                          (torch.stack([x for i in range(self.m * self.n)]) - self.weights))
        # delta = torch.mul(learning_rate_multiplier, (torch.stack([x for i in range(self._hidden_dim)]) - self.weights))
        new_weights = torch.add(self.weights, delta)

        # Winc.append(new_weights)
        self.weights = new_weights

        return self.weights, self.locations

    def som_train_layer_multi(self, x):
        Winc = []
        # it = self.iter_num
        new_weights = self.weights
        if torch.cuda.is_available():
            new_weights = new_weights.cuda()
            self.locations = self.locations.cuda()
            self.weights = self.weights.cuda()

        '''# Resample the input, from 20000 to 500
        resample_rate = x.unsqueeze(0).transpose(1, 2).size(-1) / 40
        sample_rate = x.unsqueeze(0).transpose(1, 2).size(-1)

        resampled_waveform_test = F.resample(x.unsqueeze(0).transpose(1, 2), sample_rate, resample_rate,
                                             lowpass_filter_width=6)

        x = resampled_waveform_test.transpose(1, 2).squeeze(0)'''

        for t in range(len(x)):
            for it in range(self.n_iter):
                # dists = self.pdist(torch.stack([x[t, :] for i in range(self.m * self.n)]), self.weights)
                dists = self.pdist(torch.stack([x[t, :] for i in range(self.m * self.n)]), new_weights)
                _, bmu_index = torch.min(dists, 0)
                bmu_loc = self.locations[bmu_index, :]
                bmu_loc = bmu_loc.squeeze()

                # self.learning_rate_op = 1.0 - it / self.n_iter
                # learning_rate_op = self.alpha
                alpha_op = self.alpha * self.learning_rate_op
                sigma_op = self.sigma * self.learning_rate_op

                bmu_distance_squares = torch.sum(
                    torch.pow(self.locations.float() - torch.stack([bmu_loc for i in range(self.m * self.n)]).float(), 2), 1)

                neighbourhood_func = torch.exp(torch.neg(torch.div(bmu_distance_squares, sigma_op ** 2)))

                self.learning_rate_op = alpha_op * neighbourhood_func
                if torch.cuda.is_available():
                    self.learning_rate_op = self.learning_rate_op.cuda()

                learning_rate_multiplier = torch.stack(
                    # [learning_rate_op[i:i + 1].repeat(self.dim) for i in range(self.m * self.n)])
                    [self.learning_rate_op[i:i + 1].repeat(self.weights.size(-1)) for i in range(self.m * self.n)])
                delta = torch.mul(learning_rate_multiplier, (torch.stack([x[t, :] for i in range(self.m * self.n)]) - self.weights))
                new_weights = torch.add(new_weights, delta)
                # self.weights = torch.add(self.weights, delta)

        Winc.append(new_weights - self.weights)
            # self.weights = new_weights

        # return self.weights, self.locations
        return Winc

    def get_weights(self):
        return self.weights_

    def get_locations(self):
        return self.locations

    def CPC_layer(self, preds, y_encoded):
        dot_product = torch.mean(y_encoded * preds, dim=-1)
        dot_product = torch.mean(dot_product, dim=-1, keepdims=True)  # average along the temporal dimension

        dot_product_probs = torch.sigmoid(dot_product)

        return dot_product_probs

    # Forward
    def forward(self, u, y=None, reset_state=True, eval_state=False):
        """
        Forward function
        :param u: Input signal
        :param y: Target outputs (or None if prediction)
        :param reset_state: Reset hidden state to zero or keep old one ?
        :return: Output (eval) or hidden states (train)
        """
        # Sizes
        time_length = int(u.size(1))
        batch_sizes = int(u.size(0))

        # Keep hidden states
        # hidden_states = torch.zeros(batch_sizes, time_length, self._hidden_dim * self._n_layers, dtype=self._dtype)
        # hidden_states = torch.zeros(batch_sizes, time_length, self._hidden_dim * self._n_layers, dtype=self._dtype)

        # Input to first layer
        layer_input = u

        # Compute hidden states for each layer
        for layer_i in range(self._n_layers):
            # Feed ESN
            if layer_i == 0:
                self._reservoirs[layer_i].w_in[40:, :] = 0
                self._reservoirs[layer_i].w_bias = 2 * torch.rand_like(self._reservoirs[layer_i].w_bias) - 1
                # self._reservoirs[layer_i].w_bias = torch.zeros_like(self._reservoirs[layer_i].w_bias)
                layer_hidden_states = self._reservoirs[layer_i](layer_input, reset_state=reset_state)
                hidden_states_0 = layer_hidden_states
                layer_input_0 = hidden_states_0
            elif layer_i == 1:
                if self.train_weight == True:
                    w, w_in, w_bias = self._generate_matrices(
                        self._get_hyperparam_value(self._w_generator, layer_i),
                        self._get_hyperparam_value(self._win_generator, layer_i),
                        self._get_hyperparam_value(self._wbias_generator, layer_i),
                        layer_i == 0
                    )

                    # Apply mask on the input to the second layer
                    if self.with_mask is True:
                        # w_in_layer1 = self._reservoirs[0].w_in
                        # mask = self.mask(w_in_layer1.t())
                        # # layer_input_0 = torch.mul(layer_input_0, mask.t())
                        # mask = torch.tensor(mask)
                        # index = torch.nonzero(mask, as_tuple=False)
                        # b = torch.zeros([layer_input_0.size(0), layer_input_0.size(1), len(index)])
                        # for num_batch in range(layer_input_0.size(0)):
                        #     for i in range(layer_input_0.size(1)):
                        #         for j in range(len(index)):
                        #             b[num_batch][i][j] = layer_input_0[num_batch][i][index[j]]
                        #
                        # layer_input_0 = b  # layer_input_size [batch_size, time_step, hidden_size]

                        w_in_layer1 = self._reservoirs[0].w_in
                        mask = self.mask(w_in_layer1.t())
                        mask = torch.tensor(mask).cuda()
                        # Expand the mask tensor along the batch and time_step dimensions
                        mask = mask.expand_as(layer_input_0)

                        # Get the indices of the non-zero elements in the mask tensor
                        mask_indices = torch.nonzero(mask)

                        # Index the input tensor using the mask indices to extract the non-zero elements
                        masked_tensor = layer_input_0[mask_indices[:, 0], mask_indices[:, 1], mask_indices[:, 2]]

                        # Reshape the masked tensor to the original shape of the input tensor
                        result_tensor = torch.zeros_like(layer_input_0).cuda()
                        result_tensor[mask_indices[:, 0], mask_indices[:, 1], mask_indices[:, 2]] = masked_tensor
                        layer_input_0 = masked_tensor.view([layer_input_0.size(0), layer_input_0.size(1), -1])


                    if torch.cuda.is_available():
                        layer_input_0 = layer_input_0.cuda()


                    # # Train the weight between 2 reservoirs
                    # # w_in = self.hebbian_train_layer(layer_hidden_states)
                    # for iter_no in range(self.n_iter):
                    #     for i in range(len(layer_input_0)):
                    #         for j in range(len(layer_input_0[i])):
                    #             self.som_train_layer(layer_input_0[i][j], iter_no)



                    # multi-processor
                    Niter = 5
                    ns = layer_input_0.size(0)
                    Npoints = int(ns / Niter)
                    torch.multiprocessing.set_start_method('forkserver', force=True)
                    if torch.cuda.is_available():
                        self.weights = self.weights.cuda()

                    # Resample the input, from 20000 to 500
                    x = layer_input_0
                    downsample_lst = []
                    for i in range(len(x)):
                        x_down = x[i].unsqueeze(0)
                        resample_rate = x_down.transpose(1, 2).size(-1) / 40
                        sample_rate = x_down.transpose(1, 2).size(-1)

                        resampled_waveform_test = F.resample(x_down.transpose(1, 2), sample_rate, resample_rate,
                                                             lowpass_filter_width=6)

                        x_down = resampled_waveform_test.transpose(1, 2)
                        downsample_lst.append(x_down)
                    layer_input_0 = torch.stack(downsample_lst).squeeze(1)
                    layer_input_0_downsample = layer_input_0

                    for j in tqdm(range(Niter)):
                        items = [(layer_input_0[k + j * Npoints, :, :]) for k in range(Npoints)]
                        multi_pool = Pool(processes=10)
                        results = multi_pool.map(self.som_train_layer_multi, items)
                        for result in results:
                            Winc = result[0]
                            self.weights = self.weights + Winc
                        self.learning_rate_op = 1.0 - j / Niter
                        multi_pool.close()
                        multi_pool.join()

                    self.weights = torch.where(torch.isnan(self.weights), torch.full_like(self.weights, 0), self.weights)
                    w_in = self.weights

                    if torch.cuda.is_available():
                        w = w.cuda()
                        w_in = w_in.cuda()
                        w_bias = w_bias.cuda()

                    layer_input_dim = w_in.size(1)

                    esn_cell_trained = LiESNCell(
                        input_dim=layer_input_dim,
                        output_dim=self._hidden_dim,
                        w=w,
                        w_in=w_in,
                        w_bias=w_bias,
                        leaky_rate=self._get_hyperparam_value(self.leak_rate_lst[layer_i], layer_i),
                        input_scaling=self._get_hyperparam_value(self._input_scaling, layer_i),
                        nonlin_func=self._get_hyperparam_value(self._nonlin_func, layer_i),
                        dtype=self.dtype
                    )
                    if torch.cuda.is_available():
                        esn_cell_trained = esn_cell_trained.cuda()


                    self._reservoirs[layer_i] = esn_cell_trained

                    layer_hidden_states_1 = self._reservoirs[layer_i](layer_input_0, reset_state=reset_state)

                    # # Resample the input, from 500 to 20000
                    # x = layer_hidden_states_1
                    # upsample_lst = []
                    # for i in range(len(x)):
                    #     x_up = x[i].unsqueeze(0)
                    #     resample_rate = x_up.transpose(1, 2).size(-1) * 40
                    #     sample_rate = x_up.transpose(1, 2).size(-1)
                    #
                    #     resampled_waveform_test = F.resample(x_up.transpose(1, 2), sample_rate, resample_rate,
                    #                                          lowpass_filter_width=6)
                    #
                    #     x_up = resampled_waveform_test.transpose(1, 2)
                    #     upsample_lst.append(x_up)
                    # layer_hidden_states_1 = torch.stack(upsample_lst).squeeze(1)

                    hidden_states_1 = layer_hidden_states_1
                    layer_input_1 = layer_hidden_states_1  # [batch_size, time_step, hidden_size]

                    if torch.cuda.is_available():
                        layer_hidden_states_1 = layer_hidden_states_1.cuda()
                        hidden_states_1 = hidden_states_1.cuda()
                        layer_input_1 = layer_input_1.cuda()
                else:
                    # Resample the input, from 20000 to 500
                    x = layer_input_0
                    downsample_lst = []
                    for i in range(len(x)):
                        x_down = x[i].unsqueeze(0)
                        resample_rate = x_down.transpose(1, 2).size(-1) / 40
                        sample_rate = x_down.transpose(1, 2).size(-1)

                        resampled_waveform_test = F.resample(x_down.transpose(1, 2), sample_rate, resample_rate,
                                                             lowpass_filter_width=6)

                        x_down = resampled_waveform_test.transpose(1, 2)
                        downsample_lst.append(x_down)
                    layer_input_0 = torch.stack(downsample_lst).squeeze(1)

                    # Apply mask on the input to the second layer
                    if self.with_mask is True:
                        w_in_layer1 = self._reservoirs[0].w_in
                        mask = self.mask(w_in_layer1.t())
                        mask = torch.tensor(mask).cuda()
                        # Expand the mask tensor along the batch and time_step dimensions
                        mask = mask.expand_as(layer_input_0)

                        # Get the indices of the non-zero elements in the mask tensor
                        mask_indices = torch.nonzero(mask)

                        # Index the input tensor using the mask indices to extract the non-zero elements
                        masked_tensor = layer_input_0[mask_indices[:, 0], mask_indices[:, 1], mask_indices[:, 2]]

                        # Reshape the masked tensor to the original shape of the input tensor
                        result_tensor = torch.zeros_like(layer_input_0).cuda()
                        result_tensor[mask_indices[:, 0], mask_indices[:, 1], mask_indices[:, 2]] = masked_tensor
                        layer_input = masked_tensor.view([layer_input_0.size(0), layer_input_0.size(1), -1])
                    else:
                        layer_input = layer_input_0  # layer_input_size [batch_size, time_step, hidden_size]

                    if torch.cuda.is_available():
                        self._reservoirs[1].w = self._reservoirs[1].w.cuda()
                        self._reservoirs[1].w_in = self._reservoirs[1].w_in.cuda()
                        self._reservoirs[1].w_bias = self._reservoirs[1].w_bias.cuda()
                        self._reservoirs[1].hidden = self._reservoirs[1].hidden.cuda()


                    layer_hidden_states_1 = self._reservoirs[layer_i](layer_input, reset_state=reset_state)

                    # # upsample before predicting
                    # x = layer_hidden_states_1
                    # upsample_lst = []
                    # for i in range(len(x)):
                    #     x_up = x[i].unsqueeze(0)
                    #     resample_rate = x_up.transpose(1, 2).size(-1) * 40
                    #     sample_rate = x_up.transpose(1, 2).size(-1)
                    #
                    #     resampled_waveform_test = F.resample(x_up.transpose(1, 2), sample_rate, resample_rate,
                    #                                          lowpass_filter_width=6)
                    #
                    #     x_up = resampled_waveform_test.transpose(1, 2)
                    #     upsample_lst.append(x_up)
                    # layer_hidden_states_1 = torch.stack(upsample_lst).squeeze(1)


                    hidden_states_1 = layer_hidden_states_1
                    layer_input_1 = layer_hidden_states_1  # [batch_size, time_step, hidden_size]
            else:
                if self.train_weight == True:
                    # Apply mask on the input to the third layer
                    if self.with_mask is True:
                        w_in_layer1 = self._reservoirs[0].w_in
                        mask = self.mask(w_in_layer1.t())
                        mask = torch.tensor(mask).cuda()
                        index = torch.nonzero(mask, as_tuple=False)
                        w_in_layer = nn.Linear(in_features=self._hidden_dim, out_features=len(index))
                    else:
                        w_in_layer = nn.Linear(in_features=self._hidden_dim, out_features=self._hidden_dim)

                    if torch.cuda.is_available():
                        w_in_layer = w_in_layer.cuda()


                    optimizer = optim.SGD(w_in_layer.parameters(), lr=self.output_learning_rate, momentum=self.momentum)

                    predict_output = layer_input_0_downsample[:, int(self.shift_time / 40):, :]
                    z = torch.zeros(
                        [layer_input_0_downsample.size(0), int(self.shift_time / 40), layer_input_0_downsample.size(2)])
                    if torch.cuda.is_available():
                        z = z.cuda()
                    predict_output = torch.cat([predict_output, z], dim=1)
                    # criterion = nn.MSELoss()
                    # if torch.cuda.is_available():
                    #     criterion.cuda()
                    # for i in range(len(hidden_states_1)):
                    #     out = w_in_layer(hidden_states_1[i])
                    #     if torch.cuda.is_available():
                    #         out = out.cuda()
                    #
                    #     loss = criterion(out, predict_output[i])
                    #     optimizer.zero_grad()
                    #     loss.backward()
                    #     optimizer.step()

                    contrastive_output_lst = []
                    for i in range(int(self.shift_time / 40)):
                        predict_output = layer_input_0_downsample[:, int(self.shift_time / 40 - i):, :]
                        z = torch.zeros([layer_input_0_downsample.size(0), int(self.shift_time / 40 - i),
                                         layer_input_0_downsample.size(2)])
                        if torch.cuda.is_available():
                            z = z.cuda()
                        predict_output = torch.cat([predict_output, z], dim=1)
                        contrastive_output_lst.append(predict_output)

                    criterion = nn.BCELoss()
                    out = w_in_layer(hidden_states_1)  # [batch_size, time_step, hidden_size]
                    for i in range(len(out)):
                        contrastive_output_ = []
                        for step in range(int(self.shift_time / 40)):
                            contrastive_output_.append(contrastive_output_lst[step][i])
                        contrastive_output = torch.stack(contrastive_output_)
                        dot_prob = self.CPC_layer(out[i].expand_as(contrastive_output), contrastive_output)
                        target = torch.zeros([len(dot_prob), 1])
                        target[0, 0] = 1
                        if torch.cuda.is_available():
                            dot_prob = dot_prob.cuda()
                            target = target.cuda()

                        loss = criterion(dot_prob, target)
                        optimizer.zero_grad()
                        loss.backward(retain_graph=True)
                        optimizer.step()


                    # criterion = nn.BCELoss()
                    # out = w_in_layer(hidden_states_1)  # [batch_size, time_step, hidden_size]
                    # for i in range(len(out)):
                    #     for t in range(out.size(1) - int(self.shift_time / 40)):
                    #         dot_prob_lst = []
                    #         for step in range(int(self.shift_time / 40)):
                    #             dot_prob_element = self.CPC_layer(out[i][t], predict_output[i][t + step])
                    #             dot_prob_lst.append(dot_prob_element)
                    #         dot_prob = torch.stack(dot_prob_lst)
                    #         target = torch.zeros([1, int(self.shift_time / 40)])
                    #         target[0, -1] = 1
                    #
                    #         if torch.cuda.is_available():
                    #             dot_prob = dot_prob.cuda()
                    #             target = target.cuda()
                    #
                    #         loss = criterion(dot_prob, target.squeeze(0))
                    #         optimizer.zero_grad()
                    #         loss.backward(retain_graph=True)
                    #         optimizer.step()

                    # extend the mask weight matrix
                    if self.with_mask is True:
                        w_in = torch.zeros([self._hidden_dim, self._hidden_dim])
                        w_bias = torch.zeros([self._hidden_dim])
                        if torch.cuda.is_available():
                            w_in = w_in.cuda()
                            w_bias = w_bias.cuda()
                        for h in range(len(index)):
                            w_in[index[h]] = w_in_layer.weight[h]
                            w_bias[index[h]] = w_in_layer.bias[h]
                    else:
                        w_in = w_in_layer.weight
                        w_bias = w_in_layer.bias

                    if torch.cuda.is_available():
                        self._reservoirs[0].w = self._reservoirs[0].w.cuda()
                        w_in = w_in.cuda()
                        w_bias = w_bias.cuda()


                    layer_input_dim = w_in.size(1)
                    esn_cell_trained = LiESNCell(
                        input_dim=layer_input_dim,
                        output_dim=self._hidden_dim,
                        w=self._reservoirs[0].w,
                        w_in=w_in,
                        w_bias=w_bias,
                        leaky_rate=self._get_hyperparam_value(self.leak_rate_lst[layer_i], layer_i),
                        input_scaling=self._get_hyperparam_value(self._input_scaling, layer_i),
                        nonlin_func=self._get_hyperparam_value(self._nonlin_func, layer_i),
                        dtype=self.dtype
                    )

                    if torch.cuda.is_available():
                        esn_cell_trained = esn_cell_trained.cuda()

                    self._reservoirs[layer_i] = esn_cell_trained

                    # upsample after predicting
                    x = layer_input_1
                    upsample_lst = []
                    for i in range(len(x)):
                        x_up = x[i].unsqueeze(0)
                        resample_rate = x_up.transpose(1, 2).size(-1) * 40
                        sample_rate = x_up.transpose(1, 2).size(-1)

                        resampled_waveform_test = F.resample(x_up.transpose(1, 2), sample_rate, resample_rate,
                                                             lowpass_filter_width=6)

                        x_up = resampled_waveform_test.transpose(1, 2)
                        upsample_lst.append(x_up)
                    layer_input_1 = torch.stack(upsample_lst).squeeze(1)


                    layer_hidden_states_2 = self._reservoirs[layer_i](layer_input_1, reset_state=reset_state)
                    hidden_states = layer_hidden_states_2
                    layer_input = layer_hidden_states_2  # [batch_size, time_step, hidden_size]
                else:
                    # upsample after predicting
                    x = layer_input_1
                    upsample_lst = []
                    for i in range(len(x)):
                        x_up = x[i].unsqueeze(0)
                        resample_rate = x_up.transpose(1, 2).size(-1) * 40
                        sample_rate = x_up.transpose(1, 2).size(-1)

                        resampled_waveform_test = F.resample(x_up.transpose(1, 2), sample_rate, resample_rate,
                                                             lowpass_filter_width=6)

                        x_up = resampled_waveform_test.transpose(1, 2)
                        upsample_lst.append(x_up)
                    layer_input_1 = torch.stack(upsample_lst).squeeze(1)

                    inputs = torch.zeros(len(u), time_length, self._hidden_dim, dtype=self.dtype)
                    if torch.cuda.is_available():
                        inputs = inputs.cuda()


                    layer_hidden_states_2 = self._reservoirs[layer_i](layer_input_1, reset_state=reset_state)
                    hidden_states = layer_hidden_states_2
                    layer_input = layer_hidden_states_2  # [batch_size, time_step, hidden_size]


        # Learning algo
        # if not self.training:
        if eval_state:
            # hidden_states = torch.cat([hidden_states, hidden_states_0], dim=2)
            hidden_states = hidden_states_0[:, :, 40:80]
            return self._output(hidden_states.cuda())
        else:
            optimizer = optim.SGD(self._output.parameters(), lr=self.output_learning_rate, momentum=self.momentum)
            # hidden_states = torch.cat([hidden_states, hidden_states_0], dim=2)
            hidden_states = hidden_states_0[:, :, 40:80]

            criterion = nn.MSELoss()
            for i in range(len(hidden_states)):
                out = self._output(hidden_states[i])
                loss = criterion(out, y[i])
                optimizer.zero_grad()
                # Backward pass
                loss.backward()
                # Optimize
                optimizer.step()

            # criterion = nn.BCELoss()
            # out = self._output(hidden_states)  # [batch_size, time_step, hidden_size]
            # for i in range(len(out)):
            #     for t in range(out.size(1) - int(self.shift_time)):
            #         dot_prob_lst = []
            #         for step in range(int(self.shift_time)):
            #             dot_prob_element = self.CPC_layer(out[i][t], y[i][t + step])
            #             dot_prob_lst.append(dot_prob_element)
            #         dot_prob = torch.stack(dot_prob_lst)
            #         target = torch.zeros([1, int(self.shift_time)])
            #         target[0, -1] = 1
            #
            #         if torch.cuda.is_available():
            #             dot_prob = dot_prob.cuda()
            #             target = target.cuda()
            #
            #         loss = criterion(dot_prob, target.squeeze(0))
            #         optimizer.zero_grad()
            #         loss.backward(retain_graph=True)
            #         optimizer.step()

            # contrastive_output_lst = []
            # for i in range(int(self.shift_time)):
            #     predict_output = layer_input_0_downsample[:, int(self.shift_time - i):, :]
            #     z = torch.zeros([layer_input_0_downsample.size(0), int(self.shift_time - i),
            #                      layer_input_0_downsample.size(2)])
            #     if torch.cuda.is_available():
            #         z = z.cuda()
            #     predict_output = torch.cat([predict_output, z], dim=1)
            #     contrastive_output_lst.append(predict_output)
            #
            # criterion = nn.BCELoss()
            # out = w_in_layer(hidden_states_1)  # [batch_size, time_step, hidden_size]
            # for i in range(len(out)):
            #     contrastive_output_ = []
            #     for step in range(int(self.shift_time)):
            #         contrastive_output_.append(contrastive_output_lst[step][i])
            #     contrastive_output = torch.stack(contrastive_output_)
            #     dot_prob = self.CPC_layer(out[i].expand_as(contrastive_output), contrastive_output)
            #     target = torch.zeros([len(dot_prob), 1])
            #     target[0, 0] = 1
            #     if torch.cuda.is_available():
            #         dot_prob = dot_prob.cuda()
            #         target = target.cuda()
            #
            #     loss = criterion(dot_prob, target)
            #     optimizer.zero_grad()
            #     loss.backward(retain_graph=True)
            #     optimizer.step()

            return self._output(hidden_states)


            # return self._output(hidden_states, y[:, self._washout:])
        # end if
    # end forward

    # Reset layer (not trained)
    def reset(self):
        """
        Reset layer (not trained)
        """
        # Reset output layer
        self._output.reset()

        # Training mode again
        self.train(True)
    # end reset

    # Reset hidden layer
    def reset_hidden(self):
        """
        Reset hidden layer
        :return:
        """
        for layer_i in range(self._n_layers):
            self._reservoirs[layer_i].reset_hidden()
        # end for
    # end reset_hidden

    # Get item (get layer)
    def __getitem__(self, item):
        """
        Get item (get layer)
        :param item: Item index
        :return: ESNCell at item-th layer
        """
        return self._reservoirs[item]
    # end __getitem__

    # Set item (set layer)
    def __setitem__(self, key, value):
        """
        Set item (set layer)
        :param key: Layer index
        :param value: ESNCell object
        """
        self._reservoirs[key] = value
    # end __setitem__

    # Extra-information
    def extra_repr(self):
        """
        Extra-information
        :return: String
        """
        s = super(DeepESN, self).extra_repr()
        s += ', layers=[\n'
        for layer_i in range(self._n_layers):
            s += '\t{_reservoirs[' + str(layer_i) + ']},\n'
        # end for
        s += ']'
        return s.format(**self.__dict__)
    # end extra_repr

    # endregion OVERRIDE

# end DeepESN