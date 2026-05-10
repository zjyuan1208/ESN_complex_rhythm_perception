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
import os
import numbers
import logging
from copy import deepcopy
from scipy.stats import multivariate_normal
from sklearn import linear_model
from sklearn.linear_model._base import _rescale_data
from sklearn.preprocessing import label_binarize
import statsmodels.api as sm
from statsmodels.genmod.families import Poisson, Binomial
from statsmodels.tools import add_constant
from builtins import object
from future import standard_library
from .forward_backward import forward_backward
standard_library.install_aliases()
EPS = np.finfo(float).eps



def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

'''class BaseModel(object):
    """
    A generic supervised model for data with input and output.
    BaseModel does nothing, but lays out the methods expected of any subclass.
    """

    def __init__(self,
                 solver,
                 fit_intercept=True,
                 est_stderr=False,
                 tol=1e-4,
                 max_iter=100,
                 reg_method=None,
                 alpha=0,
                 l1_ratio=0,
                 coef=None,
                 stderr=None):
        """
        Constructor
        Parameters
        ----------
        solver: specific solver for each linear model
        fit_intercept: boolean indicating fit intercept or not
        est_stderr: boolean indicating calculte std.err of coefficients (usually expensive) or not
        tol: tolerence of fitting error
        max_iter: maximum iteraration of fitting
        reg_method: method to regularize the model, one of (None, l1, l2, elstic_net).
                    Need to be compatible with the solver.
        alpha: regularization strength
        l1_ratio: if elastic_net, the l1 alpha ratio
        coef: the coefficients if loading from trained model
        stderr: the std.err of coefficients if loading from trained model
        -------
        """
        self.solver = solver
        self.fit_intercept = fit_intercept
        self.est_stderr = est_stderr
        self.tol = tol
        self.max_iter = max_iter
        self.reg_method = reg_method
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.coef = coef
        self.stderr = stderr

    def fit(self, X, Y, sample_weight=None):
        """
        Fit the weighted model
        Parameters
        ----------
        X : design matrix of shape (n_samples, n_features), 2d
        Y : observed response matrix of shape
            (n_samples, ) or (n_samples, k) based on specific model
        sample_weight: sample weight vector of shape (n_samples, ), or float, or None
        """
        raise NotImplementedError

    def _raise_error_if_model_not_trained(self):
        """
        Raise error if the model is not trained (thus has coef)
        ----------
        """
        if self.coef is None:
            raise ValueError('Model is not trained.')

    def _raise_error_if_sample_weight_sum_zero(self, sample_weight):
        """
        Raise error if the sum of sample_weight is 0
        ----------
        sample_weight: array of (n_samples, )
        """
        if np.sum(sample_weight) < EPS:
            raise ValueError('Sum of sample weight is 0.')

    def _transform_X(self, X):
        """
        Transform the design matrix X
        ----------
        X : design matrix of shape (n_samples, n_features), 2d
        Returns
        -------
        X : design matrix of shape (n_samples, n_features + 1) if fit intercept
        """
        if self.fit_intercept:
            X = add_constant(X, has_constant='add')
        return X

    def _transform_sample_weight(self, X, sample_weight=None):
        """
        Transform the sample weight from anyform to array
        ----------
        X : design matrix of shape (n_samples, n_features), 2d
        sample_weight: sample weight vector of shape (n_samples, ), or float, or None
        Returns
        -------
        sample_weight: array of (n_samples, )
        """
        if sample_weight is None:
            sample_weight = np.ones(X.shape[0])
        elif isinstance(sample_weight, numbers.Number):
            sample_weight = np.ones(X.shape[0]) * sample_weight
        assert X.shape[0] == sample_weight.shape[0]
        return sample_weight

    def _transform_X_sample_weight(self, X, sample_weight=None):
        """
        Transform the design matrix X and sample_weight to the form they can be used to fit
        ----------
        X : design matrix of shape (n_samples, n_features), 2d
        sample_weight: sample weight vector of shape (n_samples, ), or float, or None
        Returns
        -------
        X : design matrix of shape (n_samples, n_features + 1) if fit intercept
        sample_weight: array of (n_samples, )
        """
        X = self._transform_X(X)
        sample_weight = self._transform_sample_weight(X, sample_weight=sample_weight)
        return X, sample_weight

    def predict(self, X):
        """
        Predict the Y value based on the model
        ----------
        X : design matrix of shape (n_samples, n_features), 2d
        Returns
        -------
        predicted value: of shape (n_samples, ) or (n_samples, k) based on specific model
        """
        raise NotImplementedError

    def loglike_per_sample(self, X, Y):
        """
        Given a set of X and Y, calculate the log probability of
        observing each of Y_i value given each X_i value
        Parameters
        ----------
        X : design matrix of shape (n_samples, n_features), 2d
        Y : observed response matrix of shape
            (n_samples, ) or (n_samples, k) based on specific model
        Returns
        -------
        log_p: array of shape (n_samples, )
        """
        raise NotImplementedError

    def loglike(self, X, Y, sample_weight=None):
        """
        Given a set of X and Y, calculate the log probability of
        observing Y, considering the sample weight.
        Parameters
        ----------
        X : design matrix of shape (n_samples, n_features), 2d
        Y : observed response matrix of shape
            (n_samples, ) or (n_samples, k) based on specific model
        Returns
        -------
        log_likelihood: float
        """
        self._raise_error_if_model_not_trained()
        sample_weight = self._transform_sample_weight(X, sample_weight=sample_weight)
        return np.sum(sample_weight * self.loglike_per_sample(X, Y))

    def to_json(self, path):
        """
        Generate json object of the model
        Parameters
        ----------
        path : the path to save the model
        Returns
        -------
        json_dict: a dictionary containing the attributes of the model
        """
        json_dict = {
            'data_type': self.__class__.__name__,
            'properties': {
                'solver': self.solver,
                'fit_intercept': self.fit_intercept,
                'est_stderr': self.est_stderr,
                'tol': self.tol,
                'max_iter': self.max_iter,
                'reg_method': self.reg_method,
                'alpha': self.alpha,
                'l1_ratio': self.l1_ratio,
                'coef': {
                    'data_type': 'numpy.ndarray',
                    'path': os.path.join(path, 'coef.npy')
                },
                'stderr': {
                    'data_type': 'numpy.ndarray',
                    'path': os.path.join(path, 'stderr.npy')
                }
            }
        }
        if not os.path.exists(os.path.dirname(json_dict['properties']['coef']['path'])):
            os.makedirs(os.path.dirname(json_dict['properties']['coef']['path']))
        np.save(json_dict['properties']['coef']['path'], self.coef)
        if not os.path.exists(os.path.dirname(json_dict['properties']['stderr']['path'])):
            os.makedirs(os.path.dirname(json_dict['properties']['stderr']['path']))
        np.save(json_dict['properties']['stderr']['path'], self.stderr)
        return json_dict

    @classmethod
    def _from_json(cls, json_dict, solver, fit_intercept, est_stderr,
                   tol, max_iter, reg_method, alpha, l1_ratio, coef, stderr):
        """
        Helper function to construct the linear model used by from_json.
        This function is designed to be override by subclasses.
        Parameters
        ----------
        json_dict : the dictionary that specifies the model
        solver: specific solver for each linear model
        fit_intercept: boolean indicating fit intercept or not
        est_stderr: boolean indicating calculte std.err of coefficients (usually expensive) or not
        tol: tolerence of fitting error
        max_iter: maximum iteraration of fitting
        reg_method: method to regularize the model, one of (None, l1, l2, elstic_net).
        alpha: regularization strength
        l1_ratio: if elastic_net, the l1 alpha ratio
        coef: the coefficients
        stderr: the std.err of coefficients
        Returns
        -------
        linear model object: a linear model object specified by the json_dict and other arguments
        """
        return cls(
            solver=solver, fit_intercept=fit_intercept, est_stderr=est_stderr,
            tol=tol, max_iter=max_iter,
            reg_method=reg_method, alpha=alpha, l1_ratio=l1_ratio,
            coef=coef, stderr=stderr)

    @classmethod
    def from_json(cls, json_dict):
        """
        Construct a linear model from a saved dictionary.
        This function is NOT designed to be override by subclasses.
        Parameters
        ----------
        json_dict: a json dictionary containing the attributes of the linear model.
        Returns
        -------
        linear model: a linear model object specified by the json_dict
        """
        return cls._from_json(
            json_dict,
            solver=json_dict['properties']['solver'],
            fit_intercept=json_dict['properties']['fit_intercept'],
            est_stderr=json_dict['properties']['est_stderr'],
            tol=json_dict['properties']['tol'],
            max_iter=json_dict['properties']['max_iter'],
            reg_method=json_dict['properties']['reg_method'],
            alpha=json_dict['properties']['alpha'],
            l1_ratio=json_dict['properties']['l1_ratio'],
            coef=np.load(json_dict['properties']['coef']['path'], allow_pickle=True),
            stderr=np.load(json_dict['properties']['stderr']['path'], allow_pickle=True))

class BaseMNL(BaseModel):
    """
    A Base Multinomial Logistic regression model.
    BaseMNL does nothing, to be extended by
    (1) MNL with discrete output (DiscreteMNL) and.
    (2) MNL with probability output (CrossEntropyMNL).
    """

    def __init__(self, solver='lbfgs', fit_intercept=True, est_stderr=False,
                 reg_method='l2', alpha=0, l1_ratio=0,
                 tol=1e-4, max_iter=100,
                 coef=None, stderr=None,
                 classes=None, n_classes=None):
        """
        Constructor
        Parameters
        ----------
        solver: specific solver for each linear model, default 'lbfgs',
                possible solvers are {'newton-cg', 'lbfgs', 'liblinear', 'sag'}.
                Need to be consistent with the regularization method.
        fit_intercept: boolean indicating fit intercept or not
        est_stderr: boolean indicating calculte std.err of coefficients (usually expensive) or not
        tol: tolerence of fitting error
        max_iter: maximum iteraration of fitting
        reg_method: method to regularize the model, one of (l1, l2).
                    Need to be compatible with the solver.
        alpha: regularization strength
        l1_ratio: the l1 alpha ratio
        coef: the coefficients if loading from trained model
        stderr: the std.err of coefficients if loading from trained model

        classes: an array of class labels
        n_classes: the number of classes to be classified
        -------
        """
        super(BaseMNL, self).__init__(
            solver=solver, fit_intercept=fit_intercept, est_stderr=est_stderr,
            tol=tol, max_iter=max_iter,
            reg_method=reg_method, alpha=alpha, l1_ratio=l1_ratio,
            coef=coef, stderr=stderr)

        self.classes = classes
        self.n_classes = n_classes
        if self.coef is not None:
            if self.n_classes >= 2:
                self._pick_model()
                self._model.coef_ = coef
                self._model.classes_ = classes
                self._model.intercept_ = 0

    def _pick_model(self):
        """
        Helper function to select a proper sklearn logistic regression model
        based on the regulariztaion specified by the user.
        """
        C = np.float64(1) / self.alpha
        if self.n_classes == 2:
            # perform logistic regression
            self._model = linear_model.LogisticRegression(
                fit_intercept=False, penalty=self.reg_method, C=C,
                solver=self.solver, tol=self.tol, max_iter=self.max_iter)

        else:
            # perform multinomial logistic regression
            self._model = linear_model.LogisticRegression(
                fit_intercept=False, penalty=self.reg_method, C=C,
                solver=self.solver, tol=self.tol, max_iter=self.max_iter,
                multi_class='multinomial')

    def fit(self, X, Y, sample_weight=None):
        """
        Fit the weighted model
        Parameters
        ----------
        X : design matrix of shape (n_samples, n_features), 2d
        Y : response matrix of shape (n_samples, ) for DiscreteMNL and
            (n_samples, n_classes) for CrossEntropyMNL
        sample_weight: sample weight vector of shape (n_samples, ), or float, or None
        """
        def _estimate_stderr():
            """
            Estimate standard deviation of the coefficients.
            Returns
            -------
            None for now, since I am not sure if we can estimate the stderr
            under the case there is sample_weight since there is no likelihood,
            thus no hessian of the log likelihood.
            Notes
            -------
            http://mplab.ucsd.edu/tutorials/MultivariateLogisticRegression.pdf
            https://github.com/cran/mlogit/blob/master/R/mlogit.methods.R
            https://arxiv.org/pdf/1404.3177.pdf
            https://stats.stackexchange.com/questions/283780/calculate-standard-
            error-of-weighted-logistic-regression-coefficients

            Two codes to calculate hessian:
            1. with sample weights:
            https://github.com/scikit-learn/scikit-learn/
            blob/ab93d657eb4268ac20c4db01c48065b5a1bfe80d/sklearn/linear_model/logistic.py
            2. without sample weights
            http://www.statsmodels.org/dev/_modules/statsmodels/
            discrete/discrete_model.html#MNLogit
            """
            return None

        X, sample_weight = self._transform_X_sample_weight(X, sample_weight=sample_weight)
        self._raise_error_if_sample_weight_sum_zero(sample_weight)
        X, Y, sample_weight = self._label_encoder(
            X, Y, sample_weight)
        assert Y.ndim == 1
        classes = np.unique(Y)
        self.n_classes = len(classes)

        if self.n_classes == 1:
            # no need to perform any model
            # self.coef is a all zeros array of shape (n_features,1)
            self.coef = np.zeros((X.shape[1], 1))
            self.classes = classes
        else:
            self._pick_model()
            self._model.fit(X, Y, sample_weight=sample_weight)
            # self.coef shape is wierd in sklearn, I will stick with it
            self.coef = self._model.coef_
            self.classes = self._model.classes_
            if self.est_stderr:
                self.stderr = _estimate_stderr()

    @staticmethod
    def _label_encoder(X, Y, sample_weight):
        """
        Convert input to proper format to be used by sklearn logistic regression.
        Mainly transforms Y to a 1d vector containing the class label for each sample.
        This function is designed to be override by subclasses.
        Parameters
        ----------
        X : design matrix of shape (n_samples, n_features), 2d
        Y : response matrix of shape (n_samples, ) for DiscreteMNL and
            (n_samples, n_classes) for CrossEntropyMNL
        sample_weight: sample weight vector of shape (n_samples, )
        Returns
        -------
        X_transformed : design matrix of shape (n, n_features), 2d
        Y_transformed : response matrix of shape (n, )
        sample_weight_transformed: sample weight vector of shape (n, )
        where n:
        is n_samples in the discrete case and
        is n_samples * n_classes in the cross entropy case
        """
        raise NotImplementedError

    def _label_decoder(self, Y):
        """
        Convert the response vector to probability matrix.
        This function is designed to be override by subclasses.
        Parameters
        ----------
        Y : response matrix of shape (n_samples, ) for DiscreteMNL and
            (n_samples, n_classes) for CrossEntropyMNL
        Returns
        -------
        Y_transformed : of shape (n_samples, n_classes).
        """
        raise NotImplementedError

    def predict_log_proba(self, X):
        """
        Predict the log probability of each class
        ----------
        X : design matrix of shape (n_samples, n_features), 2d
        Returns
        -------
        log probability matrix : of shape (n_samples, n_classes), 2d
        """
        self._raise_error_if_model_not_trained()
        X = self._transform_X(X)
        if self.n_classes == 1:
            return np.zeros((X.shape[0], 1))

        return self._model.predict_log_proba(X)

    def predict(self, X):
        """
        Predict the most likely class label for each sample
        ----------
        X : design matrix of shape (n_samples, n_features), 2d
        Returns
        -------
        labels : of shape (n_samples, ), 1d
        """
        self._raise_error_if_model_not_trained()
        X = self._transform_X(X)
        if self.n_classes == 1:
            return self.classes[np.zeros(X.shape[0], dtype=np.int)]
        return self._model.predict(X)

    def loglike_per_sample(self, X, Y):
        """
        Given a set of X and Y, calculate the log probability of
        observing each of Y value given each X value
        Parameters
        ----------
        X : design matrix of shape (n_samples, n_features), 2d
        Y : response matrix of shape (n_samples, ) for DiscreteMNL and
            (n_samples, n_classes) for CrossEntropyMNL
        Returns
        -------
        log_p: array of shape (n_samples, )
        """
        self._raise_error_if_model_not_trained()
        assert X.shape[0] == Y.shape[0]
        Y = self._label_decoder(Y)
        assert X.shape[0] == Y.shape[0]
        assert Y.shape[1] == self.n_classes
        log_p = np.sum(self.predict_log_proba(X) * Y, axis=1)
        log_p[np.sum(Y, axis=1) < EPS] = -np.Infinity
        return log_p

    @classmethod
    def _from_json_MNL(cls, json_dict, solver, fit_intercept, est_stderr,
                       tol, max_iter, reg_method, alpha, l1_ratio, coef, stderr):
        """
        Helper function within the BaseMNL class to construct the specific MNL used by _from_json.
        This function is designed to be override by subsubclasses.
        Parameters
        ----------
        json_dict : the dictionary that specifies the model
        solver: specific solver for each MNL
        fit_intercept: boolean indicating fit intercept or not
        est_stderr: boolean indicating calculte std.err of coefficients (usually expensive) or not
        tol: tolerence of fitting error
        max_iter: maximum iteraration of fitting
        reg_method: method to regularize the model, one of (l1, l2).
                    Need to be compatible with the solver.
        alpha: regularization strength
        l1_ratio: the l1 alpha ratio
        coef: the coefficients
        stderr: the std.err of coefficients
        Returns
        -------
        Discrete/CrossEntropyMNL object: a MNL object specified by the json_dict and other arguments
        """
        return cls(
            solver=solver, fit_intercept=fit_intercept, est_stderr=est_stderr,
            reg_method=reg_method, alpha=alpha, l1_ratio=l1_ratio,
            coef=coef, stderr=stderr, tol=tol, max_iter=max_iter)

    @classmethod
    def _from_json(cls, json_dict, solver, fit_intercept, est_stderr,
                   tol, max_iter, reg_method, alpha, l1_ratio, coef, stderr):
        """
        Helper function to construct the linear model used by from_json.
        This function overrides the parent class.
        Parameters
        ----------
        json_dict : the dictionary that specifies the model
        solver: specific solver for each MNL
        fit_intercept: boolean indicating fit intercept or not
        est_stderr: boolean indicating calculte std.err of coefficients (usually expensive) or not
        tol: tolerence of fitting error
        max_iter: maximum iteraration of fitting
        reg_method: method to regularize the model, one of (l1, l2).
                    Need to be compatible with the solver.
        alpha: regularization strength
        l1_ratio: the l1 alpha ratio
        coef: the coefficients
        stderr: the std.err of coefficients
        Returns
        -------
        Discrete/CrossEntropyMNL object: a MNL object specified by the json_dict and other arguments
        """
        return cls._from_json_MNL(
            json_dict,
            solver=solver, fit_intercept=fit_intercept, est_stderr=est_stderr,
            reg_method=reg_method, alpha=alpha, l1_ratio=l1_ratio,
            coef=coef, stderr=stderr, tol=tol, max_iter=max_iter)

class CrossEntropyMNL(BaseMNL):
    """
    A MNL for the case where responses are probabilities sum to one.
    """

    def __init__(self, solver='lbfgs', fit_intercept=True, est_stderr=False,
                 reg_method='l2', alpha=0, l1_ratio=0,
                 tol=1e-4, max_iter=100,
                 coef=None, stderr=None,
                 n_classes=None):
        """
        Constructor
        Parameters
        ----------
        solver: specific solver for each linear model, default 'lbfgs',
                possible solvers are {'newton-cg', 'lbfgs', 'liblinear', 'sag'}.
                Need to be consistent with the regularization method.
        fit_intercept: boolean indicating fit intercept or not
        est_stderr: boolean indicating calculte std.err of coefficients (usually expensive) or not
        tol: tolerence of fitting error
        max_iter: maximum iteraration of fitting
        reg_method: method to regularize the model, one of (l1, l2).
                    Need to be compatible with the solver.
        alpha: regularization strength
        l1_ratio: the l1 alpha ratio
        coef: the coefficients if loading from trained model
        stderr: the std.err of coefficients if loading from trained model

        n_classes: number of classes to be classified
        -------
        """
        classes = None if n_classes is None else np.arange(n_classes)
        super(CrossEntropyMNL, self).__init__(
            solver=solver, fit_intercept=fit_intercept, est_stderr=est_stderr,
            reg_method=reg_method, alpha=alpha, l1_ratio=l1_ratio,
            tol=tol, max_iter=max_iter,
            coef=coef, stderr=stderr,
            classes=classes, n_classes=n_classes)

    @staticmethod
    def _label_encoder(X, Y, sample_weight):
        """
        Convert input to proper format to be used by sklearn logistic regression.
        Mainly transforms Y to a 1d vector containing the class label for each sample.
        This function overrides parent class.
        Parameters
        ----------
        X : design matrix of shape (n_samples, n_features), 2d
        Y : response matrix of shape (n_samples, n_classes)
        sample_weight: sample weight vector of shape (n_samples, )
        Returns
        -------
        X_repeated : design matrix of shape (n_samples * n_classes, n_features), 2d
        Y_repeated : response matrix of shape (n_samples * n_classes, )
        sample_weight_repeated: sample weight vector of shape (n_samples * n_classes, )
        Notes
        ----------
        idea from https://stats.stackexchange.com/questions/90622/
        regression-model-where-output-is-a-probability
        """
        n_samples, n_classes = X.shape[0], Y.shape[1]
        X_repeated = np.repeat(X, n_classes, axis=0)
        Y_repeated = np.tile(np.arange(n_classes), n_samples)
        sample_weight_repeated = Y.reshape(-1, ) * np.repeat(sample_weight, n_classes)
        return X_repeated, Y_repeated, sample_weight_repeated

    def _label_decoder(self, Y):
        """
        Convert the response vector to probability matrix.
        In CrossEntropyMNL, this function basically does nothing.
        This function overrides parent classes.
        Parameters
        ----------
        Y : response matrix of shape (n_samples, n_classes)
        Returns
        -------
        Y_transformed : of shape (n_samples, n_classes).
        """
        assert Y.ndim == 2
        assert Y.shape[1] == self.n_classes
        return Y

    def to_json(self, path):
        """
        Generate json object of the model
        Parameters
        ----------
        path : the path to save the model
        Returns
        -------
        json_dict: a dictionary containing the attributes of the CrossEntropyMNL
        """
        json_dict = super(CrossEntropyMNL, self).to_json(path=path)
        json_dict['properties'].update(
            {
                'n_classes': self.n_classes
            })
        return json_dict

    @classmethod
    def _from_json_MNL(cls, json_dict, solver, fit_intercept, est_stderr,
                       reg_method, alpha, l1_ratio, coef, stderr,
                       tol, max_iter):
        """
        Helper function within the construct the CrossEntropyMNL used by _from_json.
        This function overrides parent class.
        Parameters
        ----------
        json_dict : the dictionary that specifies the model
        solver: specific solver for each linear model
        fit_intercept: boolean indicating fit intercept or not
        est_stderr: boolean indicating calculte std.err of coefficients (usually expensive) or not
        tol: tolerence of fitting error
        max_iter: maximum iteraration of fitting
        reg_method: method to regularize the model, one of (l1, l2).
                    Need to be compatible with the solver.
        alpha: regularization strength
        l1_ratio: the l1 alpha ratio
        coef: the coefficients
        stderr: the std.err of coefficients
        Returns
        -------
        CrossEntropyMNL object:
            a CrossEntropyMNL object specified by the json_dict and other arguments
        """
        return cls(
            solver=solver, fit_intercept=fit_intercept, est_stderr=est_stderr,
            reg_method=reg_method, alpha=alpha, l1_ratio=l1_ratio,
            coef=coef, stderr=stderr,
            tol=tol, max_iter=max_iter,
            n_classes=json_dict['properties']['n_classes'])

class LinearModelLoader(object):
    """
    The map from data_type of a linear model
    ('GLM', 'OLS', 'DiscreteMNL', 'CrossEntropyMNL')
    to the correct class.
    """
    # GLM = GLM
    # OLS = OLS
    # DiscreteMNL = DiscreteMNL
    CrossEntropyMNL = CrossEntropyMNL

class BaseIOHMM(object):
    """
    Base class for IOHMM models. Should not be directly called.
    Intended for subclassing.
    """

    def __init__(self, num_states=4):
        """
        Constructor
        Parameters
        ----------
        num_states: the number of hidden states
        """
        self.num_states = num_states
        self.trained = False

    def set_models(self, model_emissions,
                   model_initial=CrossEntropyMNL(),
                   model_transition=CrossEntropyMNL(), trained=False):
        """
        Set the initial probability model, transition probability models,
        and emission models.
        (1) model_initial: a linear model
        (2) model_transitions: a list of linear models, one for each hidden state.
        (3) model_emissions: a list of list of linear models,
                             the outer list is for each hidden state,
                             the inner list is for each emission model.
        Parameters
        ----------
        trained: a boolean indicating whether the models are already trained.
                 If the models are already trained, set the models directly,
                 otherwise initialize from empty linear models.
        if trained models, then the parameters are:
            model_initial: a linear model
            model_transitions: a list of linear models, one for each hidden state.
            model_emissions: a list of list of linear models,
                             the outer list is for each hidden state,
                             the inner list is for each emission model.
        otherwise:
            model_initial: the initial probability model (simply indicates its type)
            model_transition: the transition probability model (simply indicates its type)
            model_emissions: list of linear models, one for each emission.

        Notes
        -------
        Initial model and transition model must be CrossEntropyMNL models
        """
        if trained:
            self.model_initial = model_initial
            self.model_transition = model_transition
            self.model_emissions = model_emissions
            self.trained = True
        else:
            self.model_initial = model_initial
            self.model_transition = [deepcopy(model_initial) for _ in range(self.num_states)]
            self.model_emissions = [deepcopy(model_emissions) for _ in range(self.num_states)]

    def set_inputs(self, covariates_initial, covariates_transition, covariates_emissions):
        """
        Set input covariates for initial, transition and emission models
        Parameters
        ----------
        covariates_initial: list of strings,
                            indicates the field names in the dataframe
                            to use as the independent variables.
        covariates_transition: list of strings,
                               indicates the field names in the dataframe
                               to use as the independent variables.
        covariates_emissions: list of list of strings, each outer list is for one emission model
                              and each inner list of strings
                              indicates the field names in the dataframe
                              to use as the independent variables.
        """
        self.covariates_initial = covariates_initial
        self.covariates_transition = covariates_transition
        self.covariates_emissions = covariates_emissions

    def set_outputs(self, responses_emissions):
        """
        Set output covariates for emission models
        Parameters
        ----------
        responses_emissions: list of list of strings, each outer list is for one emission
                             and each inner list of strings
                             indicates the field names in the dataframe
                             to use as the dependent variables.
        Notes
        ----------
        Emission model such as Multivariate OLS, CrossEntropyMNL
        will have multiple strings (columns) in the inner list.
        """
        self.responses_emissions = responses_emissions
        self.num_emissions = len(responses_emissions)

    def set_data(self, dfs):
        """
        Set data for the model
        Parameters
        ----------
        dfs: a list of dataframes, each df represents a sequence.
        Notes
        ----------
        The column names of each df must contains the covariates and response fields
        specified above.
        """
        raise NotImplementedError

    def _initialize(self, with_randomness=True):
        """
        Initialize
        (1) log_gammas: list of arrays, the state posterior probability for each sequence
        (2) log_epsilons: list of arrays, the state posterior 'transition' probability
            (joint probability of two consecutive points) for each sequence
        based on the ground truth labels supplied.
        (3) log likelihood as negative inifinity
        (4) inp_initials: list of arrays of shape (1, len(covariates_initial)),
                          the independent variables for the initial activity of each sequence.
        (5) inp_initials_all_sequences: array of shape(len(sequences), len(covariates_initial)),
                                        the concatenation of inp_initials.
        (6) inp_transitions: list of arrays of shape (df.shape[0]-1, len(covariates_transition)),
                             the independent variables for the transition activity of each sequence.
                             (Note that the -1 is for the first activity,
                             there is no transition, it is used for initial independent variable.)
        (7) inp_transitions_all_sequences: array of shape
                                           (sum(df.shape[0]-1 for df in dfs),
                                           len(covariates_transition)),
                                           the concatenation of inp_transitions.
        (8) inp_emissions: list of list of arrays of shape
                           (df.shape[0], len(covariates_emission[i])).
                           The outer list is for each df (sequence).
                           The inner list is for each emission model.
        (9) inp_emissions_all_sequences: list of array of shape
                                         (sum(df.shape[0] for df in dfs),
                                         len(covariates_emission[i])).
                                         The list is for each emission model.
                                         This is the concatenation of all sequences
                                         for each emission model.
        (10) out_emissions: list of list of arrays of shape
                            (df.shape[0], len(response_emission[i])).
                            The outer list is for each df (sequence).
                            The inner list is for each emission model.
        (11) out_emissions_all_sequences: list of array of shape
                                          (sum(df.shape[0] for df in dfs),
                                          len(response_emission[i])).
                                          The list is for each emission model.
                                          This is the concatenation of all sequences
                                          for each emission model.


        Parameters
        ----------
        with_randomness: After initializing log_gammas and log_epsilons,
                         there might be some states that no sample is associated with it.
                         In this case, should we add some random posterior probability to it,
                         so as to start the EM iterations?

                         For UnsupervisedIOHMM and SemiSupervisedIOHMM this is set to True,
                         since we want to use EM iterations to figure out the true posterior.

                         For SupervisedIOHMM, this is set to False,
                         since we only want to use labeled data for training.
        """
        def _initialize_log_gamma(df, log_state):
            """
            Initialize posterior probability for a dataframe and the log_state provided.
            Parameters
            ----------
            df: The dataframe for a sequence, actually we only need its length.
            log_state: a dictionary (int -> array of shape (num_states, )).
                       The log_state[t] is the ground truth hidden state array of time stamp t.
                       log_state[t][k] is 0 and log_state[t][~k] is -np.Infinity
                       if the hidden state of timestamp t is k.
            Returns:
            ----------
            log_gamma: array of shape (df.shape[0], num_states).
                       The posterior probability of each timestamp.
                       log_gamma[t][k] is 0 and log_gamma[t][k] is -np.Infinity
                       if the hidden state of timestamp t is k.
                       If at time stamp t there is no ground truth,
                       log_gamma[t] will be all -np.Infinity.
            """
            log_gamma = np.log(np.zeros((df.shape[0], self.num_states)))
            for time_stamp in log_state:
                log_gamma[time_stamp, :] = log_state[time_stamp]
            return log_gamma

        def _initialize_log_epsilon(df, log_state):
            """
            Initialize posterior joint probability of two consecutive timestamp
            for a dataframe and the log_state provided.
            Parameters
            ----------
            df: The dataframe for a sequence, actually we only need its length.
            log_state: a dictionary (int -> array of shape (num_states, )).
                       The log_state[i] is the ground truth hidden state array of time stamp i.
                       log_state[i][k] is 0 and log_state[i][~k] is -np.Infinity
                       if the hidden state of timestamp i is k.
            Returns:
            ----------
            log_epsilon: array of shape (df.shape[0] - 1, num_states, num_states).
                         The posterior joint probability of two consecutive points.
                         log_epsilon[t][k][j] is 0 and log_epsilon[t][~k][~j] is -np.Infinity
                         if the hidden state of timestamp t is k and
                         hidden state of timestamp t+1 is j.
                         If at time stamp t or t+1 there is no ground truth,
                         log_epsilon[t] will be all -np.Infinity.

            """
            log_epsilon = np.log(np.zeros((df.shape[0] - 1, self.num_states, self.num_states)))
            for time_stamp in log_state:
                if time_stamp + 1 in log_state:
                    # actually should find the index of 1
                    st = int(np.argmax(log_state[time_stamp]))
                    log_epsilon[time_stamp, st, :] = log_state[time_stamp + 1]
            return log_epsilon

        # initialize log_gammas
        self.log_gammas = [_initialize_log_gamma(df, log_state)
                           for df, log_state in self.dfs_logStates]
        # initialize log_epsilons
        self.log_epsilons = [_initialize_log_epsilon(df, log_state)
                             for df, log_state in self.dfs_logStates]
        if with_randomness:
            for st in range(self.num_states):
                if np.exp(np.hstack([lg[:, st] for lg in self.log_gammas])).sum() < EPS:
                    # there is no any sample associated with this state
                    for lg in self.log_gammas:
                        lg[:, st] = np.random.rand(lg.shape[0])
            for st in range(self.num_states):
                if np.exp(np.vstack([le[:, st, :] for le in self.log_epsilons])).sum() < EPS:
                    # there is no any sample associated with this state
                    for le in self.log_epsilons:
                        le[:, st, :] = np.random.rand(le.shape[0], self.num_states)

        # initialize log_likelihood
        self.log_likelihoods = [-np.Infinity for _ in range(self.num_seqs)]
        self.log_likelihood = -np.Infinity

        # initialize input/output covariates
        self.inp_initials = [np.array(df[self.covariates_initial].iloc[0]).reshape(
            1, -1).astype('float64') for df, log_state in self.dfs_logStates]
        self.inp_initials_all_sequences = np.vstack(self.inp_initials)

        self.inp_transitions = [np.array(df[self.covariates_transition].iloc[1:]).astype(
            'float64') for df, log_state in self.dfs_logStates]
        self.inp_transitions_all_sequences = np.vstack(self.inp_transitions)

        self.inp_emissions = [[np.array(df[cov]).astype('float64') for
                               cov in self.covariates_emissions]
                              for df, log_state in self.dfs_logStates]
        self.inp_emissions_all_sequences = [np.vstack([seq[emis] for
                                                       seq in self.inp_emissions]) for
                                            emis in range(self.num_emissions)]
        self.out_emissions = [[np.array(df[res]) for
                               res in self.responses_emissions]
                              for df, log_state in self.dfs_logStates]

        self.out_emissions_all_sequences = [np.vstack([seq[emis] for
                                                       seq in self.out_emissions]) for
                                            emis in range(self.num_emissions)]

    def E_step(self):
        """
        The Expectation step, Update
        (1) log_gammas: list of arrays, state posterior probability for each sequence
        (2) log_epsilons: list of arrays, state posterior 'transition' probability
            (joint probability of two consecutive points) for each sequence
        (3) log likelihood
        based on the model coefficients from last iteration,
        with respect to the ground truth hidden states if any.
        """
        self.log_gammas = []
        self.log_epsilons = []
        self.log_likelihoods = []
        for seq in range(self.num_seqs):
            n_records = self.dfs_logStates[seq][0].shape[0]
            # initial probability
            log_prob_initial = self.model_initial.predict_log_proba(
                self.inp_initials[seq]).reshape(self.num_states,)
            # transition probability
            log_prob_transition = np.zeros((n_records - 1, self.num_states, self.num_states))
            for st in range(self.num_states):
                log_prob_transition[:, st, :] = self.model_transition[st].predict_log_proba(
                    self.inp_transitions[seq])
            assert log_prob_transition.shape == (n_records - 1, self.num_states, self.num_states)
            # emission probability
            log_Ey = np.zeros((n_records, self.num_states))
            for emis in range(self.num_emissions):
                model_collection = [models[emis] for models in self.model_emissions]
                log_Ey += np.vstack([model.loglike_per_sample(
                    np.array(self.inp_emissions[seq][emis]).astype('float64'),
                    np.array(self.out_emissions[seq][emis])) for model in model_collection]).T
            # forward backward to calculate posterior
            log_gamma, log_epsilon, log_likelihood = forward_backward(
                log_prob_initial, log_prob_transition, log_Ey, self.dfs_logStates[seq][1])
            self.log_gammas.append(log_gamma)
            self.log_epsilons.append(log_epsilon)
            self.log_likelihoods.append(log_likelihood)
        self.log_likelihood = sum(self.log_likelihoods)

    def M_step(self):
        """
        The Maximization step, Update
        (1) model_initial: a linear model
        (2) model_transitions: a list of linear models, one for each hidden state.
        (3) model_emissions: a list of list of linear models,
                             the outer list is for each hidden state,
                             the inner list is for each emission model.
        based on the posteriors, and dependent/independent covariates.
        Notes:
        ----------
        In the emission models, if the sum of sample weight is zero,
        the linear model will raise ValueError.
        """

        # optimize initial model
        X = self.inp_initials_all_sequences
        Y = np.exp(np.vstack([lg[0, :].reshape(1, -1) for lg in self.log_gammas]))
        self.model_initial.fit(X, Y)

        # optimize transition models
        X = self.inp_transitions_all_sequences
        for st in range(self.num_states):
            Y = np.exp(np.vstack([eps[:, st, :] for eps in self.log_epsilons]))
            self.model_transition[st].fit(X, Y)

        # optimize emission models
        for emis in range(self.num_emissions):
            X = self.inp_emissions_all_sequences[emis]
            Y = self.out_emissions_all_sequences[emis]
            for st in range(self.num_states):
                sample_weight = np.exp(np.hstack([lg[:, st] for lg in self.log_gammas]))
                self.model_emissions[st][emis].fit(X, Y, sample_weight=sample_weight)

    def train(self):
        """
        The ieratioin of EM step,
        Notes:
        ----------
        For SupervisedIOHMM, max_EM_iter is 1, thus will only go through one iteration of EM step,
        which means that it will only use the ground truth hidden states to train.
        """
        for it in range(self.max_EM_iter):
            log_likelihood_prev = self.log_likelihood
            self.M_step()
            self.E_step()
            logging.info('log likelihood of iteration {0}: {1:.4f}'.format(it, self.log_likelihood))
            if abs(self.log_likelihood - log_likelihood_prev) < self.EM_tol:
                break
        self.trained = True

    def to_json(self, path):
        """
        Generate json object of the IOHMM model
        Parameters
        ----------
        path : the path to save the model
        Returns
        -------
        json_dict: a dictionary containing the attributes of the model
        """
        json_dict = {
            'data_type': self.__class__.__name__,
            'properties': {
                'num_states': self.num_states,
                'covariates_initial': self.covariates_initial,
                'covariates_transition': self.covariates_transition,
                'covariates_emissions': self.covariates_emissions,
                'responses_emissions': self.responses_emissions,
                'model_initial': self.model_initial.to_json(
                    path=os.path.join(path, 'model_initial')),
                'model_transition': [self.model_transition[st].to_json(
                    path=os.path.join(path, 'model_transition', 'state_{}'.format(st))) for
                    st in range(self.num_states)],
                'model_emissions': [[self.model_emissions[st][emis].to_json(
                    path=os.path.join(
                        path, 'model_emissions', 'state_{}'.format(st), 'emission_{}'.format(emis))
                ) for emis in range(self.num_emissions)] for st in range(self.num_states)]
            }
        }
        return json_dict

    @classmethod
    def _from_setup(
            cls, json_dict, num_states,
            model_initial, model_transition, model_emissions,
            covariates_initial, covariates_transition, covariates_emissions,
            responses_emissions, trained):
        """
        Helper function to construct the IOHMM model used by from_json and from_config.
        Parameters
        ----------
        json_dict : the dictionary that specifies the model
        num_states: number of hidden states
        trained: a boolean indicating whether the models are already trained.
                 If the models are already trained, set the models directly,
                 otherwise initialize from empty linear models.
        if trained models, then the parameters are:
            model_initial: a linear model
            model_transitions: a list of linear models, one for each hidden state.
            model_emissions: a list of list of linear models,
                             the outer list is for each hidden state,
                             the inner list is for each emission model.
        otherwise:
            model_initial: the initial probability model (simply indicates its type)
            model_transition: the transition probability model (simply indicates its type)
            model_emissions: list of linear models, one for each emission.
        covariates_initial: list of strings,
                            each indicates the field name in the dataframe
                            to use as the independent variables.
        covariates_transition: list of strings,
                               each indicates the field name in the dataframe
                               to use as the independent variables.
        covariates_emissions: list of list of strings, each outer list is for one emission model
                              and each inner list of strings
                              indicates the field names in the dataframe
                              to use as the independent variables.
        responses_emissions: list of list of strings, each outer list is for one emission
                             and each inner list of strings
                             indicates the field names in the dataframe
                             to use as the dependent variables.
        Returns
        -------
        IOHMM object: an IOHMM object specified by the json_dict and other arguments
        """
        model = cls(num_states=num_states)
        model.set_models(
            model_initial=model_initial,
            model_transition=model_transition,
            model_emissions=model_emissions,
            trained=trained)
        model.set_inputs(covariates_initial=covariates_initial,
                         covariates_transition=covariates_transition,
                         covariates_emissions=covariates_emissions)
        model.set_outputs(responses_emissions=responses_emissions)
        return model

    @classmethod
    def from_config(cls, json_dict):
        """
        Construct an IOHMM object from a json dictionary which specifies the structure of the model.
        Parameters
        ----------
        json_dict: a json dictionary containing the config/structure of the IOHMM.
        Returns
        -------
        IOHMM: an IOHMM object specified by the json_dict
        """
        return cls._from_setup(
            json_dict,
            num_states=json_dict['properties']['num_states'],
            model_initial=getattr(
                LinearModelLoader, json_dict['properties']['model_initial']['data_type'])(
                    **json_dict['properties']['model_initial']['properties']),
            model_transition=getattr(
                LinearModelLoader, json_dict['properties']['model_transition']['data_type'])(
                    **json_dict['properties']['model_transition']['properties']),
            model_emissions=[getattr(
                LinearModelLoader, model_emission['data_type'])(**model_emission['properties'])
                for model_emission in json_dict['properties']['model_emissions']],
            covariates_initial=json_dict['properties']['covariates_initial'],
            covariates_transition=json_dict['properties']['covariates_transition'],
            covariates_emissions=json_dict['properties']['covariates_emissions'],
            responses_emissions=json_dict['properties']['responses_emissions'],
            trained=False)

    @classmethod
    def from_json(cls, json_dict):
        """
        Construct an IOHMM object from a saved json dictionary.
        Parameters
        ----------
        json_dict: a json dictionary containing the attributes of the IOHMM.
        Returns
        -------
        IOHMM: an IOHMM object specified by the json_dict
        """
        return cls._from_setup(
            json_dict,
            num_states=json_dict['properties']['num_states'],
            model_initial=getattr(
                LinearModelLoader, json_dict['properties']['model_initial']['data_type']).from_json(
                json_dict['properties']['model_initial']),
            model_transition=[getattr(
                LinearModelLoader, model_transition_json['data_type']
            ).from_json(model_transition_json) for
                model_transition_json in json_dict['properties']['model_transition']],
            model_emissions=[[getattr(
                LinearModelLoader, model_emission_json['data_type']
            ).from_json(model_emission_json) for model_emission_json in model_emissions_json] for
                model_emissions_json in json_dict['properties']['model_emissions']],
            covariates_initial=json_dict['properties']['covariates_initial'],
            covariates_transition=json_dict['properties']['covariates_transition'],
            covariates_emissions=json_dict['properties']['covariates_emissions'],
            responses_emissions=json_dict['properties']['responses_emissions'],
            trained=True)

class OLS(BaseModel):
    """
    A wrapper for Univariate and Multivariate Ordinary Least Squares (OLS).
    """

    def __init__(self, solver='svd', fit_intercept=True, est_stderr=False,
                 reg_method=None,  alpha=0, l1_ratio=0, tol=1e-4, max_iter=100,
                 coef=None, stderr=None,  dispersion=None, n_targets=None):
        """
        Constructor
        Parameters
        ----------
        solver: specific solver for OLS, default 'svd', possible solvers are:
                {'auto', 'svd', 'cholesky', 'lsqr', 'sparse_cg', 'sag'}.
        fit_intercept: boolean indicating fit intercept or not
        est_stderr: boolean indicating calculte std.err of coefficients (usually expensive) or not
        tol: tolerence of fitting error
        max_iter: maximum iteraration of fitting
        reg_method: method to regularize the model, one of (None, l1, l2, elstic_net).
                    Need to be compatible with the solver.
        alpha: regularization strength
        l1_ratio: if elastic_net, the l1 alpha ratio
        coef: the coefficients if loading from trained model
        stderr: the std.err of coefficients if loading from trained model

        n_targets: the number of dependent variables
        dispersion: dispersion/scale mareix of the OLS
        -------
        """
        super(OLS, self).__init__(
            solver=solver, fit_intercept=fit_intercept, est_stderr=est_stderr,
            tol=tol, max_iter=max_iter,
            reg_method=reg_method, alpha=alpha, l1_ratio=l1_ratio,
            coef=coef, stderr=stderr)
        self.dispersion = dispersion
        self.n_targets = n_targets
        self._pick_model()
        if self.coef is not None:
            self._model.coef_ = coef
            self._model.intercept_ = 0

    def _pick_model(self):
        """
        Helper function to select a proper sklearn linear regression model
        based on the regulariztaion specified by the user.
        """
        if self.reg_method is None or self.alpha < EPS:
            self._model = linear_model.LinearRegression(
                fit_intercept=False)
        if self.reg_method == 'l1':
            self._model = linear_model.Lasso(
                fit_intercept=False, alpha=self.alpha,
                tol=self.tol, max_iter=self.max_iter)
        if self.reg_method == 'l2':
            self._model = linear_model.Ridge(
                fit_intercept=False, alpha=self.alpha, tol=self.tol,
                max_iter=self.max_iter, solver=self.solver)
        if self.reg_method == 'elastic_net':
            self._model = linear_model.ElasticNet(
                fit_intercept=False, alpha=self.alpha,
                l1_ratio=self.l1_ratio, tol=self.tol,
                max_iter=self.max_iter)

    def fit(self, X, Y, sample_weight=None):
        """
        Fit the weighted model
        Parameters
        ----------
        X : design matrix of shape (n_samples, n_features), 2d
        Y : response matrix of shape (n_samples, n_targets), 2d
        sample_weight: sample weight vector of shape (n_samples, ), or float, or None
        """
        def _estimate_dispersion():
            """
            Estimate dispersion matrix based on the fitted model
            Returns
            -------
            dispersion matrix: array of shape (n_targets, n_targets), 2d
            """
            mu, wendog, _ = _rescale_data(self.predict(X), Y, sample_weight)
            wresid = mu - wendog
            return np.dot(wresid.T, wresid) / np.sum(sample_weight)

        def _estimate_stderr():
            """
            Estimate standard deviation of the coefficients.
            Returns
            -------
            standard deviation of the coefficients: array with the same shape as coef
            Notes
            -------
            It is not the same stderr as Weighted Least Squares (WLS).
            WLS assumes sample weight is inversely proportional to the covariance.
            Useful links:
            http://www.public.iastate.edu/~maitra/stat501/lectures/MultivariateRegression.pdf
            https://stats.stackexchange.com/questions/52704/covariance-of-linear-
            regression-coefficients-in-weighted-least-squares-method
            http://pj.freefaculty.org/guides/stat/Regression/GLS/GLS-1-guide.pdf
            https://stats.stackexchange.com/questions/27033/in-r-given-an-output-from-
            optim-with-a-hessian-matrix-how-to-calculate-paramet
            http://msekce.karlin.mff.cuni.cz/~vorisek/Seminar/0910l/jonas.pdf
            """
            if self.reg_method is None or self.alpha < EPS:
                wexog, wendog, _ = _rescale_data(X_train, Y, sample_weight)
                stderr = np.zeros((self.n_targets, X_train.shape[1]))
                try:
                    XWX_inverse_XW_sqrt = np.linalg.inv(np.dot(wexog.T, wexog)).dot(wexog.T)
                except np.linalg.linalg.LinAlgError:
                    logging.warning('Covariance matrix is singular, cannot estimate stderr.')
                    return None
                sqrt_diag_XWX_inverse_XW_sqrt_W_XWX_inverse_XW_sqrt = np.sqrt(np.diag(
                    XWX_inverse_XW_sqrt.dot(np.diag(sample_weight)).dot(XWX_inverse_XW_sqrt.T)))
                for target in range(self.n_targets):
                    stderr[target, :] = (np.sqrt(self.dispersion[target, target]) *
                                         sqrt_diag_XWX_inverse_XW_sqrt_W_XWX_inverse_XW_sqrt)
                return stderr.reshape(self.coef.shape)
            return None

        X_train, sample_weight = self._transform_X_sample_weight(X, sample_weight=sample_weight)
        self._raise_error_if_sample_weight_sum_zero(sample_weight)
        Y = self._transform_Y(Y)
        self.n_targets = Y.shape[1]
        self._model.fit(X_train, Y, sample_weight)
        self.coef = self._model.coef_
        self.dispersion = _estimate_dispersion()
        if self.est_stderr:
            self.stderr = _estimate_stderr()

    def _transform_Y(self, Y):
        """
        Transform the response Y
        ----------
        Y : response matrix of shape (n_samples, ) or (n_samples, n_targets) depending on family
        Returns
        -------
        Y : response matrix of shape (n_samples, n_targets)
        """
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
        return Y

    def predict(self, X):
        """
        Predict the Y value based on the model
        ----------
        X : design matrix of shape (n_samples, n_features), 2d
        Returns
        -------
        predicted value, of shape (n_samples, n_targets), 2d
        """
        self._raise_error_if_model_not_trained()
        X = self._transform_X(X)
        return self._model.predict(X).reshape(-1, self.n_targets)

    def loglike_per_sample(self, X, Y):
        """
        Given a set of X and Y, calculate the log probability of
        observing each of Y value given each X value
        Parameters
        ----------
        X : design matrix of shape (n_samples, n_features), 2d
        Y : observed response matrix of shape (n_samples, n_targets), 2d
        Returns
        -------
        log_p: array of shape (n_samples, )
        """
        self._raise_error_if_model_not_trained()
        assert X.shape[0] == Y.shape[0]
        mu = self.predict(X)
        # https://stackoverflow.com/questions/13312498/how-to-find-degenerate-
        # rows-columns-in-a-covariance-matrix
        Y = self._transform_Y(Y)
        zero_inds = np.where(np.diag(self.dispersion) < EPS)[0]
        log_p = np.zeros(Y.shape[0])
        log_p[~np.isclose(
            np.linalg.norm(
                Y[:, zero_inds] - mu[:, zero_inds], axis=1), 0)] = - np.Infinity
        non_zero_inds = np.setdiff1d(
            np.arange(Y.shape[1]), zero_inds, assume_unique=True)
        dispersion = self.dispersion[np.ix_(non_zero_inds, non_zero_inds)]
        if dispersion.shape[0] == 0:
            return log_p
        if np.linalg.cond(dispersion) < 1 / EPS:
            # This is a harsh test, if the det is ensured to be > 0
            # all diagonal of dispersion will be > 0
            # for the zero parts:
            rv = multivariate_normal(cov=dispersion)
            log_p += rv.logpdf(Y[:, non_zero_inds] - mu[:, non_zero_inds])
            return log_p
        else:
            raise ValueError(
                """
                    Dispersion matrix is singular, cannot calculate likelike_per_sample.
                    Most like due to perfect correlations among dependent variables.
                    Try another model specification.
                """
            )

    def to_json(self, path):
        """
        Generate json object of the model
        Parameters
        ----------
        path : the path to save the model
        Returns
        -------
        json_dict: a dictionary containing the attributes of the OLS
        """
        json_dict = super(OLS, self).to_json(path=path)
        json_dict['properties'].update(
            {
                'dispersion': {
                    'data_type': 'numpy.ndarray',
                    'path': os.path.join(path, 'dispersion.npy')
                },
                'n_targets': self.n_targets
            })
        if not os.path.exists(os.path.dirname(json_dict['properties']['dispersion']['path'])):
            os.makedirs(os.path.dirname(json_dict['properties']['dispersion']['path']))
        np.save(json_dict['properties']['dispersion']['path'], self.dispersion)
        return json_dict

    @classmethod
    def _from_json(cls, json_dict, solver, fit_intercept, est_stderr,
                   tol, max_iter, reg_method, alpha, l1_ratio, coef, stderr):
        """
        Helper function to construct the OLS used by from_json.
        This function overrides the parent class.
        Parameters
        ----------
        json_dict : the dictionary that specifies the model
        solver: specific solver for OLS
        fit_intercept: boolean indicating fit intercept or not
        est_stderr: boolean indicating calculte std.err of coefficients (usually expensive) or not
        tol: tolerence of fitting error
        max_iter: maximum iteraration of fitting
        reg_method: method to regularize the model, one of (None, l1, l2, elstic_net).
                    Need to be compatible with the solver.
        alpha: regularization strength
        l1_ratio: if elastic_net, the l1 alpha ratio
        coef: the coefficients
        stderr: the std.err of coefficients
        Returns
        -------
        OLS object: an OLS object specified by the json_dict and other arguments
        """
        return cls(solver=solver, fit_intercept=fit_intercept, est_stderr=est_stderr,
                   reg_method=reg_method, alpha=alpha, l1_ratio=l1_ratio,
                   coef=coef, stderr=stderr,
                   tol=tol, max_iter=max_iter,
                   dispersion=np.load(json_dict['properties']['dispersion']['path'],
                                      allow_pickle=True),
                   n_targets=json_dict['properties']['n_targets'])

class SupervisedIOHMM(BaseIOHMM):
    """
    SemiSupervised IOHMM models.
    This model is intended to be used when the user
    simply want to use ground truth hidden states to train the model
    """

    def __init__(self, num_states=2):
        """
        Constructor
        Parameters
        ----------
        num_states: the number of hidden states
        -------
        """
        super(SupervisedIOHMM, self).__init__(num_states=num_states)
        self.max_EM_iter = 1
        self.EM_tol = 0

    def set_data(self, dfs_states):
        """
        Set data for the model
        Constructs:
        ----------
        (1) num_seqs: number of seqences
        (2) dfs_logStates: list of (dataframe, log_state)
        (3) posteriors withOUT randomness and input/output covariates
        Parameters
        ----------
        dfs_states: a list of (dataframes, states), each dataframe represents a sequence.
                    and states if a dictionary of (timestamp -> array of shape (num_states, ))
                    states[t][k] is 1 and states[t][~k] is 0 if the hidden state is k at
                    timestamp t.
        Notes
        ----------
        The column names of each df must contain the covariates and response fields
        specified above.
        """
        self.num_seqs = len(dfs_states)
        self.dfs_logStates = [[x[0], {k: np.log(x[1][k]) for k in x[1]}] for x in dfs_states]
        self._initialize(with_randomness=False)
'''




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

    def change_diagonal(self, matrix):
        diagonal = torch.diag(matrix)
        reciprocal = 1.0 / diagonal
        matrix.diagonal().copy_(reciprocal)
        return matrix

    def generate(self, n=40, eps_c=None):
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

        # self.k = -0.01
        # self.k = self.k - 0.2 * torch.rand([n, n])
        # self.dk = - 0.1 / n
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

        for i in range(n):
            self.M1[i, i] = 1 / self.dt - self.kp / 2
            self.Mprime1[i, i] = 1 / self.dt + self.kp / 2

        for i in range(1, self.n + 1):
            # if dk != 0:
            for ii in range(1, self.n + 1):
                self.Nx1[ii - 1, ii - 1] = 1 / self.dt + (self.k[ii - 1, i - 1] + self.dk * (i - 1)) / 2
                self.Nxprime1[ii - 1, ii - 1] = 1 / self.dt - (self.k[ii - 1, i - 1] + self.dk * (i - 1)) / 2
                self.Ny1[ii - 1, ii - 1] = 1 / self.dt + (self.k[ii - 1, i - 1] + self.dk * (i - 1)) / 2
                self.Nyprime1[ii - 1, ii - 1] = 1 / self.dt - (self.k[ii - 1, i - 1] + self.dk * (i - 1)) / 2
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
                          self. Minv @ self.Ry @ self.Nyinv @ self.Nyprime]),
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

class ReinforceLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(ReinforceLayer, self).__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.fc = nn.Linear(input_dim, output_dim)  # Assuming binary prediction (0 or 1)

    def forward(self, x):
        return torch.softmax(self.fc(self.norm(x)), dim=-1)
        # return torch.softmax(self.fc(x), dim=-1)
        # return self.fc(x)


class EuESN_hmm(nn.Module):
    def __init__(self, input_dim, n_reservoir1, n_reservoir2, n_out, connectivity=0.1, spectral_radius=0.6,
                 leaky_rate1=0.03, leaky_rate2=0.7, downsample_factor=40, prediction_horizon=5, mask_state=True, eval_state=True):
        super(EuESN_hmm, self).__init__()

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

        self.baseline_COEFF = 0.99
        self.EFS = 1e-7

    def change_diagonal(self, matrix):
        diagonal = torch.diag(matrix)
        reciprocal = 1.0 / diagonal
        matrix.diagonal().copy_(reciprocal)
        return matrix

    def update_c(self, eps_c=0):
        self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n, eps_c=eps_c)

    # def update_k(self, eps_k=0):
    #     self.c *= 1 + eps_k
    #     self.A, self.W_res1, self.c, self.k = self.w_weight_generator.generate(n=self.n, eps_c=eps_c)

    def pre_process(self, sequence_tensor, threshold):
        """
        Pre-processes a tensor by setting values above a threshold to 1 and the rest to 0.

        Args:
            sequence_tensor (torch.Tensor): Input tensor of size "time_step, n_feature".
            threshold (float): Threshold value.

        Returns:
            torch.Tensor: Pre-processed tensor.
        """
        pre_processed_tensor = torch.where(sequence_tensor > threshold, torch.tensor(1, dtype=torch.int).cuda(), torch.tensor(0, dtype=torch.int).cuda())
        return pre_processed_tensor

    def get_4_states_labels(self, processed_labels):
        states = torch.zeros(processed_labels.shape[0], dtype=torch.int).cuda()

        # If both channels are 0, the state is 0
        # If the first channel is 1, the other is 0, the state is 1
        # If the second one is 1, the state is 2
        # If both are 1, the state is 3
        states += torch.tensor(processed_labels, dtype=torch.int)[:, 0]
        states += 2 * torch.tensor(processed_labels, dtype=torch.int)[:, 1]

        return states

    def reverse_get_4_states_labels(self, states):
        """
        Converts the 4 defined states back into processed labels.

        Args:
            states (torch.Tensor): States with values 0, 1, 2, or 3 with size "time_step".

        Returns:
            torch.Tensor: Processed labels with size "time_step, n_feature".
        """
        batch_size, time_step = states.shape
        processed_labels = torch.zeros((batch_size, time_step, 2), dtype=torch.int)

        # Decode states back into processed labels
        processed_labels[:, :, 0] = states % 2
        processed_labels[:, :, 1] = (states // 2) % 2

        return processed_labels

    def calculate_precision_recall(self, output, labels):
        # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # output = output.to(device)
        # labels = labels.to(device)

        # Flatten the arrays
        output_flat = output.view(-1)
        labels_flat = labels.view(-1)

        # Calculate true positives, false positives, false negatives
        # tp = ((output_flat == 1) & (labels_flat == 1)).sum().item()
        # fp = ((output_flat == 1) & (labels_flat == 0)).sum().item()
        # fn = ((output_flat == 0) & (labels_flat == 1)).sum().item()
        tp = 0
        fp = 0
        fn = 0
        for i in range(3):
            # if i == 0:
            #     tp += 0.5 * ((output_flat == i) & (labels_flat == i)).sum().item()  # True Positives
            #     fp += 0.5 * ((output_flat == i) & (labels_flat != i)).sum().item()  # False Positives
            #     fn += 0.5 * ((output_flat != i) & (labels_flat == i)).sum().item()  # False Negatives
            # else:
            tp += ((output_flat == i) & (labels_flat == i)).sum().item()  # True Positives
            fp += ((output_flat == i) & (labels_flat != i)).sum().item()  # False Positives
            fn += ((output_flat != i) & (labels_flat == i)).sum().item()  # False Negatives


        # Calculate precision and recall
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)

        return precision, recall

    def compute_reward(self, output, true_labels, tolerance):
        """
        Computes rewards based on predicted probabilities and true labels.

        Args:
            output (torch.Tensor): Model output with dimensions (time_step, 4).
            true_labels (torch.Tensor): True labels with dimensions (time_step,).

        Returns:
            torch.Tensor: Rewards for each time step.
        """
        # predicted_probs = torch.softmax(output, dim=-1)

        # Define rewards for different label combinations
        # If both channels are 0, the state is 0
        # If the first channel is 1, the other is 0, the state is 1
        # If the second one is 1, the state is 2
        softmax_vals = torch.softmax(output.unsqueeze(0).float(), dim=-1)
        predict_beats = torch.argmax(softmax_vals, dim=-1)

        # rewards = 0
        # rewards += torch.where((true_labels == 0) & (predict_beats == 0), 1.0, 0)
        # rewards += torch.where((true_labels == 0) & (predict_beats != 0), -10.0, 0)
        # rewards += torch.where((true_labels == 1) & (predict_beats == 1), 10.0, 0)
        # # rewards += torch.where((true_labels == 1) & (y_out != 1), -10.0, 0)
        # rewards += torch.where((true_labels == 2) & (predict_beats == 2), 10.0, 0)
        # # rewards += torch.where((true_labels == 2) & (y_out != 2), -10.0, 0)
        # rewards += torch.where((true_labels == 3) & (predict_beats == 3), 10.0, 0)
        # # rewards += torch.where((true_labels == 3) & (y_out != 3), -10.0, 0)

        precision, recall = self.calculate_precision_recall(predict_beats, true_labels)
        # f1 = 2 * (precision * recall) / (precision + recall + EPS)
        os = recall / (precision + EPS) - 1
        r1 = torch.sqrt((1 - torch.tensor(recall)) ** 2 + os ** 2)
        r2 = (-os + recall - 1) / (np.sqrt(2))
        rVal = 1 - (torch.abs(torch.tensor(r1)) + torch.abs(torch.tensor(r2))) / 2

        rewards = -torch.maximum(rVal, torch.Tensor([0]).cuda())


        return rewards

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


        if eval_state is False:
            x1 = torch.zeros(batch_size, seq_len, self.n_reservoir1)

            if torch.cuda.is_available():
                x1 = x1.cuda()
                input_data = input_data.cuda()

            self.output = ReinforceLayer(
                input_dim=int(self.n_reservoir1 / 3),
                output_dim=4
            )
            if torch.cuda.is_available():
                self.output = self.output.cuda()
            # criterion = nn.NLLLoss()
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(self.output.parameters(), lr=0.001)

            with tqdm.tqdm(total=batch_size) as pbar:
                # eps_c = 0.5
                # self.A, self.W_res1 = self.update_c(A=self.A, eps_c=eps_c)
                eps_c_lst = []

                for b in range(batch_size):
                    for t in range(seq_len):
                        u = input_data[b * seq_len + t, :].detach()
                        if t == 0:
                            x1[b, t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1 + self.b_res1)
                        else:
                            x1[b, t, :] = (1 - self.leaky_rate1) * x1[b, t - 1, :] + self.leaky_rate1 * torch.tanh(
                                u @ self.Win1 + x1[b, t - 1, :] @ self.W_res1 + self.b_res1)


                            torch.cuda.empty_cache()


                    pbar.update(1)

                for i in range(batch_size):
                    output = self.output(x1[i, :, :int(self.n_reservoir1 / 3)].detach())
                    target_data[i] = self.pre_process(target_data[i], threshold=80)
                    true_beats = self.get_4_states_labels(target_data[i])

                    loss = criterion(torch.log(output), torch.tensor(true_beats, dtype=torch.long))

                    reward = self.compute_reward(output, true_beats, tolerance=4)

                    loss = loss * (torch.sum(reward) + 1E-7) / seq_len

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()


            y_out = self.output(x1[:, :, :int(self.n_reservoir1 / 3)].detach())
            softmax_vals = torch.softmax(y_out.float(), dim=-1)
            max_index = torch.argmax(softmax_vals, dim=-1)
            y_out = self.reverse_get_4_states_labels(max_index) * 70

            return y_out, x1.reshape(batch_size, seq_len, -1)
        else:
            # eval state
            target_data = target_data.reshape(-1, self.input_dim)
            x1 = torch.zeros(batch_size * seq_len, self.n_reservoir1)
            if torch.cuda.is_available():
                x1 = x1.cuda()

            update_steps = 800


            # eps_c = 0
            # self.update_c(eps_c=eps_c)

            # updata_state = False


            for t in range(int(batch_size * seq_len)):

                u = input_data[t, :]

                if t % seq_len == 0:
                    x1[t, :] = self.leaky_rate1 * F.tanh(u @ self.Win1 + self.b_res1)
                else:
                    x1[t, :] = (1 - self.leaky_rate1) * x1[t - 1, :] + self.leaky_rate1 * torch.tanh(u @ self.Win1 +
                                                                                                     x1[t - 1,
                                                                                                     :] @ self.W_res1 +
                                                                                                     self.b_res1)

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

            y_out = self.output(x1[:, :int(self.n_reservoir1 / 3)].detach())
            y_out = y_out.reshape(batch_size, seq_len, -1)
            softmax_vals = torch.softmax(y_out.float(), dim=-1)
            max_index = torch.argmax(softmax_vals, dim=-1)
            y_out = self.reverse_get_4_states_labels(max_index) * 70


            # y_out = x1[:, :int(self.n_reservoir1 / 3)] @ self.W_out.t()
            # # y_out = x1[:, :int(self.n_reservoir1 / 3)] @ self.output.w_out.t().cuda()
            # # y_out = x1 @ self.W_out.t()
            # y_out = y_out.reshape(batch_size, seq_len, self.n_out)

            return y_out, x1.reshape(batch_size, seq_len, -1)
