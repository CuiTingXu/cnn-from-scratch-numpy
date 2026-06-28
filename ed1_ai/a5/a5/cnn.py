import numpy as np
import torch
from layers import Linear, ReLU, Conv, MaxPool, softmax_loss


class ConvNet(object):
    """
    A three-layer convolutional network with the following architecture:

    conv - relu - 2x2 maxpool - linear - relu - linear - softmax 

    The network operates on minibatches of data that have shape (N, C, H, W)
    consisting of N images, each with height H and width W and with C input
    channels.
    Note that this class does not implement gradient descent; instead, it
    will interact with a separate Solver object that is responsible for
    running optimization.
    The learnable parameters of the model are stored in the dictionary
    self.params that maps parameter names to numpy arrays.
    """

    def __init__(self, input_dims=(1, 28, 28), num_filters=32, filter_size=11,
                   hidden_dim=100, num_classes=10, dtype=np.float32):
        """
        Initialize a new network.
        
        Inputs:
        - input_dims: Tuple (C, H, W) giving size of input data
        - num_filters: Number of filters to use in the convolutional layer
        - filter_size: Size of square filters to use in the convolutional layer
        - hidden_dim: Number of units to use in the hidden linear layer
        - num_classes: Number of scores to produce from the final linear layer
        - dtype: numpy data type to use for computation.
        """
        self.params = {}
        self.dtype = dtype
        ######################################################################
        # TODO: Initialize the weights and biases of the network, with the   #
        # arch "conv - relu - maxpool - linear - relu - linear - softmax".   #
        # Weights should be initialized with the Kaiming initialization, and #
        # biases should be initialized to zero. All weights and biases       #
        # should be stored in the dictionary self.params, `W#` and `b#`.     #
        # Hint: the Kaiming initialization samples parameters from           #
        # a Gaussian centered at 0 with std = sqrt(2 / Din),                 #
        # where Din is the input dim of a linear layer, and Din = Cin*KH*KW  #
        # of a convolutional layer with a weight in the shape of             #
        # (Cout, Cin, KH, KW).                                               #
        ######################################################################
        C, H, W = input_dims
        conv_h = H - filter_size + 1
        conv_w = W - filter_size + 1
        pool_h = conv_h // 2
        pool_w = conv_w // 2

        self.params['W1'] = np.random.randn(num_filters, C, filter_size, filter_size) * np.sqrt(2.0 / (C * filter_size * filter_size))
        self.params['b1'] = np.zeros(num_filters)
        self.params['W2'] = np.random.randn(num_filters * pool_h * pool_w, hidden_dim) * np.sqrt(2.0 / (num_filters * pool_h * pool_w))
        self.params['b2'] = np.zeros(hidden_dim)
        self.params['W3'] = np.random.randn(hidden_dim, num_classes) * np.sqrt(2.0 / hidden_dim)
        self.params['b3'] = np.zeros(num_classes)
        ######################################################################
        #                          END OF YOUR CODE                          #
        ######################################################################

        for k, v in self.params.items():
            self.params[k] = v.astype(dtype)
     
 
    def loss(self, x, y=None):
        """
        Compute loss and gradient for a minibatch of data.

        Inputs:
        - x: A numpy array of input data of shape (N, C, H, W)
        - y: A numpy array of labels, of shape (N,).
          y[i] gives the label for x[i].

        Returns:
        If y is None, run a test-time forward pass and return:
        - scores: Array of shape (N, K) giving classification scores, where
          scores[i, k] is the classification score for x[i] and class k.
        If y is not None, then run a training-time forward and backward pass
        and return a tuple of:
        - loss: Scalar value giving the loss
        - grads: Dictionary with the same keys as self.params, mapping param
          names to gradients of the loss with respect to those parameters.
        """
        W1, b1 = self.params['W1'], self.params['b1']
        W2, b2 = self.params['W2'], self.params['b2']
        W3, b3 = self.params['W3'], self.params['b3']

        # pass pool_param to the forward pass for the max-pooling layer
        pool_param = {'pool_height': 2, 'pool_width': 2, 'stride': 2}

        scores = None
        ######################################################################
        # TODO: Implement the forward pass for the three-layer conv network, #
        # computing the class scores of `x` and storing them in `scores`.    #
        # Hint: you may need to flatten the features after the max pooling   #
        # layer before feeding them into the linear layer.                   #
        ######################################################################
        out1, cache1 = FastConv.forward(x, W1, b1)
        out2, cache2 = ReLU.forward(out1)
        out3, cache3 = FastMaxPool.forward(out2, pool_param)
        out4, cache4 = Linear.forward(out3, W2, b2)
        out5, cache5 = ReLU.forward(out4)
        scores, cache6 = Linear.forward(out5, W3, b3)
        ######################################################################
        #                          END OF YOUR CODE                          #
        ######################################################################

        if y is None:
            return scores

        loss, grads = 0, {}
        ######################################################################
        # TODO: Implement the backward pass for the three-layer conv network.#
        # Compute the loss and its gradient with `softmax_loss`, and then    #
        # call backward functions with upstream gradients and caches from    #
        # forward functions. Make sure that grads[k] holds the gradients for #
        # self.params[k].                                                    #
        ######################################################################
        loss, dscores = softmax_loss(scores, y)
        dout5, grads['W3'], grads['b3'] = Linear.backward(dscores, cache6)
        dout4 = ReLU.backward(dout5, cache5)
        dout3, grads['W2'], grads['b2'] = Linear.backward(dout4, cache4)
        dout2 = FastMaxPool.backward(dout3, cache3)
        dout1 = ReLU.backward(dout2, cache2)
        _, grads['W1'], grads['b1'] = FastConv.backward(dout1, cache1)
        ######################################################################
        #                          END OF YOUR CODE                          #
        ######################################################################
        
        return loss, grads


class FastConv(object):

    @staticmethod
    def forward(x, w, b):
        N, C, H, W = x.shape
        F, _, HH, WW = w.shape
        layer = torch.nn.Conv2d(C, F, (HH, WW), stride=1, padding=0)
        layer.weight = torch.nn.Parameter(torch.tensor(w))
        layer.bias = torch.nn.Parameter(torch.tensor(b))
        tx = torch.tensor(x)
        tx.requires_grad = True
        out = layer(tx)
        cache = (x, w, b, tx, out, layer)
        return out.detach().numpy(), cache

    @staticmethod
    def backward(dout, cache):
        try:
            x, _, _, tx, out, layer = cache
            out.backward(torch.tensor(dout))
            dx = tx.grad.numpy()
            dw = layer.weight.grad.numpy()
            db = layer.bias.grad.numpy()
            layer.weight.grad = layer.bias.grad = None
        except RuntimeError:
            dx = np.zeros_like(tx)
            dw = np.zeros_like(layer.weight)
            db = np.zeros_like(layer.bias)
        return dx, dw, db


class FastMaxPool(object):

    @staticmethod
    def forward(x, pool_param):
        N, C, H, W = x.shape
        pool_height = pool_param['pool_height']
        pool_width = pool_param['pool_width']
        stride = pool_param['stride']
        layer = torch.nn.MaxPool2d(kernel_size=(pool_height, pool_width),
                                   stride=stride)
        tx = torch.tensor(x)
        tx.requires_grad = True
        out = layer(tx)
        cache = (x, pool_param, tx, out, layer)
        return out.detach().numpy(), cache

    @staticmethod
    def backward(dout, cache):
        try:
            x, _, tx, out, layer = cache
            out.backward(torch.tensor(dout))
            dx = tx.grad.numpy()
        except RuntimeError:
            dx = np.zeros_like(tx)
        return dx
