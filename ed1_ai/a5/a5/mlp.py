import numpy as np
from layers import Linear, ReLU, softmax_loss


class FullyConnectedNet(object):
    """
    A three-layer fully-connected network with the following architecture:

    linear - relu - linear - relu - linear - softmax

    The network operates on a batch of data that have shape (N, d_1, ..., d_k)
    consisting of N data with (d_1, ..., d_k) dimensions, where data are
    flatten in the first Linear layer.
    Note that this class does not implement gradient descent; instead, it
    will interact with a separate Solver object that is responsible for
    running optimization.
    The learnable parameters of the model are stored in the dictionary
    self.params that maps parameter names to numpy arrays.
    """
    def __init__(self, hidden_dims=[300, 100], input_dim=1*28*28,
                 num_classes=10, dtype=np.float32):
        """
        Initialize a new network.

        Inputs:
        - hidden_dims: A list of integers giving the size of the hidden layers
        - input_dim: An integer giving the size of the input
        - num_classes: An integer giving the number of classes to classify
        """
        self.params = {'W1': None, 'b1': None,
                       'W2': None, 'b2': None,
                       'W3': None, 'b3': None}
        ######################################################################
        # TODO: Initialize the weights and biases of the network, with the   #
        # architecture "linear - relu - linear - relu - linear - softmax".   #
        # Weights should be initialized with the Kaiming initialization, and #
        # biases should be initialized to zero. All weights and biases       #
        # should be stored in the dictionary self.params, `W#` and `b#`.     #
        # Hint: the Kaiming initialization samples parameters from           #
        # a Gaussian centered at 0 with std = sqrt(2 / Din),                 #
        # where Din is the input dim of each layer.                          #
        ######################################################################
        dims = [input_dim] + hidden_dims + [num_classes]
        for i in range(3):
            din, dout = dims[i], dims[i + 1]
            self.params['W{}'.format(i + 1)] = np.random.randn(din, dout) * np.sqrt(2.0 / din)
            self.params['b{}'.format(i + 1)] = np.zeros(dout)
        ######################################################################
        #                          END OF YOUR CODE                          #
        ######################################################################

        for k, v in self.params.items():
            self.params[k] = v.astype(dtype)

    def loss(self, x, y=None):
        """
        Compute loss and gradient for a minibatch of data.

        Inputs:
        - x: A numpy array of input data of shape (N, d_1, ..., d_k)
        - y: A numpy array of labels, of shape (N,).
          y[i] gives the label for x[i].

        Returns:
        If y is None, run a test-time forward pass of the model and return:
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

        scores = None
        ######################################################################
        # TODO: Implement the forward pass for the three-layer network,      #
        # computing the class scores of `x` and storing them in `scores`.    #
        ######################################################################
        out1, cache1 = Linear.forward(x, W1, b1)
        out2, cache2 = ReLU.forward(out1)
        out3, cache3 = Linear.forward(out2, W2, b2)
        out4, cache4 = ReLU.forward(out3)
        scores, cache5 = Linear.forward(out4, W3, b3)
        ######################################################################
        #                          END OF YOUR CODE                          #
        ######################################################################

        # If y is None then we are in test mode so just return scores
        if y is None:
            return scores

        loss, grads = 0, {}
        ######################################################################
        # TODO: Implement the backward pass for the three-layer network.     #
        # Compute the loss and its gradient with `softmax_loss`, and then    #
        # call backward functions with upstream gradients and caches from    #
        # forward functions. Make sure that grads[k] holds the gradients for #
        # self.params[k].                                                    #
        ######################################################################
        loss, dscores = softmax_loss(scores, y)
        dout4, grads['W3'], grads['b3'] = Linear.backward(dscores, cache5)
        dout3 = ReLU.backward(dout4, cache4)
        dout2, grads['W2'], grads['b2'] = Linear.backward(dout3, cache3)
        dout1 = ReLU.backward(dout2, cache2)
        _, grads['W1'], grads['b1'] = Linear.backward(dout1, cache1)
        ######################################################################
        #                          END OF YOUR CODE                          #
        ######################################################################

        return loss, grads
