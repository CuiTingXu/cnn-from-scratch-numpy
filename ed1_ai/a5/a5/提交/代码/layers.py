import numpy as np
import math


class Linear(object):

    @staticmethod
    def forward(x, w, b):
        """
        Compute the forward pass for a linear (fully-connected) layer.
        The input x has shape (N, d_1, ..., d_k) and contains a minibatch of N
        examples, where each example x[i] has shape (d_1, ..., d_k). We will
        reshape each input into a vector of dimension D = d_1 * ... * d_k, and
        then transform it to an output vector of dimension M.

        Inputs:
        - x: A numpy array containing input data, of shape (N, d_1, ..., d_k)
        - w: A numpy array of weights, of shape (D, M)
        - b: A numpy array of biases, of shape (M,)

        Returns a tuple of:
        - out: output, of shape (N, M)
        - cache: (x, w, b)
        """
        out = None
        ######################################################################
        # TODO: Implement the linear forward pass. Store the result in out.  #
        # You will need to reshape the input into a 2-D array.               #
        ######################################################################
        x_row = x.reshape(x.shape[0], -1)
        out = x_row.dot(w) + b
        ######################################################################
        #                          END OF YOUR CODE                          #
        ######################################################################
        cache = (x, w, b)
        return out, cache

    @staticmethod
    def backward(dout, cache):
        """
        Compute the backward pass for a linear (fully-connected) layer.

        Inputs:
        - dout: Upstream derivative, of shape (N, M)
        - cache: Tuple of:
          - x: Input data, of shape (N, d_1, ... d_k)
          - w: Weights, of shape (D, M)
          - b: Biases, of shape (M,)

        Returns a tuple of:
        - dx: Gradient with respect to x, of shape  (N, d1, ..., d_k)
        - dw: Gradient with respect to w, of shape (D, M)
        - db: Gradient with respect to b, of shape (M,)
        """
        x, w, b = cache
        dx, dw, db = None, None, None
        ######################################################################
        # TODO: Implement the linear backward pass.                          #
        ######################################################################
        x_row = x.reshape(x.shape[0], -1)
        dw = x_row.T.dot(dout)
        db = np.sum(dout, axis=0)
        dx = dout.dot(w.T).reshape(x.shape)
        ######################################################################
        #                          END OF YOUR CODE                          #
        ######################################################################
        return dx, dw, db


class ReLU(object):

    @staticmethod
    def forward(x):
        """
        Compute the forward pass for a rectified linear units (ReLUs) layer.

        Input:
        - x: Input; a numpy array of any shape

        Returns a tuple of:
        - out: Output, a numpy array of the same shape as x
        - cache: x
        """
        out = None
        ######################################################################
        # TODO: Implement the ReLU forward pass.                             #
        # you should not change the input tensor with an in-place operation. #
        ######################################################################
        out = np.maximum(0, x)
        ######################################################################
        #                          END OF YOUR CODE                          #
        ######################################################################
        cache = x
        return out, cache

    @staticmethod
    def backward(dout, cache):
        """
        Compute the backward pass for a rectified linear units (ReLUs) layer.

        Input:
        - dout: Upstream derivatives, of any shape
        - cache: Input x, of same shape as dout

        Returns:
        - dx: Gradient with respect to x
        """
        dx, x = None, cache
        ######################################################################
        # TODO: Implement the ReLU backward pass.                            #
        # You should not change the input tensor with an in-place operation. #
        ######################################################################
        dx = dout * (x >= 0)
        ######################################################################
        #                          END OF YOUR CODE                          #
        ######################################################################
        return dx


class Conv(object):

    @staticmethod
    def forward(x, w, b):
        """
        Compute the forward pass for a convolutional layer.
        The input consists of N data points, each with C channels, height H and
        width W. We convolve each input with F different filters, where each
        filter spans all C channels and has height KH and width KW.

        Input:
        - x: Input data of shape (N, C, H, W)
        - w: Filter weights of shape (F, C, KH, KW)
        - b: Biases, of shape (F,)

        Returns a tuple of:
        - out: Output data of shape (N, F, H', W') where H' and W' are given by
          H' = H - KH + 1
          W' = W - KW + 1
        - cache: (x, w, b)
        """
        out = None
        ######################################################################
        # TODO: Implement the convolutional forward pass. Assume that        #
        # filters are already flipped, i.e., what you implement is           #
        # essentially a filtering (or cross-correlation) operation.          #
        ######################################################################
        N, C, H, W = x.shape
        F, _, KH, KW = w.shape
        H_out = H - KH + 1
        W_out = W - KW + 1
        out = np.zeros((N, F, H_out, W_out), dtype=x.dtype)

        for i in range(H_out):
            for j in range(W_out):
                x_slice = x[:, :, i:i + KH, j:j + KW]
                out[:, :, i, j] = np.tensordot(x_slice, w, axes=([1, 2, 3], [1, 2, 3])) + b
        ######################################################################
        #                          END OF YOUR CODE                          #
        ######################################################################
        cache = (x, w, b)
        return out, cache


    @staticmethod
    def backward(dout, cache):
        """
        Compute the backward pass for a convolutional layer.

        Inputs:
        - dout: Upstream derivatives.
        - cache: A tuple of (x, w, b) as in conv_forward

        Returns a tuple of:
        - dx: Gradient with respect to x
        - dw: Gradient with respect to w
        - db: Gradient with respect to b
        """
        x, w, b = cache
        N, C, H, W = x.shape
        F, _, KH, KW = w.shape
        _, _, H_out, W_out = dout.shape

        dx = np.zeros_like(x)
        dw = np.zeros_like(w)
        db = np.sum(dout, axis=(0, 2, 3))
        ######################################################################
        # TODO: Implement the convolutional backward pass.                   #
        ######################################################################
        for i in range(H_out):
            for j in range(W_out):
                x_slice = x[:, :, i:i + KH, j:j + KW]
                dw += np.tensordot(dout[:, :, i, j], x_slice, axes=([0], [0]))
                dx[:, :, i:i + KH, j:j + KW] += np.tensordot(dout[:, :, i, j], w, axes=([1], [0]))
        ######################################################################
        #                          END OF YOUR CODE                          #
        ######################################################################
        return dx, dw, db


class MaxPool(object):

    @staticmethod
    def forward(x, pool_param):
        """
        Compute the forward pass for a max-pooling layer.

        Inputs:
        - x: Input data, of shape (N, C, H, W)
        - pool_param: dictionary with the following keys:
          - 'pool_height': The height of each pooling region
          - 'pool_width': The width of each pooling region
          - 'stride': The distance between adjacent pooling regions
        No padding is necessary here.

        Returns a tuple of:
        - out: Output of shape (N, C, H', W') where H' and W' are given by
          H' = 1 + (H - pool_height) / stride
          W' = 1 + (W - pool_width) / stride
        - cache: (x, pool_param)
        """
        out = None
        ######################################################################
        # TODO: Implement the max-pooling forward pass.                      #
        ######################################################################
        N, C, H, W = x.shape
        pool_height = pool_param['pool_height']
        pool_width = pool_param['pool_width']
        stride = pool_param['stride']
        H_out = 1 + (H - pool_height) // stride
        W_out = 1 + (W - pool_width) // stride
        out = np.zeros((N, C, H_out, W_out), dtype=x.dtype)

        for i in range(H_out):
            for j in range(W_out):
                x_slice = x[:, :, i * stride:i * stride + pool_height, j * stride:j * stride + pool_width]
                out[:, :, i, j] = np.max(x_slice, axis=(2, 3))
        ######################################################################
        #                          END OF YOUR CODE                          #
        ######################################################################
        cache = (x, pool_param)
        return out, cache

    @staticmethod
    def backward(dout, cache):
        """
        Compute the backward pass for a max-pooling layer.

        Inputs:
        - dout: Upstream derivatives
        - cache: A tuple of (x, pool_param) as in the forward pass.

        Returns:
        - dx: Gradient with respect to x
        """
        dx = None
        ######################################################################
        # TODO: Implement the max-pooling backward pass.                     #
        ######################################################################
        x, pool_param = cache
        N, C, H, W = x.shape
        pool_height = pool_param['pool_height']
        pool_width = pool_param['pool_width']
        stride = pool_param['stride']
        H_out = 1 + (H - pool_height) // stride
        W_out = 1 + (W - pool_width) // stride
        dx = np.zeros_like(x)

        for i in range(H_out):
            for j in range(W_out):
                x_slice = x[:, :, i * stride:i * stride + pool_height, j * stride:j * stride + pool_width]
                max_vals = np.max(x_slice, axis=(2, 3), keepdims=True)
                mask = (x_slice == max_vals)
                dx[:, :, i * stride:i * stride + pool_height, j * stride:j * stride + pool_width] += mask * dout[:, :, i, j][:, :, None, None]
        ######################################################################
        #                          END OF YOUR CODE                          #
        ######################################################################
        return dx


def softmax_loss(x, y):
    """
    Compute the loss and gradient for softmax classification.
    Inputs:
    - x: Input data, of shape (N, K) where x[i, j] is the score for the j-th
      class for the i-th input.
    - y: Vector of labels, of shape (N,) where y[i] is the label for x[i] and
      0 <= y[i] < K
    Returns a tuple of:
    - loss: Scalar giving the loss
    - dx: Gradient of the loss with respect to x
    """
    loss, dx = None, None
    ##########################################################################
    # TODO: Implement the softmax loss and gradient of the loss.             #
    ##########################################################################
    shifted = x - np.max(x, axis=1, keepdims=True)
    exp_shifted = np.exp(shifted)
    probs = exp_shifted / np.sum(exp_shifted, axis=1, keepdims=True)
    N = x.shape[0]
    loss = -np.sum(np.log(probs[np.arange(N), y])) / N
    dx = probs.copy()
    dx[np.arange(N), y] -= 1
    dx /= N
    ##########################################################################
        #                          END OF YOUR CODE                          #
    ##########################################################################
    return loss, dx
