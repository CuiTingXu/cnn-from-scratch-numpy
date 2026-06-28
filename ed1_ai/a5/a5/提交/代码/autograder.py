import numpy as np
from layers import Linear, ReLU, Conv, MaxPool, softmax_loss


"""
Autograder to check if your implementation is correct.
As long as your error is small enough, your implementation pass this test;
slightly exceeding the expected order of error is totally fine.
However, note that the autograder just checks the result for one specific
example. Hence, passing these tests does not necessarily mean that your
implementation is 100% correct.
"""

def rel_error(x, y):
  """ returns relative error """
  return np.max(np.abs(x - y) / (np.maximum(1e-8, np.abs(x) + np.abs(y))))


def eval_numerical_gradient(f, x, verbose=True, h=0.00001):
    """
    a naive implementation of numerical gradient of f at x
    - f should be a function that takes a single argument
    - x is the point (numpy array) to evaluate the gradient at
    """

    fx = f(x) # evaluate function value at original point
    grad = np.zeros_like(x)
    # iterate over all indexes in x
    it = np.nditer(x, flags=['multi_index'], op_flags=['readwrite'])
    while not it.finished:

        # evaluate function at x+h
        ix = it.multi_index
        oldval = x[ix]
        x[ix] = oldval + h # increment by h
        fxph = f(x) # evalute f(x + h)
        x[ix] = oldval - h
        fxmh = f(x) # evaluate f(x - h)
        x[ix] = oldval # restore

        # compute the partial derivative with centered formula
        grad[ix] = (fxph - fxmh) / (2 * h) # the slope
        if verbose:
            print(ix, grad[ix])
        it.iternext() # step to next dimension

    return grad


def eval_numerical_gradient_array(f, x, df, h=1e-5):
    """
    Evaluate a numeric gradient for a function that accepts a numpy
    array and returns a numpy array.
    """
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=['multi_index'], op_flags=['readwrite'])
    while not it.finished:
        ix = it.multi_index

        oldval = x[ix]
        x[ix] = oldval + h
        pos = f(x).copy()
        x[ix] = oldval - h
        neg = f(x).copy()
        x[ix] = oldval



        grad[ix] = np.sum((pos - neg) * df) / (2 * h)
        it.iternext()
    return grad


# Test the Linear.forward function
num_inputs = 2
input_shape = np.array([4, 5, 6])
output_dim = 3

input_size = num_inputs * np.prod(input_shape)
weight_size = output_dim * np.prod(input_shape)

x = np.linspace(-0.1, 0.5, num=input_size)
w = np.linspace(-0.2, 0.3, num=weight_size)
b = np.linspace(-0.3, 0.1, num=output_dim)
x = x.reshape(num_inputs, *input_shape)
w = w.reshape(np.prod(input_shape), output_dim)

out, _ = Linear.forward(x, w, b)
correct_out = np.array([[1.49834967, 1.70660132, 1.91485297,],
                        [3.25553199, 3.5141327,  3.77273342,]])

# The error might be on the order of e-10 or less
print('Testing Linear.forward function:')
print('difference: ', rel_error(out, correct_out))


# Test the Linear.backward function
np.random.seed(0)
x = np.random.randn(10, 2, 3)
w = np.random.randn(6, 5)
b = np.random.randn(5)
dout = np.random.randn(10, 5)

dx_num = eval_numerical_gradient_array(lambda x: Linear.forward(x, w, b)[0], x, dout)
dw_num = eval_numerical_gradient_array(lambda w: Linear.forward(x, w, b)[0], w, dout)
db_num = eval_numerical_gradient_array(lambda b: Linear.forward(x, w, b)[0], b, dout)

_, cache = Linear.forward(x, w, b)
dx, dw, db = Linear.backward(dout, cache)

# The error might be on the order of e-10 or less
print('\nTesting Linear.backward function:')
print('dx error: ', rel_error(dx_num, dx))
print('dw error: ', rel_error(dw_num, dw))
print('db error: ', rel_error(db_num, db))


# Test the ReLU.forward function
x = np.linspace(-0.5, 0.5, num=12)
x = x.reshape(3, 4)

out, _ = ReLU.forward(x)
correct_out = np.array([[0.,         0.,         0.,         0.,        ],
                        [0.,         0.,         0.04545455, 0.13636364,],
                        [0.22727273, 0.31818182, 0.40909091, 0.5,       ]])

# The error might be on the order of e-8 or less
print('\nTesting ReLU.forward function:')
print('difference: ', rel_error(out, correct_out))


# Test the ReLU.backward function
np.random.seed(0)
x = np.random.randn(10, 10)
dout = np.random.randn(*x.shape)

dx_num = eval_numerical_gradient_array(lambda x: ReLU.forward(x)[0], x, dout)

_, cache = ReLU.forward(x)
dx = ReLU.backward(dout, cache)
# The error might be on the order of e-12 or less
print('\nTesting ReLU.backward function:')
print('dx error: ', rel_error(dx_num, dx))


# Test the Conv.forward function
x_shape = np.array([2, 3, 4, 5])
w_shape = np.array([4, 3, 3, 3])
x = np.linspace(-0.1, 0.5, num=np.prod(x_shape)).reshape(*x_shape)
w = np.linspace(-0.2, 0.3, num=np.prod(w_shape)).reshape(*w_shape)
b = np.linspace(-0.1, 0.2, num=4)

out, _ = Conv.forward(x, w, b)
correct_out = np.array([
    [[[-0.13377916, -0.1527362,  -0.17169324],
      [-0.22856436, -0.2475214,  -0.26647844]],
     [[ 0.07213854,  0.07035734,  0.06857614],
      [ 0.06323255,  0.06145135,  0.05967015]],
     [[ 0.27805623,  0.29345088,  0.30884552],
      [ 0.35502945,  0.37042409,  0.38581874]],
     [[ 0.48397393,  0.51654441,  0.5491149 ],
      [ 0.64682636,  0.67939684,  0.71196733]]],
    [[[-1.2712016,  -1.29015864, -1.30911568],
      [-1.36598681, -1.38494385, -1.40390089]],
     [[-0.03473337, -0.03651457, -0.03829577],
      [-0.04363936, -0.04542056, -0.04720176]],
     [[ 1.20173486,  1.21712951,  1.23252415],
      [ 1.27870808,  1.29410273,  1.30949737]],
     [[ 2.43820309,  2.47077358,  2.50334407],
      [ 2.60105553,  2.63362601,  2.6661965 ]]]
])

# The error might be on the order of e-8 or less
print('\nTesting Conv.forward function:')
print('difference: ', rel_error(out, correct_out))


# Test the Conv.backward function
np.random.seed(0)
x = np.random.randn(4, 3, 7, 8)
w = np.random.randn(2, 3, 3, 3)
b = np.random.randn(2)
dout = np.random.randn(4, 2, 5, 6)

dx_num = eval_numerical_gradient_array(lambda x: Conv.forward(x, w, b)[0], x, dout)
dw_num = eval_numerical_gradient_array(lambda w: Conv.forward(x, w, b)[0], w, dout)
db_num = eval_numerical_gradient_array(lambda b: Conv.forward(x, w, b)[0], b, dout)

_, cache = Conv.forward(x, w, b)
dx, dw, db = Conv.backward(dout, cache)

print('\nTesting Conv.backward function:')
# The error might be on the order of e-9 or less
print('dx error: ', rel_error(dx_num, dx))
# The error might be on the order of e-10 or less
print('dw error: ', rel_error(dw_num, dw))
# The error might be on the order of e-12 or less
print('db error: ', rel_error(db_num, db))


# Softmax loss
np.random.seed(0)
num_classes, num_inputs = 10, 50
x = 0.001 * np.random.randn(num_inputs, num_classes)
y = np.random.randint(num_classes, size=num_inputs)

dx_num = eval_numerical_gradient(lambda x: softmax_loss(x, y)[0], x, verbose=False)
loss, dx = softmax_loss(x, y)

# Test the softmax_loss function
# Loss should be around 2.3, and dx error might be on the order of e-9 or less
print('\nTesting softmax_loss:')
print('loss: ', loss)
print('dx error: ', rel_error(dx_num, dx))


# Test the MaxPool.forward function
x_shape = np.array([2, 3, 5, 6])
x = np.linspace(-0.3, 0.4, num=np.prod(x_shape)).reshape(*x_shape)
pool_param = {'pool_height': 3, 'pool_width': 2, 'stride': 2}

out, _ = MaxPool.forward(x, pool_param)
correct_out = np.array([
    [[[-0.24916201, -0.24134078, -0.23351955,],
      [-0.20223464, -0.19441341, -0.18659218,]],
     [[-0.13184358, -0.12402235, -0.11620112,],
      [-0.0849162,  -0.07709497, -0.06927374,]],
     [[-0.01452514, -0.00670391,  0.00111732,],
      [ 0.03240223,  0.04022346,  0.04804469,]]],
    [[[ 0.1027933,   0.11061453,  0.11843575,],
      [ 0.14972067,  0.1575419,   0.16536313,]],
     [[ 0.22011173,  0.22793296,  0.23575419,],
      [ 0.26703911,  0.27486034,  0.28268156,]],
     [[ 0.33743017,  0.3452514,   0.35307263,],
      [ 0.38435754,  0.39217877,  0.4,       ]]],
])

# The error might be on the order of e-7 or less
print('\nTesting MaxPool.forward function:')
print('difference: ', rel_error(out, correct_out))


# Test the MaxPool.backward function
np.random.seed(0)
x = np.random.randn(2, 3, 6, 5)
pool_param = {'pool_height': 2, 'pool_width': 3, 'stride': 2}

dout = np.random.randn(2, 3, 3, 2)
dx_num = eval_numerical_gradient_array(lambda x: MaxPool.forward(x, pool_param)[0], x, dout)

_, cache = MaxPool.forward(x, pool_param)
dx = MaxPool.backward(dout, cache)

# The error might be on the order of e-12 or less
print('\nTesting MaxPool.backward function:')
print('dx error: ', rel_error(dx_num, dx))
