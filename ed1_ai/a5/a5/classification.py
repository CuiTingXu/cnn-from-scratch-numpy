import time, os, json, gzip
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from solver import Solver
from mlp import FullyConnectedNet
from cnn import ConvNet


def get_mnist():
    filenames = [
        ['X_train', 'data/train-images-idx3-ubyte.gz'],
        ['y_train', 'data/train-labels-idx1-ubyte.gz'],
        ['X_test', 'data/t10k-images-idx3-ubyte.gz'],
        ['y_test', 'data/t10k-labels-idx1-ubyte.gz']
    ]
    data = {}
    for name in filenames[::2]:
        with gzip.open(name[1], 'rb') as f:
            data[name[0]] = np.frombuffer(f.read(), np.uint8, offset=16) \
                            .reshape(-1,1,28,28).astype(np.float32) / 255.
    for name in filenames[1::2]:
        with gzip.open(name[1], 'rb') as f:
            data[name[0]] = np.frombuffer(f.read(), np.uint8, offset=8)
    data['X_train'], data['X_val'] = \
        data['X_train'][:50000], data['X_train'][50000:]
    data['y_train'], data['y_val'] = \
        data['y_train'][:50000], data['y_train'][50000:]
    return data

def main():
    data = get_mnist()

    for model_name in ['fc', 'conv']:
        if model_name == 'fc':
            model = FullyConnectedNet()
            ##################################################################
            # TODO: Tune the learning rate for the MLP classifier.           #
            ##################################################################
            lr = 5e-2
            ##################################################################
            #                        END OF YOUR CODE                        #
            ##################################################################
        else:
            model = ConvNet()
            ##################################################################
            # TODO: Tune the learning rate for the CNN classifier.           #
            ##################################################################
            lr = 1e-2
            ##################################################################
            #                        END OF YOUR CODE                        #
            ##################################################################

        solver = Solver(model, data,
                        update_rule=Solver.sgd,
                        optim_config={'learning_rate': lr, 'momentum': 0.9},
                        lr_decay=0.1,
                        schedule=[4],
                        num_epochs=5,
                        batch_size=100,
                        print_every=100)
        solver.train()

        test_acc = solver.check_accuracy(X=data['X_test'], y=data['y_test'])
        print('Test accuracy: %.4f' % test_acc)

        # save accuracies and model
        np.savez('best_{}.npz'.format(model_name),
            model=solver.model.params,
            train_acc=solver.train_acc_history,
            val_acc=solver.val_acc_history,
        )

        # Plot the training losses
        plt.plot(solver.loss_history)
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.title('Test accuracy: %.4f' % test_acc)
        plt.show()
        plt.savefig('loss_{}.png'.format(model_name))
        plt.clf()
        plt.close()

if __name__== "__main__":
    main()
