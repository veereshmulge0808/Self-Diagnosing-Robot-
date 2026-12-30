"""A neural network written by hand, with nothing but multiplication and addition.

    inputs (6)  ->  hidden numbers (32)  ->  outputs (2)

Every arrow is a table of weights. Learning means: change the weights a little, again and again, so that the gap gets smaller.
"""
import numpy as np


class Network:
    def __init__(self, inputs=6, hidden=32, outputs=2, seed=0):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, 1 / np.sqrt(inputs), (inputs, hidden))      # weights from the inputs to the hidden numbers
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(0, 1 / np.sqrt(hidden), (hidden, outputs))     # weights from the hidden numbers to the outputs
        self.b2 = np.zeros(outputs)

    def predict(self, x):
        self.x = x
        self.hidden = np.tanh(x @ self.w1 + self.b1)        # tanh bends the straight line. Without it the network could only learn straight lines
        return self.hidden @ self.w2 + self.b2

    def gap(self, x, y):
        """Average squared error."""
        return np.mean((self.predict(x) - y) ** 2)

    def slopes(self, x, y):
        """How does the gap change if a weight grows a little? One slope for every weight, worked out from the back to the front.

        This is backpropagation: the error at the output is passed back through the same weights that made it.
        """
        wrong = 2 * (self.predict(x) - y) / y.size          # how the gap changes with each output
        w2, b2 = self.hidden.T @ wrong, wrong.sum(0)
        back = (wrong @ self.w2.T) * (1 - self.hidden ** 2)  # passed back to the hidden numbers; (1 - tanh²) is the slope of tanh
        w1, b1 = self.x.T @ back, back.sum(0)
        return w1, b1, w2, b2

    def learn(self, x, y, rounds=200, rate=.3, batch=32, seed=0):
        """Gradient descent, 32 examples at a time. Returns the gap after every round."""
        rng, gaps = np.random.default_rng(seed), []
        for round_ in range(rounds):
            step = rate * (1 - round_ / rounds)             # big steps first, small steps at the end
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch):
                rows = order[start:start + batch]
                for weight, slope in zip((self.w1, self.b1, self.w2, self.b2), self.slopes(x[rows], y[rows])):
                    weight -= step * slope                  # the same line as in lesson 2: new = old - rate * slope
            gaps.append(self.gap(x, y))
        return gaps


def straight_line(x, y):
    """The simplest rival: the best straight-line formula. Returns a function that predicts."""
    table = np.column_stack([x, np.ones(len(x))])
    weights = np.linalg.lstsq(table, y, rcond=None)[0]
    return lambda new: np.column_stack([new, np.ones(len(new))]) @ weights
