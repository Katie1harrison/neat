import numpy as np


class AdamOptimizer:
    def __init__(
        self,
        num_parameters=3,
        learning_rate=1.0,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
    ):

        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        # Initialize first and second moments
        self.m = np.zeros(num_parameters)
        self.v = np.zeros(num_parameters)

        self.k = 0

    def step(self, controls, gradient):

        controls = np.asarray(controls, dtype=float)
        gradient = np.asarray(gradient, dtype=float)

        self.k += 1

        # First moment
        self.m = self.beta1 * self.m + (1 - self.beta1) * gradient

        # Second moment
        self.v = self.beta2 * self.v + (1 - self.beta2) * gradient**2

        # Bias correction
        m_hat = self.m / (1 - self.beta1**self.k)
        v_hat = self.v / (1 - self.beta2**self.k)

        # Update applied controls
        updated_controls = controls - self.learning_rate * m_hat / (
            np.sqrt(v_hat) + self.epsilon
        )

        return updated_controls
