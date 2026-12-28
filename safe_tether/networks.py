"""Network blocks of the PI-LSTM: a feedforward network plus a continuous-time LSTM, with the output Jacobians that the
online update laws need (Hart et al., IEEE L-CSS 2024)."""
import numpy as np


def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))


class Feedforward:
    """Four hidden layers of seven tanh neurons, linear output."""

    def __init__(self, n_in, n_out, rng, width=7, layers=4):
        sizes = [n_in] + [width] * layers + [n_out]
        self.W = [rng.uniform(-1, 1, (a + 1, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.size = sum(w.size for w in self.W)

    def get(self):
        return np.concatenate([w.ravel(order="F") for w in self.W])

    def set(self, z):
        o = 0
        for k, w in enumerate(self.W):
            self.W[k] = z[o:o + w.size].reshape(w.shape, order="F")
            o += w.size

    def __call__(self, x):
        """Output and its Jacobian with respect to the weights."""
        n, inputs, pre, y = len(self.W), [], [], x
        for k in range(n):
            inputs.append(np.concatenate([y, [1.0]]))
            pre.append(self.W[k].T @ inputs[k])
            y = np.tanh(pre[k]) if k < n - 1 else pre[k]
        back, J = np.eye(y.size), [None] * n
        for k in range(n - 1, -1, -1):
            J[k] = back @ np.kron(np.eye(self.W[k].shape[1]), inputs[k][None, :])
            if k > 0:
                back = back @ self.W[k][:-1, :].T @ np.diag(1 - np.tanh(pre[k - 1]) ** 2)
        return y, np.hstack(J)


class LSTM:
    """Continuous-time LSTM: c' = b_c (psi_c - c), h' = b_h (psi_h - h), y = W_h' psi_h."""

    def __init__(self, n_in, n_out, rng, cells=2, b_c=2.0, b_h=2.0):
        self.n_out, self.b_c, self.b_h = n_out, b_c, b_h
        l1 = n_in + cells + 1
        self.shapes = [(l1, cells)] * 4 + [(cells, n_out)]          # W_g, W_i, W_f, W_o, W_h
        self.offsets = np.cumsum([0] + [a * b for a, b in self.shapes])
        self.size = int(self.offsets[-1])
        rng.uniform(-1.0, 1.0, self.size + (self.size - self.offsets[4]))   # discarded: keeps the initial weights used in the paper
        self.w = rng.uniform(-1, 1, self.size)
        self.c, self.h = np.zeros(cells), np.zeros(cells)

    def __call__(self, x):
        """Output, Jacobian with respect to the weights, and the derivatives of c and h."""
        Wg, Wi, Wf, Wo, Wh = [self.w[a:b].reshape(s, order="F") for a, b, s in zip(self.offsets, self.offsets[1:], self.shapes)]
        c, z = self.c, np.concatenate([x, self.h, [1.0]])
        f, i, o, g = sigmoid(Wf.T @ z), sigmoid(Wi.T @ z), sigmoid(Wo.T @ z), np.tanh(Wg.T @ z)
        psi_c = f * c + i * g
        t = np.tanh(psi_c)
        psi_h = o * t
        gate = lambda q: np.kron(Wh.T * (o * (1 - t ** 2) * q)[None, :], z[None, :])
        J = np.hstack([gate(i * (1 - g ** 2)), gate(g * i * (1 - i)), gate(c * f * (1 - f)),
                       np.kron(Wh.T * (t * o * (1 - o))[None, :], z[None, :]), np.kron(np.eye(self.n_out), psi_h[None, :])])
        return Wh.T @ psi_h, J, -self.b_c * c + self.b_c * psi_c, -self.b_h * self.h + self.b_h * psi_h


class Block:
    """Estimate chi(x) = scale_out (feedforward(x / scale_in) + LSTM(x / scale_in)) of one term of the winch dynamics."""

    def __init__(self, n_in, gain, scale_in, scale_out, rng):
        self.ff, self.lstm = Feedforward(n_in, 1, rng), LSTM(n_in, 1, rng)
        self.gain, self.scale_in, self.scale_out = gain, np.asarray(scale_in, float), scale_out
        self.z0 = self.get()

    def get(self):
        return np.concatenate([self.ff.get(), self.lstm.w])

    def set(self, z):
        self.ff.set(z[:self.ff.size])
        self.lstm.w = z[self.ff.size:]

    def __call__(self, x):
        xs = x / self.scale_in
        y1, J1 = self.ff(xs)
        y2, J2, self.dc, self.dh = self.lstm(xs)
        self.J_ff, self.J_lstm = self.scale_out * J1[0], self.scale_out * J2[0]
        return float(self.scale_out * (y1[0] + y2[0]))

    def learn(self, reg, dt, radius):
        """Gradient step with the regression signal reg and projection onto a ball around the initial weights."""
        z = self.get() - dt * np.concatenate([self.gain * self.J_ff * reg, self.gain * self.J_lstm * reg])
        if radius is not None:
            dz = z - self.z0
            norm = np.sqrt(np.sum(dz * dz / np.full(z.size, self.gain)))
            if norm > radius:
                z = self.z0 + dz * (radius / norm)
        self.set(z)
        self.lstm.c = self.lstm.c + dt * self.dc
        self.lstm.h = self.lstm.h + dt * self.dh
