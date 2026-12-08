"""CPU-only neural controllers with explicit Adam updates."""
from collections import deque

import numpy as np


PPO_RATE = 3e-4
DDQN_RATE = 1e-3
GAMMA = 0.97
ROLLOUT = 100
REPLAY_SIZE = 4096
WARMUP = 100
TARGET_INTERVAL = 100


class Network:
    def __init__(self, rng, outputs):
        self.weights = []
        for inputs, units, scale in ((9, 32, np.sqrt(2)), (32, 32, np.sqrt(2)),
                                     (32, outputs, 0.1)):
            self.weights.extend([rng.normal(0, scale / np.sqrt(inputs), (inputs, units)),
                                 np.zeros(units)])
        self.first = [np.zeros_like(weight) for weight in self.weights]
        self.second = [np.zeros_like(weight) for weight in self.weights]
        self.updates = 0

    def forward(self, x):
        w1, b1, w2, b2, w3, b3 = self.weights
        h1 = np.maximum(0, x @ w1 + b1)
        h2 = np.maximum(0, h1 @ w2 + b2)
        return (h1, h2), h2 @ w3 + b3

    def update(self, x, hidden, derivative, rate):
        h1, h2 = hidden
        d2 = (derivative @ self.weights[4].T) * (h2 > 0)
        d1 = (d2 @ self.weights[2].T) * (h1 > 0)
        gradients = [x.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0),
                     h2.T @ derivative, derivative.sum(0)]
        norm = np.sqrt(sum(np.sum(g * g) for g in gradients))
        scale = min(1.0, 0.5 / (norm + 1e-8))
        self.updates += 1
        for w, m, v, grad in zip(self.weights, self.first, self.second, gradients):
            grad = grad * scale
            m[:] = 0.9 * m + 0.1 * grad
            v[:] = 0.999 * v + 0.001 * grad * grad
            corrected_m = m / (1 - 0.9 ** self.updates)
            corrected_v = v / (1 - 0.999 ** self.updates)
            w -= rate * corrected_m / (np.sqrt(corrected_v) + 1e-8)


class Agent:
    def __init__(self, kind, seed):
        self.kind = kind
        self.rng = np.random.default_rng(seed)
        self.network = Network(self.rng, 5 if kind == "ppo" else 4)
        self.target = Network(self.rng, 4) if kind == "ddqn" else None
        if self.target is not None:
            self.copy_target()
        self.buffer = deque(maxlen=REPLAY_SIZE)
        self.steps = 0

    def copy_target(self):
        self.target.weights = [w.copy() for w in self.network.weights]

    def action(self, state, training=False):
        _, prediction = self.network.forward(state)
        if not training:
            return int(np.argmax(prediction[:4])), 0.0, 0.0
        if self.kind == "ppo":
            probability = softmax(prediction[:4])
            action = self.rng.choice(4, p=probability)
            return int(action), float(probability[action]), float(prediction[4])
        epsilon = max(0.05, 1 - 0.95 * self.steps / 1600)
        action = self.rng.integers(4) if self.rng.random() < epsilon else np.argmax(prediction)
        return int(action), 0.0, 0.0

    def learn(self, experience):
        self.steps += 1
        self.buffer.append(experience)
        if self.kind == "ppo":
            if len(self.buffer) == ROLLOUT:
                self.finish_rollout()
        elif self.steps >= WARMUP:
            if self.steps % 4 == 0:
                self.ddqn_update()
            if self.steps % TARGET_INTERVAL == 0:
                self.copy_target()

    def ddqn_update(self):
        batch = [self.buffer[i] for i in self.rng.choice(len(self.buffer), 32, replace=False)]
        x, action, reward, next_x, done, _, _ = arrays(batch)
        hidden, predicted = self.network.forward(x)
        indices = np.arange(len(action))
        online_actions = self.network.forward(next_x)[1].argmax(axis=1)
        target_values = self.target.forward(next_x)[1][indices, online_actions]
        gradient = np.zeros_like(predicted)
        error = predicted[indices, action] - (reward + GAMMA * (1 - done) * target_values)
        gradient[indices, action] = np.clip(error, -1, 1) / len(action)
        self.network.update(x, hidden, gradient, DDQN_RATE)

    def finish_rollout(self):
        if self.kind != "ppo" or not self.buffer:
            return
        x, a, r, next_x, done, old_probability, value = arrays(self.buffer)
        self.buffer.clear()
        bootstrap = self.network.forward(next_x[-1])[1][4]
        advantage = np.empty(len(a))
        gae = 0.0
        for i in range(len(a) - 1, -1, -1):
            future = bootstrap if i == len(a) - 1 else value[i + 1]
            delta = r[i] + GAMMA * (1 - done[i]) * future - value[i]
            gae = delta + GAMMA * 0.95 * (1 - done[i]) * gae
            advantage[i] = gae
        returns = advantage + value
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        for _ in range(4):
            order = self.rng.permutation(len(a))
            for start in range(0, len(a), 20):
                idx = order[start:start + 20]
                rows = np.arange(len(idx))
                hidden, predicted = self.network.forward(x[idx])
                probability = softmax(predicted[:, :4])
                log_p = np.log(np.maximum(probability, 1e-12))
                ratio = probability[rows, a[idx]] / old_probability[idx]
                adv = advantage[idx]
                clipped = ((adv > 0) & (ratio > 1.2)) | ((adv < 0) & (ratio < 0.8))
                slope = np.where(clipped, 0, -ratio * adv)
                gradient = np.empty_like(predicted)
                gradient[:, :4] = -probability * slope[:, None]
                gradient[rows, a[idx]] += slope
                gradient[:, :4] += 0.01 * probability * (
                    log_p - (probability * log_p).sum(axis=1, keepdims=True))
                gradient[:, 4] = 0.5 * (predicted[:, 4] - returns[idx])
                self.network.update(x[idx], hidden, gradient / len(idx), PPO_RATE)

    def save(self, path):
        np.savez_compressed(path, *self.network.weights)


def arrays(batch):
    return [np.asarray(values) for values in zip(*batch)]


def softmax(values):
    exp = np.exp(values - values.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)
