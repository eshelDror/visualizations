import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt


global sigma_proposal, times, y, y_err


# generate some fake data
np.random.seed(42)

amount = 100
bounds = (-20, 20)
ndim = 4
times = np.linspace(*bounds, amount)
scaling = np.vander(np.arange(1,1+ndim), ndim)[:, 0] # Coefficients of lower powers are greater to increase their impact
c_true = np.random.normal(scale=scaling, size=ndim) # <- Prior
print(f"{c_true=}")
y = np.dot(np.vander(times, ndim), c_true)
y_err = 10 * (ndim-1) ** 2
y += y_err * np.random.randn(amount)

# choose mcmc hyperparameter
sigma_proposal = 10 * scaling


def calculate_posterior_prob(c, times=times, y=y, y_err=y_err):
    model_prediction = np.dot(np.vander(times, ndim), c)
    residual = model_prediction - y
    chi2_array = (residual / y_err) ** 2
    chi2 = np.sum(chi2_array)

    posterior_prob = np.exp(-0.5 * chi2)
    return posterior_prob


def pick_next_state(c_current):
    c_new = np.random.normal(loc=c_current, scale=sigma_proposal, size=ndim)
    return c_new


# def calculate_proposal_prob(m_new, m_current):
#     proposal_prob = norm.pdf(m_new, loc=m_current, scale=sigma_proposal)
#     return proposal_prob


def calculate_acceptance_prob(m_current, m_new):

    acceptance_prob = np.min(
        [
            1,
            calculate_posterior_prob(m_new) / calculate_posterior_prob(m_current),
            # * calculate_proposal_prob(m_current, m_new)
            # / calculate_proposal_prob(m_new, m_current),
        ]
    )

    return acceptance_prob


def mh_mcmc(m_initial_guess=47, num_steps=200):

    markov_chain = []

    m_current = m_initial_guess
    for i in range(num_steps):
        if i % 10000 == 0:
            print(f"{i} / {num_steps} steps", end="\r")

        m_proposal = pick_next_state(m_current)
        acceptance_prob = calculate_acceptance_prob(m_current, m_proposal)

        random_number = np.random.uniform(0, 1, size=1)
        if acceptance_prob >= random_number:
            m_current = m_proposal

        markov_chain.append(m_current)

    return markov_chain


if __name__ == "__main__":

    m_initial_guess = np.zeros(ndim)
    num_steps = 3000000
    burn = 2500000

    markov_chain = mh_mcmc(m_initial_guess=m_initial_guess, num_steps=num_steps)

    chain = np.array(markov_chain)
    
    fig, axes = plt.subplots(ndim, figsize=(10,7), sharex=True)
    for i in range(ndim):
        ax: plt.Axes = axes[i]
        ax.plot(chain[:,i], 'k', alpha=0.3)
        ax.set_xlim(0, len(chain))
        ax.set_ylabel(f"c_{i}")
        ax.vlines(burn, *ax.get_ylim())
        ax.hlines(c_true[i], *ax.get_xlim())
    axes[-1].set_xlabel("step")
    
    plt.savefig("markov_chain.png", dpi=250)
    plt.close()

    samples = np.random.randint(burn, len(chain), size = 100)
    for sample in samples:
        plt.plot(times, np.dot(np.vander(times,ndim), chain[sample, :]), 'C1', alpha=0.1)
    plt.errorbar(times, y, y_err, fmt='.k')
    plt.plot(times, np.dot(np.vander(times, ndim), c_true), 'k')
    plt.ylim(np.min(y), np.max(y))
    plt.xlabel("x")
    plt.ylabel("y")
    plt.savefig("data.png", dpi=250)