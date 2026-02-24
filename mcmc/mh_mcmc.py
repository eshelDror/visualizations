import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt


global sigma_proposal, times, y, y_err

# choose mcmc hyperparameter
sigma_proposal = 10

# generate some fake data
amount = 100
bounds = (-20, 20)
ndim = 3
times = np.linspace(*bounds, amount)
c_true = (5, 15, 30)
y = np.dot(np.vander(times, 3), c_true)
y_err = 50
y += y_err * np.random.randn(amount)



def calculate_posterior_prob(c, times=times, y=y, y_err=y_err):
    model_prediction = np.dot(np.vander(times, 3), c)
    residual = model_prediction - y
    chi2_array = (residual / y_err) ** 2
    chi2 = np.sum(chi2_array)

    posterior_prob = np.exp(-0.5 * chi2)
    return posterior_prob


def pick_next_state(c_current):
    c_new = np.random.normal(loc=c_current, scale=sigma_proposal, size=3)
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

    np.random.seed(10)

    m_initial_guess = (20, 10, 3)
    num_steps = 500000
    burn = 400000

    markov_chain = mh_mcmc(m_initial_guess=m_initial_guess, num_steps=num_steps)

    chain = np.array(markov_chain)
    
    fig, axes = plt.subplots(3, figsize=(10,7), sharex=True)
    labels = ['a','b','c']
    for i in range(3):
        ax: plt.Axes = axes[i]
        ax.plot(chain[:,i], 'k', alpha=0.3)
        ax.set_xlim(0, len(chain))
        ax.set_ylabel(labels[i])
        ax.vlines(burn, *ax.get_ylim())
        ax.hlines(c_true[i], *ax.get_xlim())
    axes[-1].set_xlabel("step")
    
    plt.savefig("markov_chain.png", dpi=250)
    plt.close()

    samples = np.random.randint(burn, len(chain), size = 100)
    for sample in samples:
        plt.plot(times, np.dot(np.vander(times,3), chain[sample, :]), 'C1', alpha=0.1)
    plt.errorbar(times, y, y_err, fmt='.k')
    plt.plot(times, np.dot(np.vander(times, 3), c_true), 'k')
    plt.ylim(np.min(y), np.max(y))
    plt.xlabel("x")
    plt.ylabel("y")
    plt.savefig("data.png", dpi=250)