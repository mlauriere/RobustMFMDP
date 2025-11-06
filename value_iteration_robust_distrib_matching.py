import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import matplotlib.pyplot as plt
import logging

# Configure logging
logging.basicConfig(filename='outputs.log', level=logging.INFO)

# Record global start time
start_time_beginning = time.time()

# ---------------------------------------------------------------------------
# Target distribution
# ---------------------------------------------------------------------------
mu_target = np.array([0, 0.05, 0.2, 0.4, 0.2, 0.05, 0])
mu_target_torch = torch.tensor(mu_target, dtype=torch.float32)

N_STATES = mu_target.size  # Number of discrete states for individuals

# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------
ACTIONS = np.array([-1, 0, 1])
ACTIONS_TORCH = torch.tensor(ACTIONS, dtype=torch.float32)
N_ACTIONS = ACTIONS.size

# ---------------------------------------------------------------------------
# Initial distribution (perturbation of target distribution)
# ---------------------------------------------------------------------------
pert_init_scale = 0.05  # Perturbation size for the initial distribution
pert_init_types = {
    # Subtract mean to ensure the perturbation sums to 0,
    # maintaining a valid probability distribution
    'Gauss': lambda: (lambda v: v - v.mean())(
        np.random.normal(scale=pert_init_scale, size=N_STATES)
    ),
    'Unif': lambda: (lambda v: v - v.mean())(
        np.random.uniform(low=-pert_init_scale, high=pert_init_scale, size=N_STATES)
    )
}
# If not found in list: no perturbation
pert_init_type = 'Gauss'
pert_init_sampler = pert_init_types[pert_init_type]

# ---------------------------------------------------------------------------
# Common noise distribution over {-1, 0, +1}
# ---------------------------------------------------------------------------
e_vals = [-1, 0, 1]  # Possible common noise values

nu_0 = np.array([0.2, 0.7, 0.1])  # True common noise (for evaluation)
nu_0_hat = np.array([0, 1.0, 0])  # Estimated common noise

# ---------------------------------------------------------------------------
# Noise distribution perturbation for robustness
# ---------------------------------------------------------------------------
pert_cn_dist_types = {
    'Gauss': lambda pert_cn_dist_scale: (lambda v: v - v.mean())(
        np.random.normal(scale=pert_cn_dist_scale, size=N_ACTIONS)
    ),
    'Unif': lambda pert_cn_dist_scale: (lambda v: v - v.mean())(
        np.random.uniform(low=-pert_cn_dist_scale, high=pert_cn_dist_scale, size=N_ACTIONS)
    )
}
# If not found in list: no perturbation
pert_cn_dist_type = 'Unif'
pert_cn_dist_sampler = pert_cn_dist_types[pert_cn_dist_type]

# Discount factor
gamma = 0.4

# ---------------------------------------------------------------------------
# Transition tensor: shape (N_STATES, 3, 3, N_STATES)
# ---------------------------------------------------------------------------
transition_tensor = torch.zeros(N_STATES, 3, 3, N_STATES)

for x in range(1, N_STATES + 1):
    x_idx = x - 1
    for a_idx, a in enumerate(ACTIONS):
        for e_idx, e in enumerate(e_vals):
            next_x = x + a + e
            next_x_clipped = min(max(next_x, 1), N_STATES)
            next_idx = next_x_clipped - 1
            transition_tensor[x_idx, a_idx, e_idx, next_idx] = 1.0


def transition_noise_torch_batch(mu, policy, e_batch):
    """Compute the next-state distributions and corresponding costs
    given a batch of common noise samples.

    Args:
        mu (torch.Tensor): Current distribution over states,
            shape (N_STATES,).
        policy (torch.Tensor): Policy over actions for each state,
            shape (N_STATES, 3).
        e_batch (torch.Tensor or array-like): Batch of common noise
            samples with values in {-1, 0, 1}, shape (N_MC,).

    Returns:
        tuple:
            mu_nexts (torch.Tensor): Next-state distributions for each
                noise realization, shape (N_MC, N_STATES).
            costs (torch.Tensor): Cost tensor for each realization,
                shape (N_MC,).
    """
    N_MC = len(e_batch)
    device = mu.device
    mu_nexts = torch.zeros((N_MC, N_STATES), dtype=mu.dtype, device=device)

    # Convert e_batch (values in [-1, 0, 1]) to indices in [0, 1, 2]
    if not isinstance(e_batch, torch.Tensor):
        e_batch = torch.tensor(e_batch, dtype=torch.int64, device=device)
    else:
        e_batch = e_batch.clone().detach().to(dtype=torch.int64, device=device)

    e_idx_batch = (e_batch + 1).clamp(0, 2)

    # Reshape for broadcasting
    mu_exp = mu.view(1, N_STATES, 1)                   # (1, N_STATES, 1)
    policy_exp = policy.view(1, N_STATES, 3)           # (1, N_STATES, 3)
    T_batch = transition_tensor[:, :, e_idx_batch]     # (N_STATES, 3, N_MC, N_STATES)

    # Permute to shape (N_MC, N_STATES, 3, N_STATES)
    T_batch = T_batch.permute(2, 0, 1, 3)

    # Multiply and sum
    weighted = mu_exp * policy_exp                     # (1, N_STATES, 3)
    weighted = weighted.expand(N_MC, -1, -1).unsqueeze(3)  # (N_MC, N_STATES, 3, 1)

    transitions = weighted * T_batch                   # (N_MC, N_STATES, 3, N_STATES)
    mu_nexts = transitions.sum(dim=(1, 2))             # (N_MC, N_STATES)

    # Normalize distributions
    mu_nexts = mu_nexts / mu_nexts.sum(dim=1, keepdim=True)

    # Cost (same for all samples, based on current mu)
    cost_mu = torch.sum((mu - mu_target_torch) ** 2)
    costs = cost_mu.repeat(N_MC)

    return mu_nexts, costs


# ---------------------------------------------------------------------------
# Neural networks for V(mu) and a_loc(mu)
# ---------------------------------------------------------------------------
N_HIDDEN = 128


class ValueNet(nn.Module):
    """Neural network approximating the value function V(mu).

    The network takes a mean-field distribution `mu` as input and outputs
    a scalar value estimate.

    Architecture:
        Input:  N_STATES
        Hidden: 4 fully connected layers (ReLU activation)
        Output: 1 scalar value

    """

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(N_STATES, N_HIDDEN)
        self.fc2 = nn.Linear(N_HIDDEN, N_HIDDEN)
        self.fc3 = nn.Linear(N_HIDDEN, N_HIDDEN)
        self.fc4 = nn.Linear(N_HIDDEN, N_HIDDEN)
        self.out = nn.Linear(N_HIDDEN, 1)

    def forward(self, mu):
        """Forward pass through the value network.

        Args:
            mu (torch.Tensor): Input state distribution, shape (N_STATES,).

        Returns:
            torch.Tensor: Estimated scalar value of the input distribution.
        """
        x = F.relu(self.fc1(mu))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        return self.out(x).squeeze(-1)


class PolicyNet(nn.Module):
    """Neural network approximating the local policy a_loc(mu).

    The network takes a mean-field distribution `mu` as input and outputs
    a probability distribution over actions for each state.

    Architecture:
        Input:  N_STATES
        Hidden: 4 fully connected layers (ReLU activation)
        Output: 3 * N_STATES action probabilities (softmax-normalized)
    """

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(N_STATES, N_HIDDEN)
        self.fc2 = nn.Linear(N_HIDDEN, N_HIDDEN)
        self.fc3 = nn.Linear(N_HIDDEN, N_HIDDEN)
        self.fc4 = nn.Linear(N_HIDDEN, N_HIDDEN)
        self.out = nn.Linear(N_HIDDEN, 3 * N_STATES)  # Output policy for each state

    def forward(self, mu):
        """Forward pass through the policy network.

        Args:
            mu (torch.Tensor): Input state distribution, shape (N_STATES,).

        Returns:
            torch.Tensor: Probability distribution over actions for each state,
                shape (N_STATES, 3).
        """
        x = F.relu(self.fc1(mu))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        logits = self.out(x).view(N_STATES, 3)
        probs = F.softmax(logits, dim=1)
        return probs


# ---------------------------------------------------------------------------
# Sampling utilities
# ---------------------------------------------------------------------------

def sample_mu_batch(batch_size):
    """Sample a batch of perturbed mean-field distributions around `mu_target`.

    Each sample is slightly perturbed to maintain diversity during training.

    Args:
        batch_size (int): Number of mean-field samples to generate.

    Returns:
        torch.Tensor: Batch of mean-field distributions,
            shape (batch_size, N_STATES).
    """
    batch = []
    for _ in range(batch_size):
        mu = mu_target + pert_init_sampler()
        mu = np.clip(mu, 0.0, None)
        mu /= mu.sum()
        batch.append(mu)
    return torch.tensor(np.array(batch), dtype=torch.float32)


def sample_nu_p(pert_cn_dist_size):
    """Sample a perturbed version of the common noise distribution.

    The perturbation is centered around the estimated common noise `nu_0_hat`.

    Args:
        pert_cn_dist_size (float): Perturbation scale. If 0, returns
            `nu_0_hat` unchanged.

    Returns:
        numpy.ndarray: Perturbed and normalized noise distribution,
            shape (N_ACTIONS,).
    """
    nu_np = nu_0_hat  # Perturb the estimated distribution
    if pert_cn_dist_size > 0:
        nu_np = nu_0_hat + pert_cn_dist_sampler(pert_cn_dist_size)
        nu_np = np.clip(nu_np, 0.0, None)
        nu_np /= nu_np.sum()
    return nu_np

# ---------------------------------------------------------------------------
# Test and plotting utilities
# ---------------------------------------------------------------------------

def plots_evaluate_policy(policy_net, suffix='', prefix=''):
    """Evaluate a policy network through simulation and visualize results.

    This function simulates several realizations of the system evolution under
    a given policy network and produces plots for both the state distributions
    and the policies at selected time steps.

    Args:
        policy_net (nn.Module): Trained policy network that maps state
            distributions to action probabilities.
        suffix (str, optional): String appended to output filenames.
            Defaults to an empty string.
        prefix (str, optional): String prepended to output filenames.
            Defaults to an empty string.

    Saves:
        - PDF files with distribution and policy evolution plots.
        - PDF file showing cumulative common noise trajectories.
    """
    T = 20
    plot_steps = [0, 1, 2, 5, 10, 15, 20]
    n_realizations = 3  # Number of simulation runs

    fig, all_axes = plt.subplots(
        nrows=2 * n_realizations,
        ncols=len(plot_steps),
        figsize=(16, 7 * n_realizations),
        sharex=True,
        sharey='row'
    )

    all_common_noises = []

    for sim in range(n_realizations):
        # Initialize mean-field distribution
        mu_batch = sample_mu_batch(1)
        mu = mu_batch[0].detach().numpy()

        mus_over_time = [mu.copy()]
        policies_over_time = []

        # Track cumulative sum of common noise (starts at 0)
        common_noises = [0]

        for t in range(T + 1):
            mu_tensor = torch.tensor(mu, dtype=torch.float32).unsqueeze(0)  # (1, N_STATES)
            policy = policy_net(mu_tensor).squeeze(0)  # (N_STATES, 3)

            # Save policy and distribution at specified time steps
            if t in plot_steps:
                policies_over_time.append(policy.detach().numpy().copy())
                mus_over_time.append(mu.copy())

            if t < T:
                # Transition step
                e = np.random.choice(e_vals, p=nu_0)
                common_noises.append(common_noises[-1] + e)

                # Apply batch transition with a single noise realization
                e_batch = torch.tensor([e])
                mu_tensor_next_batch, _ = transition_noise_torch_batch(
                    mu_tensor.squeeze(0), policy, e_batch
                )
                mu_tensor_next = mu_tensor_next_batch[0]
                mu = mu_tensor_next.detach().numpy()
                mu /= mu.sum()  # Normalize distribution (safety check)

        all_common_noises.append(common_noises)

        # -------------------------------------------------------------------
        # Plot distributions and policies
        # -------------------------------------------------------------------
        for j, step in enumerate(plot_steps):
            # Distribution plot
            ax_dist = all_axes[2 * sim, j]
            ax_dist.bar(
                np.arange(N_STATES),
                mus_over_time[j + 1],  # +1 because t=0 is included
                color='blue',
                alpha=0.7,
                width=0.8,
                label='Current' if sim == 0 and step == 0 else ""
            )
            ax_dist.bar(
                np.arange(N_STATES),
                mu_target,
                fill=False,
                edgecolor='red',
                linestyle='--',
                linewidth=2,
                width=0.8,
                label='Target' if sim == 0 and step == 0 else ""
            )
            ax_dist.set_ylim(0, 1.0)
            if j == 0:
                ax_dist.set_ylabel(f"Sim {sim + 1} — Distribution")
            if sim == 0 and step == 0:
                ax_dist.legend()
            ax_dist.set_title(f"t = {step}")

            # Policy plot
            ax_pol = all_axes[2 * sim + 1, j]
            policy = np.array(policies_over_time[j])
            bottoms = np.zeros(N_STATES)
            for a in range(3):
                ax_pol.bar(
                    np.arange(N_STATES),
                    policy[:, a],
                    bottom=bottoms,
                    label=f"a={ACTIONS[a]}" if sim == 0 and step == 0 else "",
                    width=0.8,
                    alpha=0.7
                )
                bottoms += policy[:, a]
            ax_pol.set_ylim(0, 1.0)
            if j == 0:
                ax_pol.set_ylabel("Policy")
            if sim == 0 and step == 0:
                ax_pol.legend()

    plt.tight_layout()
    plt.savefig(f"{prefix}testing-simu-{sim}-distrib-and-policy-{suffix}.pdf")

    # -----------------------------------------------------------------------
    # Plot cumulative common noise trajectories
    # -----------------------------------------------------------------------
    plt.figure(figsize=(10, 4))
    for sim in range(n_realizations):
        plt.plot(range(T + 1), all_common_noises[sim], label=f"Sim {sim + 1}")
    plt.xlabel("Time")
    plt.ylabel("Cumulative Common Noise")
    plt.title("Cumulative Sum of Common Noise over Time")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{prefix}testing-simu-{sim}-common-noise-{suffix}.pdf")



# ---------------------------------------------------------------------------
# Main training loop with perturbation over common noise distributions
# ---------------------------------------------------------------------------


def train_networks(V_net, policy_net, b_size=32, n_epochs=10, Iter_v=100,
                   Iter_a=100, N_P=1, N_MC=1, pert_cn_dist_size=0):
    """Train the value and policy networks using perturbation-based updates.

    The training alternates between improving the policy network (actor step)
    and updating the value network (critic step). Perturbations of the common
    noise distribution are used to improve robustness.

    Args:
        V_net (ValueNet): Neural network estimating the value function.
        policy_net (PolicyNet): Neural network estimating the policy.
        b_size (int, optional): Batch size for mean-field samples.
            Defaults to 32.
        n_epochs (int, optional): Number of outer training epochs.
            Defaults to 10.
        Iter_v (int, optional): Number of value network updates per epoch.
            Defaults to 100.
        Iter_a (int, optional): Number of policy network updates per epoch.
            Defaults to 100.
        N_P (int, optional): Number of perturbations of the common noise
            distribution per sample. Defaults to 1.
        N_MC (int, optional): Number of Monte Carlo samples per perturbation.
            Defaults to 1.
        pert_cn_dist_size (float, optional): Scale of common noise perturbation.
            Defaults to 0.

    Returns:
        None. Training progress and loss values are logged to file and stdout.
    """
    # Create a frozen copy of the value network for target computation
    V_old = ValueNet()

    for epoch in range(n_epochs):
        start_time = time.time()

        # Freeze old value network (for Bellman target computation)
        V_old.load_state_dict(V_net.state_dict())
        V_old.eval()

        # Optimizers
        value_optimizer = torch.optim.Adam(V_net.parameters(), lr=1e-3)
        policy_optimizer = torch.optim.Adam(policy_net.parameters(), lr=1e-3)

        # -------------------------------------------------------------------
        # Improve policy network (actor update)
        # -------------------------------------------------------------------
        for i in range(Iter_a):
            policy_optimizer.zero_grad()
            mu_batch = sample_mu_batch(b_size)
            total_loss = 0

            for mu in mu_batch:
                mu_tensor = mu.unsqueeze(0)  # (1, N_STATES)
                policy = policy_net(mu_tensor).squeeze(0)  # (N_STATES, 3)

                # Sample N_P perturbations of nu_0
                nu_np_batch = np.array([
                    sample_nu_p(pert_cn_dist_size) for _ in range(N_P)
                ])  # (N_P, 3)

                # For each perturbation, sample N_MC common noise realizations
                e_batch_np = np.array([
                    np.random.choice(e_vals, size=N_MC, p=nu_np)
                    for nu_np in nu_np_batch
                ])  # (N_P, N_MC)

                e_batch_flat = e_batch_np.flatten()  # (N_P * N_MC,)

                # Apply transition for all noise samples in batch
                mu_nexts, costs = transition_noise_torch_batch(
                    mu_tensor.squeeze(0), policy, e_batch_flat
                )  # (N_P * N_MC, N_STATES)

                # Compute rewards and next-state values
                rewards = -costs
                values = rewards + gamma * V_old(mu_nexts)

                # Compute expected value for each perturbation
                values = values.view(N_P, N_MC)
                avg_vals = values.mean(dim=1)

                # Policy objective: maximize minimum expected return
                min_val = avg_vals.min()
                total_loss -= min_val

            # Normalize and update
            total_loss /= b_size
            total_loss.backward()
            policy_optimizer.step()

            if epoch == 0 and i == 0:
                print(f"[Initialization] Policy NN: Value Loss: {total_loss.item():.2E}")
                logging.info(f"[Initialization] Policy NN: Value Loss: {total_loss.item():.2E}")

        print(f"[Epoch {epoch + 1}] Policy NN: Value Loss: {total_loss.item():.2E}")
        logging.info(f"[Epoch {epoch + 1}] Policy NN: Value Loss: {total_loss.item():.2E}")

        # -------------------------------------------------------------------
        # Improve value network (critic update)
        # -------------------------------------------------------------------
        for i in range(Iter_v):
            mu_batch = sample_mu_batch(b_size)
            value_optimizer.zero_grad()
            loss = 0

            for mu in mu_batch:
                mu_tensor = mu.unsqueeze(0)  # (1, N_STATES)
                policy = policy_net(mu_tensor).squeeze(0)  # (N_STATES, 3)

                # Create all perturbed noise distributions in batch
                nu_np_batch = np.array([
                    sample_nu_p(pert_cn_dist_size) for _ in range(N_P)
                ])  # (N_P, 3)

                # For each nu_p, sample N_MC common noise values
                e_batch_np = np.array([
                    np.random.choice(e_vals, size=N_MC, p=nu_np_batch[i])
                    for i in range(N_P)
                ])  # (N_P, N_MC)

                # Flatten noise samples and convert to tensor
                e_flat = e_batch_np.flatten()
                e_flat_tensor = torch.tensor(e_flat, dtype=torch.int64)

                # Apply transition function
                mu_nexts_flat, costs_flat = transition_noise_torch_batch(
                    mu_tensor.squeeze(0), policy, e_flat_tensor
                )

                # Compute target values
                rewards_flat = -costs_flat
                values_flat = rewards_flat + gamma * V_old(mu_nexts_flat)

                # Average values across Monte Carlo samples
                values = values_flat.view(N_P, N_MC)
                avg_vals = values.mean(dim=1)
                min_val = avg_vals.min()

                # Value loss (Bellman residual)
                v_pred = V_net(mu_tensor)
                loss += (v_pred - min_val).pow(2)

            # Normalize and update
            loss /= b_size
            loss.backward()
            value_optimizer.step()

            if epoch == 0 and i == 0:
                print(f"[Epoch {epoch}] Value NN: Value Loss: {loss.item():.2E}")
                logging.info(f"[Epoch {epoch}] Value NN: Value Loss: {loss.item():.2E}")

        print(
            f"[Epoch {epoch + 1}] Value NN: Value Loss: {loss.item():.2e}, "
            f"time: {time.time() - start_time:.4f} seconds"
        )
        logging.info(
            f"[Epoch {epoch + 1}] Value NN: Value Loss: {loss.item():.2e}, "
            f"time: {time.time() - start_time:.4f} seconds"
        )

# ---------------------------------------------------------------------------
# Training Hyperparameters
# ---------------------------------------------------------------------------

b_size = 8             # Batch size for mean-field samples
n_epochs = 20          # Number of epochs
Iter_v = 500           # Number of value network updates per epoch
Iter_a = 500           # Number of policy network updates per epoch
N_P = 10               # Number of perturbed common noise distributions
N_MC = 5               # Number of Monte Carlo samples per perturbation
pert_cn_dist_sizes = [ # Range of perturbation magnitudes for robustness testing
    0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
    1.0, 1.1, 1.2
]


# ---------------------------------------------------------------------------
# Policy Evaluation under Robustness
# ---------------------------------------------------------------------------

"""## Testing value robustness with deterministic initial distribution"""


def compute_value(policy_net, dist_noise, n_sim_eval, T):
    """Evaluate a trained policy under a given noise distribution.

    Simulates multiple trajectories using the trained policy and a fixed
    noise distribution, and computes the average discounted return.

    Args:
        policy_net (PolicyNet): Trained policy network to be evaluated.
        dist_noise (np.ndarray): Probability distribution over common noises.
        n_sim_eval (int): Number of Monte Carlo simulation runs.
        T (int): Time horizon for each simulation.

    Returns:
        float: Estimated average value (expected discounted reward).
    """
    avg_val = 0

    for sim in range(n_sim_eval):
        # Initialize mean-field distribution
        mu_batch = sample_mu_batch(1)
        mu = mu_batch[0].detach().numpy()

        value = 0

        for t in range(T + 1):
            mu_tensor = torch.tensor(mu, dtype=torch.float32).unsqueeze(0)  # (1, N_STATES)
            policy = policy_net(mu_tensor).squeeze(0)  # (N_STATES, 3)

            if t < T:
                # Draw a noise realization from the given distribution
                e_idx = np.random.multinomial(1, dist_noise).argmax()
                e = e_vals[e_idx]

                # Compute next state and cost for the sampled noise
                e_batch = torch.tensor([e])
                mu_next_batch, cost_batch = transition_noise_torch_batch(
                    mu_tensor.squeeze(0), policy, e_batch
                )

                cost = cost_batch[0]
                mu_next = mu_next_batch[0]

                # Normalize next mean-field distribution
                mu = mu_next.detach().numpy()
                mu /= mu.sum()

                # Accumulate discounted return
                value += -gamma**t * cost.detach().numpy()

        avg_val += value

    avg_val /= n_sim_eval

    print(f"Policy evaluation with nu_0: Value (to be max): {avg_val.item():.2E}")
    logging.info(f"Policy evaluation with nu_0: Value (to be max): {avg_val.item():.2E}")
    return avg_val


# ---------------------------------------------------------------------------
# Main Experiment Loop (multiple seeds and perturbation levels)
# ---------------------------------------------------------------------------

T = 20             # Time horizon
n_sim_eval = 10000 # Number of evaluation simulations per policy

# Seeds for reproducibility
seeds = [1, 2, 3, 4, 5, 6, 7, 8]
values_all_seeds = []

for seed in seeds:
    # Set random seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    print("\n\n========================================")
    print(f"seed = {seed}")
    logging.info("\n\n========================================")
    logging.info(f"seed = {seed}")

    prefix = f'seed{seed}-'
    values = []
    V_nets, policy_nets = [], []

    # -----------------------------------------------------------------------
    # Training for each perturbation level
    # -----------------------------------------------------------------------
    for pert_cn_dist_size in pert_cn_dist_sizes:
        print("\n\n========================================")
        print(f"pert_cn_dist_size = {pert_cn_dist_size}")
        logging.info("\n\n========================================")
        logging.info(f"pert_cn_dist_size = {pert_cn_dist_size}")

        # Initialize networks
        V_net = ValueNet()
        policy_net = PolicyNet()

        # Train value and policy networks
        train_networks(V_net, policy_net, b_size, n_epochs, Iter_v,
                       Iter_a, N_P, N_MC, pert_cn_dist_size)

        V_nets.append(V_net)
        policy_nets.append(policy_net)

    # -----------------------------------------------------------------------
    # Policy Evaluation
    # -----------------------------------------------------------------------
    plots_evaluate_policy(policy_net, 'trained', prefix=prefix)

    for pert_cn_dist_size, policy_net in zip(pert_cn_dist_sizes, policy_nets):
        print("\n\n----------------------------------------")
        print(f"pert_cn_dist_size = {pert_cn_dist_size}")
        logging.info("\n\n----------------------------------------")
        logging.info(f"pert_cn_dist_size = {pert_cn_dist_size}")

        val = compute_value(policy_net, nu_0, n_sim_eval, T)
        values.append(val)

    values_all_seeds.append(values)

    print(f"values = {values}")
    logging.info(f"values = {values}")

    # -----------------------------------------------------------------------
    # Save Results
    # -----------------------------------------------------------------------
    nnfile_name = prefix + 'data_final.npz'
    np.savez(
        nnfile_name,
        pert_cn_dist_sizes=pert_cn_dist_sizes,
        values=values
    )

    # -----------------------------------------------------------------------
    # Plot Value vs Perturbation
    # -----------------------------------------------------------------------
    plt.figure(figsize=(8, 5))
    plt.plot(pert_cn_dist_sizes, values, color='blue', marker='x', linestyle='-', label='Values')
    plt.xlabel('Perturbation Size')
    plt.ylabel('Value')
    plt.title('Effect of Common Noise Perturbation')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(prefix + "comparison.pdf")
    plt.close('all')

    # -----------------------------------------------------------------------
    # Timing Information
    # -----------------------------------------------------------------------
    elapsed = time.time() - start_time_beginning
    hours, rem = divmod(elapsed, 3600)
    minutes, seconds = divmod(rem, 60)

    print(f"Total time: {int(hours)}h {int(minutes)}m {seconds:.2f}s")
    logging.info(f"Total time: {int(hours)}h {int(minutes)}m {seconds:.2f}s")


# ---------------------------------------------------------------------------
# Aggregate Results across Seeds
# ---------------------------------------------------------------------------

values_array = np.stack(values_all_seeds, axis=0)  # (N_seeds, N_points)
values_mean = np.mean(values_array, axis=0)
values_std = np.std(values_array, axis=0)
values_std = values_std / np.sqrt(len(values_array[0]))  # Standard error of the mean

# ---------------------------------------------------------------------------
# Summary Plot across Seeds
# ---------------------------------------------------------------------------
plt.figure(figsize=(8, 5))

# Reference (non-robust) baseline
value_NR_mean = values_mean[0]
plt.axhline(y=value_NR_mean, color='red', lw=2, linestyle='--', label='NR Value (mean)')

# Mean value curve with confidence interval
plt.plot(pert_cn_dist_sizes, values_mean, color='blue', marker='x', linestyle='-', label='Values (mean)')
plt.fill_between(
    pert_cn_dist_sizes,
    values_mean - values_std,
    values_mean + values_std,
    color='blue', alpha=0.2, label='Values ± std'
)

plt.xlabel('Perturbation Size')
plt.ylabel('Value')
plt.legend()
plt.grid(True, ls="--")
plt.tight_layout()
plt.savefig("comparison_multi_seed_notitle.pdf")
