# Model-Based vs Model-Free Reinforcement Learning: Q-Learning vs Dyna-Q

An experimental study comparing **Q-Learning and Dyna-Q** using MATLAB, investigating how simulated planning influences learning efficiency, convergence speed, and sample complexity in a GridWorld environment.

## Overview

Reinforcement Learning (RL) enables an agent to learn optimal behavior by interacting with an environment and receiving feedback through rewards and penalties.

This project explores the differences between two reinforcement learning approaches:

- **Q-Learning:** A model-free reinforcement learning algorithm that learns action values directly from environmental interactions.
- **Dyna-Q:** A model-based reinforcement learning algorithm that combines direct Q-learning updates with simulated planning using an internally learned environment model.

The primary objective is to investigate whether incorporating simulated experience through Dyna-Q can improve sample efficiency and accelerate learning compared with standard Q-Learning.

## Objectives

- Implement tabular Q-Learning and Dyna-Q algorithms.
- Develop a custom GridWorld environment with obstacles and a terminal goal state.
- Investigate the impact of different planning-step configurations.
- Compare learning efficiency and convergence behavior.
- Evaluate sample complexity in terms of real environment interactions.
- Analyze the relationship between planning effort and learning performance.

## Environment Configuration

| Parameter | Value |
|---|---:|
| Environment | GridWorld |
| Grid dimensions | 10 × 10 |
| Number of states | 100 |
| Number of actions | 4 |
| Start state | 1 |
| Goal state | 100 |
| Learning rate (α) | 0.1 |
| Discount factor (γ) | 0.95 |
| Exploration rate (ε) | 0.1 |
| Independent runs | 30 |
| Episodes per run | 200 |
| Maximum steps per episode | 500 |
| Planning configurations | 0, 5, 10, 20, 50 |

### Reward Structure

- Goal reached: +20
- Every other transition: -1
- Obstacle collision: Agent remains in its current state.

The environment uses deterministic transitions and a fixed obstacle configuration.

## Algorithms

### 1. Q-Learning

Q-Learning is a model-free temporal-difference learning algorithm.

It updates its action-value function using:

\[
Q(s,a) \leftarrow Q(s,a)+\alpha
\left[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\right]
\]

The agent learns exclusively through actual environment interactions.

### 2. Dyna-Q

Dyna-Q extends Q-Learning by incorporating an internal model of the environment.

It performs two types of updates:

1. **Direct RL Update:** Updates the Q-table using an actual environment transition.
2. **Planning Update:** Samples previously observed state-action pairs from the learned model and performs simulated Q-value updates.

The planning configurations evaluated in this project are:

| Planning Steps | Algorithm |
|---:|---|
| 0 | Standard Q-Learning |
| 5 | Dyna-Q |
| 10 | Dyna-Q |
| 20 | Dyna-Q |
| 50 | Dyna-Q |

This allows the impact of simulated planning on learning performance to be investigated.

## Experimental Results

Experiments were conducted across 30 independent runs, with 200 episodes per run.

### 1. Learning Efficiency

Measures the average number of steps required to reach the goal during each episode.

**[FIGURE PLACEHOLDER: Learning Efficiency Comparison]**

### 2. Sample Complexity

Evaluates cumulative reward against the number of real environment interactions.

| Planning Steps | Average Real Interactions |
|---:|---:|
| 0 | 16,752 |
| 5 | 6,758.8 |
| 10 | 5,617.8 |
| 20 | 5,171.3 |
| 50 | 4,778.2 |

**[FIGURE PLACEHOLDER: Sample Complexity Comparison]**

The reported results show that increasing the number of planning steps reduces the number of real environment interactions required across the evaluated configurations.

### 3. Planning Performance

Compares the average reward over the final 20 episodes.

| Planning Steps | Average Final Reward |
|---:|---:|
| 0 | 0.58833 |
| 5 | 0.71333 |
| 10 | 0.73167 |
| 20 | 0.56333 |
| 50 | 0.83667 |

**[FIGURE PLACEHOLDER: Planning Steps vs Average Final Reward]**

The results indicate that planning performance is not strictly monotonic. More planning updates do not necessarily produce better rewards in every configuration.

### 4. Goal Achievement Success Rate

| Planning Steps | Success Rate |
|---:|---:|
| 0 | 100% |
| 5 | 100% |
| 10 | 100% |
| 20 | 100% |
| 50 | 100% |

**[FIGURE PLACEHOLDER: Success Rate Comparison]**

All configurations achieved a 100% success rate over the final evaluation window.

This suggests that both algorithms successfully learned to navigate the deterministic environment, making convergence speed and sample efficiency more informative comparison metrics than final success rate alone.

### 5. Convergence Analysis

Convergence was evaluated using a rolling window of 10 episodes, with a threshold of 90% average success.

| Algorithm | Convergence Episode |
|---|---:|
| Q-Learning | 7 |
| Dyna-Q (10 Planning Steps) | 2 |

**[FIGURE PLACEHOLDER: Q-Learning vs Dyna-Q Convergence]**

Dyna-Q reached the defined convergence threshold earlier than standard Q-Learning in the reported experiment.

## Key Observations

1. Dyna-Q with 10 planning steps reached the 90% success threshold earlier than standard Q-Learning.
2. Increasing planning steps reduced the reported number of real environment interactions.
3. Dyna-Q with 50 planning steps achieved the highest reported average final reward.
4. Planning performance was not strictly monotonic, demonstrating that additional simulated updates do not guarantee better learning performance.
5. All configurations eventually achieved 100% success in the evaluated deterministic environment.

**Important:** These results describe the tested environment and hyperparameter settings. They do not establish that Dyna-Q universally outperforms Q-Learning.

## Visualizations

The project includes:

- Learning efficiency curves.
- Sample complexity comparisons.
- Planning-based performance analysis.
- Goal achievement success-rate curves.
- Planning-step sensitivity analysis.
- Learned policy visualization.
- Direct Q-Learning vs Dyna-Q comparison charts.

**[FIGURE PLACEHOLDER: Learned GridWorld Policy]**

## Project Structure

```text
dyna-q-vs-q-learning/
│
├── README.md
├── LICENSE
├── .gitignore
│
├── src/
│   └── DynaQ_Comparative_Analysis.m
│
├── results/
│   ├── figures/
│   └── experiment_summary.md
│
└── docs/
    └── methodology.md
```

## Installation and Execution

### Prerequisites

- MATLAB
- Basic familiarity with reinforcement learning concepts

No external MATLAB toolboxes are required for the core implementation.

### Running the Project

1. Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/dyna-q-vs-q-learning.git
```

2. Navigate to the project directory:

```bash
cd dyna-q-vs-q-learning
```

3. Open MATLAB.

4. Navigate to the `src` directory.

5. Execute:

```matlab
DynaQ_Comparative_Analysis
```

The script performs the experiments, generates visualizations, and displays the evaluation tables.

## Future Improvements

- Introduce stochastic state transitions to investigate robustness under uncertainty.
- Experiment with dynamically generated obstacle configurations.
- Evaluate scalability using larger GridWorld environments.
- Investigate the effect of inaccurate learned environment models.
- Compare computational overhead against real environment sample efficiency.
- Explore additional reinforcement learning algorithms such as SARSA and prioritized sweeping.
- Extend the experiments to continuous or more complex environments.

## Technologies Used

- MATLAB
- Reinforcement Learning
- Q-Learning
- Dyna-Q
- Model-Based Reinforcement Learning
- Temporal-Difference Learning
- Statistical Analysis
- Data Visualization

## Author

**Manu Sharma**

Machine Learning | Reinforcement Learning | MATLAB

[GitHub Profile](https://github.com/ClusterClassifier)

---

If you find this project useful or interesting, consider giving the repository a star!
