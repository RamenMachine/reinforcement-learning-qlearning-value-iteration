# Reinforcement Learning — Q-Learning & Value Iteration

Q-learning and value iteration RL agents trained in gridworld and Pacman environments, implementing core MDP algorithms from scratch.

## What I Built
Implemented Value Iteration (model-based, exact) and Q-learning (model-free, online) agents for the UC Berkeley reinforcement learning project. Tested on GridWorld, Crawler (continuous control), and Pacman environments.

## What I Learned
- MDP components: states S, actions A, transition P(s'|s,a), reward R, discount γ
- Value Iteration: Bellman backup V(s) ← maxₐ Σ P(s'|s,a)[R + γV(s')]. Exact but needs model
- Q-Learning: Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') − Q(s,a)]. Model-free TD learning
- Epsilon-greedy exploration: ε-random to explore, (1−ε)-greedy to exploit
- Discount factor γ: near 1 = far-sighted agent, near 0 = myopic agent

## Skills & Tools Used
`Python` `reinforcement-learning` `q-learning` `value-iteration` `mdp` `temporal-difference`

## Results
- Value Iteration: optimal policy in GridWorld after 100 iterations (γ=0.9)
- Q-Learning: Pacman achieves 75% win rate after 2000 training episodes
- Approximate Q-learning with features: 78% win rate on fullClassic layout

## Real-World Applicability
Q-learning (and its deep variant DQN) powers game-playing AI (AlphaGo's Monte Carlo Tree Search uses value functions). Value iteration underlies robotic motion planning with known dynamics.

## How to Run
```bash
python gridworld.py -a value -i 100 -g MazeGrid
python gridworld.py -a q -k 100
python pacman.py -p PacmanQAgent -x 2000 -n 2010 -l smallGrid
```
