from collections import defaultdict
import random
from pathlib import Path
import sys

# Support running this file directly as well as with python -m.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Worksheet1.Task3 import task3Gridworld


actions = [0, 1, 2, 3]  # Assuming 4 actions: up, down, left, right

def epsilon_greedy(state, Q, actions, epsilon=0.1):
    if random.random() < epsilon:
        return random.choice(actions)  # Explore: choose a random action
    else:
        best_value = max(Q[state, a] for a in actions)
        best_actions = [a for a in actions if Q[state, a] == best_value]
        return random.choice(best_actions)  # Exploit: choose the best action

def generate_episode(env, Q, actions, epsilon=0.1, max_steps=100):
    episode = []
    state = env.reset()
    done = False
    
    for _ in range(max_steps):
        action = epsilon_greedy(state, Q, actions, epsilon)
        next_state, reward, done = env.step(action)
        episode.append((state, action, reward))
        state = next_state
        
        if done:
            break
            
    return episode, done

def calculate_returns(episode, gamma=0.9):
    returns = []
    G = 0
    for state, action, reward in reversed(episode):
        G = reward + gamma * G
        returns.insert(0, (state, action, G))
    return returns

def update_Q(returns, Q, Returns):
    visited_state_actions = set()
    for state, action, G in returns:
        if (state, action) not in visited_state_actions:
            visited_state_actions.add((state, action))
            Returns[state, action].append(G)
            Q[state, action] = sum(Returns[state, action]) / len(Returns[state, action])

def monte_carlo_control(env, actions, episodes=1000, gamma=0.9, epsilon=0.1):
    Q = defaultdict(lambda: 0)
    Returns = defaultdict(lambda: [])
    for _ in range(episodes):
        episode, terminated = generate_episode(env, Q, actions, epsilon)
        if terminated:
            returns = calculate_returns(episode, gamma)
            update_Q(returns, Q, Returns)

    return Q, Returns

Q = defaultdict(lambda: 0)
Returns = defaultdict(lambda: [])
if __name__ == "__main__":
    env = task3Gridworld(width=5, height=5)
    env.render()
    Q, Returns = monte_carlo_control(env, actions, episodes=1000, gamma=0.9, epsilon=0.1)

    episode, terminated = generate_episode(env, Q, actions, epsilon=0.0)
    print("Generated Episode:")
    print(episode)