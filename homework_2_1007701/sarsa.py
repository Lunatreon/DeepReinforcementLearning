import MonteCarloControl
from collections import defaultdict
from homework_1_1007701.Task3 import task3Gridworld
from matplotlib import pyplot as plt

def sarsa(env, Q, actions, steps=100, alpha=0.1, gamma=0.9, epsilon=0.1, printing=False):
    state = env.reset()
    action = MonteCarloControl.epsilon_greedy(state, Q, actions, epsilon)
    G = 0

    for step in range(steps):
        next_state, reward, done = env.step(action)
        if printing:
            print(f"Step: {step}, State: {state}, Action: {action}, Reward: {reward}, Next State: {next_state}, Done: {done}")

        if done:
            target = reward
        else:
            next_action = MonteCarloControl.epsilon_greedy(next_state, Q, actions, epsilon)
            target = reward + gamma * Q[next_state, next_action]

        Q[state, action] += alpha * (target - Q[state, action])
        G += gamma ** step * reward
        if done:
            break
        state = next_state
        action = next_action
    return Q, G

def q_learning(env, Q, actions, steps=100, alpha=0.1, gamma=0.9, epsilon=0.1, printing=False):
    state = env.reset()
    action = MonteCarloControl.epsilon_greedy(state, Q, actions, epsilon)
    G = 0

    for step in range(steps):
        next_state, reward, done = env.step(action)
        if printing:
            print(f"Step: {step}, State: {state}, Action: {action}, Reward: {reward}, Next State: {next_state}, Done: {done}")
        

        if done:
            target = reward
        else:
            next_action = MonteCarloControl.epsilon_greedy(next_state, Q, actions, epsilon)
            target = reward + gamma * max(Q[next_state, a] for a in actions)

        Q[state, action] += alpha * (target - Q[state, action])
        G += gamma ** step * reward
        if done:
            break
        state = next_state
        action = next_action
    return Q, G

if __name__ == "__main__":
    env = task3Gridworld(width=8, height=8)
    env.render()
    Q_sarsa = defaultdict(lambda: 0)

    actions = [0, 1, 2, 3]  # Up, Down, Left, Right
    sarsa_returns = []
    print("Running SARSA...")
    for episode in range(100):
        printing = True if episode <= 5 else False
        Q, G = sarsa(env, Q_sarsa, actions, steps=100, alpha=0.1, gamma=0.9, epsilon=0.1, printing=printing)
        sarsa_returns.append(G)

    Q_q_learning = defaultdict(lambda: 0)
    q_learning_returns = []
    print("Running Q-learning...")
    for episode in range(100):
        printing = True if episode <= 5 else False
        Q, G = q_learning(env, Q_q_learning, actions, steps=100, alpha=0.1, gamma=0.9, epsilon=0.1, printing=printing)
        q_learning_returns.append(G)

    episodes = range(1, len(sarsa_returns) + 1)

    plt.plot(episodes, sarsa_returns, label="SARSA")
    plt.plot(episodes, q_learning_returns, label="Q-learning")
    plt.xlabel("Episode")
    plt.ylabel("Discounted return $G_0$")
    plt.legend()

    plt.savefig("sarsa_vs_q_learning.png")
    plt.show()