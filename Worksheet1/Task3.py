if __package__:
    from . import task2
else:
    import task2

class task3Gridworld(task2.GridWorld):
    def get_states(self):
        states = []
        for y in range(self.height):
            for x in range(self.width):
                if self.grid[y][x] != -1:  # Exclude walls
                    states.append((x, y))
        return states

    def is_terminal(self, state):
        x, y = state
        cell = self.get_cell(x, y)
        return cell == 2 or cell == -2  # Terminal if it's a goal or kill cell

    def trans(self, state, action):
        if self.is_terminal(state):
            return state  # No transition from terminal states

        x, y = state
        if action == 0:  # Up
            new_position = (x, y - 1)
        elif action == 1:  # Down
            new_position = (x, y + 1)
        elif action == 2:  # Left
            new_position = (x - 1, y)
        elif action == 3:  # Right
            new_position = (x + 1, y)
        else:
            raise ValueError("Invalid action")

        if 0 <= new_position[0] < self.width and 0 <= new_position[1] < self.height and self.get_cell(*new_position) != -1:
            return new_position
        else:
            return state  # Return current state if the move is invalid

    def reward(self, state):
        x, y = state
        cell = self.get_cell(x, y)
        if cell == 0:
            return 0
        elif cell == 1:
            return -1
        elif cell == -2:
            return -5
        elif cell == 2:
            return 10
        else:
            return 0  # Default reward for other cells

    def value_iteration(self, gamma=0.9, theta=1e-6):
        states = self.get_states()
        V = {state: 0 for state in states}

        while True:
            delta = 0
            for state in states:
                if self.is_terminal(state):
                    continue

                action_values = []
                for action in range(4):  # Assuming 4 actions: up, down, left, right
                    next_state = self.trans(state, action)
                    r = self.reward(next_state)
                    action_values.append(r + gamma * V[next_state])

                v = V[state]
                V[state] = max(action_values)
                delta = max(delta, abs(v - V[state]))

            if delta < theta:
                break

        return V

    def policy_extraction(self, V, gamma=0.9):
        states = self.get_states()
        policy = {}

        for state in states:
            if self.is_terminal(state):
                policy[state] = None  # No action for terminal states
                continue

            action_values = []
            for action in range(4):  # Assuming 4 actions: up, down, left, right
                next_state = self.trans(state, action)
                r = self.reward(next_state)
                action_values.append(r + gamma * V[next_state])

            best_action = max(range(4), key=lambda a: action_values[a])
            policy[state] = best_action

        return policy

    def render_policy(self, policy):
        arrows = {0: "^", 1: "v", 2: "<", 3: ">"}

        for y in range(self.height):
            for x in range(self.width):
                cell = self.get_cell(x, y)

                if cell == -1:
                    symbol = "#"
                elif cell == -2:
                    symbol = "X"
                elif cell == 2:
                    symbol = "G"
                else:
                    action = policy[(x, y)]
                    symbol = arrows[action] if action is not None else "."

                print(symbol, end=" ")

            print()


if __name__ == "__main__":
    env = task3Gridworld(width=3, height=1)

    # Replace the random map with a known test map.
    env.grid = [[0, 0, 2]]
    env.grid_initState = [row[:] for row in env.grid]
    env.reset()

    V = env.value_iteration(gamma=0.9)
    policy = env.policy_extraction(V, gamma=0.9)

    for state in env.get_states():
        print(
            f"State {state}: "
            f"value={V[state]:.3f}, action={policy[state]}"
        )

    env = task3Gridworld()
    V = env.value_iteration()
    policy = env.policy_extraction(V)

    env.render()
    print("\nPolicy:")
    env.render_policy(policy)

    state = env.reset()
    G = 0.0
    gamma = 0.9

    for step in range(100):
        action = policy[state]
        next_state, r, terminated = env.step(action)

        print(
            f"{state} -- action {action} --> {next_state}, "
            f"reward={r}, terminal={terminated}"
        )

        G += r * gamma ** step
        state = next_state

        if terminated:
            print(f"Terminated at step {step + 1} with total discounted reward G={G:.3f}")
            break

    print("Actual discounted return:", G)
    print("Predicted value:", V[(0, 0)])