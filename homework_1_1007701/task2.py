
# -1 = wall
# -2 = kill
# 2 = goal
# 1 = mud
# 0 = empty space
import random
from turtle import width


class GridWorld:
    def __init__(self, width=6, height=6):
        random.seed(161)  # Set a fixed seed for reproducibility
        self.width = width
        self.height = height
        self.grid = [[0 for _ in range(width)] for _ in range(height)]
        #place some walls randomly, coins, kill cells, and goal cells in the grid

        goal_x, goal_y = (0, 0)
        while (goal_x, goal_y) == (0, 0):
            goal_x = random.randint(0, width - 1)
            goal_y = random.randint(0, height - 1)
        if self.grid[goal_y][goal_x] == 0 and (goal_x, goal_y) != (0, 0):
            self.grid[goal_y][goal_x] = 2 

        for _ in range(width * height // 10):  # Place walls randomly
            x, y = random.randint(0, width - 1), random.randint(0, height - 1)
            if self.grid[y][x] == 0 and (x, y) != (0, 0):
                self.grid[y][x] = -1
        for _ in range(width * height // 20):  # Place mud cells randomly
            x, y = random.randint(0, width - 1), random.randint(0, height - 1)
            if self.grid[y][x] == 0 and (x, y) != (0, 0):
                self.grid[y][x] = 1
        for _ in range(width * height // 20):  # Place kill cells randomly
            x, y = random.randint(0, width - 1), random.randint(0, height - 1)
            if self.grid[y][x] == 0 and (x, y) != (0, 0):
                self.grid[y][x] = -2       

        self.grid_initState = [row[:] for row in self.grid]  # Store the initial state of the grid
        self.agent_position = (0, 0)  # Starting position of the agent
    def reset(self):
        self.agent_position = (0, 0)
        self.grid = [row[:] for row in self.grid_initState]  # Reset the grid to its initial state
        return self.agent_position

    def set_cell(self, x, y, value):
        if 0 <= x < self.width and 0 <= y < self.height:
            self.grid[y][x] = value
        else:
            raise ValueError("Cell coordinates out of bounds")

    def get_cell(self, x, y):
        if 0 <= x < self.width and 0 <= y < self.height:
            return self.grid[y][x]
        else:
            raise ValueError("Cell coordinates out of bounds")

    def render(self):
        for y in range(self.height):
            for x in range(self.width):
                if (x, y) == self.agent_position:
                    print('A', end=' ')
                elif self.grid[y][x] == -1:
                    print('#', end=' ')
                elif self.grid[y][x] == 1:
                    print('M', end=' ')
                elif self.grid[y][x] == -2:
                    print('X', end=' ')
                elif self.grid[y][x] == 2:
                    print('G', end=' ')
                else:
                    print(self.grid[y][x], end=' ')
            print()

    def step(self, action):
        x, y = self.agent_position
        if action == 0: # Up
            new_position = (x, y - 1)
        elif action == 1: # Down
            new_position = (x, y + 1)
        elif action == 2: # Left
            new_position = (x - 1, y)
        elif action == 3: # Right
            new_position = (x + 1, y)
        else:
            raise ValueError("Invalid action")

        if 0 <= new_position[0] < self.width and 0 <= new_position[1] < self.height:
            self.agent_position = new_position
            if self.get_cell(*new_position) == -1:
                return new_position, -1, False  # Return new position, reward, and if terminated
        else:
            return self.agent_position, -1, False

        if self.get_cell(*self.agent_position) == 0:
            return new_position, 0, False  # Return new position, reward, and if terminated
        elif self.get_cell(*self.agent_position) == 1:
            return new_position, -1, False  # Return new position, reward, and if terminated
        elif self.get_cell(*self.agent_position) == -2:
            return new_position, -5, True   # Return new position, reward, and if terminated
        elif self.get_cell(*self.agent_position) == 2:
            return new_position, 10, True   # Return new position, reward, and if terminated


if __name__ == "__main__":
    import os
    # this class should be yours
    env = GridWorld()
    S = env.reset()
    G = 0
    gamma = 1
    t = 0
    # you might need to adjust the mappings to fit your Gridworld implementation
    directions = {'w': 0, 'a': 2, 's': 1, 'd': 3}
    while True:
        os.system("clear") # if you're on windows use "cls"
        env.render()
        print("Return: ", G)
        d = input("Enter Action: ").strip()
        if d not in directions:
            continue
        A = directions[d]
        S, R, termination = env.step(A)
        G += gamma ** t * R
        t += 1
        if termination:
            break
    env.render()
    print("Final Return: ", G)
