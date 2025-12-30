import pygame
import random
import numpy as np

## pygame initialize
pygame.init()

width = 300
height = 300
grid_size = 5
cell_size = width // grid_size
fps = 5

## colors for grid 
white = (255,255,255)
green = (0,255,0)
red = (255,0,0)
black = (0,0,0)

## Actions for game
up = (0,-1)
down = (0,1)
left = (-1,0)
right =(1,0)
actions = [up,down,left,right]

## seting to display

win = pygame.display.set_mode((width,height))
pygame.display.set_caption("Snake Q-Learning - Small Grid")
font = pygame.font.SysFont(None,24)

## food
class Food:
    def __init__(self):
        self.position = (random.randint(0,grid_size - 1), random.randint(0,grid_size-1))
       
    def randomize(self):
        self.position = (random.randint(0,grid_size - 1), random.randint(0,grid_size-1))

## Snake Class 
class Snake:
    def __init__(self):
        self.positions = [(2,2)]
        self.direction= random.choice(actions)
        
    def move(self, action):
        self.direction = action
        head_x, head_y = self.positions[0]
        dir_x, dir_y = self.direction
        new_head = (head_x + dir_x, head_y + dir_y)
        self.positions = [new_head] + self.positions[:-1]  
    def grow(self):
        tail = self.positions[-1]
        self.positions.append(tail)
    def collision(self):
        head = self.positions[0]
        return (
            head in self.positions[1:] or
            head[0] < 0 or head[0] >= grid_size or
            head[1] < 0 or head[1] >= grid_size
         )
         
## Initializes Q-Table
q_table = np.zeros((grid_size, grid_size,4))


alpha = 0.1 ## Learning Rate
gamma = 0.9 ## Discount Factor
epsilon = 0.2 ## Exploration Rate
num_episodes = 50 

## get current state
def get_state(snake):
    return snake.positions[0]
    
def get_reward(snake, food):
    if snake.positions[0] == food.position:
        return 10
    elif snake.collision():
        return -100
    else:
        return -1
        
        
## Main Training Loop
clock = pygame.time.Clock()

for episode in range(1, num_episodes + 1):
    snake = Snake()
    food = Food()
    done = False
    total_reward = 0
    
    while not done:
        clock.tick(fps)
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()
        current_state = get_state(snake)
        
        if random.uniform(0,1) < epsilon:
            action_idx = random.randint(0,3)
            
        else:
            action_idx = np.argmax(q_table[current_state[0], current_state[1]]) 
        action  = actions[action_idx]
        snake.move(action)
        
        reward =get_reward(snake,food)
        total_reward += reward
        
        next_state = get_state(snake)
        
        
        if 0 <= next_state[0] < grid_size and 0 <= next_state[1] < grid_size:
            q_table[current_state[0], current_state[1], action_idx] = q_table[current_state[0], current_state[1], action_idx]
            
            
        if snake.positions[0] == food.position:
            snake.grow()
            food.randomize()
            
        ## Draw Everything
        win.fill(white)
        for i in range(grid_size):
            for j in range(grid_size):
                pygame.draw.rect(win,black,(i * cell_size, j * cell_size, cell_size,  cell_size),1)
                
                
        for pos in snake.positions:
            pygame.draw.rect(win,green, (pos[0]*cell_size,pos[1]*cell_size,cell_size,cell_size))
            label = font.render("Snake", True,black)
            
            win.blit(label,(pos[0]*cell_size + 5, pos[1] * cell_size + 5))
            
        pygame.draw.rect(win,red,(food.position[0] * cell_size, food.position[1] * cell_size, cell_size, cell_size))
        label = font.render("Food", True, black)
        win.blit(label, (food.position[0]*cell_size + 5, food.position[1]*cell_size + 5))
        pygame.display.update()
        
        if snake.collision():
            done = True
            
    print(f"Episode {episode} finished with Total Reward {total_reward}")