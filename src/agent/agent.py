class Agent:
    def __init__(self, name):
        self.name = name
        self.position = (640, 360)  # Starting position (x, y)
        self.velocity = (1, 1)
    
    def update_pos(self):
        # Update position based on velocity
        self.position = (self.position[0] + self.velocity[0], 
                         self.position[1] + self.velocity[1])
        
    def update_velocity(self, new_velocity):
        self.velocity = new_velocity
        