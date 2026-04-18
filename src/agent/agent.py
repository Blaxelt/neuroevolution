class Agent:
    def __init__(self, name, position=(640, 360), velocity=(1, 1), color="blue"):
        self.name = name
        self.position = position
        self.velocity = velocity
        self.color = color

    def move(self):
        # Update position based on velocity
        self.position = (self.position[0] + self.velocity[0], 
                         self.position[1] + self.velocity[1])
        
    def update_velocity(self, new_velocity):
        self.velocity = new_velocity
        