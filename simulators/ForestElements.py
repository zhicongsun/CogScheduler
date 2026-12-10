import numpy as np

from simulators.Element import Element


class Tree(Element):
    def __init__(self, alpha, beta, position=None, numeric_id=None, model='exponential'):
        Element.__init__(self)

        self.healthy = 0
        self.on_fire = 1
        self.burnt = 2

        self.state = self.healthy
        self.next_state = self.state
        self.state_space = [self.healthy,
                            self.on_fire,
                            self.burnt]

        self.position = position
        self.numeric_id = numeric_id

        self.model = model
        self.alpha = alpha
        self.beta = beta

        self.neighbors = []
        self.neighbors_states = []
        self.neighbors_types = [Tree, SimpleUrban]
        return

    def reset(self):
        self.state = self.healthy
        self.next_state = self.state
        return

    def update(self):
        self.state = self.next_state
        return

    def next(self, forest, control=(0, 0), random_state=None, neighbors_on_fire_override=None):
        self.next_state = self.state

        if self.state != self.burnt:
            number_neighbors_on_fire = None
            if self.state == self.healthy:
                if neighbors_on_fire_override is None:
                    self.neighbors_states = self.query_neighbors(forest)
                    number_neighbors_on_fire = self.neighbors_states.count(True)
                else:
                    number_neighbors_on_fire = float(neighbors_on_fire_override)

            transition_p = self.dynamics((self.state, number_neighbors_on_fire, self.state+1), control)

            if random_state is None:
                random_value = np.random.rand()
            else:
                random_value = random_state.rand()

            if random_value < transition_p:
                self.next_state = self.state + 1

        return

    def query_neighbors(self, forest):
        return [forest[j].is_on_fire(forest[j].state) for j in self.neighbors
                if any(isinstance(forest[j], t) for t in self.neighbors_types)]

    def dynamics(self, state_and_next_state, control=(0, 0)):
        if self.model == 'linear':
            return self.dynamics_linear(state_and_next_state, control)
        elif self.model == 'exponential':
            return self.dynamics_exponential(state_and_next_state, control)

    def dynamics_linear(self, state_and_next_state, control=(0, 0)):
        state, number_neighbors_on_fire, next_state = state_and_next_state
        delta_alpha, delta_beta = control

        if state is self.healthy:
            if next_state is self.healthy:
                return 1 - (self.alpha - delta_alpha)*number_neighbors_on_fire
            elif next_state is self.on_fire:
                return (self.alpha - delta_alpha)*number_neighbors_on_fire
            else:
                return 0

        elif state is self.on_fire:
            if next_state is self.healthy:
                return 0
            elif next_state is self.on_fire:
                return self.beta - delta_beta
            elif next_state is self.burnt:
                return 1 - self.beta + delta_beta

        else:
            if next_state is self.burnt:
                return 1
            else:
                return 0

    def dynamics_exponential(self, state_and_next_state, control=(0, 0)):
        state, number_neighbors_on_fire, next_state = state_and_next_state
        delta_alpha, delta_beta = control

        if state == self.healthy:
            if next_state == self.healthy:
                return (1 - self.alpha + delta_alpha)**number_neighbors_on_fire
            elif next_state == self.on_fire:
                return 1 - (1 - self.alpha + delta_alpha)**number_neighbors_on_fire
            else:
                return 0

        elif state == self.on_fire:
            if next_state == self.healthy:
                return 0
            elif next_state == self.on_fire:
                return self.beta - delta_beta
            elif next_state == self.burnt:
                return 1 - self.beta + delta_beta

        else:
            if next_state is self.burnt:
                return 1
            else:
                return 0

    def is_healthy(self, query):
        return query == self.healthy

    def is_on_fire(self, query):
        return query == self.on_fire

    def is_burnt(self, query):
        return query == self.burnt

    def set_on_fire(self):
        self.state = self.on_fire
        
    def set_burnt(self):
        self.state = self.burnt


class SimpleUrban(Element):
    def __init__(self, alpha, beta, position=None, numeric_id=None):
        Element.__init__(self)

        self.healthy = 0
        self.on_fire = 1
        self.burnt = 2
        self.removed = 3

        self.state = self.healthy
        self.next_state = self.state
        self.state_space = [self.healthy,
                            self.on_fire,
                            self.burnt,
                            self.removed]

        self.position = position
        self.numeric_id = numeric_id

        self.alpha = alpha
        self.beta = beta

        self.neighbors = []
        self.neighbors_states = []
        self.neighbors_types = [Tree, SimpleUrban]
        return

    def reset(self):
        self.state = self.healthy
        self.next_state = self.state
        return

    def update(self):
        self.state = self.next_state
        return

    def next(self, forest, control=(0, 0), random_state=None):
        self.next_state = self.state

        if self.state != self.burnt and self.state != self.removed:
            number_neighbors_on_fire = None
            if self.state == self.healthy:
                self.neighbors_states = self.query_neighbors(forest)
                number_neighbors_on_fire = self.neighbors_states.count(True)

            transition_p = [self.dynamics((self.state, number_neighbors_on_fire, ns), control)
                            for ns in self.state_space]
            if random_state is None:
                self.next_state = np.random.choice(self.state_space, p=transition_p)
            else:
                self.next_state = random_state.choice(self.state_space, p=transition_p)

        return

    def query_neighbors(self, forest):
        return [forest[j].is_on_fire(forest[j].state) for j in self.neighbors
                if any(isinstance(forest[j], t) for t in self.neighbors_types)]

    def dynamics(self, state_and_next_state, control=(0, 0)):
        state, number_neighbors_on_fire, next_state = state_and_next_state
        delta_alpha, delta_beta = control

        if state == self.healthy:
            if delta_alpha > 0:
                if next_state == self.removed:
                    return 1
                else:
                    return 0
            else:
                if next_state == self.healthy:
                    return (1 - self.alpha)**number_neighbors_on_fire
                elif next_state == self.on_fire:
                    return 1 - (1 - self.alpha)**number_neighbors_on_fire
                else:
                    return 0

        elif state == self.on_fire:
            if next_state == self.on_fire:
                return self.beta - delta_beta
            elif next_state == self.burnt:
                return 1 - self.beta + delta_beta
            else:
                return 0

        elif state == self.burnt:
            if next_state == self.burnt:
                return 1
            else:
                return 0

        elif state == self.removed:
            if next_state == self.removed:
                return 1
            else:
                return 0

    def is_healthy(self, query):
        return query == self.healthy

    def is_on_fire(self, query):
        return query == self.on_fire

    def is_burnt(self, query):
        return query == self.burnt

    def is_removed(self, query):
        return query == self.removed

    def set_on_fire(self):
        self.state = self.on_fire
