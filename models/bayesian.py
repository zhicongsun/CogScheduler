from collections import defaultdict
import numpy as np
from experiments import environments


class BayesianFilter():
    def __init__(self, args) -> None:
        self.measure_correct = args.measure_correct
        self.threshold = args.threshold

        self.alpha = args.filter_alpha
        self.beta = args.filter_beta
        
        self.healthy = 0
        self.on_fire = 1
        self.burnt = 2


    def update_belief(self, simulation_group, prior, advance, observation, measure_correct, threshold, control=None):
        if control is None:
            control = defaultdict(lambda: (0, 0))

        posterior = dict()
        for key in simulation_group.keys():
            element = simulation_group[key]
            element_posterior = np.zeros(len(element.state_space))
            num_neighbors = len(element.neighbors)
            on_fire = 1
            caf = np.zeros(num_neighbors+1)
            for state_idx in range(2**num_neighbors):
                xj = np.base_repr(state_idx, base=2).zfill(num_neighbors)
                active = xj.count('1')

                values = []
                for n in range(num_neighbors):
                    neighbor_key = element.neighbors[n]
                    prob = None
                    if int(xj[n]) == 0:
                        prob = 1 - prior[neighbor_key][on_fire]
                    elif int(xj[n]) == 1:
                        prob = prior[neighbor_key][on_fire]

                    values.append(prob)

                caf[active] += self.multiply_probabilities(values, threshold)

            for x_t in element.state_space:
                for x_tm1 in element.state_space:
                    if advance:
                        for active in range(num_neighbors+1):
                            values = [self.dynamics_exponential((x_tm1, active, x_t), control[key]), caf[active], prior[key][x_tm1]]
                            element_posterior[x_t] += self.multiply_probabilities(values, threshold)
                    else:
                        element_posterior[x_t] += (x_t == x_tm1)*prior[key][x_tm1]

            for x_t in element.state_space:
                if key in observation.keys():
                    if type(observation[key]) == int:
                        element_posterior[x_t] *= environments.measure_model(element, x_t, observation[key], measure_correct)
                    elif type(observation[key]) == list:
                        element_posterior[x_t] *= np.prod([environments.measure_model(element, x_t, obs, measure_correct)
                                                           for obs in observation[key]])
            posterior[key] = element_posterior/np.sum(element_posterior)

        return posterior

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

    def multiply_probabilities(self, values, threshold):
        if any([v < threshold for v in values]):
            return 0
        else:
            sum_log = sum([np.log(v) for v in values])
            if sum_log <= np.log(threshold):
                return 0
            else:
                return np.exp(sum_log)
