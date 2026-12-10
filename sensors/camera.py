import math
import numpy as np
from experiments import environments


class Camera(object):
    def __init__(self, uncertainty, image_size, measure_correct) -> None:
        self.uncertainty = uncertainty
        self.image_size = image_size
        self.measure_correct = measure_correct

    def get_image(self, position, simulation):
        state = simulation.dense_state()
        r0, c0 = position
        image = np.zeros((self.image_size, self.image_size)).astype(np.int8)
        observation = dict()

        half_row = (self.image_size-1)//2
        half_col = (self.image_size-1)//2
        for ri, dr in enumerate(np.arange(-half_row, half_row+1, 1)):
            for ci, dc in enumerate(np.arange(-half_col, half_col+1, 1)):
                r = r0 + dr
                c = c0 + dc

                if 0 <= r < state.shape[0] and 0 <= c < state.shape[1]:
                    if not self.uncertainty:
                        image[ri, ci] = state[r, c]
                    else:
                        element = simulation.group[(r, c)]
                        probs = [environments.measure_model(element, element.state, o, self.measure_correct) for o in element.state_space]
                        obs = np.random.choice(element.state_space, p=probs)
                        observation[(r, c)] = obs
                        image[ri, ci] = obs

        return image, observation
