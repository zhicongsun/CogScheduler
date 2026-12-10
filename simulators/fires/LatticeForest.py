import itertools
from collections import defaultdict
import numpy as np

from simulators.ForestElements import Tree
from simulators.Simulator import Simulator


class LatticeForest(Simulator):
    def __init__(self, dimension, rng=None, initial_fire=None,
             alpha=None, beta=None, tree_model='exponential',
             wind_enable=False, windx=0.0, windy=0.0, wind_k=0.0):
        Simulator.__init__(self)

        self.dims = (dimension, dimension) if isinstance(dimension, int) else dimension
        if tree_model == 'exponential':
            self.alpha = defaultdict(lambda: 0.2763) if alpha is None else defaultdict(lambda: alpha)
        elif tree_model == 'linear':
            self.alpha = defaultdict(lambda: 0.2) if alpha is None else defaultdict(lambda: alpha)
        self.beta = defaultdict(lambda: np.exp(-1/10)) if beta is None else defaultdict(lambda: beta)

        self.wind_enable = bool(wind_enable)
        self.wind = np.array([float(windx), float(windy)], dtype=float)
        self.wind_k = float(wind_k)

        self.stats = np.zeros(3).astype(np.uint32)
        self.stats[0] += self.dims[0]*self.dims[1]

        self.rng = rng
        self.random_state = np.random.RandomState(self.rng)

        self.group = dict()
        for r in range(self.dims[0]):
            for c in range(self.dims[1]):
                self.group[(r, c)] = Tree(self.alpha[(r, c)], self.beta[(r, c)], position=np.array([r, c]),
                                          numeric_id=r*self.dims[1]+c, model=tree_model)

                if 0 <= r+1 < self.dims[0]:
                    self.group[(r, c)].neighbors.append((r+1, c))
                if 0 <= r-1 < self.dims[0]:
                    self.group[(r, c)].neighbors.append((r-1, c))
                if 0 <= c+1 < self.dims[1]:
                    self.group[(r, c)].neighbors.append((r, c+1))
                if 0 <= c-1 < self.dims[1]:
                    self.group[(r, c)].neighbors.append((r, c-1))

        self.iter = 0
        self.fires = []
        self.initial_fire = initial_fire
        self._start_fire()
        
        r_center = np.floor((self.dims[0]-1)/2).astype(np.uint8)
        c_center = np.floor((self.dims[1]-1)/2).astype(np.uint8)
        self.fire_center = (r_center, c_center)

        self.end = False
        self.early_end = False
        return

    def _start_fire(self):
        if self.initial_fire is not None:
            self.fires = self.initial_fire
            for p in self.initial_fire:
                self.group[p].set_on_fire()

            self.stats[0] -= len(self.initial_fire)
            self.stats[1] += len(self.initial_fire)

            return

        r_center = np.floor((self.dims[0]-1)/2).astype(np.uint8)
        c_center = np.floor((self.dims[1]-1)/2).astype(np.uint8)

        delta_r = [0] if self.dims[0]<4 else [k for k in range(-1, 3)]
        delta_c = [0] if self.dims[1]<4 else [k for k in range(-1, 3)]
        deltas = itertools.product(delta_r, delta_c)

        for (dr, dc) in deltas:
            r, c = r_center+dr, c_center+dc
            self.fires.append((r, c))
            self.group[(r, c)].set_on_fire()

        self.stats[0] -= len(self.fires)
        self.stats[1] += len(self.fires)
        return

    def reset(self):
        self.stats = np.zeros(3).astype(np.uint32)
        self.stats[0] += self.dims[0]*self.dims[1]

        for element in self.group.values():
            element.reset()

        self.iter = 0
        self.fires = []
        self._start_fire()
        self.random_state = np.random.RandomState(self.rng)

        self.end = False
        self.early_end = False
        return

    def dense_state(self):
        return np.array([[self.group[(r, c)].state for c in range(self.dims[1])]
                         for r in range(self.dims[0])])

    def update(self, control=None):
        if self.end:
            print("fire extinguished")
            return

        if control is None:
            control = defaultdict(lambda: (0, 0))

        self.early_end = True

        add = []
        checked = []

        for f in self.fires:
            for fn in self.group[f].neighbors:
                if fn not in checked and self.group[fn].is_healthy(self.group[fn].state):

                    self.early_end = False

                    if self.wind_enable and (np.linalg.norm(self.wind) > 1e-12) and (self.wind_k != 0.0):
                        w = self.wind / (np.linalg.norm(self.wind) + 1e-12)

                        n_eff = 0.0
                        fr, fc = fn
                        for nb in self.group[fn].neighbors:
                            if self.group[nb].is_on_fire(self.group[nb].state):
                                nr, nc = nb
                                v = np.array([fr - nr, fc - nc], dtype=float)
                                v_norm = np.linalg.norm(v)
                                if v_norm < 1e-12:
                                    continue
                                v = v / v_norm
                                cos = float(np.clip(np.dot(v, w), -1.0, 1.0))
                                weight = np.exp(self.wind_k * cos)
                                n_eff += weight
                    else:
                        n_eff = 0
                        for nb in self.group[fn].neighbors:
                            if self.group[nb].is_on_fire(self.group[nb].state):
                                n_eff += 1
                    self.group[fn].next(self.group, control[fn], self.random_state, neighbors_on_fire_override=n_eff)

                    if self.group[fn].is_on_fire(self.group[fn].next_state):
                        add.append(fn)

                    checked.append(fn)

            self.group[f].next(self.group, control[f], self.random_state)
            if self.group[f].is_burnt(self.group[f].next_state):
                self.stats[1] -= 1
                self.stats[2] += 1

        for element in self.group.values():
            element.update()

        self.fires = [f for f in self.fires
                      if self.group[f].is_on_fire(self.group[f].state)]

        self.fires.extend(add)
        self.stats[0] -= len(add)
        self.stats[1] += len(add)

        self.iter += 1

        if not self.fires:
            self.early_end = True
            self.end = True
            return

        return
    
    def ignite_patch(self, center, size):
        if center is None or size <= 0:
            return
        r0, c0 = center
        half = (size - 1) // 2
        new_fires = []
        for r in range(r0 - half, r0 + half + 1):
            for c in range(c0 - half, c0 + half + 1):
                if 0 <= r < self.dims[0] and 0 <= c < self.dims[1]:
                    if self.group[(r, c)].is_on_fire(self.group[(r, c)].state):
                        continue
                    self.group[(r, c)].set_on_fire()
                    new_fires.append((r, c))
        if not new_fires:
            return
        existing = set(self.fires)
        for cell in new_fires:
            if cell not in existing:
                self.fires.append(cell)
                existing.add(cell)
        self.stats[0] -= len(new_fires)
        self.stats[1] += len(new_fires)
        self.end = False
        self.early_end = False
