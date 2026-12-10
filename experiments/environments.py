from simulators.fires.LatticeForest import LatticeForest
import numpy as np
import itertools
import random


def get_environment(args):
    if args.env == 1:
        try:
            if bool(getattr(args, "wind_enable", False)) and getattr(args, "wind_dir_deg", None) is not None:
                import math
                theta_deg = float(getattr(args, "wind_dir_deg"))
                speed = getattr(args, "wind_speed", None)
                speed = 1.0 if speed is None else float(speed)
                theta = math.radians(theta_deg)
                windx = speed * math.sin(theta)
                windy = speed * math.cos(theta)
                setattr(args, "windx", float(windx))
                setattr(args, "windy", float(windy))

                base_k = float(getattr(args, "wind_k", 0.0))
                setattr(args, "wind_k_per_speed", float(base_k))
                setattr(args, "wind_k", float(base_k * speed))
                setattr(args, "wind_speed", float(speed))
                setattr(args, "wind_dir_deg", float(theta_deg))
        except Exception:
            pass

        initial_fire, fire_centers = set_initial_fire(
            args.dimension, args.fire_size, args.fire_num,
            center=getattr(args, "initial_fire_center", None),
        )
        env = LatticeForest(
            args.dimension, args.seed, initial_fire, args.alpha, args.beta,
            wind_enable=getattr(args, "wind_enable", False),
            windx=getattr(args, "windx", 0.0),
            windy=getattr(args, "windy", 0.0),
            wind_k=getattr(args, "wind_k", 0.0),
        )
    elif args.env == 2:
        env = Cell2Forest(fire_map="Harvest40x40", save_name=args.save_name, strategy=args.strategy, update_minutes=args.update_minutes, ros_cv=args.ros_cv, seed=args.seed)
        initial_fire = set_initial_fire(
            env.dims, args.fire_size, args.fire_num,
            center=getattr(args, "initial_fire_center", None),
        )
        env.start_fire(initial_fire)

    else:
        raise ValueError("Invalid environment selection.")
    return env, fire_centers


def set_initial_fire(dim, fire_size, fire_num, center=None):
    dims = (dim, dim) if isinstance(dim, int) else dim
    overlap_thre = 2

    size_dict = {2: (-1, 1),
                 3: (-1, 2),
                 4: (-1, 3),
                 5: (-2, 3),
                 6: (-2, 4),
                 7: (-3, 4),
                 8: (-3, 5)}

    fires = []
    if fire_num == 1:
        if fire_size in size_dict:
            left, right = size_dict[fire_size]
        else:
            raise ValueError

        if center is not None:
            r_center = int(center[0])
            c_center = int(center[1])
        else:
            r_center = np.floor((dims[0] - 1) / 2).astype(np.uint8)
            c_center = np.floor((dims[1] - 1) / 2).astype(np.uint8)

        delta_r = [0] if dims[0] < 4 else [k for k in range(left, right)]
        delta_c = [0] if dims[1] < 4 else [k for k in range(left, right)]
        deltas = itertools.product(delta_r, delta_c)

        for (dr, dc) in deltas:
            r = np.int16(r_center) + np.int16(dr)
            c = np.int16(c_center) + np.int16(dc)
            fires.append((r, c))
        selected_coords = [(r_center, c_center)]

    else:
        start_coords = [(i, j) for i in range(dims[0] - fire_size) for j in range(dims[1] - fire_size)]

        random.shuffle(start_coords)
        selected_coords = [start_coords[0]]

        delta_r = [k for k in range(0, fire_size)]
        delta_c = [k for k in range(0, fire_size)]
        deltas = itertools.product(delta_r, delta_c)

        for (dr, dc) in deltas:
            r, c = start_coords[0][0] + dr, start_coords[0][1] + dc
            fires.append((r, c))

        for coord in start_coords[1:]:
            overlaps = False
            for sel_coord in selected_coords:
                if np.abs(sel_coord[0] - coord[0]) <= overlap_thre and np.abs(sel_coord[1] - coord[1]) <= overlap_thre:
                    overlaps = True
                    break
            if not overlaps:
                deltas = itertools.product(delta_r, delta_c)
                for (dr, dc) in deltas:
                    r, c = coord[0] + dr, coord[1] + dc
                    fires.append((r, c))
                selected_coords.append(coord)
            if len(fires) == fire_num * fire_size * fire_size:
                break
        
        print(f'selected initial coords: {selected_coords}' )
        
    return fires, selected_coords


def measure_model(element, state, observation, measure_correct):
    measure_wrong = (1 / (len(element.state_space) - 1)) * (1 - measure_correct)

    if state != observation:
        return measure_wrong
    elif state == observation:
        return measure_correct
