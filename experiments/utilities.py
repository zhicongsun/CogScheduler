import numpy as np
import os
import pickle
import random


def makefile(dir_name):
    if os.path.exists(f'{dir_name}.pkl'):
        i = 1
        while True:
            new_name = dir_name + "_" + str(i)
            if not os.path.exists(f'{new_name}.pkl'):
                dir_name = new_name
                break
            i += 1
    print("savedir:", dir_name)
    return f'{dir_name}.pkl'


def makedir(dir_name):
    if os.path.exists(f'{dir_name}'):
        i = 1
        while True:
            new_name = dir_name + "_" + str(i)
            if not os.path.exists(f'{new_name}'):
                dir_name = new_name
                break
            i += 1
    print("savedir:", dir_name)
    return f'{dir_name}'


def readpkl(pkldir, seed=None):
    with open(pkldir, 'rb') as f:
        data = pickle.load(f, encoding='bytes')
    if seed:
        data = data[seed]
    return data


def allocate_robots_to_fires(N, M):
    fires = list(range(N))
    robots = list(range(M))
    
    random.shuffle(fires)
    
    robot_allocations = {}
    for i, robot_id in enumerate(robots):
        fire_id = fires[i % N]
        robot_allocations[robot_id] = fire_id
    
    return robot_allocations

def print_metrics(logger):
    print("\n========== Metrics ==========")
    print(f'Final Healthy: {logger.save_data["healthy"][-1]:.3f}')
    print(f'Final Onfire: {logger.save_data["onfire"][-1]:.3f}')
    print(f'Final Burnt: {logger.save_data["burnt"][-1]:.3f}')
    if 'FER' in logger.save_data:
        print(f'FER: {logger.save_data["FER"]:.3f}')
    if 'FCR' in logger.save_data:
        print(f'FCR: {logger.save_data["FCR"]:.3f}')

    zones = logger.save_data.get("critical_zones_metrics", []) if isinstance(logger.save_data, dict) else []
    if isinstance(zones, list) and len(zones) > 0:
        print("\n===== Safety Critical Zone Metrics =====")
        for z in zones:
            try:
                name = str(z.get("name", "zone"))
                w = float(z.get("weight", 1.0))
                cfcr = float(z.get("CFCR", 0.0))
                cfer = float(z.get("CFER", 0.0))
                fh = float(z.get("final_healthy_crit", 0.0))
                fo = float(z.get("final_onfire_crit", 0.0))
                fb = float(z.get("final_burnt_crit", 0.0))
                mx = float(z.get("max_onfire_crit", 0.0))
                auc = float(z.get("auc_onfire_crit", 0.0))
                print(f"  Zone '{name}' (weight={w:.2f})")
                print(f"  CFCR: {cfcr:.3f}")
                print(f"  CFER: {cfer:.3f}")
                print(f"  final_healthy_crit: {fh:.3f}")
                print(f"  final_onfire_crit:  {fo:.3f}")
                print(f"  final_burnt_crit:   {fb:.3f}")
                print(f"  max_onfire_crit:    {mx:.3f}")
                print(f"  auc_onfire_crit:    {auc:.3f}")
            except Exception:
                continue
    print("\n============Runtime=============")
    print(f'Runtime (s): {logger.save_data["runtime"]:.3f}')
    pt = logger.save_data.get("plan_time", [])
    if len(pt) > 0:
        pt = np.asarray(pt, dtype=float)
        print(f'Avg Plan_time (s): {pt.mean():.4f}')
        print(f'P95 Plan_time (s): {np.percentile(pt, 95):.4f}')
        print(f'Max Plan_time (s): {pt.max():.4f}')
        print(f'Sum Plan_time (s): {pt.sum():.4f}')
