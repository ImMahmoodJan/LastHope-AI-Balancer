import pandas as pd
import numpy as np
import os

np.random.seed(42)

def generate_combat_data(num_samples=5000):
    data = []
    for _ in range(num_samples):
        hp = np.random.randint(10, 101)
        ammo = np.random.randint(0, 50)
        zombies = np.random.randint(1, 15)
        distance = np.random.uniform(2, 30)
        weapon_type = np.random.choice([1, 2, 3]) # 1: Pistol, 2: Shotgun, 3: Rifle
        
        # Survival Logic + Random Noise
        score = (hp * 0.3) + (ammo * 0.5) + (distance * 0.4) - (zombies * 2.5) + (weapon_type * 5)
        score += np.random.normal(0, 10)
        
        survived = 1 if score > 30 else 0
        data.append([hp, ammo, zombies, distance, weapon_type, survived])

    df = pd.DataFrame(data, columns=['hp', 'ammo', 'zombie_count', 'distance', 'weapon_type', 'survived'])
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/combat_logs.csv', index=False)
    print("Dataset created: data/combat_logs.csv")

if __name__ == "__main__":
    generate_combat_data()