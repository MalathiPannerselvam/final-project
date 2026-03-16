import pandas as pd
import numpy as np
import random

# Base center of Coimbatore
base_lat, base_lon = 11.0183, 76.9558

data = []

# GEOFENCES (lat, lon, radius_in_degrees, label, safety)
geofences = [
    # WATER BODIES (UNSAFE)
    (10.9890, 77.0227, 0.008, "Singanallur Lake", "Unsafe"),
    (10.9816, 76.9547, 0.007, "Ukkadam Lake", "Unsafe"),
    (10.9997, 76.9744, 0.006, "Valankulam Lake", "Unsafe"),
    (10.9333, 76.9667, 0.008, "Kurichi Lake", "Unsafe"),
    
    # MAJOR ROADS (UNSAFE)
    (11.025, 77.010, 0.003, "Avinashi Road", "Unsafe"),
    (11.010, 76.940, 0.003, "Mettupalayam Road", "Unsafe"),
    (11.018, 76.979, 0.003, "Trichy Road", "Unsafe"),
    
    # CROWDED PARTS (UNSAFE)
    (11.018, 76.968, 0.005, "Gandhipuram Market", "Unsafe"),
    (10.992, 76.960, 0.006, "Town Hall Crowd", "Unsafe"),

    # NEW: UNSAFE SARAVANAMPATTI AREA (CROWDED/TRAFFIC)
    (11.078, 77.005, 0.007, "Saravanampatti - High Congestion/Unsafe", "Unsafe"),

    # RESIDENTIAL / PARK AREAS (SAFE)
    (11.015, 76.985, 0.010, "Race Course Walkway", "SAFE"),
    (11.040, 76.940, 0.010, "Sai Baba Colony Residential", "SAFE"),
    (11.025, 76.910, 0.012, "Vadavalli Green Zone", "SAFE"),
    # Reduced safe zone in Saravanampatti to allow for unsafe pocket
    (11.060, 76.990, 0.008, "Saravanampatti Quiet Pocket", "SAFE")
]

def get_safety_at(lat, lon):
    for g_lat, g_lon, radius, label, safety in geofences:
        dist = np.sqrt((lat - g_lat)**2 + (lon - g_lon)**2)
        if dist < radius:
            return safety, label
    return "SAFE", "Standard Neighborhood"

for _ in range(5000):
    if random.random() < 0.8:
        g = random.choice(geofences)
        lat = g[0] + random.uniform(-g[2]*1.1, g[2]*1.1)
        lon = g[1] + random.uniform(-g[2]*1.1, g[2]*1.1)
    else:
        lat = base_lat + random.uniform(-0.15, 0.15)
        lon = base_lon + random.uniform(-0.15, 0.15)
        
    safety, reason = get_safety_at(lat, lon)
    data.append([lat, lon, safety, reason])

df = pd.DataFrame(data, columns=["latitude", "longitude", "safety", "reason"])
df.to_csv("dataset.csv", index=False)
print(f"✅ Generated {len(df)} points with Saravanampatti Unsafe Zone.")
