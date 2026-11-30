# Implementation of Random Forest Algorithm for Weather Prediction
## AIM:
To write a program to predict daily temperature , PM2.5 pollution level and Energy based on environmental sensor data using Random Forest Algorithm.

### Problem Statement and Dataset

1. **Problem Statement:** Predict daily temperature (`tem`), $\text{PM}_{2.5}$ air pollution level (`pm2_5`), and solar energy using a Random Forest regression model trained on environmental sensor data.
2. **Dataset Source:** The dataset `weather-station-eee-block_2024_07_13.csv` contains 1,000 sensor records with 14 columns (`time`, `hum`, `tem`, `co2`, `illumination`, `pressure`, `pm2_5`, `pm10`, `wind_direction`, `wind_direction_angle`, `wind_speed`, `wind_speed_level`, `tsr`, and `bat`).
3. **Data Preprocessing & Cleaning:** Three rows with missing core sensor values are removed, leaving 997 valid records, while `bat` (997 missing values) is excluded.
4. **Feature Engineering:** Timestamp features (`hour`, `dayofyear`) and one-hot encoded `wind_direction` are generated from raw columns, and solar energy flux ($\text{W/m}^2$) is derived from `illumination` ($\text{lux} \times 0.0079$).
5. **Target & Feature Split:** The cleaned dataset is partitioned into input environmental features and three target variables (`tem`, `pm2_5`, and `solar_energy_wm2`) for 80/20 train–test evaluation.


## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Load the sensor CSV dataset and remove rows with missing core sensor values.
2. Extract time features (hour, dayofyear), encode wind_direction, and compute a solar energy proxy (illumination * 0.0079).
3. Select input features and target variables (tem, pm2_5, and solar_energy_wm2) while avoiding direct target leakage.
4. Split the dataset into 80% training and 20% testing subsets (random_state=42).
5. Train RandomForestRegressor (n_estimators=100) on each target and evaluate using MAE, RMSE, and $R^2$.

## Program:
```

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

file_path = "weather-station-eee-block_2024_07_13.csv"
df = pd.read_csv(file_path)

df["dt"] = pd.to_datetime(df["time"])
core_cols = [
    "hum", "tem", "co2", "illumination", "pressure",
    "pm2_5", "pm10", "wind_direction", "wind_direction_angle",
    "wind_speed", "wind_speed_level", "tsr"
]
data = df.dropna(subset=core_cols).copy()

data["hour"] = data["dt"].dt.hour
data["dayofyear"] = data["dt"].dt.dayofyear
data["solar_energy_wm2"] = data["illumination"] * 0.0079

data = pd.get_dummies(data, columns=["wind_direction"], drop_first=True)

base_features = [
    "hum", "tem", "co2", "illumination", "pressure",
    "pm2_5", "pm10", "wind_direction_angle", "wind_speed",
    "wind_speed_level", "tsr", "hour", "dayofyear"
] + [col for col in data.columns if col.startswith("wind_direction_")]

targets = {
    "Temperature (tem)": {
        "col": "tem",
        "exclude": ["tem"]
    },
    "PM2.5 Pollution (pm2_5)": {
        "col": "pm2_5",
        "exclude": ["pm2_5", "pm10"]
    },
    "Solar Energy (W/m^2)": {
        "col": "solar_energy_wm2",
        "exclude": ["solar_energy_wm2", "illumination"]
    }
}

for label, cfg in targets.items():
    target_col = cfg["col"]
    feature_cols = [c for c in base_features if c not in cfg["exclude"]]

    X = data[feature_cols]
    y = data[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"=== {label} ===")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}\n")
```

## Output:

<img width="462" height="305" alt="image" src="https://github.com/user-attachments/assets/f6eb8072-fa07-4595-81e5-bfb36ac7297b" />


## Result:

Random Forest successfully predicted temperature ($R^2 = 0.9566$), PM2.5 ($R^2 = 0.9771$), and solar energy ($R^2 = 0.9924$) from the environmental sensor data.
