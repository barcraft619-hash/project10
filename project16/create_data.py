import pandas as pd
import numpy as np

rng = np.random.default_rng(6)

dates = pd.date_range("2026-01-01", periods=120, freq="D")

data = []

for date in dates:
    for i in range(rng.integers(2, 8)):
        price = rng.choice([500, 1000, 1500, 2000])
        quantity = rng.integers(1, 4)
        status = rng.choice(["paid", "paid", "paid", "cancelled"])

        data.append({
            "date": date,
            "price": price,
            "quantity": quantity,
            "status": status
        })

df = pd.DataFrame(data)
df.to_csv("data/clean/sales.csv", index=False)

print("Файл sales.csv успешно создан!")
print(df.head())
