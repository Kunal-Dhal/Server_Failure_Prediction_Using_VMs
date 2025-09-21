import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def generate_server_data(server_id, start_time, periods=100000, freq="1min", failure_prob=0.001):
    time_index = pd.date_range(start=start_time, periods=periods, freq=freq)

    cpu = np.random.normal(50, 10, periods).clip(10, 100)
    ram = np.random.normal(60, 15, periods).clip(20, 100)
    net = np.random.normal(50, 20, periods).clip(5, 300)
    temp = np.random.normal(55, 10, periods).clip(25, 100)
    logs = np.random.poisson(1, periods)

    failure_label = np.zeros(periods)
    failure_points = np.random.choice(periods, size=int(periods * failure_prob), replace=False)
    
    for fp in failure_points:
        failure_label[fp] = 1
        start_fp = max(0, fp - 30)
        cpu[start_fp:fp] = np.random.randint(85, 100, fp - start_fp)
        ram[start_fp:fp] = np.random.randint(80, 100, fp - start_fp)
        net[start_fp:fp] = np.random.randint(200, 300, fp - start_fp)
        temp[start_fp:fp] = np.random.randint(75, 100, fp - start_fp)
        logs[start_fp:fp] = np.random.randint(5, 20, fp - start_fp)

    return pd.DataFrame({
        "timestamp": time_index,
        "server_id": server_id,
        "cpu": cpu,
        "ram": ram,
        "network_latency": net,
        "temperature": temp,
        "error_logs": logs,
        "failure_label": failure_label
    })


if __name__ == "__main__":
    servers = []
    start_time = datetime.now() - timedelta(days=30)
    for sid in range(1, 11):
        df = generate_server_data(f"server_{sid}", start_time)
        servers.append(df)

    dataset = pd.concat(servers, ignore_index=True)
    dataset.to_csv("data/synthetic_server_dataset.csv", index=False)
    print("Dataset generated:", dataset.shape)
