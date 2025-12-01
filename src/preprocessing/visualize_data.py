import matplotlib.pyplot as plt
from src.preprocessing.parse_consumer_credits import parse

def plot_series():
    df = parse()
    """Simple line plot + 12-month rolling mean."""
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df["volume_mil_lei"], label="Volume credite noi (mil. lei)")

    if len(df) >= 12:
        plt.plot(
            df.index,
            df["volume_mil_lei"].rolling(12, min_periods=1).mean(),
            linestyle="--",
            label="Medie mobilă 12 luni",
        )

    plt.title("Credite de consum (1–2 ani, persoane fizice, MDL)")
    plt.xlabel("Data")
    plt.ylabel("Volum credite noi (mil. lei)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_series()