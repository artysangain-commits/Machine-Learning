from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from load_data import load_data
from preprocess import prepare

ROOT = Path(__file__).resolve().parent
PLOT = ROOT / "result_plot"

def main():
    PLOT.mkdir(exist_ok=True)
    raw = load_data()
    hourly = prepare(raw)
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    raw["Global_active_power"].resample("D").mean().plot(ax=ax[0,0], title="Daily average active power")
    hourly["Global_active_power"].hist(bins=40, ax=ax[0,1]); ax[0,1].set_title("Hourly active power")
    hourly.groupby(hourly.index.hour)["Global_active_power"].mean().plot(kind="bar", ax=ax[1,0], title="Average by hour")
    hourly["Power_Level"].value_counts().reindex(["Low","Medium","High"]).plot(kind="bar", ax=ax[1,1], title="Class counts")
    fig.tight_layout(); fig.savefig(PLOT / "02_eda.png", dpi=150); plt.close(fig)
    print(f"Saved EDA figure to {PLOT / '02_eda.png'}")

if __name__ == "__main__": main()
