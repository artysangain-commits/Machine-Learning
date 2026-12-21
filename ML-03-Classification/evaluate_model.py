from pathlib import Path
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from preprocess import FEATURES, CSV_DIR
from train_model import MODEL, PLOT

def main():
    test = pd.read_csv(CSV_DIR / "test_data.csv",index_col=0)
    X, y = test[FEATURES], test.Power_Level
    PLOT.mkdir(exist_ok=True)
    for tag in ["baseline","tuned"]:
        model = joblib.load(MODEL / ("dt_base.pkl" if tag == "baseline" else "dt_best.pkl"))
        pred = model.predict(X)
        pd.DataFrame(classification_report(y,pred,output_dict=True,zero_division=0)).T.to_csv(CSV_DIR / f"06_report_{tag}.csv")
        pd.DataFrame({"actual":y.astype(str),"predicted":pred},index=test.index).to_csv(CSV_DIR / f"06_predictions_{tag}.csv")
        ConfusionMatrixDisplay(confusion_matrix(y,pred,labels=["Low","Medium","High"]),display_labels=["Low","Medium","High"]).plot(cmap="Blues",values_format="d")
        plt.title(f"Confusion matrix: {tag}"); plt.tight_layout(); plt.savefig(PLOT / f"06_confusion_{tag}.png",dpi=150); plt.close()
    print("Saved per-class reports, predictions and confusion matrices.")

if __name__ == "__main__": main()

