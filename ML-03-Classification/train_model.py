from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from preprocess import FEATURES, CSV_DIR

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model"
PLOT = ROOT / "result_plot"

def get_xy():
    train = pd.read_csv(CSV_DIR / "train_data.csv", index_col=0)
    test = pd.read_csv(CSV_DIR / "test_data.csv", index_col=0)
    return train[FEATURES], test[FEATURES], train.Power_Level, test.Power_Level

def score(model, X, y):
    p = model.predict(X)
    return {"accuracy": accuracy_score(y,p), "f1_macro": f1_score(y,p,average="macro")}

def main():
    MODEL.mkdir(exist_ok=True); PLOT.mkdir(exist_ok=True)
    Xtr, Xte, ytr, yte = get_xy()
    base = DecisionTreeClassifier(random_state=42).fit(Xtr,ytr)
    base_result = {"model":"baseline", "depth":base.get_depth(), "leaves":base.get_n_leaves(), **score(base,Xte,yte)}
    joblib.dump(base, MODEL / "dt_baseline.joblib")
    search = GridSearchCV(DecisionTreeClassifier(random_state=42),
        {"criterion":["gini","entropy"],"max_depth":[8,12,15],"min_samples_leaf":[5,20],"min_samples_split":[2,10]},
        cv=StratifiedKFold(3,shuffle=True,random_state=42), scoring="accuracy", n_jobs=-1, refit=True)
    search.fit(Xtr,ytr); best = search.best_estimator_
    tuned_result = {"model":"tuned", "depth":best.get_depth(), "leaves":best.get_n_leaves(), "cv_accuracy":search.best_score_, **score(best,Xte,yte)}
    joblib.dump(best, MODEL / "dt_tuned.joblib")
    pd.DataFrame([base_result,tuned_result]).to_csv(CSV_DIR / "05_model_comparison.csv",index=False)
    pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(CSV_DIR / "05_grid_search.csv",index=False)
    (CSV_DIR / "05_best_parameters.json").write_text(json.dumps(search.best_params_,indent=2),encoding="utf8")
    pd.Series(best.feature_importances_,index=FEATURES).sort_values().plot.barh(figsize=(8,5),title="Tuned tree feature importance")
    plt.tight_layout(); plt.savefig(PLOT / "05_feature_importance.png",dpi=150); plt.close()
    plt.figure(figsize=(22,10)); plot_tree(best,feature_names=FEATURES,class_names=["Low","Medium","High"],filled=True,rounded=True,max_depth=3,fontsize=8)
    plt.tight_layout(); plt.savefig(PLOT / "05_tree_top_levels.png",dpi=150); plt.close()
    print(pd.DataFrame([base_result,tuned_result]).to_string(index=False))

if __name__ == "__main__": main()
