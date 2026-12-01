"""Evaluation script: run with python -m src.evaluate."""
import json, os
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, brier_score_loss, confusion_matrix
from src.pipeline import load_data, split, make_pipeline, global_top_features

def main():
    df=load_data()
    Xtr,Xte,ytr,yte=split(df)
    yte=np.asarray(yte)
    models={"Naive Bayes":make_pipeline("nb"),"Logistic Regression":make_pipeline("lr"),
            "NB + calibration":make_pipeline("nb_cal"),
            "LR + char n-grams (extension)":make_pipeline("lr",analyzer="char_wb")}
    results={}
    os.makedirs("results",exist_ok=True)
    for name,pipe in models.items():
        pipe.fit(Xtr,ytr); p=pipe.predict_proba(Xte)[:,1]; pred=(p>=.5).astype(int)
        pr,rc,f1,_=precision_recall_fscore_support(yte,pred,average="binary",zero_division=0)
        results[name]={"precision":float(pr),"recall":float(rc),"f1":float(f1),
                       "brier":float(brier_score_loss(yte,p))}
    lr=models["Logistic Regression"]
    p=lr.predict_proba(Xte)[:,1]
    cm=confusion_matrix(yte,(p>=.5).astype(int))
    with open("results/metrics.json","w") as f: json.dump({"models":results,"confusion_matrix_lr":cm.tolist()},f,indent=2)
    print(json.dumps(results,indent=2)); print("Confusion matrix:",cm.tolist())
if __name__=="__main__": main()
