"""Run real bundled datasets through the public EDA API."""
import json
from sklearn.datasets import load_wine,load_diabetes,load_breast_cancer
from xplora_eda import analyse

def main():
    results=[]
    for name,loader,task in [("wine",load_wine,"classification"),("diabetes",load_diabetes,"regression"),("breast_cancer",load_breast_cancer,"classification")]:
        data=loader(as_frame=True).frame
        before=data.copy(deep=True)
        report=analyse(data,target="target",task=task,pca_components=3,covariance_threshold=4.)
        result=report.to_dict()
        assert result["rows"]==len(data)
        assert "target" not in result["pca"]["columns"]
        assert result["pca"]["status"]=="descriptive"
        assert data.equals(before)
        assert "Principal components" in report.to_html()
        results.append({"dataset":name,"rows":len(data),"columns":len(data.columns),"pca_rows":result["pca"]["complete_rows"],"variance_fraction":result["pca"]["components"][-1]["cumulative_fraction"]})
    print(json.dumps(results,allow_nan=False))
if __name__=="__main__":
    main()
