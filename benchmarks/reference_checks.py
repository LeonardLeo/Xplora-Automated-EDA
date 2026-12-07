"""Numerical cross-checks against established implementations, not a human audit."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.datasets import load_wine
from xplora_eda import analyse

def main():
    data=load_wine(as_frame=True).frame
    r=analyse(data,target="target",task="classification",pca_components=3).to_dict()
    names=r["pca"]["columns"]
    x=data[names].to_numpy()
    x=(x-x.mean(axis=0))/x.std(axis=0,ddof=1)
    reference=PCA(n_components=3,svd_solver="full").fit(x)
    np.testing.assert_allclose([c["explained_variance_fraction"] for c in r["pca"]["components"]],reference.explained_variance_ratio_,rtol=1e-8,atol=1e-10)
    for item in r["correlations"]:
        pair=data[[item["left"],item["right"]]].dropna()
        expected=(pearsonr if item["method"]=="pearson" else spearmanr)(pair.iloc[:,0],pair.iloc[:,1]).statistic
        np.testing.assert_allclose(item["coefficient"],expected,atol=1e-10)
    group_report=analyse(data,stratified_pairs=(("alcohol","color_intensity"),),stratified_group="target",include_values=True).to_dict()["stratified_relationships"][0]
    for group in group_report["groups"]:
        part=data[data.target==int(group["value"])]
        np.testing.assert_allclose(group["spearman"],spearmanr(part.alcohol,part.color_intensity).statistic,atol=1e-10)
    print("Reference checks passed: wine PCA variance, numeric correlations and stratified Spearman")
    print("Wine stratified relationship:",group_report)

if __name__=="__main__":
    main()
