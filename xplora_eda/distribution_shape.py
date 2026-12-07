"""Bounded distribution shape and uncertainty screens, with explicit assumptions."""
import numpy as np
from scipy.stats import gaussian_kde, norm
from scipy.signal import find_peaks


def wilson_interval(successes,total,confidence=.95):
    if not total:
        return None
    p=successes/total
    z=float(norm.ppf((1+confidence)/2))
    denom=1+z*z/total
    centre=(p+z*z/(2*total))/denom
    radius=z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/denom
    return [max(0.,float(centre-radius)),min(1.,float(centre+radius))]


def distribution_shape(series,*,max_points=2000,seed=42):
    x=series.to_numpy(dtype=float,na_value=np.nan,copy=True)
    finite=x[np.isfinite(x)]
    if len(finite)>max_points:
        finite=finite[np.random.default_rng(seed).choice(len(finite),max_points,replace=False)]
    result={"finite_sample_rows":len(finite),"status":"insufficient_support","bandwidth_checks":[],
            "persistent_multiple_peaks":None,"zero_fraction":None,"bowley_skew":None,
            "interpretation":"KDE peak counts are exploratory, bandwidth-sensitive screens, not a formal multimodality test or proof of distinct populations."}
    if not len(finite):
        return result
    result["zero_fraction"]=float((finite==0).mean())
    if len(finite)<30 or np.unique(finite).size<10:
        result["status"]="insufficient_continuous_variation"
        return result
    scale=float(np.max(np.abs(finite))) or 1.
    y=finite/scale
    q1,median,q3=np.quantile(y,[.25,.5,.75])
    if q3>q1:
        result["bowley_skew"]=float(np.clip((q3+q1-2*median)/(q3-q1),-1.,1.))
    if np.std(y)==0:
        return result
    try:
        kde=gaussian_kde(y)
        for multiplier in (.75,1.,1.5):
            bandwidth=kde.scotts_factor()*multiplier
            kde.set_bandwidth(bw_method=bandwidth)
            spread=float(np.sqrt(kde.covariance[0,0]))
            # Evaluate a padded full sampled range; widely spaced outliers
            # may lower grid resolution, so the result is not definitive.
            grid=np.linspace(y.min()-3*spread,y.max()+3*spread,256)
            density=kde(grid)
            if not np.isfinite(density).all() or density.max()<=0:
                return result
            peaks,_=find_peaks(density,prominence=.05*float(density.max()),distance=3)
            result["bandwidth_checks"].append({"scott_multiplier":multiplier,"peak_count":len(peaks)})
    except (ValueError,np.linalg.LinAlgError,FloatingPointError):
        result["status"]="density_estimation_failed"
        return result
    result["status"]="descriptive"
    result["persistent_multiple_peaks"]=all(r["peak_count"]>=2 for r in result["bandwidth_checks"])
    return result


def shape_report(frame,columns,*,max_points=2000,seed=42):
    if type(max_points) is not int or not 30<=max_points<=5000:
        raise ValueError("shape_max_points must be between 30 and 5000")
    return {"sample_rows":len(frame),"columns":[{"column":c,**distribution_shape(frame[c],max_points=max_points,seed=seed)} for c in columns],
            "limits":{"max_points":max_points,"grid_points":256,"max_columns":10}}


def missing_uncertainty(frame,columns,*,confidence=.95):
    if type(confidence) not in (int,float) or not .5<=confidence<=.999:
        raise ValueError("uncertainty_confidence must be in [.5,.999]")
    rows=[]
    for c in columns:
        count=int(frame[c].isna().sum())
        rows.append({"column":c,"missing_rows":count,"rows":len(frame),
                     "observed_fraction":count/len(frame) if len(frame) else None,
                     "wilson_interval":wilson_interval(count,len(frame),confidence)})
    return {"confidence":confidence,"fields":rows,
            "interpretation":"Intervals assume independent Bernoulli observations sampled from a population. They do not quantify uncertainty in a fixed complete dataset, account for clustering or sampling weights, or adjust for multiple comparisons."}
