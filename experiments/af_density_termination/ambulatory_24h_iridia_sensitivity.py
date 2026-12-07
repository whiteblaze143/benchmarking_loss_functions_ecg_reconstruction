"""Within-IRIDIA sensitivity on episodes eligible for both 6 h and 24 h history."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ambulatory_history_ablation import tables
from ambulatory_long_lookback_ablation import BASE, features, matched_frame
from ambulatory_prediction_metrics import metric_rows, prediction_metrics

DRAWS = 500


def run(frame, study, use_last=False, demographics=()):
    frame = frame.reset_index(drop=True)
    event = (frame.terminated & frame.duration.le(3600)).to_numpy(dtype=int)
    assert (event.astype(bool) | frame.duration.gt(3600).to_numpy()).all()
    patients, index = np.unique(frame.patient, return_inverse=True)
    models = {}
    pairs = []
    for hours in (6, 24):
        base, density = f"history_{hours}h", f"density_{hours}h"
        models[base] = [f"{column}_{hours}h" for column in BASE]
        models[density] = models[base] + [f"density_{hours}h"]
        pairs.append((base, density))
        if use_last:
            last, both = f"last_{hours}h", f"last_density_{hours}h"
            models[last] = models[base] + [f"last_{hours}h"]
            models[both] = models[last] + [f"density_{hours}h"]
            pairs.extend([(base, last), (last, both)])
    pairs.extend((f"{m}_6h", f"{m}_24h") for m in
                 (("history", "density", "last", "last_density") if use_last else ("history", "density")))
    if demographics:
        unadjusted = list(models)
        models.update({f"{name}_adj": models[name] + list(demographics) for name in unadjusted})
        pairs += [(f"{base}_adj", f"{model}_adj") for base, model in pairs]
        pairs += [(name, f"{name}_adj") for name in unadjusted]
    matrices = {name: frame[columns].to_numpy() for name, columns in models.items()}

    def evaluate(counts):
        weights = counts[index]
        use = weights > 0
        if np.unique(event[use]).size < 2:
            return None
        risk = {name: np.zeros(len(frame)) for name in models}
        for patient in np.flatnonzero(counts):
            test = index == patient
            train = use & ~test
            if np.unique(event[train]).size < 2:
                return None
            assert not np.intersect1d(index[train], index[test]).size
            for name, x in matrices.items():
                scale = StandardScaler().fit(x[train], sample_weight=weights[train])
                fit = LogisticRegression(C=1, max_iter=200).fit(
                    scale.transform(x[train]), event[train], sample_weight=weights[train])
                risk[name][test] = fit.predict_proba(scale.transform(x[test]))[:, 1]
        return {name:prediction_metrics(np.repeat(event, weights), np.repeat(pred, weights),
                                        np.ones(weights.sum()))
                for name, pred in risk.items()}

    ones = np.ones(len(patients), dtype=int)
    point = evaluate(ones)
    rng = np.random.default_rng(491)
    counts = rng.multinomial(len(patients), ones / len(patients), size=DRAWS)
    draws = []
    usable = 0
    for weights in counts:
        scores = evaluate(weights)
        if scores is not None:
            draws.append([scores[model]-scores[base] for base, model in pairs])
            usable += 1
        else:
            draws.append(np.full((len(pairs), len(next(iter(point.values())))), np.nan))
    assert point is not None and usable > 0
    deleted = [evaluate(ones - indicator) for indicator in np.eye(len(patients), dtype=int)]
    for i, (base, model) in enumerate(pairs):
        for j, row in enumerate(metric_rows(point[base], point[model], np.asarray(draws)[:, i, :])):
            effects = np.asarray([(p[model]-p[base])[j] for p in deleted if p is not None])
            valid = effects[np.isfinite(effects)]
            yield dict(study=study, episodes=len(frame), patients=len(patients), ended=int(event.sum()),
                       ongoing=int((1-event).sum()), baseline=base, model=model,
                       attempted_draws=DRAWS, deletion_min=valid.min() if len(valid) else np.nan,
                       deletion_max=valid.max() if len(valid) else np.nan, **row)
    print(f"Finished {study} with {usable}/{DRAWS} usable refits",flush=True)


def run_job(job):
    return list(run(*job))


if __name__ == "__main__":
    frame = matched_frame(features(),24).query("cohort=='IRIDIA'")
    assert len(frame)==44 and frame.patient.nunique()==13
    parser = argparse.ArgumentParser()
    parser.add_argument("--demographics", action="store_true")
    args = parser.parse_args()
    demographics = ()
    filename = "long_lookback_24h_iridia_metrics.csv"
    if args.demographics:
        from ambulatory_demographic_sensitivity import DEM, attach
        frame = attach(frame)
        demographics = DEM
        filename = "ambulatory_demographics_24h_iridia.csv"
    prior = frame[frame.available_6h.eq(1) & frame.available_24h.eq(1)]
    landmark = frame[frame.duration.gt(1800)].assign(duration=lambda x:x.duration-1800)
    jobs = [(frame,"onset",False),(prior,"onset_completed_prior",True),(landmark,"at_30min",False)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [row for group in pool.map(run_job, [(*job, demographics) for job in jobs]) for row in group]
    pd.DataFrame(rows).to_csv(tables/filename, index=False)
