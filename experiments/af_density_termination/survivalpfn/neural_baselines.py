"""Fit small neural survival comparators through pycox."""
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

NEURAL_GRID = {"DeepSurv": [8, 16], "CoxTime": [8, 16], "LogisticHazard": [8, 16]}


def neural_risk(model, width, train, test, columns, times):
    import torchtuples as tt
    from pycox.models import CoxPH, CoxTime, LogisticHazard
    from pycox.models.cox_time import MLPVanillaCoxTime

    torch.manual_seed(388)
    np.random.seed(388)
    scaler = StandardScaler().fit(train[columns])
    x = scaler.transform(train[columns]).astype(np.float32)
    z = scaler.transform(test[columns]).astype(np.float32)
    duration = train.duration.to_numpy(dtype=np.float32)
    event = train.terminated.to_numpy(dtype=np.float32)
    if model == "CoxTime":
        labels = CoxTime.label_transform()
        target = labels.fit_transform(duration, event)
        net = MLPVanillaCoxTime(x.shape[1], [width], batch_norm=False, dropout=0.1)
        fit = CoxTime(net, tt.optim.Adam(0.01), device="cpu", labtrans=labels)
    elif model == "LogisticHazard":
        labels = LogisticHazard.label_transform(32, scheme="quantiles")
        target = labels.fit_transform(duration, event)
        net = tt.practical.MLPVanilla(x.shape[1], [width], labels.out_features,
                                      batch_norm=False, dropout=0.1)
        fit = LogisticHazard(net, tt.optim.Adam(0.01), device="cpu", duration_index=labels.cuts)
    else:
        target = duration, event
        net = tt.practical.MLPVanilla(x.shape[1], [width], 1, batch_norm=False, dropout=0.1)
        fit = CoxPH(net, tt.optim.Adam(0.01), device="cpu")
    fit.fit(x, target, batch_size=256, epochs=20, verbose=False)
    if model == "LogisticHazard":
        curves = fit.interpolate(10).predict_surv_df(z)
    else:
        fit.compute_baseline_hazards()
        curves = fit.predict_surv_df(z)
    grid = curves.index.to_numpy()
    if model == "LogisticHazard":
        values = np.column_stack([np.interp(times, grid, survival) for survival in curves.to_numpy().T])
        return 1 - values.T
    indices = np.searchsorted(grid, times, side="right") - 1
    risk = np.zeros((len(test), len(times)))
    supported = indices >= 0
    risk[:, supported] = 1 - curves.to_numpy()[indices[supported]].T
    return risk
