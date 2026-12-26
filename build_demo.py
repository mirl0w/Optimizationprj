"""Builds ../demo/index.html: one self-contained page that solves the battery LP live in the browser."""
import base64
import numpy as np
import pandas as pd
from battery import Site, tariff, schedule, realised_cost
from common import load_demand, RESULTS, ROOT

cols = ["actual", "SVR (our interior point)", "Random forest", "Linear regression", "Persistence"]
blob = []
for z in (1, 2, 3):
    F = pd.read_csv(RESULTS / f"forecast_zone{z}.csv", parse_dates=["TIMESTAMP"], index_col="TIMESTAMP")
    for c in cols:
        blob.append(np.round(F[c].to_numpy()*10000))
blob.append(np.round(load_demand(F.index)*10000))
data = base64.b64encode(np.concatenate(blob).astype("<u2").tobytes()).decode()
html = (ROOT / "demo_template.html").read_text(encoding="utf8").replace("__DATA__", data)
(ROOT.parent / "demo").mkdir(exist_ok=True)
(ROOT.parent / "demo" / "index.html").write_text(html, encoding="utf8")

# Reference answers for checking the page's own solver (rounded inputs, same as the page sees)
A = np.concatenate(blob).reshape(-1, 365, 24)/10000; p, f = tariff(); s = Site(); ref = []
for z, d, m in [(0, 0, 1), (0, 198, 1), (1, 45, 2), (1, 300, 4), (2, 130, 3), (2, 364, 1)]:
    L, a, v = A[15, d]*4, A[z*5, d]*10, A[z*5 + m, d]*10
    r = schedule(L, v, p, f, s, 'ipm')
    ref.append([z, d, m, round(r["cost"], 6), round(realised_cost(L, a, p, f, r["c"] - r["d"]), 6),
                round(schedule(L, a, p, f, s)["cost"], 6)])
print(len(html)//1024, "KB"); print(ref)
