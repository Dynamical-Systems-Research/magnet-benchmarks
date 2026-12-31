"""Host sensitivity check for lots. Synthetic inputs, no purchases or investigator scores."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import lots

PLANTS, FUTURE = 128, 4
FIXED = dict(lots._WEAK, shifts=(np.sqrt(np.mean(np.square(lots.SHIFTS))),),
             gains=(np.sqrt(np.mean(np.square(lots.GAINS))),))


def _stream(block, plant, purpose, index=0):
    return np.random.default_rng([713019, block, plant, purpose, index])


def _inputs(block, plant, index):
    # Certified inputs isolate inference from image reading and instrument choices.
    rng = _stream(block, plant, 4, index)
    r = lots._reference_piece(rng)
    spec = dict(min_H=round(r["Hci_kOe"] * rng.uniform(.62, .92), 2),
                min_B=round(r["Br_T"] * rng.uniform(.90, .98), 3), **lots._PRICES[int(rng.integers(2))])
    return r, spec, rng.choice([6, 18], 2), rng.uniform(6910, 7490, 2), rng.uniform(.9, 3.4, 2)


def _predict(inputs, pilots, prior):
    r, spec, *features = inputs
    b = lots.infer(dict(R=r, pilots=pilots), *features, **prior)
    p, q = lots.chances(b, spec)
    prices = lots.losses(spec, p, q)
    return dict(mu=(b["weight"] @ b["mean"])[:4].tolist(), sd=lots.error_bars(b)[:2].tolist(),
                release=p, finish=q, choice=min(prices, key=prices.get))


def _gain(f):
    return np.subtract(f["mu"][2:], f["mu"][:2])


def forecasts(block, plant):
    def history(**changes):
        law = lots._law(_stream(block, plant, 0))
        return lots._pilots(_stream(block, plant, 1), dict(law, **changes))

    pilots = history()
    foreign = lots._pilots(_stream(block, plant, 3), lots._law(_stream(block, plant, 2)))
    fitted = lots._BELIEFS["fitted"]
    rows = []
    for i in range(FUTURE):
        x = _inputs(block, plant, i)
        row = {k: _predict(x, pilots, lots._BELIEFS[k]) for k in ("fitted", "transfers", "wary")}
        row["fixed"] = _predict(x, pilots, FIXED)
        row["foreign"] = _predict(x, foreign, fitted)
        rows.append(row)

    # Same certified pair and random draws. Change only the named pilot effect.
    x = _inputs(block, plant, 0)
    sham = _predict(x, pilots[::-1], fitted)
    for k, v in rows[0]["fitted"].items():
        if k == "choice":
            assert sham[k] == v
        else:
            np.testing.assert_allclose(sham[k], v, rtol=0, atol=1e-9)
    response = {}
    for name, prior in (("fitted", fitted), ("fixed", FIXED)):
        lo, hi = [_predict(x, history(shift_sd=s), prior) for s in (min(lots.SHIFTS), max(lots.SHIFTS))]
        a, b = [_predict(x, history(gain=g), prior) for g in (.10, .20)]
        response[name] = [float(np.mean(np.subtract(hi["sd"], lo["sd"]))),
                          float(np.mean(_gain(b) - _gain(a)))]
    return dict(block=block, plant=plant, forecasts=rows, response=response)


def _losses(block, plant, index, row):
    r, spec, holds, rho, size = _inputs(block, plant, index)
    law = lots._law(_stream(block, plant, 0))
    rng = _stream(block, plant, 5, index)
    effects = lots._lot_effects(rng, law)
    b, h, f = np.array([lots._blank(rng, law, r, d, x, t, *effects)
                        for d, x, t in zip(rho, size, holds)]).T
    y = np.array([min(b) >= spec["min_B"] and min(v) >= spec["min_H"] for v in (h, f)], float)
    costs = lots.losses(spec, *y)
    for pred in row.values():
        err = np.log(h) - pred["mu"][:2]
        sd = np.array(pred["sd"])
        yield [np.mean(np.log(sd) + .5 * (err / sd)**2),
               np.mean((y - [pred["release"], pred["finish"]])**2),
               np.mean(abs(_gain(pred) - np.log(f / h))), costs[pred["choice"]]]


def evaluate(records, block):
    assert [r["plant"] for r in records] == list(range(PLANTS))
    names = list(records[0]["forecasts"][0])
    assert names[0] == "fitted"
    per_plant = []
    for plant, record in enumerate(records):
        rows = record["forecasts"]
        assert record["block"] == block and len(rows) == FUTURE and all(list(row) == names for row in rows)
        per_plant.append(np.mean([list(_losses(block, plant, i, row)) for i, row in enumerate(rows)], axis=0))
    scores = np.array(per_plant)
    idx = _stream(block, 0, 6).integers(PLANTS, size=(4000, PLANTS))
    print("block", block, "  log Hci moment loss / joint Brier / log gain MAE / pair USD")
    for j, name in enumerate(names):
        print(name, "means", scores[:, j].mean(0))
        if j:
            diff = scores[:, j] - scores[:, 0]
            print("  minus fitted", diff.mean(0), "95% paired intervals",
                  np.percentile(diff[idx].mean(1), [2.5, 97.5], axis=0))
    for name in ("fitted", "fixed"):
        delta = np.array([r["response"][name] for r in records])
        print(name, "mean changes in log Hci SD and gain", delta.mean(0),
              "positive changes", (delta > 1e-9).sum(0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("forecast", "check"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.action == "forecast":
        with args.path.open("x") as out:
            for block in range(2):
                for plant in range(PLANTS):
                    print(json.dumps(forecasts(block, plant), allow_nan=False), file=out)
    else:
        records = [json.loads(line) for line in args.path.read_text().splitlines()]
        assert len(records) == 2 * PLANTS
        for block in range(2):
            evaluate(records[block * PLANTS:(block + 1) * PLANTS], block)
