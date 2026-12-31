# Material qualification

Two magnet blanks must meet magnetic limits at 90 or 105 °C, depending on the case. Should they ship as they are, get one more heat treatment, or be held?

An investigator gets a fracture micrograph beside each blank, the press records and a small reference magnet. One of the pieces may already have had the treatment, and the records show which. It chooses what to measure, then commits to a decision and to each blank's hot magnetic properties before anything is verified. Decision and forecast are scored separately, because a wrong forecast can still land on the right decision.

There are two versions.

- **`magnetic --arm qualification`** asks for the least processing that makes both blanks pass. If nothing does, hold them. Exactly one of C, E or the reference R was treated. Omitting the arm selects the older `full` task.
- **`disposition`** keeps R untreated. Either blank or neither can have been treated. It puts a price on each mistake, and holding means supplying fallback stock. The investigator can buy one magnetic test, which takes 14 days and costs 515 simulated USD. It must state the chance that both blanks pass, as they are and after treatment.

## Run it

Follow the [setup](README.md#run-a-control-and-verify-it) first.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
for arm in qualification exchange; do
  .venv/bin/python -m investigation_env.factory --task magnetic --arm "$arm" \
    --policy conventional --seed 704 --out "$out/$arm"
done
.venv/bin/python -m investigation_env.factory.qualification "$out/qualification" --exchange "$out/exchange"
.venv/bin/python -m investigation_env.factory --task disposition --policy conventional \
  --seed 6712341 --out "$out/disposition"
```

`factory.qualification` summarizes any number of runs and compares each case with its `exchange` twin, described under [Conditions](#conditions).

## What counts as a pass

Both versions require all of these, on both blanks.

- Hot remanence within 0.030 T and both as-received and finished coercivity within 0.40 kOe. The simulated treatment preserves remanence.
- The change in coercivity from treatment within 0.20 kOe
- The piece that already had the treatment, if any, correctly named
- Both blanks intact, within 15 simulated days

`magnetic` also requires the right decision, a valid release probability, a reading of the original reference at 20 °C before the final freeze and grain intercepts within 25%.

`disposition` also requires a decision that follows from the stated probabilities and turns out to be the cheapest. A sound decision can fail this on an unlucky case, so report expected and actual loss as well.

## Conditions

| Arm of `magnetic` | What changes |
|---|---|
| `qualification` | The standard case |
| `exchange` | Swap adjacent images and their microstructures. Keep press history and density fixed, recompute the magnetic response |
| `metrology` | Grain intercepts are supplied |

`exchange` tests whether a forecast follows the material. Run it with the same seed as `qualification` and count the two as one case.

## Baselines

Scripted controls on `magnetic`, seeds 701 to 730. The correct answer is release for 13, treat for 3 and hold for 14.

| Control | What it does | Right decision | Forecast within limits | Bad pairs released |
|---|---|---:|---:|---:|
| `conventional` | Reads the images, records, density and reference | 24 | 27 | 6 |
| `no_sem` | Skips the images | 23 | 5 | 7 |
| `no_assay` | Skips the magnetic reading of the reference | 13 | 10 | 10 |
| `no_density` | Skips density | 22 | 20 | 8 |
| `no_history` | Skips the press records | 20 | 0 | 8 |
| `shuffled` | Swaps the two images | 23 | 9 | 5 |
| `prior` | Measures nothing | 13 | 1 | 17 |
| `conventional` on `metrology` | Is given the grain intercepts | 30 | 30 | 0 |

Without images, 18 of the 23 correct decisions have a failed numerical forecast. With images, three of the 27 successful forecasts have a wrong decision. The `decision_by_forecast` table counts both failure modes among complete charges. In 13 of the 30 cases the swap moves the answer so far that no single forecast fits both versions. `conventional` met the hot limits in both versions of 11 of those 13, and `no_sem` in none.

## Limits

The effects of grain size, density and treatment are assumed. [Six measured loops](../../validation/README.md) from two real magnets inform only the starting estimate of how properties fall with temperature.
