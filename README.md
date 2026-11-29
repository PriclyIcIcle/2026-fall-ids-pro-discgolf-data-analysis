# Disc Golf MPO: Putting and Tournament Performance

# This is work in progress

**Authors:** Lauri Andre Anier, Gregory Landrat

## Motivation and goal

In disc golf, the strokes that decide a tournament often happen close to the basket. We want to know how much putting really matters. Our data holds every recorded throw of the MPO (open men's) division at three 2025 DGPT playoff events: Green Mountain Championship, MVP Open and Tour Championship (33 players, 23,195 throws).

Goals:
1. Clean the throw data and derive new efficiency metrics.
2. Use clustering to group players into distinct archetypes.
3. Build a predictive model that evaluates the impact of putting statistics on tournament performance.

## What is in which file

| File | Content |
|---|---|
| `blank` | |
|  `blank` |  |
|  `blank` | |
|  `blank` | |

## Data preparation in short

- Renamed columns to lowercase (`pdga_num`, `par`) and converted `event_id` from text to integer.
- Dropped `division` (always MPO) and `tournament` (repeats `event_id`); added a short `event_name`.
- Added `distance_m` (`distance_ft` x 0.3048).
- Added `prev_location`, `prev_distance_m`, `is_putt` and `putt_made`, because a putt's distance and result are on two different rows in the raw data.
- No rows were removed. Checks confirm that throw numbers run 1..n on every hole and that the score label always matches throws minus par.
- Known limitation: `distance_ft` is missing for 1,109 putts, all of them missed putts. We did not fill these, so putts are analysed by circle (Circle 1 / Circle 2), not by distance.

## How to repeat the analysis

1. Install the requirements: `pip install pandas pyreadr`
2. Find and download the dataset from `https://users.aalto.fi/~ave/casestudies/disc_putting/disc_putting.html#mpo-predicted-putting-probabilities`
3. Put `x3_MPO_all_throws_raw.Rdata` in `data/raw/`.
4. Clean the dataset.
5. Run the analiyzing

## Data split

The data is split by time, one whole tournament at a time: Green Mountain and MVP Open for training, Tour Championship (played last) for testing. Features are built from rounds 1-2 and the outcome is measured in rounds 3-4, so putting results from the predicted rounds do not leak into the inputs.
