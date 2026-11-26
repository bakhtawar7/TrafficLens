# Vehicle-count labelling protocol

This protocol records the human-counting rules used for the pilot annotation set. Count
vehicles as objects, not occupants. Keep first-pass and review-pass records separate.
Blank counts in `audited_counts.csv` mean that no human label for that pass is included;
they do not mean zero.

## Categories

Record a non-negative count for each category, using zero when none are present:

* `car`: passenger cars, including hatchbacks, sedans, SUVs, and vans used as cars.
* `bus`: public or private buses and coaches.
* `truck`: goods vehicles, lorries, pickups used for cargo, and tankers.
* `motorcycle`: motorcycles and scooters, with or without a rider.
* `rickshaw`: auto rickshaws and cycle rickshaws.
* `loader_rickshaw`: small motorised load carriers and three-wheel cargo vehicles.
* `other`: vehicles that fit none of the categories above. Record the specifics in notes.

## Counting rules

* Count real road vehicles, not signs, murals, billboards, or fixed scenery.
* Count a partly visible vehicle when enough is visible to identify its category.
* Count a distinct occluded vehicle only when the visible evidence supports it; do not
  guess from ambiguous fragments.
* Count a vehicle when its longest visible dimension is at least 12 pixels in the stored
  image. Exclude smaller objects as background detail.
* Count parked vehicles on the roadway, shoulder, or roadside. Do not count vehicles
  inside an enclosed showroom, garage, or parking structure that is not visible from the
  road.
* “Bike” means motorcycle; do not count the rider. Count passenger auto rickshaws as
  `rickshaw`, cargo auto rickshaws as `loader_rickshaw`, pedal bicycles and tangas as
  `other`.
* When a vehicle cannot be classified confidently, record it as `other` and explain why
  in notes.

## Recording and review

For each labelled image, record its item ID, category counts, pass number (`1` or `2`),
and any decision notes. A second-pass label is counted from scratch without looking at
the first-pass counts. Keep both records; do not silently replace one with the other.

When counts differ, use the category rules above and document adjudication in notes.
Archive-provided annotations are not human labels and must not be used to fill missing
human counts.
