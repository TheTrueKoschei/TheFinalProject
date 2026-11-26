# Build notes — decisions made along the way

Short record of every choice the spec left open, and why it went that way.
Written for the presentation: if someone asks "why did you do it like that?",
the answer is here.

## Decisions

**A separate `geo.py` helper module.** The spec put the local projection
inside `features.py`, but `router.py` needs the same haversine distance for
its A\* heuristic and `synth_data.py` needs the same projection to scatter
incidents. Rather than import features from the router, the three shared
functions live in `geo.py`. One place to get the coordinate maths right.

**`is_night` as a column, not a separate model.** Day and night could have
been two models. One model with an `is_night` feature is simpler, trains on
all 30,000 rows at once, and lets the feature-importance chart show how much
night actually matters — which is a better thing to show in a demo.

**Night is 19:00–06:00 inclusive**, matching the spec's incident weighting.
`DAY_HOUR = 12` and `NIGHT_HOUR = 22` are the representative hours used when
scoring the whole graph, so "Day" and "Night" in the app mean midday and
10 pm rather than an average.

**Day and night risk are both precomputed.** `score_graph` writes `risk_day`
and `risk_night` onto every edge, and `build_all.py` precomputes all six
`cost_<mode>_<day|night>` attributes. Switching Day→Night in the app is then
instant: no model calls, no recomputation, just a different weight string.

**Three extra columns in the feature table.** `in_no_go` is in the table but
deliberately *not* a model feature — a closed area is an order, not a
prediction, so it blocks edges in the router instead. `mid_lat`/`mid_lon` are
kept only for drawing the risk heat layer.

**`zone_exposure` fades out to 1.5× the zone radius.** Risk that stopped dead
at the circle's edge would give A\* a cliff rather than a gradient, and the
detours would look arbitrary. The 1.5 factor comes straight from the spec's
formula; this note just records why it is not 1.0.

**Mean risk is length-weighted.** A plain average over segments would let a
20 m side street count as much as 2 km of highway. Weighting by length is
what makes "mean risk 0.21" mean something comparable between routes.

**Strongly connected component, not weakly.** A convoy has to be able to
drive both ways, and `nx.astar_path` on a directed graph needs genuine
reachability. Weak connectivity would leave one-way traps in the graph.

**Snapping happens on the filtered graph.** `find_routes` removes the no-go
edges *before* calling `nearest_nodes`, and also drops nodes left with no
usable edges. Snapping first would let a click land on a junction only
reachable through a closed area, and every search from it would fail.

**`PRESET_POINTS` are public landmarks** (clock tower, bus terminal, railway
station, two road locations). They are only map coordinates — chosen because
they are far enough apart to produce interesting routes, and recognisable to
anyone who knows the city.

**Identical paths are flagged, not hidden.** When two modes return the same
route the table says "same path as Fastest". That is informative — it means
the fastest route was already the safe one — and hiding it would make the app
look broken.

**`MAX_SAFEST_TIME_PENALTY = 0.40` lives in `config.py`** rather than being
hardcoded in the recommendation rule, since it is exactly the kind of number
a demonstrator might want to argue about.

**Dark map is a checkbox, not the default.** The light OpenStreetMap tiles
make the orange threat zones and coloured routes much easier to read on a
projector; the dark option is there for the look.

**Risk heat layer is capped.** Drawing all ~59,000 road segments produced a
36 MB map that took 17 seconds to render — enough to stall a live demo. The
layer now draws only segments at or above `HEAT_MIN_RISK` (0.25), capped at
`HEAT_MAX_SEGMENTS` (6,000), sorted so the cut always drops the least
interesting ones first. That is 3.6 MB and under 2 seconds, and the caption
under the map says exactly what is being shown.

**Dark map is CSS-inverted OpenStreetMap, not CartoDB.** The obvious choice was
`CartoDB dark_matter`, as the spec suggested, but the installed folium warns
that *"CartoDB tiles now require an API key"* and the tiles come back blank.
Rather than add a key the project does not need, the dark option applies a CSS
filter (`invert(1) hue-rotate(180deg)`) to the Leaflet tile pane. The overlays
drawn on top — zones, routes, markers — keep their real colours, and no extra
service is involved.

**"Fastest" means shortest.** With α = 0 the cost is pure distance, which is
the spec's formula. Since convoy speed depends on road class, the shortest
route is occasionally *slower* than a longer one on main roads, so the Safest
route can come out quicker than the Fastest one. The recommendation wording
handles that case explicitly ("Safest is actually 15% quicker...") rather than
printing a nonsensical "-15% more travel time", and there is a test for it.

## Deviations from the spec

**`CONVOY_OVERPASS_URL` environment variable.** The default Overpass endpoint
(`overpass-api.de`) was unreachable from the machine this was built on, so
`roads.py` accepts an override:

```
set CONVOY_OVERPASS_URL=https://overpass.private.coffee/api
```

Left unset — which is the normal case — OSMnx uses its own default endpoint.
Nothing else in the project touches the network.

**An extra `cache/incidents.geojson`.** The spec only required the zones to be
saved. The incidents are saved too, because they are what the
`incidents_500m` feature is built from, and being able to look at them makes
the feature explainable.

**An optional `tools/fetch_osm_xml.py`.** The machine this was built on could
not reach *any* Overpass endpoint — the default host's connections were reset
and two public mirrors timed out — so the road download could not be tested at
all. Rather than leave it unverified, this script fetches the same roads from
the main OpenStreetMap API (`api.openstreetmap.org`), which answers in about a
second. It splits the region into a 12×12 grid because the API caps each
request at 50,000 nodes, keeps only drivable ways using the same filter OSMnx
applies for `network_type="drive"`, and writes `cache/region.osm`, which
`roads.py` now picks up automatically. It is a genuine fallback for demo day,
not just a build-time workaround: if Overpass is down, this still works.

**Python version.** The spec targets Python 3.10–3.12, which is what
`requirements.txt` is pinned for and what the laptop runs. The build was
developed and verified on 3.13 and works there.

## Known limits (worth saying out loud in the presentation)

- The risk model is trained on **synthetic** data from a formula we wrote. A
  high ROC AUC proves it recovered a planted pattern from noisy labels, not
  that it predicts real-world risk. Real incident data would be needed for
  that, and the honest caveat is in the app's About box.
- The equirectangular projection is accurate to a few metres over 8 km. It
  would need replacing with a proper projected CRS for a region-sized map.
- Convoy travel time comes from a fixed speed per road class. It ignores
  traffic, gradient, convoy length and halts.
- `HIGH_RISK = 0.6` is a presentation threshold, not a calibrated one — and
  with the default data the model's *daytime* predictions only just reach it
  (about 0.1% of roads, against 1.5% at night). So the "km in high risk"
  column is effectively a night-time measure. The spec fixes the value at 0.6
  so it has been left there, but lowering it to about 0.45 would make that
  column informative during the day too. `config.py` says so at the setting.

## What was actually verified, and how

Run on the build machine, not assumed:

- `python build_all.py` end to end: 25,779 nodes and 59,368 edges of real
  Dehradun road network, 6 threat zones, 2 no-go zones, 400 incidents, 30,000
  training rows, **ROC AUC 0.670** against a 0.805 majority baseline and 0.5
  coin-flip, in 21 seconds (after the road download).
- `pytest convoy_planner/tests` — 22 passed, including the three that route on
  the real cached graph.
- The Streamlit app driven in a real browser: both points set by clicking the
  map, the preset dropdowns, *Reset points*, Day and Night, the threat-zone
  and heat layers, the dark map, the comparison table, and the About expander.
  No console or Python errors.
- Routing checked over all ten preset pairs in both day and night. The clearest
  demo pair is **ISBT Dehradun → Rajpur Road (north) at night**: Safest removes
  0.65 km of high-risk road and drops the worst segment from 0.72 to 0.32, for
  5 extra minutes.

The one thing **not** verified here is the normal Overpass download path, which
no endpoint would serve from this machine. That code is unchanged from the
spec; `tools/fetch_osm_xml.py` exists because of it.
