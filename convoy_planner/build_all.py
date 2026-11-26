"""
One-command build: roads -> synthetic threats -> features -> model -> scored graph.

Run this once before using the app:

    python build_all.py

It takes a few minutes, almost all of it the OpenStreetMap download. Every
result is written to cache/, and the Streamlit app only ever reads from there:
the app never downloads and never trains, so it starts instantly.

Add --force-download to fetch fresh road data instead of using the cache.
"""

import pickle
import sys
import time

import config
import features
import risk_model
import roads
import router
import synth_data


def main(force_download=False):
    started = time.time()
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # --- 1. Roads ----------------------------------------------------------
    print("\n[1/6] Road network")
    G = roads.load_graph(force_download=force_download)

    # --- 2. Synthetic threat data -----------------------------------------
    print("\n[2/6] Synthetic threat data  (FICTIONAL - generated locally)")
    zones = synth_data.make_threat_zones(G)
    synth_data.save_zones(zones)
    incidents = synth_data.make_incidents(zones)
    synth_data.save_incidents(incidents)
    print(
        f"  {len(zones['threats'])} threat zones, "
        f"{len(zones['no_go'])} no-go zones, "
        f"{len(incidents['lat'])} past incidents"
    )

    # --- 3. Features -------------------------------------------------------
    print("\n[3/6] Edge features")
    features_df = features.edge_features(G, zones, incidents)
    print(f"  feature table: {features_df.shape[0]} rows x {features_df.shape[1]} columns")
    print(f"  edges inside a no-go area: {int(features_df['in_no_go'].sum())}")

    # --- 4. Training samples and model ------------------------------------
    print("\n[4/6] Training samples and risk model")
    samples = synth_data.make_training_samples(features_df)
    print(f"  {len(samples):,} samples, {samples['label'].mean():.1%} labelled as incidents")
    model, metrics = risk_model.train(samples)
    risk_model.save(model, metrics)

    # --- 5. Score every edge ----------------------------------------------
    print("\n[5/6] Scoring every road segment")
    G = risk_model.score_graph(G, model, features_df)

    # --- 6. Precompute route costs and save -------------------------------
    print("\n[6/6] Route costs and cached graph")
    G = router.add_cost_attributes(G)

    # Pickle, not GraphML: GraphML stores everything as text, so risks and
    # costs would come back as strings and every comparison would be wrong.
    scored_path = config.CACHE_DIR / config.SCORED_GRAPH_FILE
    with open(scored_path, "wb") as handle:
        pickle.dump(G, handle)
    print(f"  saved scored graph to {scored_path}")

    risk_model.print_metrics(metrics)

    if metrics["roc_auc"] < 0.60:
        print(
            "WARNING: ROC AUC is close to 0.5, which means the model learned "
            "little. Check that the features and labels line up.\n"
        )

    print(f"Build finished in {time.time() - started:.0f} s.")
    print("Next step:  streamlit run app.py\n")


if __name__ == "__main__":
    main(force_download="--force-download" in sys.argv)
