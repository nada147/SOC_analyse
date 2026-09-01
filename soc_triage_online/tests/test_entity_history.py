"""
Smoke test for the entity_history brick: builds the unified table on a row subset of
GUIDE_Train.parquet (fast), then exercises soc_triage_online.connectors.entity_history_lookup.

Checks:
  1. detect_sentinel_value() correctly flags a dominant value and ignores a non-dominant one
     (unit check on the generalized sentinel-detection logic itself).
  2. A known entity with enough history returns status="ok" consistent with the built table.
  3. An entity with too little history (or never seen) is flagged as such, never handed out
     as if tp_rate were meaningful.
  4. The same numeric entity_id under two different entity_type values returns two
     different results (non-regression on GUIDE's per-column id anonymization overlap).
  5. If the real production entity_history.parquet has been built, no row's total_occurrences
     is anywhere near the size of the dataset -- a regression guard for the sentinel-filtering
     bug (a wrongly-kept sentinel value inflates one "entity" to a huge, bogus occurrence count).
     Checked PER entity_type against its own ceiling in SANITY_CEILINGS, not one global number:
     "detector" has a legitimately different volume profile than the other 4 types (see
     rag.indexers.entity_history.SENTINEL_THRESHOLD_OVERRIDES).
  6. detect_sentinel_value() still finds the exact sentinel values already verified manually on
     the real GUIDE_Train.parquet during this project (KNOWN_SENTINELS) -- catches a silent
     regression if this function's logic, or the source data, ever changes.

Plain script, no test framework required: run with `python -m soc_triage_online.tests.test_entity_history`.
"""

import logging
import os
import tempfile

import pandas as pd
import pyarrow.parquet as pq

import soc_triage_online.connectors.entity_history_lookup as ehl
from soc_triage_online.config.settings import ENTITY_HISTORY_FILE, RAW_GUIDE_TRAIN_PATH
from soc_triage_online.rag.indexers.entity_history import (
    BASE_COLUMNS,
    ENTITY_COLUMN_MAP,
    build_all_entity_history,
    detect_sentinel_value,
    save_entity_history,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SUBSET_ROWS = 200_000
SYNTHETIC_COLLISION_ID = 999999001  # used only if the subset has no natural id overlap

# Per-entity_type sanity ceilings, far above what any legitimate entity of that type should
# reach -- used to catch a sentinel value slipping through the filter and inflating one
# "entity" to bogus counts. A SINGLE global ceiling doesn't work here: "detector" has a
# fundamentally different volume profile than the other 4 types -- it has no "absence" sentinel
# at all (see rag.indexers.entity_history.SENTINEL_THRESHOLD_OVERRIDES: DetectorId's most active
# values legitimately reach the hundreds of thousands, confirmed empirically on the real
# production table, not a filtering bug). Applying the other types' 50k ceiling to detector
# used to fail this test on every run.
SANITY_CEILINGS = {
    "account": 50_000,
    "device": 50_000,
    "ip": 50_000,
    "hash": 50_000,
    "detector": 500_000,
}

# Sentinel values already verified manually on the real GUIDE_Train.parquet during this project
# (the source rag.indexers.entity_history.build_all_entity_history reads by default -- see
# RAW_GUIDE_TRAIN_PATH above). Regression guard: if detect_sentinel_value's logic, or the source
# data itself, ever changes, this fails loudly instead of silently feeding a wrong sentinel into
# the production table.
KNOWN_SENTINELS = {
    "DeviceId": 98799,
    "IpAddress": 360606,
    "Sha256": 138268,
}


def _assert_occurrences_within_ceilings(df, context):
    """Check total_occurrences.max() against each entity_type's OWN entry in SANITY_CEILINGS --
    never a single global number (see SANITY_CEILINGS comment for why)."""
    for entity_type, group in df.groupby("entity_type"):
        ceiling = SANITY_CEILINGS.get(entity_type)
        assert ceiling is not None, (
            "entity_type={!r} found in {} has no entry in SANITY_CEILINGS -- add one rather "
            "than silently skipping the sanity check for a new entity type".format(entity_type, context)
        )
        max_occurrences = group["total_occurrences"].max()
        assert max_occurrences < ceiling, (
            "{}: entity_type={!r} total_occurrences.max()={} exceeds its {} sanity ceiling -- a "
            "sentinel value is probably leaking through the filter again".format(
                context, entity_type, max_occurrences, ceiling)
        )
        logger.info("OK (%s): entity_type=%s total_occurrences.max()=%s < %s",
                    context, entity_type, max_occurrences, ceiling)


def _write_raw_subset(subset_path):
    """Read the first SUBSET_ROWS evidence rows (only the needed columns) and write them to subset_path."""
    columns = BASE_COLUMNS + list(ENTITY_COLUMN_MAP.values())
    pf = pq.ParquetFile(RAW_GUIDE_TRAIN_PATH)
    batch = next(pf.iter_batches(batch_size=SUBSET_ROWS, columns=columns))
    subset_df = batch.to_pandas()
    subset_df.to_parquet(subset_path, index=False)
    logger.info("Wrote raw subset: %d rows to %s", len(subset_df), subset_path)
    return subset_df


def _find_natural_collision(unified_df):
    """Look for an entity_id shared by two different entity_type groups in the built table."""
    by_type = {t: set(g["entity_id"]) for t, g in unified_df.groupby("entity_type")}
    types = list(by_type.keys())
    for i in range(len(types)):
        for j in range(i + 1, len(types)):
            common = by_type[types[i]] & by_type[types[j]]
            if common:
                return types[i], types[j], next(iter(common))
    return None


def _inject_synthetic_collision(unified_df):
    """Append two synthetic rows sharing SYNTHETIC_COLLISION_ID under different entity_types."""
    template = unified_df.iloc[0].to_dict()
    row_a = dict(template, entity_type="account", entity_id=SYNTHETIC_COLLISION_ID,
                 count_BenignPositive=1, count_FalsePositive=0, count_TruePositive=9,
                 total_occurrences=10, tp_rate=0.9)
    row_b = dict(template, entity_type="device", entity_id=SYNTHETIC_COLLISION_ID,
                 count_BenignPositive=9, count_FalsePositive=1, count_TruePositive=0,
                 total_occurrences=10, tp_rate=0.0)
    return pd.concat([unified_df, pd.DataFrame([row_a, row_b])], ignore_index=True)


def test_detect_sentinel_value():
    """Unit check: the generalized detector flags a dominant value, and only a dominant one."""
    dominant = pd.Series([42] * 950 + list(range(50)))  # 42 covers 95% of rows
    no_dominant = pd.Series(list(range(1000)))  # every value is unique, nothing dominates

    value, frac = detect_sentinel_value(dominant, threshold=0.10)
    assert value == 42, "expected the 95%-frequent value to be detected as the sentinel"
    assert frac > 0.9

    value, frac = detect_sentinel_value(no_dominant, threshold=0.10)
    assert value is None, "expected no sentinel to be detected when no value dominates"
    logger.info("OK: detect_sentinel_value distinguishes a dominant value from a flat distribution")


def test_known_sentinel_values():
    """
    Regression guard: detect_sentinel_value() must still find the exact sentinel values already
    verified manually on the real GUIDE_Train.parquet during this project (see KNOWN_SENTINELS).
    """
    for column, expected_value in KNOWN_SENTINELS.items():
        series = pd.read_parquet(RAW_GUIDE_TRAIN_PATH, columns=[column])[column]
        value, frac = detect_sentinel_value(series)
        assert value == expected_value, (
            "expected sentinel for {!r} to be {!r}, got {!r} ({:.1f}% of rows) -- either "
            "GUIDE_Train.parquet changed or detect_sentinel_value's logic regressed".format(
                column, expected_value, value, frac * 100)
        )
        logger.info("OK: sentinel for %s is still %r (%.1f%% of rows)", column, value, frac * 100)


def test_production_entity_history_sane():
    """If the real entity_history.parquet has been built, sanity-check its occurrence counts."""
    if not os.path.exists(ENTITY_HISTORY_FILE):
        logger.warning("Skipping production sanity check: %s does not exist yet (run the indexer first).",
                        ENTITY_HISTORY_FILE)
        return

    df = pd.read_parquet(ENTITY_HISTORY_FILE, columns=["entity_type", "total_occurrences"])
    print("\n=== production entity_history.parquet: total_occurrences distribution ===")
    print(df.groupby("entity_type")["total_occurrences"].describe())

    _assert_occurrences_within_ceilings(df, "production entity_history.parquet")


def main():
    test_detect_sentinel_value()
    test_known_sentinel_values()

    with tempfile.TemporaryDirectory() as tmp_dir:
        subset_raw_path = os.path.join(tmp_dir, "GUIDE_Train_subset.parquet")
        entity_history_path = os.path.join(tmp_dir, "entity_history.parquet")

        _write_raw_subset(subset_raw_path)

        unified_df = build_all_entity_history(raw_path=subset_raw_path)
        assert not unified_df.empty, "expected a non-empty entity history table from the subset"
        _assert_occurrences_within_ceilings(unified_df, "subset build")

        collision = _find_natural_collision(unified_df)
        if collision:
            type_a, type_b, collision_id = collision
            logger.info("Found a natural id collision in the subset: entity_id=%s appears as both "
                        "%r and %r", collision_id, type_a, type_b)
        else:
            logger.info("No natural id collision in this subset; injecting a synthetic one "
                        "(entity_id=%s) to test the composite-key lookup mechanism.",
                        SYNTHETIC_COLLISION_ID)
            unified_df = _inject_synthetic_collision(unified_df)
            type_a, type_b, collision_id = "account", "device", SYNTHETIC_COLLISION_ID

        save_entity_history(unified_df, output_path=entity_history_path)

        # --- readable summary -------------------------------------------------
        print("\n=== entity_history summary (subset of %d raw rows) ===" % SUBSET_ROWS)
        print(unified_df["entity_type"].value_counts().rename("unique_entities"))
        print("\ntotal_occurrences distribution:")
        print(unified_df["total_occurrences"].describe())
        print("\nSample rows:")
        print(unified_df.sample(min(5, len(unified_df)), random_state=0).to_string(index=False))
        print()

        # --- prime the lookup module's cache with our subset-built table ------
        ehl._entity_history_df = ehl._load_entity_history(path=entity_history_path)

        # 2. known entity with enough history -> status "ok", consistent with the built table
        eligible = unified_df[unified_df["total_occurrences"] >= ehl.DEFAULT_MIN_OCCURRENCES]
        assert not eligible.empty, "expected at least one entity with enough history in the subset"
        known_row = eligible.iloc[0]
        result = ehl.lookup_entity_history(known_row["entity_type"], known_row["entity_id"])
        assert result["status"] == "ok", "expected status=ok for an entity with enough history"
        assert result["total_occurrences"] == known_row["total_occurrences"]
        assert result["tp_rate"] == known_row["tp_rate"]
        logger.info("OK: known entity (%s, %s) -> %s", known_row["entity_type"],
                    known_row["entity_id"], result)

        # 3a. entity seen but below min_occurrences -> flagged, not a bare (misleading) tp_rate
        sparse = unified_df[unified_df["total_occurrences"] < ehl.DEFAULT_MIN_OCCURRENCES]
        if not sparse.empty:
            sparse_row = sparse.iloc[0]
            result = ehl.lookup_entity_history(sparse_row["entity_type"], sparse_row["entity_id"])
            assert result["status"] == "historique_insuffisant"
            assert "tp_rate" not in result
            logger.info("OK: sparse entity (%s, %s, total_occurrences=%s) -> %s",
                        sparse_row["entity_type"], sparse_row["entity_id"],
                        sparse_row["total_occurrences"], result)

        # 3b. invented entity -> "jamais_vu", not an error
        made_up_id = int(unified_df["entity_id"].max()) + 123_456_789
        result = ehl.lookup_entity_history("account", made_up_id)
        assert result == {"status": "jamais_vu", "total_occurrences": 0}
        logger.info("OK: invented entity_id=%s -> %s", made_up_id, result)

        # 4. same numeric entity_id, different entity_type -> different results
        result_a = ehl.lookup_entity_history(type_a, collision_id)
        result_b = ehl.lookup_entity_history(type_b, collision_id)
        assert result_a["status"] == "ok" and result_b["status"] == "ok"
        assert result_a != result_b, (
            "entity_id={} collided across entity_type but returned identical results "
            "-- the composite key is not being honored".format(collision_id)
        )
        logger.info("OK: entity_id=%s differs by entity_type -> %r=%s vs %r=%s",
                    collision_id, type_a, result_a, type_b, result_b)

    # 5. production table sanity check (only runs if entity_history.parquet already exists)
    test_production_entity_history_sane()

    print("All entity_history checks passed.")


if __name__ == "__main__":
    main()
