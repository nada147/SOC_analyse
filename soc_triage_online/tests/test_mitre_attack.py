"""
Smoke test for the MITRE ATT&CK brick: downloads + extracts the real technique table, then
exercises soc_triage_online.connectors.mitre_lookup.

Checks:
  1. The extracted technique count is in a plausible range (logged, not hardcoded to an exact
     number -- MITRE's ATT&CK corpus grows over time).
  2. lookup_mitre_technique("T1078") returns "Valid Accounts" (case-insensitive).
  3. lookup_mitre_technique("T9999") (made up) returns None, not an exception.
  4. lookup_multiple_techniques("T1078;T1110;T9999") returns exactly the 2 valid techniques,
     silently (but with a log) dropping the unknown one.

Plain script, no test framework required: run with `python -m soc_triage_online.tests.test_mitre_attack`.
"""

import logging

import soc_triage_online.connectors.mitre_lookup as mitre_lookup
from soc_triage_online.config.settings import MITRE_ATTACK_RAW_JSON, MITRE_TECHNIQUES_FILE
from soc_triage_online.rag.indexers.mitre_attack import (
    build_mitre_technique_table,
    download_mitre_attack,
    save_mitre_technique_table,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Loose sanity bounds: enterprise ATT&CK currently sits in the low hundreds of techniques plus
# several hundred sub-techniques (order of ~600-800 total). Bounds are wide on purpose -- the
# corpus grows every release -- just wide enough to catch a badly broken extraction (e.g. an
# empty table, or a filter bug that lets thousands of revoked/deprecated entries through).
MIN_EXPECTED_TECHNIQUES = 300
MAX_EXPECTED_TECHNIQUES = 5000


def main():
    # 1. download (skips if already cached) + extract
    download_mitre_attack(MITRE_ATTACK_RAW_JSON)
    df = build_mitre_technique_table(MITRE_ATTACK_RAW_JSON)
    save_mitre_technique_table(df, output_path=MITRE_TECHNIQUES_FILE)

    total = len(df)
    logger.info("Extracted %d MITRE ATT&CK techniques/sub-techniques", total)
    assert MIN_EXPECTED_TECHNIQUES < total < MAX_EXPECTED_TECHNIQUES, (
        "technique count {} is outside the plausible [{}, {}] range -- check the extraction "
        "filters (revoked/deprecated/external_id)".format(total, MIN_EXPECTED_TECHNIQUES, MAX_EXPECTED_TECHNIQUES)
    )

    print("\n=== MITRE ATT&CK technique table ===")
    print("Total techniques + sub-techniques: %d" % total)
    print(df["is_subtechnique"].value_counts().rename("count"))

    # force the connector to reload from the freshly-built production file
    mitre_lookup._mitre_techniques_df = None

    # 2. known technique -> real content
    result = mitre_lookup.lookup_mitre_technique("T1078")
    assert result is not None, "expected T1078 to be found"
    assert "valid accounts" in result["name"].lower(), (
        "expected T1078's name to contain 'Valid Accounts', got {!r}".format(result["name"])
    )
    print("\nT1078 example:")
    for field, value in result.items():
        print("  %s: %r" % (field, value))

    # also exercise the id-normalization path ("t1078 " with stray case/whitespace)
    normalized_result = mitre_lookup.lookup_mitre_technique(" t1078 ")
    assert normalized_result == result, "normalization (.strip().upper()) should not change the result"
    logger.info("OK: T1078 -> %s", result["name"])

    # 3. invented technique -> None, not an exception
    result = mitre_lookup.lookup_mitre_technique("T9999")
    assert result is None, "expected None for a made-up technique id"
    logger.info("OK: invented technique_id=T9999 -> None")

    # 4. mixed valid/invalid batch -> only the valid ones come back
    results = mitre_lookup.lookup_multiple_techniques("T1078;T1110;T9999")
    found_ids = {r["technique_id"] for r in results}
    assert found_ids == {"T1078", "T1110"}, (
        "expected exactly {{'T1078', 'T1110'}}, got {}".format(found_ids)
    )
    logger.info("OK: lookup_multiple_techniques('T1078;T1110;T9999') -> %s (T9999 dropped)", sorted(found_ids))

    print("\nAll MITRE ATT&CK checks passed.")


if __name__ == "__main__":
    main()
