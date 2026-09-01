"""
Smoke test for the CISA COUN7ER countermeasures brick: exercises
soc_triage_online.connectors.countermeasure_lookup against the real, already-built
coun7er_countermeasures.parquet table. Unlike mitre_attack/entity_history, this table doesn't
need to be freshly built for a fast test -- it's a small, static, offline-extracted reference
table already checked into data/knowledge_base/ -- so this test just reads it directly.

Checks:
  1. lookup_countermeasures("T1078") returns a non-empty list (we know by manual observation
     there are dozens of entries for this technique -- checking len(...) > 0 rather than an
     exact count, so this test doesn't break if CISA's dataset is updated).
  2. lookup_countermeasures("T9999") (made-up technique) returns an EMPTY LIST, never None --
     this is the function's explicit documented contract, checked precisely.
  3. lookup_countermeasures_for_multiple("T1078;T9999") returns a dict with BOTH keys present,
     T9999 mapped to an empty list (not omitted from the dict, not None).
  4. Every countermeasure dict returned has non-empty countermeasure_id/name/description fields.

Plain script, no test framework required: run with
`python -m soc_triage_online.tests.test_countermeasure_lookup`.
"""

import logging

import soc_triage_online.connectors.countermeasure_lookup as countermeasure_lookup

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

KNOWN_TECHNIQUE_WITH_COUNTERMEASURES = "T1078"
MADE_UP_TECHNIQUE = "T9999"


def main():
    # 1. known technique -> non-empty list
    countermeasures = countermeasure_lookup.lookup_countermeasures(KNOWN_TECHNIQUE_WITH_COUNTERMEASURES)
    assert len(countermeasures) > 0, (
        "expected at least one countermeasure for {!r}".format(KNOWN_TECHNIQUE_WITH_COUNTERMEASURES)
    )
    logger.info("OK: %s -> %d countermeasure(s)", KNOWN_TECHNIQUE_WITH_COUNTERMEASURES, len(countermeasures))

    # 4. every countermeasure has non-empty core fields
    for cm in countermeasures:
        for field in ("countermeasure_id", "name", "description"):
            value = cm.get(field)
            assert value, "countermeasure {!r} has an empty/missing {!r} field".format(cm, field)
    logger.info("OK: every countermeasure for %s has non-empty countermeasure_id/name/description",
                KNOWN_TECHNIQUE_WITH_COUNTERMEASURES)

    print("\nSample countermeasure for %s:" % KNOWN_TECHNIQUE_WITH_COUNTERMEASURES)
    for field, value in countermeasures[0].items():
        print("  %s: %r" % (field, value))

    # 2. made-up technique -> empty list, never None (explicit contract, checked precisely)
    result = countermeasure_lookup.lookup_countermeasures(MADE_UP_TECHNIQUE)
    assert result == [], (
        "expected an empty list (not None/other) for a made-up technique_id, got {!r}".format(result)
    )
    logger.info("OK: invented technique_id=%s -> [] (not None)", MADE_UP_TECHNIQUE)

    # 3. mixed valid/invalid batch -> dict has BOTH keys, invalid one mapped to []
    combined = "{};{}".format(KNOWN_TECHNIQUE_WITH_COUNTERMEASURES, MADE_UP_TECHNIQUE)
    results = countermeasure_lookup.lookup_countermeasures_for_multiple(combined)
    assert KNOWN_TECHNIQUE_WITH_COUNTERMEASURES in results, (
        "expected {!r} in the result dict".format(KNOWN_TECHNIQUE_WITH_COUNTERMEASURES)
    )
    assert MADE_UP_TECHNIQUE in results, (
        "expected {!r} present in the result dict even with no countermeasures (as an empty "
        "list, not omitted)".format(MADE_UP_TECHNIQUE)
    )
    assert results[MADE_UP_TECHNIQUE] == [], (
        "expected {!r} mapped to an empty list, got {!r}".format(MADE_UP_TECHNIQUE, results[MADE_UP_TECHNIQUE])
    )
    assert len(results[KNOWN_TECHNIQUE_WITH_COUNTERMEASURES]) == len(countermeasures)
    logger.info(
        "OK: lookup_countermeasures_for_multiple(%r) -> {%s: %d cm(s), %s: []}",
        combined, KNOWN_TECHNIQUE_WITH_COUNTERMEASURES,
        len(results[KNOWN_TECHNIQUE_WITH_COUNTERMEASURES]), MADE_UP_TECHNIQUE,
    )

    print("\nAll COUN7ER countermeasure_lookup checks passed.")


if __name__ == "__main__":
    main()
