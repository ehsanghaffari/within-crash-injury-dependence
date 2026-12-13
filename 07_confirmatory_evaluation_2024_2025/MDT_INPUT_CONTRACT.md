# Montana compatible isolated data contract

The supplied public MDT 2016–2025 Excel files were inspected at the header level only (sheet 2, first row; sheet 1 is Section 407 notice). No protected record outcomes were read. Header findings:

- Crash table: Crash ID, County Name, Crash Date, Crash Severity, Collision Type, Weather, Lighting Condition, Road Surface Condition, etc.; no independently reported crash total persons/units or separate fatal/serious person counts.
- Vehicle table: Crash ID, County Name, Crash Date, Vehicle Number, Vehicle Type, Vehicle Occupant Count, Vehicle Fatality Count, Vehicle Injury Count; occupant count is not proof of entire crash roster, especially nonmotorists.
- Person table: Crash ID, County Name, Crash Date, Vehicle Number, Person Type, Occupant Injury Severity, etc.; no unique person identifier. A generated sequential row number cannot establish absence of duplicate person records.

Consequently this version does not ingest the mixed XLSX files, and cannot establish the required complete-crash estimand from the public tables alone. The default stage skips automatically. Do not derive the independent expected counts by counting the same observed rows or manufacture IDs to pass the checks. Obtain source-system identifiers, independently recorded totals and documented KA definitions from MDT or an existing verified data extract. MDT public source: https://www.mdt.mt.gov/publications/datastats/crashdata.aspx. No numeric injury mapping is guessed from headers.

## Eligible input format

The default directory is the sibling `MDT_Eligible_2016_2022` of the PennDOT raw directory; override with `--mdt-eligible-root`. Provide separate annual CSV exports, each containing **only eligible counties**. Never place mixed files in this directory. Excluded counties: Carter, Fallon, Liberty, Lincoln, Missoula, Park, Pondera, Richland, Silver Bow, Stillwater. Excluded years: 2023–2025. Full county names, case-insensitive; unknown county rejected. Records in unit/person tables carry the same county/year as their crash. Each year 2016–2022 has three files:

| Filename | Columns |
|---|---|
| crash_YYYY.csv | crash_id,year,county,reported_people,reported_units,reported_K,reported_A,collision,weather,lighting,road_surface |
| unit_YYYY.csv | crash_id,year,county,unit_id,reported_people,vehicle_type,motor_unit |
| person_YYYY.csv | crash_id,year,county,unit_id,person_id,injury,role,motor_occupant |

`reported_people` at crash and unit levels and `reported_units`, `reported_K`, `reported_A` must be independent source-system counts. `injury`: K fatal within 30 days, A comparable suspected serious injury, B suspected minor, C possible, O no injury, U unknown/indeterminate. Only map from verified historical MDT code definitions. `motor_unit` and `motor_occupant`: 0 or 1, positively established motor-vehicle unit and occupant; unresolved = 0, crash-only. `role`: driver, passenger, nonmotor, other, unknown. Identifiers must be stable source-system identifiers, not artificial row numbers. Collision/weather/lighting/road_surface/vehicle_type are state-local raw categorical values (blank allowed as an explicit category); not required to match Pennsylvania codes. Counts must be integers >=0.

`SOURCE_PROVENANCE.json` contains nonempty source descriptions and reference links or filenames for provider, source_reference, injury_code_dictionary, person_id_source, crash_person_count_source, crash_unit_count_source, unit_person_count_source, crash_K_A_count_source, motor_eligibility_source, partition_export_method. These are provenance, not approvals. Machine checks cannot establish that the source descriptions are truthful; verify them against the source documentation. Example JSON and CSV headers in MDT_templates/ are documentation only and are intentionally not usable data. No records from the mixed spreadsheets are read by the final launcher.

Input year/county projections checked before reading outcome fields from each isolated export. Headers, duplicate keys, orphan links, independent counts, observed injury reconciliation, cohort attrition and event support are validated. 2022 outcome data are read only after local models are fitted; the 2022 filename existence check is not outcome access. If MDT is skipped, Pennsylvania remains publishable as a temporal study, and no geographic transfer claim is made.

## v1.1 implementation clarification

The original entity-key convention is person ID unique within crash and unit (`person_id_scope: "crash_unit"`, default). If the source documentation establishes crash-wide uniqueness, set `person_id_scope: "crash"` in the source provenance JSON; duplicate person identifiers across units within a crash then fail as well. The source must establish which convention is correct; this is not a data-derived choice or a model parameter. Isolated CSV bytes are snapshotted once for partition-key and payload parsing, with content hashes verified before and after parsing and a second partition check on the payload. The 2022 snapshot and its content fingerprint are created only after the local model/calibration freeze. Changed holdout bytes or changed frozen development identity stop the MDT stage, not PA. The provenance file and local hashes are not cryptographic proof of independent source counts. Local pickle files must be trusted.
