-- Reference schema for the talk-to-data SQLite database.
-- The table is created programmatically by src/data/loader.py:build_database()
-- from the (real or synthetic) Home Credit application data. This file documents
-- the core columns the NL->SQL agent is allowed to use.
--
-- NOTE: The live table also contains every original Home Credit column plus the
-- engineered columns below. This DDL is a human-readable subset for reference.

CREATE TABLE IF NOT EXISTS applications (
    SK_ID_CURR              INTEGER PRIMARY KEY,   -- applicant id
    TARGET                  INTEGER,               -- 1 = defaulted, 0 = repaid

    -- Demographics
    CODE_GENDER             TEXT,
    AGE_YEARS               REAL,                  -- engineered: -DAYS_BIRTH/365
    DAYS_BIRTH              INTEGER,
    CNT_CHILDREN            INTEGER,
    CNT_FAM_MEMBERS         REAL,
    NAME_FAMILY_STATUS      TEXT,
    NAME_EDUCATION_TYPE     TEXT,

    -- Financials
    AMT_INCOME_TOTAL        REAL,
    AMT_CREDIT              REAL,
    AMT_ANNUITY             REAL,
    AMT_GOODS_PRICE         REAL,
    NAME_INCOME_TYPE        TEXT,
    OCCUPATION_TYPE         TEXT,
    CREDIT_INCOME_RATIO     REAL,                  -- engineered
    ANNUITY_INCOME_RATIO    REAL,                  -- engineered

    -- External / credit history
    EXT_SOURCE_1            REAL,
    EXT_SOURCE_2            REAL,
    EXT_SOURCE_3            REAL,
    BUREAU_CREDIT_COUNT     REAL,
    BUREAU_ACTIVE_COUNT     REAL,
    BUREAU_TOTAL_DEBT       REAL,

    -- Behaviour / housing
    DAYS_EMPLOYED           INTEGER,
    YEARS_EMPLOYED          REAL,                  -- engineered
    NAME_HOUSING_TYPE       TEXT,
    FLAG_OWN_CAR            TEXT,
    FLAG_OWN_REALTY         TEXT,
    REGION_RATING_CLIENT    INTEGER
);

CREATE INDEX IF NOT EXISTS idx_target ON applications(TARGET);
