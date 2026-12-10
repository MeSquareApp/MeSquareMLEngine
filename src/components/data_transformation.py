# The following file was generated with the assistance of Claude (version Fable 5, Anthropic, 2026).
# Map NHANES transport files to Postgres tables and Python values.

"""Map NHANES transport files to Postgres tables and Python values."""

import math
from dataclasses import dataclass
from typing import Any, cast

import pandas as pd

from src.utils.exception import IngestError
from src.utils.main_utils import is_safe_identifier

NHANES_FILENAMES = (
    "BIOPRO_L.xpt",
    "BMX_L.xpt",
    "BPQ_L.xpt",
    "BPXO_L.xpt",
    "DEMO_L.xpt",
    "DIQ_L.xpt",
    "GHB_L.xpt",
    "HDL_L.xpt",
    "SMQ_L.xpt",
    "TCHOL_L.xpt",
)

TABLE_NAMES = {
    "BIOPRO_L.xpt": "biochemistry_profiles",
    "BMX_L.xpt": "body_measures",
    "BPQ_L.xpt": "blood_pressure_cholesterol_questionnaires",
    "BPXO_L.xpt": "blood_pressure_readings",
    "DEMO_L.xpt": "demographics",
    "DIQ_L.xpt": "diabetes_questionnaires",
    "GHB_L.xpt": "glycohemoglobin_results",
    "HDL_L.xpt": "hdl_cholesterol_results",
    "SMQ_L.xpt": "smoking_questionnaires",
    "TCHOL_L.xpt": "total_cholesterol_results",
}

# Cycle L codebook row counts (Aug 2021–Aug 2023).
EXPECTED_ROW_COUNTS = {
    "demographics": 11933,
    "biochemistry_profiles": 7199,
    "blood_pressure_readings": 7801,
    "diabetes_questionnaires": 11744,
    "glycohemoglobin_results": 7199,
    "hdl_cholesterol_results": 8068,
    "smoking_questionnaires": 9015,
    "total_cholesterol_results": 8068,
    "body_measures": 8860,
    "blood_pressure_cholesterol_questionnaires": 8501,
}

# Spot-check ranges from the codebook for columns used by the modelling view.
EXPECTED_RANGES = {
    ("demographics", "ridageyr"): (0.0, 80.0),
    ("total_cholesterol_results", "lbxtc"): (62.0, 438.0),
    ("hdl_cholesterol_results", "lbdhdd"): (22.0, 159.0),
    ("glycohemoglobin_results", "lbxgh"): (0.0, 17.1),
    ("biochemistry_profiles", "lbxscr"): (0.33, 15.17),
    ("body_measures", "bmxbmi"): (11.1, 74.8),
}

SAS_DUST_THRESHOLD = 1e-10

# Earlier layout names. The loader drops them; current scripts use temp tables.
NHANES_CORE_TABLES = (
    "ml.demographics",
    "ml.bpq",
    "ml.bmx",
    "ml.bpxo",
    "ml.smq",
    "ml.diq",
    "ml.labs",
)

ML_TABLES = ("ml.cardiovascular_training",)

_SAS_TYPES = {"double": "numeric", "string": "char"}


@dataclass(frozen=True)
class Column:
    """One SAS column after names are lowercased for Postgres."""

    name: str
    sas_type: str
    label: str


@dataclass(frozen=True)
class ImportResult:
    """Row count recorded after one table is replaced."""

    filename: str
    table_name: str
    row_count: int


@dataclass
class Dataset:
    """One NHANES file ready to copy into Postgres."""

    filename: str
    table_name: str
    columns: tuple[Column, ...]
    frame: pd.DataFrame

    def uses_seqn_primary_key(self) -> bool:
        """Return whether seqn is present, complete, and unique."""
        if "seqn" not in self.frame.columns:
            return False
        seqn = self.frame["seqn"]
        return bool(seqn.notna().all() and seqn.nunique(dropna=True) == len(self.frame))

    def copy_records(self) -> list[tuple[float | str | None, ...]]:
        """Return rows as Python values suitable for COPY."""
        sas_types = {column.name: column.sas_type for column in self.columns}
        return [
            tuple(
                python_value(value, sas_types[str(column)])
                for column, value in zip(self.frame.columns, row, strict=True)
            )
            for row in self.frame.itertuples(index=False, name=None)
        ]


def table_name(filename: str) -> str:
    """Return the lowercase Postgres table mapped to a transport file."""
    try:
        name = TABLE_NAMES[filename.rsplit("/", 1)[-1]]
    except KeyError as error:
        raise IngestError(f"No table name mapped for {filename}") from error
    if not is_safe_identifier(name):
        raise IngestError(f"Unsafe table name for {filename}")
    return name


def postgres_type(sas_type: str) -> str:
    """Map a SAS type name to a Postgres column type."""
    if sas_type == "numeric":
        return "double precision"
    if sas_type == "char":
        return "text"
    raise IngestError(f"Unsupported SAS type: {sas_type}")


def storage_url(base_url: str, filename: str) -> str:
    """Join the NHANES storage base URL and a transport filename."""
    return f"{base_url.rstrip('/')}/{filename}"


def columns_from_metadata(
    names: list[str],
    labels: list[str | None],
    variable_types: dict[str, str],
) -> tuple[Column, ...]:
    """Build column metadata from pyreadstat names, labels, and types."""
    columns: list[Column] = []
    for name, label in zip(names, labels, strict=True):
        try:
            sas_type = _SAS_TYPES[variable_types[name]]
        except KeyError as error:
            raise IngestError(f"Unsupported SAS type for {name}") from error
        column_name = name.lower()
        if not is_safe_identifier(column_name):
            raise IngestError(f"Unsafe column name {name!r}")
        columns.append(
            Column(name=column_name, sas_type=sas_type, label=(label or "").strip())
        )
    return tuple(columns)


def _is_missing(value: object) -> bool:
    """Return whether a SAS cell is null, including pandas missing values."""
    if value is None:
        return True
    try:
        missing = pd.isna(cast(Any, value))
    except TypeError, ValueError:
        return False
    return missing if isinstance(missing, bool) else False


def python_value(value: object, sas_type: str) -> float | str | None:
    """Convert one SAS cell to a Postgres-ready Python value."""
    if _is_missing(value):
        return None
    if sas_type == "char":
        if isinstance(value, bytes | bytearray):
            text = bytes(value).decode("latin1")
        else:
            text = str(value)
        return text.rstrip() or None
    number = float(value)  # type: ignore[arg-type]
    if math.isnan(number):
        return None
    if abs(number) < SAS_DUST_THRESHOLD:
        return 0.0
    return number
