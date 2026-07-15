from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "data" / "Crimes_-_2001_to_Present.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

TOP_HOTSPOTS = 4
RANDOM_STATE = 42
RECENT_YEARS_FOR_ANALYSIS = 5
MAX_SOURCE_ROWS = 200000
MAX_ANALYSIS_ROWS = 100000
EMERGENCY_SPEED_KMH = 35

POLICE_STATIONS = {
    "North Police Station": {"lat": 41.9680, "lon": -87.7280},
    "Central Police Station": {"lat": 41.8785, "lon": -87.6354},
    "West Police Station": {"lat": 41.8801, "lon": -87.7600},
    "South Police Station": {"lat": 41.7510, "lon": -87.6200},
}

POLICE_UNITS = [
    {"unit_id": "Unit-1", "station": "Central Police Station"},
    {"unit_id": "Unit-2", "station": "North Police Station"},
    {"unit_id": "Unit-3", "station": "West Police Station"},
    {"unit_id": "Unit-4", "station": "South Police Station"},
]

CRIME_SEVERITY = {
    "THEFT": 1,
    "DECEPTIVE PRACTICE": 1,
    "OTHER OFFENSE": 1,
    "CRIMINAL DAMAGE": 2,
    "BURGLARY": 2,
    "MOTOR VEHICLE THEFT": 2,
    "CRIMINAL TRESPASS": 2,
    "ASSAULT": 3,
    "BATTERY": 3,
    "WEAPONS VIOLATION": 3,
    "NARCOTICS": 3,
    "ROBBERY": 4,
    "CRIM SEXUAL ASSAULT": 4,
    "HOMICIDE": 5,
    "KIDNAPPING": 5,
}
