
import ee

# =====================================================
# 1. CONFIGURATION
# =====================================================

PROJECT_ID = "terramind-ai-516216"

DATASET_ID = "UCSB-CHC/CHIRPS/V3/DAILY_SAT"

START_DATE = "2010-01-01"
END_DATE = "2026-01-01"  # Exclusive: includes December 2025

NUM_LOCATIONS = 500
RANDOM_SEED = 42

ee.Initialize(project=PROJECT_ID)

print("Connected to Google Earth Engine!")

# =====================================================
# 2. LOAD CHIRPS DATA
# =====================================================

chirps = ee.ImageCollection(DATASET_ID)

print("CHIRPS dataset loaded:", DATASET_ID)

# =====================================================
# 3. GENERATE GLOBAL GRID CANDIDATES
# =====================================================

# Generate candidate points at approximately 2-degree
# intervals across the CHIRPS latitude coverage.

latitudes = ee.List.sequence(-59, 59, 2)
longitudes = ee.List.sequence(-179, 179, 2)

def create_row(lat):

    def create_point(lon):

        point_id = (
            ee.Number(lat).format("%.0f")
            .cat("_")
            .cat(ee.Number(lon).format("%.0f"))
        )

        return ee.Feature(
            ee.Geometry.Point([lon, lat]),
            {
                "point_id": point_id,
                "latitude": lat,
                "longitude": lon
            }
        )

    return longitudes.map(create_point)

candidate_points = ee.FeatureCollection(
    latitudes.map(create_row).flatten()
)

print(
    "Candidate grid points:",
    candidate_points.size().getInfo()
)

# =====================================================
# 4. FILTER OUT OCEAN LOCATIONS
# =====================================================

# Build a land-coverage mask using CHIRPS observations.

land_mask = (
    chirps
    .filterDate(START_DATE, END_DATE)
    .select("precipitation")
    .mean()
    .mask()
    .rename("land")
    .unmask(0)
)

# Sample the mask at candidate locations.
# Ocean pixels have value 0; valid land pixels have value 1.

land_candidates = land_mask.sampleRegions(
    collection=candidate_points,
    properties=["point_id", "latitude", "longitude"],
    scale=5566,
    geometries=True,
    tileScale=4
).filter(
    ee.Filter.eq("land", 1)
)

land_count = land_candidates.size().getInfo()

print("Valid land candidates:", land_count)

if land_count < NUM_LOCATIONS:
    raise ValueError(
        "Not enough valid land points. "
        "Check dataset coverage and sampling settings."
    )

# =====================================================
# 5. SELECT 500 REPRODUCIBLE LOCATIONS
# =====================================================

locations = (
    land_candidates
    .randomColumn(
        columnName="random",
        seed=RANDOM_SEED
    )
    .sort("random")
    .limit(NUM_LOCATIONS)
)

print(
    "Selected locations:",
    locations.size().getInfo()
)

# =====================================================
# 6. CREATE MONTHLY DATE SEQUENCE
# =====================================================

start = ee.Date(START_DATE)

month_offsets = ee.List.sequence(0, 191)

month_dates = month_offsets.map(
    lambda n: start.advance(n, "month")
)

# =====================================================
# 7. CALCULATE MONTHLY RAINFALL
# =====================================================

def get_monthly_samples(date):

    date = ee.Date(date)

    next_month = date.advance(1, "month")

    monthly_image = (
        chirps
        .filterDate(date, next_month)
        .select("precipitation")
        .sum()
        .rename("rainfall_mm")
    )

    sampled = monthly_image.sampleRegions(
        collection=locations,
        properties=[
            "point_id",
            "latitude",
            "longitude"
        ],
        scale=5566,
        geometries=False,
        tileScale=4
    )

    return sampled.map(
        lambda feature: feature.set(
            "month",
            date.format("YYYY-MM")
        )
    )

print("Generating monthly rainfall observations...")

monthly_collections = month_dates.map(
    get_monthly_samples
)

all_samples = ee.FeatureCollection(
    monthly_collections
).flatten()

# =====================================================
# 8. EXPORT TO GOOGLE DRIVE
# =====================================================

task = ee.batch.Export.table.toDrive(
    collection=all_samples,
    description="TerraMind_Global_CHIRPS_2010_2025",
    folder="TerraMind",
    fileNamePrefix="chirps_global_500_locations",
    fileFormat="CSV",
    selectors=[
        "point_id",
        "latitude",
        "longitude",
        "month",
        "rainfall_mm"
    ]
)

task.start()

print("\n================================")
print("TERRAMIND DATA EXPORT STARTED")
print("================================")

print("Locations:", NUM_LOCATIONS)
print("Years: 2010–2025")
print("Months: 192")
print("Expected records:", NUM_LOCATIONS * 192)

print("Task ID:", task.id)
print("Task status:", task.status()["state"])
