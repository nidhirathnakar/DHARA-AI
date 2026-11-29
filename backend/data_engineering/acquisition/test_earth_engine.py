import ee

PROJECT_ID = "terramind-ai-516216"

ee.Initialize(project=PROJECT_ID)

print("TerraMind AI connected successfully!")

chirps = ee.ImageCollection(
    "UCSB-CHC/CHIRPS/V3/DAILY_SAT"
)

print(
    "CHIRPS image count:",
    chirps.size().getInfo()
)