import re #regular expressions
from collections import Counter

# Read text from file
with open("document.txt", "r", encoding="utf-8") as file:
    text = file.read()

# -----------------------------
# Extract Years
# -----------------------------
years = re.findall(r"\b(?:19|20)\d{2}\b", text)

# -----------------------------
# Extract Numbers
# -----------------------------
numbers = re.findall(r"\b\d+\b", text)

# -----------------------------
# Extract Colors
# -----------------------------
colors = re.findall(
    r"\b(red|blue|green|yellow|black|white|orange|purple|pink|brown|gray|grey)\b",
    text,
    re.IGNORECASE
)

# -----------------------------
# Extract Camera Perspectives
# -----------------------------
camera = re.findall(
    r"\b(wide-angle|aerial|low-angle|high-angle|close-up|top-down)\b",
    text,
    re.IGNORECASE
)

# -----------------------------
# Extract Lighting Conditions
# -----------------------------
lighting = re.findall(
    r"\b(sunrise|sunset|golden hour|dawn|dusk|daylight|night)\b",
    text,
    re.IGNORECASE
)

# -----------------------------
# Extract Restrictions
# -----------------------------
restrictions = re.findall(
    r"Do not include(.*?)(?:\.|\n)",
    text,
    re.IGNORECASE
)

# -----------------------------
# Frequency Count
# -----------------------------
year_count = Counter(years)
number_count = Counter(numbers)
color_count = Counter([c.lower() for c in colors])
camera_count = Counter([c.lower() for c in camera])
lighting_count = Counter([l.lower() for l in lighting])

# -----------------------------
# Structured Table
# -----------------------------
print("\n==============================")
print("      EXTRACTED INFORMATION")
print("==============================")

print(f"{'Category':<20}Extracted")
print("-" * 60)

print(f"{'Years':<20}{', '.join(years)}")
print(f"{'Numbers':<20}{', '.join(numbers)}")
print(f"{'Colors':<20}{', '.join(colors)}")
print(f"{'Camera':<20}{', '.join(camera)}")
print(f"{'Lighting':<20}{', '.join(lighting)}")

# -----------------------------
# Restrictions
# -----------------------------
print("\n==============================")
print("RESTRICTIONS")
print("==============================")

if restrictions:
    for i, r in enumerate(restrictions, 1):
        print(f"{i}. Do not include{r.strip()}")
else:
    print("No restrictions found.")

# -----------------------------
# Frequency
# -----------------------------
print("\n==============================")
print("FREQUENCY COUNT")
print("==============================")

print("\nYears:")
for k, v in year_count.items():
    print(f"{k} : {v}")

print("\nNumbers:")
for k, v in number_count.items():
    print(f"{k} : {v}")

print("\nColors:")
for k, v in color_count.items():
    print(f"{k} : {v}")

print("\nCamera Perspectives:")
for k, v in camera_count.items():
    print(f"{k} : {v}")

print("\nLighting Conditions:")
for k, v in lighting_count.items():
    print(f"{k} : {v}")