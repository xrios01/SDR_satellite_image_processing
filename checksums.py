def calculate_checksum(tle_line):
    total = 0
    for char in tle_line[:-1]:  # Exclude the current checksum character at the end
        if char.isdigit():
            total += int(char)
        elif char == '-':
            total += 1
    return total % 10

# Initial TLE Line 2 for NOAA 18
tle_noaa18_line2 = "2 28654  98.8637  30.2425 0014282  15.3308 344.8294 14.13415557  371"

# Trim any trailing spaces
tle_noaa18_line2 = tle_noaa18_line2.rstrip()

# Verify length and add a space if needed to reach 69 characters
if len(tle_noaa18_line2) < 68:
    tle_noaa18_line2 = tle_noaa18_line2.ljust(68)

# Calculate the correct checksum
calculated_checksum = calculate_checksum(tle_noaa18_line2)
tle_noaa18_line2 = tle_noaa18_line2[:-1] + str(calculated_checksum)

# Ensure the line is exactly 69 characters
if len(tle_noaa18_line2) < 69:
    tle_noaa18_line2 = tle_noaa18_line2 + " "

# Print the final corrected TLE Line 2
print(f"Final Corrected TLE Line 2 for NOAA 18: {tle_noaa18_line2}")
print(f"Length of Line 2: {len(tle_noaa18_line2)}")
