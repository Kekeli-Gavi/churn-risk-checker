name = "Ada"
income = 5000
loan = 15000
age = 30
ratio = loan / income

if age < 18:
    decision = "not eligible (under 18)"
elif ratio <= 3:
    decision = "likely pre-approved"
else:
    decision = "not likely pre-approved"

print(name, "-", decision)