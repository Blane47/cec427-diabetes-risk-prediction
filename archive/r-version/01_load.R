library(readr)

diabetes <- read_csv("data/diabetes.csv")

# Basic inspection
str(diabetes)        # structure: column types
summary(diabetes)    # min/max/mean per column
dim(diabetes)        # rows, columns
head(diabetes)       # first 6 rows

# Check data types match Table 1 of your proposal:
# Pregnancies, Age = numeric-discrete
# Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction = numeric-continuous
# Outcome = categorical binary (currently loaded as numeric 0/1 — convert later)

class(diabetes$Glucose)
class(diabetes$Outcome)
