library(dplyr)

diabetes_clean <- diabetes

# Columns where 0 is biologically impossible
zero_as_na_cols <- c("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")

# Replace 0 with NA in those columns only
for (col in zero_as_na_cols) {
  diabetes_clean[[col]][diabetes_clean[[col]] == 0] <- NA
}

# Check how many NAs we now have per column
colSums(is.na(diabetes_clean))

# Impute missing values with the column median (simple, defensible approach)
for (col in zero_as_na_cols) {
  med_val <- median(diabetes_clean[[col]], na.rm = TRUE)
  diabetes_clean[[col]][is.na(diabetes_clean[[col]])] <- med_val
}

# Confirm no NAs remain
colSums(is.na(diabetes_clean))

# Convert Outcome to a factor (categorical, not numeric)
diabetes_clean$Outcome <- factor(diabetes_clean$Outcome, levels = c(0, 1), labels = c("NoDiabetes", "Diabetes"))

# Check it worked
class(diabetes_clean$Outcome)
table(diabetes_clean$Outcome)

# Save the cleaned dataset for next session
write_csv(diabetes_clean, "data/diabetes_clean.csv")
