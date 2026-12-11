
library(readr)      # read data files
library(dplyr)      # data manipulation
library(tidyr)      # reshaping
library(ggplot2)    # visualisation
library(caret)      # machine learning: splitting, cross-validation, tuning
library(recipes)    # preprocessing inside cross-validation
library(pROC)       # ROC-AUC

# Work from the folder that contains this file (so data/ is found)
if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
  setwd(dirname(rstudioapi::getSourceEditorContext()$path))
}
if (!file.exists("data/raw/heart_disease_cleveland.tsv.gz"))
  stop("Data not found. In RStudio choose Session > Set Working Directory > To Source File Location, then run again.")

set.seed(42)
dir.create("data/processed", showWarnings = FALSE, recursive = TRUE)
dir.create("figures", showWarnings = FALSE)
theme_set(theme_minimal(base_size = 12))
PALETTE <- c("No disease" = "#4C72B0", "Disease" = "#DD8452")

# -----------------------------------------------------------------------------
# 1. Load the data
# -----------------------------------------------------------------------------
cleveland <- read_tsv("data/raw/heart_disease_cleveland.tsv.gz", show_col_types = FALSE)
hungarian <- read_tsv("data/raw/heart_disease_hungarian.tsv.gz", show_col_types = FALSE)
print(dim(cleveland)); print(dim(hungarian))

# -----------------------------------------------------------------------------
# 2. Data wrangling
# -----------------------------------------------------------------------------

# 2.1 Rename columns and combine the two hospitals (merging)
new_names <- c(sex = "gender", chest_pain = "chest_pain_type", resting_bp = "resting_blood_pressure",
               cholesterol = "serum_cholesterol", fasting_bs = "high_fasting_blood_sugar",
               rest_ecg = "resting_ecg_results", max_hr = "maximum_exercise_heart_rate",
               exercise_angina = "exercise_induced_angina", st_depression = "exercise_st_depression",
               st_slope = "exercise_st_slope", n_vessels = "fluoroscopy_vessels", thal = "thallium_stress_test")

heart <- bind_rows(
  cleveland %>% rename(all_of(new_names)) %>% mutate(source = "Cleveland"),
  hungarian %>% rename(all_of(new_names)) %>% mutate(source = "Hungary")
) %>% mutate(patient_id = row_number(), .before = 1)
print(dim(heart))

# 2.2 Data quality checks: missing values, duplicates, impossible values
missing <- heart %>%
  group_by(source) %>%
  summarise(across(everything(), ~ sum(is.na(.x)))) %>%
  pivot_longer(-source, names_to = "variable", values_to = "n_missing") %>%
  pivot_wider(names_from = source, values_from = n_missing) %>%
  mutate(total = Cleveland + Hungary, pct_total = round(100 * total / nrow(heart), 1)) %>%
  filter(total > 0) %>%
  arrange(desc(total))
print(missing)

cat("Duplicate patients:", sum(duplicated(select(heart, -patient_id, -source))), "\n")
cat("Zeros in st_depression - Cleveland:", sum(cleveland$exercise_st_depression == 0, na.rm = TRUE),
    "| Hungary:", sum(hungarian$exercise_st_depression == 0, na.rm = TRUE), "\n")
print(table(hungarian$fluoroscopy_vessels, useNA = "ifany"))

# Fixes: remove the duplicate; missing st_depression in Hungary means 0 (normal result);
# n_vessels = 9 is outside the valid range 0-3, so it is set to missing
clean <- heart %>%
  filter(!duplicated(select(heart, -patient_id, -source))) %>%
  mutate(st_depression = if_else(source == "Hungary" & is.na(st_depression), 0, st_depression),
         n_vessels = if_else(n_vessels > 3, NA_real_, n_vessels))
print(dim(clean))

# 2.3 Handle missing values: drop columns with > 30% missing, impute the rest
pct_missing <- colMeans(is.na(clean)) * 100
to_drop <- names(pct_missing[pct_missing > 30])
cat("Dropped (>30% missing):", to_drop, "\n")

NUM <- c("age", "resting_bp", "cholesterol", "max_hr", "st_depression")
CAT <- c("sex", "chest_pain", "fasting_bs", "rest_ecg", "exercise_angina")
mode_of <- function(x) { ux <- na.omit(x); as.numeric(names(which.max(table(ux)))) }

combined_raw <- clean %>% select(-all_of(to_drop))     # still has NAs: used by the ML recipe
combined <- combined_raw %>%
  mutate(across(all_of(NUM), ~ if_else(is.na(.x), median(.x, na.rm = TRUE), .x)),
         across(all_of(CAT), ~ if_else(is.na(.x), mode_of(.x), .x)))
cat("Remaining missing values:", sum(is.na(combined)), "\n")

# 2.4 Data type conversion and labelled categories (merge with lookup tables)
combined <- combined %>% mutate(across(all_of(c(CAT, "target")), as.integer))
chest_lookup <- tibble(chest_pain = 0:3,
  chest_pain_label = c("Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"))
ecg_lookup <- tibble(rest_ecg = 0:2, rest_ecg_label = c("Normal", "ST-T abnormality", "LV hypertrophy"))

combined <- combined %>%
  left_join(chest_lookup, by = "chest_pain") %>%
  left_join(ecg_lookup, by = "rest_ecg") %>%
  mutate(sex_label = factor(if_else(sex == 1, "Male", "Female")),
         outcome = factor(if_else(target == 1, "Disease", "No disease"), levels = c("No disease", "Disease")),
         chest_pain_label = factor(chest_pain_label), rest_ecg_label = factor(rest_ecg_label),
         source = factor(source))
glimpse(combined)

# 2.5 Filtering and subsetting
implausible <- combined %>% filter(resting_bp < 70 | cholesterol < 100 | max_hr < 60)
print(select(implausible, patient_id, source, resting_bp, cholesterol, max_hr))

high_risk <- combined %>% filter(age >= 55, sex == 1, exercise_angina == 1)
cat("High-risk subset (men 55+ with exercise angina):", nrow(high_risk), "patients, disease rate =",
    round(100 * mean(high_risk$target)), "%\n")

# 2.6 Reshaping (wide -> long, and a pivot table)
long <- combined %>%
  pivot_longer(all_of(NUM), names_to = "variable", values_to = "value") %>%
  select(patient_id, outcome, variable, value)
print(dim(long))

pivot <- combined %>%
  group_by(chest_pain_label, sex_label) %>%
  summarise(rate = round(100 * mean(target), 1), .groups = "drop") %>%
  pivot_wider(names_from = sex_label, values_from = rate)
print(pivot)

# 2.7 Standardisation (z-scores)
scaled <- combined %>% mutate(across(all_of(NUM), ~ as.numeric(scale(.x)), .names = "{.col}_z"))
print(summary(select(scaled, ends_with("_z"))))

write_csv(combined, "data/processed/heart_clean.csv")
