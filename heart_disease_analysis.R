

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

# -----------------------------------------------------------------------------
# 3. Exploratory data analysis
# -----------------------------------------------------------------------------

# 3.1 Summary statistics
skew <- function(x) { n <- length(x); m <- mean(x); s <- sd(x); n / ((n - 1) * (n - 2)) * sum(((x - m) / s)^3) }
summary_stats <- combined %>%
  pivot_longer(all_of(NUM), names_to = "variable") %>%
  group_by(variable) %>%
  summarise(mean = mean(value), sd = sd(value), min = min(value), median = median(value),
            max = max(value), skew = skew(value)) %>%
  mutate(across(where(is.numeric), ~ round(.x, 2))) %>%
  arrange(match(variable, NUM))
print(summary_stats)
print(combined %>% group_by(outcome) %>% summarise(across(all_of(NUM), ~ round(mean(.x), 1))))
print(table(combined$outcome))

# 3.2 Histograms
p_hist <- ggplot(long, aes(value, fill = outcome)) +
  geom_histogram(aes(y = after_stat(density)), bins = 25, position = "identity", alpha = 0.45) +
  geom_density(aes(colour = outcome), fill = NA, linewidth = 0.8) +
  facet_wrap(~ factor(variable, levels = NUM), scales = "free", ncol = 3) +
  scale_fill_manual(values = PALETTE) + scale_colour_manual(values = PALETTE) +
  labs(x = NULL, y = "Density", fill = "Outcome", colour = "Outcome",
       title = "Distributions of numeric variables by outcome") +
  theme(legend.position = "bottom")
ggsave("figures/01_histograms.png", p_hist, width = 11, height = 6, dpi = 150, bg = "white")
print(p_hist)

# 3.3 Box plots and outliers
long_z <- scaled %>%
  pivot_longer(ends_with("_z"), names_to = "variable", values_to = "z") %>%
  mutate(variable = factor(sub("_z$", "", variable), levels = NUM))
p_box <- ggplot(long_z, aes(variable, z, fill = outcome)) +
  geom_boxplot(outlier.size = 1) +
  scale_fill_manual(values = PALETTE) +
  labs(x = NULL, y = "z-score", fill = "Outcome", title = "Standardised numeric variables by outcome")
ggsave("figures/02_boxplots.png", p_box, width = 10, height = 4.5, dpi = 150, bg = "white")
print(p_box)

iqr_outliers <- function(x) { q <- quantile(x, c(.25, .75)); i <- q[2] - q[1]; sum(x < q[1] - 1.5 * i | x > q[2] + 1.5 * i) }
print(sapply(combined[NUM], iqr_outliers))

# 3.4 Scatter plot: age vs maximum heart rate
p_scatter <- ggplot(combined, aes(age, max_hr, colour = outcome)) +
  geom_point(alpha = 0.6) +
  geom_smooth(method = "lm", se = FALSE, linewidth = 1.2) +
  scale_colour_manual(values = PALETTE) +
  labs(x = "Age (years)", y = "Maximum heart rate", colour = "Outcome",
       title = "Maximum heart rate falls with age and is lower in patients with disease")
ggsave("figures/03_scatter_age_maxhr.png", p_scatter, width = 7, height = 5, dpi = 150, bg = "white")
print(p_scatter)

# 3.5 Disease rate by group (patterns)
print(combined %>% group_by(sex_label) %>% summarise(rate = round(100 * mean(target), 1)))
print(combined %>% group_by(exercise_angina) %>% summarise(rate = round(100 * mean(target), 1)))
print(combined %>% group_by(source) %>% summarise(rate = round(100 * mean(target), 1)))

# -----------------------------------------------------------------------------
# 4. Statistical analysis
# -----------------------------------------------------------------------------

# 4.1 Normality check (Shapiro-Wilk)
print(sapply(combined[NUM], function(x) shapiro.test(x)$p.value))

# 4.2 Welch t-test and Mann-Whitney U test (numeric variables)
d  <- filter(combined, target == 1)
nd <- filter(combined, target == 0)
ttests <- bind_rows(lapply(NUM, function(v) tibble(
  variable = v, mean_disease = mean(d[[v]]), mean_no_disease = mean(nd[[v]]),
  t = t.test(d[[v]], nd[[v]])$statistic,
  p_t = t.test(d[[v]], nd[[v]])$p.value,
  p_mannwhitney = wilcox.test(d[[v]], nd[[v]], exact = FALSE)$p.value)))
print(ttests)

# 4.3 Chi-square tests (categorical variables)
chi <- bind_rows(lapply(c(CAT, "source"), function(v) {
  test <- chisq.test(table(combined[[v]], combined$target))
  tibble(variable = v, chi2 = unname(test$statistic), dof = unname(test$parameter), p = test$p.value)
}))
print(chi)

# 4.4 Multiple logistic regression (odds ratios with 95% CI)
lr_df <- scaled %>% mutate(chest_pain = factor(chest_pain), rest_ecg = factor(rest_ecg))
logit <- glm(target ~ age_z + resting_bp_z + cholesterol_z + max_hr_z + st_depression_z + sex +
               chest_pain + fasting_bs + rest_ecg + exercise_angina + source,
             data = lr_df, family = binomial)
print(summary(logit))

ci <- confint.default(logit)
or_table <- tibble(term = names(coef(logit)), OR = exp(coef(logit)),
                   CI_low = exp(ci[, 1]), CI_high = exp(ci[, 2]),
                   p = summary(logit)$coefficients[, 4]) %>%
  mutate(across(where(is.numeric), ~ round(.x, 3)))
print(or_table)

pseudo_r2 <- 1 - as.numeric(logLik(logit)) / as.numeric(logLik(update(logit, . ~ 1)))
lr_p <- pchisq(logit$null.deviance - logit$deviance, logit$df.null - logit$df.residual, lower.tail = FALSE)
cat("McFadden pseudo R2 =", round(pseudo_r2, 3), "; likelihood-ratio test p =", signif(lr_p, 3), "\n")

# -----------------------------------------------------------------------------
# 5. Machine learning
# -----------------------------------------------------------------------------
ml_data <- combined_raw %>%
  transmute(across(all_of(NUM)),
            across(all_of(c(CAT, "source")), ~ factor(.x)),
            outcome = factor(if_else(target == 1, "Disease", "NoDisease"), levels = c("Disease", "NoDisease")))

# 5.1 Stratified 80/20 train-test split
set.seed(42)
idx <- createDataPartition(ml_data$outcome, p = 0.8, list = FALSE)
train_df <- ml_data[idx, ]
test_df  <- ml_data[-idx, ]
cat("Train:", nrow(train_df), "| Test:", nrow(test_df), "\n")

# 5.2 Preprocessing recipe (learned inside each CV fold -> no data leakage)
rec <- recipe(outcome ~ ., data = train_df) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_normalize(all_numeric_predictors()) %>%
  step_dummy(all_nominal_predictors())

# 5.3 5-fold cross-validation (same folds for all models) and tuning grids
set.seed(42)
folds <- createFolds(train_df$outcome, k = 5, returnTrain = TRUE)
summary_fn <- function(data, lev = NULL, model = NULL)
  c(twoClassSummary(data, lev, model), defaultSummary(data, lev, model))
ctrl <- trainControl(method = "cv", number = 5, index = folds, classProbs = TRUE,
                     summaryFunction = summary_fn, savePredictions = "final")

models <- list(
  "Logistic Regression" = list(method = "glmnet", grid = expand.grid(alpha = 0, lambda = 10^seq(-4, 0, by = 0.5))),
  "k-NN"                = list(method = "knn", grid = expand.grid(k = c(5, 11, 21, 31))),
  "SVM (RBF)"           = list(method = "svmRadial", grid = expand.grid(C = c(0.1, 1, 10), sigma = c(0.01, 0.05, 0.1))),
  "Random Forest"       = list(method = "rf", grid = expand.grid(mtry = c(2, 4, 6))),
  "Gradient Boosting"   = list(method = "gbm", grid = expand.grid(n.trees = c(100, 200), interaction.depth = c(2, 3),
                                                                  shrinkage = c(0.05, 0.1), n.minobsinnode = 10))
)

fits <- list()
for (name in names(models)) {
  set.seed(42)
  args <- list(rec, data = train_df, method = models[[name]]$method, metric = "ROC",
               trControl = ctrl, tuneGrid = models[[name]]$grid)
  if (models[[name]]$method == "gbm") args$verbose <- FALSE
  if (models[[name]]$method == "rf") args$ntree <- 500
  fits[[name]] <- do.call(train, args)
}

cv_table <- bind_rows(lapply(names(fits), function(name) {
  f <- fits[[name]]
  best <- merge(f$results, f$bestTune)
  tibble(model = name, cv_roc_auc = best$ROC, cv_auc_sd = best$ROCSD, cv_accuracy = best$Accuracy,
         best_params = paste(names(f$bestTune), f$bestTune, sep = " = ", collapse = ", "))
})) %>% arrange(desc(cv_roc_auc))
print(cv_table)

# 5.4 Model selection: among models within one standard error of the best CV AUC, choose the simplest
simplicity <- c("Logistic Regression", "k-NN", "SVM (RBF)", "Gradient Boosting", "Random Forest")
se <- cv_table$cv_auc_sd[1] / sqrt(5)
eligible <- cv_table$model[cv_table$cv_roc_auc >= cv_table$cv_roc_auc[1] - se]
best_name <- simplicity[simplicity %in% eligible][1]
cat("Chosen model:", best_name, "\n")

# 5.5 Final evaluation on the test set
evaluate <- function(fit) {
  prob <- predict(fit, newdata = test_df, type = "prob", na.action = na.pass)[, "Disease"]
  pred <- if_else(prob >= 0.5, "Disease", "NoDisease")
  tp <- sum(pred == "Disease" & test_df$outcome == "Disease")
  fp <- sum(pred == "Disease" & test_df$outcome == "NoDisease")
  fn <- sum(pred == "NoDisease" & test_df$outcome == "Disease")
  tn <- sum(pred == "NoDisease" & test_df$outcome == "NoDisease")
  precision <- tp / (tp + fp); recall <- tp / (tp + fn)
  list(metrics = tibble(accuracy = (tp + tn) / nrow(test_df), precision = precision, recall = recall,
                        f1 = 2 * precision * recall / (precision + recall),
                        roc_auc = as.numeric(auc(roc(test_df$outcome, prob, levels = c("NoDisease", "Disease"),
                                                     direction = "<", quiet = TRUE)))),
       cm = matrix(c(tn, fp, fn, tp), nrow = 2, byrow = TRUE,
                   dimnames = list(c("Actual: no disease", "Actual: disease"),
                                   c("Predicted: no disease", "Predicted: disease"))))
}
evals <- lapply(fits, evaluate)
test_table <- bind_rows(lapply(names(evals), function(n) bind_cols(tibble(model = n), evals[[n]]$metrics))) %>%
  mutate(across(where(is.numeric), ~ round(.x, 3)))
print(test_table)

cat("Confusion matrix -", best_name, "\n")
print(evals[[best_name]]$cm)
