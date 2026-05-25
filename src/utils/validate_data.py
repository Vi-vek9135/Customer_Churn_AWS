import great_expectations as ge
from typing import Tuple, List
import pandas as pd


def validate_telco_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Comprehensive data validation for Telco Customer Churn dataset using Great Expectations.
    
    This function implements critical data quality checks that must pass before model training.
    It validates data integrity, business logic constraints, and statistical properties
    that the ML model expects.
    """
    print("🔍 Starting data validation with Great Expectations...")
    
    # === SET UP MODERN GREAT EXPECTATIONS CONTEXT & VALIDATOR ===
    # 1. Get an in-memory ephemeral context (no config disk files required)
    context = ge.get_context()
    
    # 2. Connect the Pandas DataFrame as a runtime asset
    data_source = context.data_sources.add_pandas(name="telco_data_source")
    data_asset = data_source.add_dataframe_asset(name="telco_dataframe_asset")
    # batch_request = data_asset.build_batch_request(dataframe=df)

    # NEW V1.0+ SYNTAX: Define a batch mapping rule on the asset
    batch_definition = data_asset.add_batch_definition_whole_dataframe(
        name="telco_batch_definition"
    )
    
    # NEW V1.0+ SYNTAX: Request the batch by passing the dataframe via parameters
    batch_parameters = {"dataframe": df}
    batch = batch_definition.get_batch(batch_parameters=batch_parameters)
    
    # 3. Create an Expectation Suite blueprint
    suite = context.suites.add(ge.ExpectationSuite(name="telco_churn_validation_suite"))
    
    # 4. Get a Validator instance using our explicit batch mapping
    validator = context.get_validator(
        batch=batch,
        expectation_suite=suite
    )
    
    # === SCHEMA VALIDATION - ESSENTIAL COLUMNS ===
    print("    📋 Validating schema and required columns...")
    
    # Customer identifier must exist (required for business operations)  
    validator.expect_column_to_exist("customerID")
    validator.expect_column_values_to_not_be_null("customerID")
    
    # Core demographic features
    validator.expect_column_to_exist("gender") 
    validator.expect_column_to_exist("Partner")
    validator.expect_column_to_exist("Dependents")
    
    # Service features (critical for churn analysis)
    validator.expect_column_to_exist("PhoneService")
    validator.expect_column_to_exist("InternetService")
    validator.expect_column_to_exist("Contract")
    
    # Financial features (key churn predictors)
    validator.expect_column_to_exist("tenure")
    validator.expect_column_to_exist("MonthlyCharges")
    validator.expect_column_to_exist("TotalCharges")
    
    # === BUSINESS LOGIC VALIDATION ===
    print("    💼 Validating business logic constraints...")
    
    # Gender must be one of expected values (data integrity)
    validator.expect_column_values_to_be_in_set("gender", ["Male", "Female"])
    
    # Yes/No fields must have valid values
    validator.expect_column_values_to_be_in_set("Partner", ["Yes", "No"])
    validator.expect_column_values_to_be_in_set("Dependents", ["Yes", "No"])
    validator.expect_column_values_to_be_in_set("PhoneService", ["Yes", "No"])
    
    # Contract types must be valid (business constraint)
    validator.expect_column_values_to_be_in_set(
        "Contract", 
        ["Month-to-month", "One year", "Two year"]
    )
    
    # Internet service types (business constraint)
    validator.expect_column_values_to_be_in_set(
        "InternetService",
        ["DSL", "Fiber optic", "No"]
    )
    
    # === NUMERIC RANGE VALIDATION ===
    print("    📊 Validating numeric ranges and business constraints...")
    
    # Tenure must be non-negative (business logic - can't have negative tenure)
    validator.expect_column_values_to_be_between("tenure", min_value=0)
    
    # Monthly charges must be positive (business logic - no free service)
    validator.expect_column_values_to_be_between("MonthlyCharges", min_value=0)
    
    # Total charges should be non-negative (business logic)
    validator.expect_column_values_to_be_between("TotalCharges", min_value=0)
    
    # === STATISTICAL VALIDATION ===
    print("    📈 Validating statistical properties...")
    
    # Tenure should be reasonable (max ~10 years = 120 months for telecom)
    validator.expect_column_values_to_be_between("tenure", min_value=0, max_value=120)
    
    # Monthly charges should be within reasonable business range
    validator.expect_column_values_to_be_between("MonthlyCharges", min_value=0, max_value=200)
    
    # No missing values in critical numeric features  
    validator.expect_column_values_to_not_be_null("tenure")
    validator.expect_column_values_to_not_be_null("MonthlyCharges")
    
    # === DATA CONSISTENCY CHECKS ===
    print("    🔗 Validating data consistency...")
    
    # Total charges should generally be >= Monthly charges
    validator.expect_column_pair_values_a_to_be_greater_than_b(
        column_A="TotalCharges",   # Must be capital A
        column_B="MonthlyCharges",  # Must be capital B
        or_equal=True,
        mostly=0.95  
    )
    
    # === RUN VALIDATION SUITE ===
    print("    ⚙️  Running complete validation suite...")
    # Modern approach: directly extract properties from the validation result
    results = validator.validate()
    
    # === PROCESS RESULTS ===
    # Extract failed expectations for detailed error reporting
    failed_expectations = []
    for r in results["results"]:
        if not r["success"]:
            expectation_type = r["expectation_config"]["expectation_type"]
            failed_expectations.append(expectation_type)
    
    # Print validation summary
    total_checks = len(results["results"])
    passed_checks = sum(1 for r in results["results"] if r["success"])
    failed_checks = total_checks - passed_checks
    
    is_success = results["success"]
    
    if is_success:
        print(f"✅ Data validation PASSED: {passed_checks}/{total_checks} checks successful")
    else:
        print(f"❌ Data validation FAILED: {failed_checks}/{total_checks} checks failed")
        print(f"   Failed expectations: {failed_expectations}")
    
    return is_success, failed_expectations