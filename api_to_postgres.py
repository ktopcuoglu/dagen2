#!/usr/bin/env python3
"""
API to PostgreSQL Pipeline
Fetches data from a REST API and saves it to PostgreSQL midas_test schema
"""

import logging
import sys
from datetime import datetime
from typing import Optional

import requests
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType, TimestampType

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration
API_URL = "https://ktopcuoglu.free.beeceptor.com/"
POSTGRES_HOST = "104.154.187.69"
POSTGRES_PORT = 5432
POSTGRES_DATABASE = "midas_test"
POSTGRES_USER = "midas_test"
POSTGRES_SCHEMA = "public"
TABLE_NAME = "api_data"
BATCH_SIZE = 1000


def create_spark_session() -> SparkSession:
    """Create and configure Spark session"""
    logger.info("Creating Spark session...")
    spark = SparkSession.builder \
        .appName("API-to-PostgreSQL-Pipeline") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .getOrCreate()
    
    # Set log level
    spark.sparkContext.setLogLevel("INFO")
    logger.info("Spark session created successfully")
    return spark


def fetch_api_data(url: str) -> Optional[list]:
    """
    Fetch data from REST API
    
    Args:
        url: API endpoint URL
        
    Returns:
        List of records or None if failed
    """
    try:
        logger.info(f"Fetching data from {url}...")
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        # Handle both list and dict responses
        if isinstance(data, dict):
            # If response is a dict, check for common data keys
            if 'data' in data:
                data = data['data']
            elif 'records' in data:
                data = data['records']
            elif 'items' in data:
                data = data['items']
            else:
                # If no common key, wrap the dict in a list
                data = [data]
        
        if isinstance(data, list):
            logger.info(f"Successfully fetched {len(data)} records from API")
            return data
        else:
            logger.warning(f"Unexpected response format: {type(data)}")
            return [data]
            
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to fetch data from API: {str(e)}")
        raise
    except ValueError as e:
        logger.error(f"Failed to parse JSON response: {str(e)}")
        raise


def infer_schema(spark: SparkSession, sample_record: dict) -> StructType:
    """
    Infer schema from sample record
    
    Args:
        spark: Spark session
        sample_record: Sample data record
        
    Returns:
        StructType schema
    """
    fields = []
    for key, value in sample_record.items():
        if isinstance(value, bool):
            field_type = StringType()
        elif isinstance(value, int):
            field_type = IntegerType()
        elif isinstance(value, float):
            field_type = DoubleType()
        elif isinstance(value, str):
            field_type = StringType()
        else:
            field_type = StringType()
        
        fields.append(StructField(key, field_type, nullable=True))
    
    # Add metadata columns
    fields.append(StructField("_fetched_at", TimestampType(), nullable=True))
    
    return StructType(fields)


def create_dataframe(spark: SparkSession, data: list, schema: StructType) -> 'DataFrame':
    """
    Create Spark DataFrame from API data
    
    Args:
        spark: Spark session
        data: List of records
        schema: DataFrame schema
        
    Returns:
        Spark DataFrame
    """
    logger.info("Creating DataFrame from API data...")
    
    # Add metadata column
    fetched_at = datetime.utcnow()
    enriched_data = [
        {**record, "_fetched_at": fetched_at}
        for record in data
    ]
    
    df = spark.createDataFrame(enriched_data, schema=schema)
    logger.info(f"DataFrame created with {df.count()} rows")
    
    return df


def save_to_postgres(df: 'DataFrame', table_name: str, mode: str = "append") -> None:
    """
    Save DataFrame to PostgreSQL
    
    Args:
        df: Spark DataFrame
        table_name: Target table name
        mode: Write mode (append, overwrite, ignore, error)
    """
    logger.info(f"Writing data to PostgreSQL table: {POSTGRES_SCHEMA}.{table_name}...")
    
    try:
        df.write \
            .format("jdbc") \
            .mode(mode) \
            .option("url", f"jdbc:postgresql://{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DATABASE}") \
            .option("dbtable", f"{POSTGRES_SCHEMA}.{table_name}") \
            .option("user", POSTGRES_USER) \
            .option("password", "{{dagen.pg_test.password}}") \
            .option("driver", "org.postgresql.Driver") \
            .option("batchsize", BATCH_SIZE) \
            .save()
        
        logger.info(f"Successfully saved data to {POSTGRES_SCHEMA}.{table_name}")
        
    except Exception as e:
        logger.error(f"Failed to write to PostgreSQL: {str(e)}")
        raise


def main():
    """Main pipeline execution"""
    try:
        logger.info("=" * 80)
        logger.info("Starting API to PostgreSQL Pipeline")
        logger.info("=" * 80)
        
        # Create Spark session
        spark = create_spark_session()
        
        # Fetch data from API
        api_data = fetch_api_data(API_URL)
        
        if not api_data:
            logger.warning("No data fetched from API")
            return
        
        # Infer schema from first record
        schema = infer_schema(spark, api_data[0])
        
        # Create DataFrame
        df = create_dataframe(spark, api_data, schema)
        
        # Show sample data
        logger.info("Sample data:")
        df.show(5, truncate=False)
        
        # Save to PostgreSQL
        save_to_postgres(df, TABLE_NAME, mode="append")
        
        logger.info("=" * 80)
        logger.info("Pipeline completed successfully!")
        logger.info("=" * 80)
        
    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}", exc_info=True)
        sys.exit(1)
    finally:
        if 'spark' in locals():
            spark.stop()
            logger.info("Spark session stopped")


if __name__ == "__main__":
    main()