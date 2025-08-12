from src.schemas import impressions_schema, clicks_schema, add_to_carts_schema, previous_orders_schema

def test_schemas_exist():
    assert impressions_schema is not None
    assert clicks_schema is not None
    assert add_to_carts_schema is not None
    assert previous_orders_schema is not None
