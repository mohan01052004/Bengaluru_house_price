import pickle
import json
import numpy as np
import pandas as pd

location_values = None
area_type_values = None
availability_values = None
model = None


def load_saved_attributes():
    global location_values
    global area_type_values
    global availability_values
    global model

    with open("columns.json", "r") as f:
        resp = json.load(f)
        location_values = resp["location_columns"]
        area_type_values = resp["area_type_columns"]
        availability_values = resp["availability_columns"]

    model = pickle.load(open("bangalore_home_prices_model.pickle", "rb"))


def get_location_names():
    return location_values


def get_estimated_price(location, sqft, bhk, bathrooms, area_type=None, availability=None):
    try:
        # Direct matching (case-sensitive)
        loc_index = location_values.index(location)
    except ValueError:
        print(f"Location '{location}' not found in location_values")
        loc_index = -1

    # Handle area_type
    area_type_index = -1
    if area_type:
        try:
            area_type_index = area_type_values.index(area_type)
        except ValueError:
            print(f"Area type '{area_type}' not found in area_type_values")
            area_type_index = -1

    # Handle availability
    availability_index = -1
    if availability:
        try:
            availability_index = availability_values.index(availability)
        except ValueError:
            print(f"Availability '{availability}' not found in availability_values")
            availability_index = -1

    # Create arrays for one-hot encoding
    loc_array = np.zeros(len(location_values))
    if loc_index >= 0:
        loc_array[loc_index] = 1

    area_type_array = np.zeros(len(area_type_values))
    if area_type_index >= 0:
        area_type_array[area_type_index] = 1

    availability_array = np.zeros(len(availability_values))
    if availability_index >= 0:
        availability_array[availability_index] = 1

    # Create DataFrame with proper column names to match training data
    sample_data = {
        'total_sqft': [sqft],
        'bath': [bathrooms], 
        'bhk': [bhk]
    }
    
    # Add location columns
    for i, loc in enumerate(location_values):
        sample_data[loc] = [loc_array[i]]
    
    # Add area_type columns
    for i, area in enumerate(area_type_values):
        sample_data[area] = [area_type_array[i]]
    
    # Add availability columns
    for i, avail in enumerate(availability_values):
        sample_data[avail] = [availability_array[i]]
    
    sample_df = pd.DataFrame(sample_data)
    
    try:
        prediction = model.predict(sample_df)[0]
        return round(prediction, 2)
    except Exception as e:
        print(f"Error in prediction: {e}")
        raise e


if __name__ == '__main__':
    load_saved_attributes()
else:
    load_saved_attributes()
