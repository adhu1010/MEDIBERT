# Assume your NER setup and functions (pipeline, process_ner etc.) are defined above this point
# from transformers import pipeline, AutoTokenizer
# from pypdf import PdfReader
# model_name =  "blaze999/Medical-NER"
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# ner_pipeline = pipeline(...)
# def read_pdf(...): ...
# def chunk_text(...): ...
# def process_ner(...): ... # This function should return the entities_by_type dictionary

# --- Required Libraries for this part ---
from context.ner import process_ner, read_pdf
from context.context_to_paragraph import context_to_para
import sys
try:
    from datasets import load_dataset
    import pandas as pd
except ImportError as e:
    print(f"Error importing libraries: {e}")
    print("Please ensure 'datasets' and 'pandas' are installed.")
    print("You can install them using: pip install datasets pandas")
    sys.exit(1)

import json
import os

# --- Dataset Loading and Preparation ---

def load_and_prepare_dataset(dataset_name="Shaheer14326/Disease_Symptoms_Dataset"):
    """Loads the dataset and prepares it for efficient lookup."""
    print(f"Loading dataset '{dataset_name}'...")
    try:
        # Using trust_remote_code=True might be necessary for some datasets on the Hub
        ds = load_dataset(dataset_name, trust_remote_code=True)
        df = ds['train'].to_pandas()
        print(f"Dataset loaded with {len(df)} entries.")

        # --- Preprocessing for lookup ---
        # Normalize the 'Disease' column for case-insensitive, whitespace-insensitive matching
        df['normalized_disease'] = df['Disease'].str.lower().str.strip()
        print("Dataset prepared for lookup (normalized 'Disease' column added).")
        return df
    except Exception as e:
        print(f"Error loading or preparing dataset: {e}")
        # Return None or raise error, depending on desired handling
        return None

# --- Dataset Lookup Function ---

def lookup_disease_in_dataset(disease_name, dataset_df):
    """
    Looks up a disease (case-insensitive) in the prepared dataset DataFrame.
    Returns a dictionary with dataset info if found, otherwise None.
    """
    if dataset_df is None or disease_name is None:
        return None

    normalized_lookup = disease_name.lower().strip()
    # Use boolean indexing on the pre-calculated normalized column
    matches = dataset_df[dataset_df['normalized_disease'] == normalized_lookup]

    if matches.empty:
        return None # Not found

    # Handle multiple matches if they occur (e.g., different entries for same normalized name)
    # For simplicity, we'll take the first match. Could be extended to return all matches.
    match_row = matches.iloc[0]

    # Extract info from the matched row
    disease_info = {
        'disease_name_in_dataset': match_row.get('Disease', disease_name), # Get original casing from dataset
        'description': None,
        'symptoms': [],
        'precautions': [] # Mapped to 'Treatment' in NER structure?
    }

    # Get Description
    desc = match_row.get('Description')
    if desc and pd.notna(desc):
         desc_str = str(desc).strip()
         if desc_str:
            disease_info['description'] = desc_str

    # Collect Symptoms from dataset row
    symptoms = []
    for i in range(1, 18):
        symptom_col = f'Symptom_{i}'
        if symptom_col in match_row and pd.notna(match_row[symptom_col]):
            symptom_text = str(match_row[symptom_col]).strip()
            if symptom_text:
                symptoms.append(symptom_text)
    # Store unique symptoms
    disease_info['symptoms'] = sorted(list(set(symptoms)))

    # Collect Precautions from dataset row
    precautions = []
    for i in range(1, 5):
        precaution_col = f'Precaution_{i}'
        if precaution_col in match_row and pd.notna(match_row[precaution_col]):
             precaution_text = str(match_row[precaution_col]).strip()
             if precaution_text:
                precautions.append(precaution_text)
    # Store unique precautions
    disease_info['precautions'] = sorted(list(set(precautions)))

    return disease_info

# --- Context Generation Function ---

def create_context_from_ner_and_dataset(ner_entities, dataset_df):
    """
    Generates a context string by combining NER findings with dataset lookups.

    Args:
        ner_entities (dict): The dictionary returned by the process_ner function.
                             Expected format: {'ENTITY_TYPE': [term1, term2, ...]}
                             or {'ENTITY_TYPE': [[term1, score1], [term2, score2], ...]}
        dataset_df (pd.DataFrame): The prepared Pandas DataFrame of the disease dataset.

    Returns:
        str: A formatted context string.
    """
    if not isinstance(ner_entities, dict):
        return "Error: NER entities data is not a valid dictionary."
    if dataset_df is None:
        return "Error: Dataset DataFrame is not available."

    context_parts = ["Context generated from document analysis and dataset lookup:"]
    processed_ner_diseases = set() # To avoid duplicate lookups for same disease

    # --- 1. Process Diseases Found by NER ---
    ner_disease_list = ner_entities.get('DISEASE', [])
    if not ner_disease_list:
        context_parts.append("\nNo specific diseases were identified in the source document.")
    else:
        context_parts.append("\n--- Disease Information (from Document & Dataset) ---")

        # Extract just the disease names, handling potential [term, score] format
        disease_names = []
        for item in ner_disease_list:
            if isinstance(item, (list, tuple)) and len(item) > 0:
                disease_names.append(str(item[0])) # Get term from [term, score]
            else:
                disease_names.append(str(item)) # Assume it's just the term

        for disease_name in set(disease_names): # Process unique disease names
            if not disease_name or not disease_name.strip(): continue

            normalized_disease = disease_name.lower().strip()
            if normalized_disease in processed_ner_diseases: continue

            context_parts.append(f"\nRegarding '{disease_name}' (identified in document):")
            dataset_info = lookup_disease_in_dataset(disease_name, dataset_df)

            if dataset_info:
                # Found in dataset - provide details
                context_parts.append(f"  Dataset details for '{dataset_info['disease_name_in_dataset']}':")
                desc = dataset_info['description']
                symp = dataset_info['symptoms']
                prec = dataset_info['precautions']

                context_parts.append(f"  - Description: {desc if desc else 'Not available in dataset.'}")
                context_parts.append(f"  - Common Symptoms: {', '.join(symp) if symp else 'Not listed in dataset.'}")
                context_parts.append(f"  - Precautions/Management: {', '.join(prec) if prec else 'Not listed in dataset.'}")
            else:
                # Not found in dataset
                context_parts.append(f"  Dataset details: No specific entry found for '{disease_name}' in the loaded dataset.")

            processed_ner_diseases.add(normalized_disease)


    # --- 2. List Other Entities Found by NER ---
    context_parts.append("\n--- Other Entities Identified in Document ---")
    other_entities_found = False
    for entity_type, entities in ner_entities.items():
        if entity_type == 'DISEASE' or not entities: # Skip diseases (handled above) or empty lists
            continue

        # Extract terms, handling potential [term, score] format
        terms = []
        for item in entities:
             if isinstance(item, (list, tuple)) and len(item) > 0:
                 terms.append(str(item[0])) # Get term from [term, score]
             else:
                 terms.append(str(item)) # Assume it's just the term

        unique_terms = sorted(list(set(term for term in terms if term and term.strip()))) # Get unique, non-empty terms

        if unique_terms:
             formatted_type = entity_type.replace('_', ' ').title()
             context_parts.append(f"- {formatted_type}: {', '.join(unique_terms)}")
             other_entities_found = True

    if not other_entities_found:
         context_parts.append("No other specific entities (like symptoms, drugs, tests etc.) were identified in the source document or the lists were empty.")

    return "\n".join(context_parts)

# --- Main Execution Example ---

def initialise(pdf_name):
    try:
        # 1. Load and prepare the dataset
        disease_df = load_and_prepare_dataset()
        if disease_df is None:
            sys.exit("Failed to load dataset. Exiting.")

        # 2. Process the document with NER
        document_text = read_pdf(pdf_name)
        if document_text:
            print("Processing document with NER...")
            ner_output_data = process_ner(document_text)  # Get NER results
            
            # 3. Generate context using NER output and Dataset
            print("\n--- Generating Context ---")
            final_context = create_context_from_ner_and_dataset(ner_output_data, disease_df)

            # 4. Print the final context
            print("\n--- Final Generated Context ---")
            print(final_context)

            # 5. Save the context
            output_file = "final_context_output.txt"
            try:
                with open(output_file, "w", encoding="utf-8") as f:
                    f.write(final_context)
                print(f"\nContext saved to '{output_file}'")
            except Exception as e:
                print(f"Error saving context: {e}")
        else:
            print("No text could be extracted from the PDF")
    except FileNotFoundError:
        print("PDF file 'text.pdf' not found. Please check the file path.")
    except Exception as e:
        print(f"An error occurred: {e}")
    context_to_para()
